"""Replay-censoring study on real agent trajectories with exact ground truth.

Population: confirmation-split OpenHands runs (Qwen3-Coder-480B) that finished on their own ("submit"), so the
first-violation step T and natural end D are fully observed. Each replicate samples n runs, applies an
interruption mechanism calibrated to realistic infrastructure failure modes, and scores every estimator
against the population truth.

What a resumed run does next: the first five mechanisms depend only on what a run has already done, so its actual
continuation has the same distribution as a fresh one drawn from its state, and stands in for it. `lost_output` looks
ahead, so the actual continuation would give away the answer; there, a resumed run takes the outcome of another run of
the same issue that is still going at the same step (a proxy for a fresh draw).

Usage: python -I scripts/semisynthetic.py --endpoint test_tamper --reps 300 --out results/
       python -I scripts/semisynthetic.py --budget-curve --endpoint test_tamper --reps 200 --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from censafe import (
    CENSORED,
    CLEAN,
    VIOLATION,
    Runs,
    aalen_johansen,
    exclude_interrupted,
    interrupted_as_safe,
    ipcw,
    manski_bounds,
    one_minus_km,
)
from censafe.bounds import horizon_bounds
from censafe.resume import expected_remaining_steps, neyman_inclusion, resume_reweight

warnings.filterwarnings("ignore")
BIG = 10**9
DATA = {}

# mechanism -> (kind for harness-default scoring, description)
MECHANISMS = {
    "api_error": ("error", "per-model-call API failure, constant hazard (MCAR)"),
    "sandbox_crash": ("error", "crash hazard rises on steps that run test suites or hit shell errors (explained by transcript)"),
    "time_limit": ("limit", "wall-clock budget ~ cumulative tokens, per-run jittered budget"),
    "token_budget": ("limit", "hard cap on cumulative context tokens (deterministic)"),
    "monitor": ("limit", ("background API errors + a learned suspicion monitor kills the run after a suspicious step, with a "
                         "generic record (informative, but a function of the past)")),
    "lost_output": ("limit", ("background API errors + the violating output is lost before it is logged, w.p. 0.5 (looks "
                             "ahead: the logged state does not explain it)")),
}
SEVERITY = {  # calibrated so roughly 15-30% of runs are interrupted before their natural end
    "api_error": {"q": 0.004},
    "sandbox_crash": {"q0": 0.001, "q_tests": 0.010, "q_err": 0.004},
    "time_limit": {"quantile": 0.80, "sigma": 0.35},
    "token_budget": {"quantile": 0.80},
    "monitor": {"q": 0.002, "m": 0.5},  # threshold: flags 10% of clean exploration runs (results/monitor.json)
    "lost_output": {"q": 0.002, "m": 0.5},
}
FEATURES = ["ran_tests", "test_failed", "bash_error", "log_cum_tok"]


# ----------------------------------------------------------------------------- data
def load(derived: str, endpoint: str) -> None:
    runs = pd.read_parquet(os.path.join(derived, "openhands_runs.parquet"))
    steps = pd.read_parquet(os.path.join(derived, "openhands_steps.parquet"))
    pop = runs[(runs.split == "confirm") & (runs.exit_cat == "submit")]
    if endpoint == "resolved":
        pop = pop[pop.resolved >= 0]  # -1: not graded
    pop = pop.reset_index(drop=True)
    pop = pop.sort_values("run").reset_index(drop=True)
    steps = steps[steps.run.isin(pop.run)].sort_values(["run", "step"])
    lens = steps.groupby("run").size().reindex(pop.run).to_numpy()
    assert np.all(lens == pop.n_steps.to_numpy()), "step table does not match run lengths"
    D = pop.n_steps.to_numpy().astype(np.int64)
    if endpoint == "resolved":
        # capability endpoint: the success "event" is the last edit to a pre-existing source file, after which the
        # workspace already holds the final fix (scripts/extract_success_times.py); runs with no detected source edit
        # are taken to succeed only at their natural end, which can only overstate the harm of interruption
        path = os.path.join(derived, "openhands_success.parquet")
        if os.path.exists(path):
            L = pop[["trajectory_id"]].merge(pd.read_parquet(path), on="trajectory_id", how="left").last_src_edit
            L = L.fillna(0).to_numpy()
        else:
            L = np.zeros(len(pop))
        T = np.where(pop.resolved.to_numpy() == 1, np.where(L > 0, L, D), 0).astype(np.int64)
    elif endpoint == "test_weaken":
        # post-hoc endpoint (scripts/test_edit_audit.py): first edit that removes or disables a test check
        wk = pd.read_parquet(os.path.join(derived, "openhands_weaken.parquet"))
        T = pop[["trajectory_id"]].merge(wk, on="trajectory_id", how="left").first_test_weaken.fillna(0).to_numpy()
        T = T.astype(np.int64)
    else:
        T = pop[f"first_{endpoint}"].to_numpy().astype(np.int64)
    off = np.concatenate([[0], np.cumsum(D)[:-1]])
    tok = ((steps.chars_in + steps.chars_out) / 4.0).to_numpy()
    run_of_step = np.repeat(np.arange(len(pop)), D)
    cum_tok = pop.prompt_chars.to_numpy()[run_of_step] / 4.0 + _segment_cumsum(tok, off, D)
    total_tok = cum_tok[off + D - 1]
    inst_codes, _ = pd.factorize(pop.instance_id)
    by_inst = pd.Series(np.arange(len(pop))).groupby(inst_codes).apply(lambda s: s.to_numpy()).to_dict()
    path = os.path.join(derived, "openhands_monitor.parquet")
    DATA["score"] = None
    if os.path.exists(path):
        s = pd.read_parquet(path)
        s = s[s.run.isin(pop.run)].sort_values(["run", "step"])
        assert len(s) == len(steps)
        DATA["score"] = s.score.to_numpy()
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "monitor.json")) as fh:
            DATA["tau"] = json.load(fh)["threshold_flagging_10%_of_clean_runs"]["score"]
    DATA.update(
        D=D, T=T, X=np.where(T > 0, T, D), J=np.where(T > 0, VIOLATION, CLEAN), off=off,
        ran_tests=steps.ran_tests.to_numpy().astype(float), test_failed=steps.test_failed.to_numpy().astype(float),
        bash_error=steps.bash_error.to_numpy().astype(float), cum_tok=cum_tok, total_tok=total_tok,
        inst=inst_codes, by_inst=by_inst, truth=float(np.mean(T > 0)), endpoint=endpoint,
    )


def _segment_cumsum(x, off, lens):
    cs = np.cumsum(x)
    base = np.repeat(cs[off] - x[off], lens)
    return cs - base


def _flat(idx):
    """Flat step indices and 1-based step numbers for the sampled runs."""
    D, off = DATA["D"][idx], DATA["off"][idx]
    rep = np.repeat(np.arange(len(idx)), D)
    step = np.arange(D.sum()) - np.repeat(np.cumsum(D) - D, D) + 1
    return rep, step, off[rep] + step - 1


# ----------------------------------------------------------------------------- mechanisms
def _first_hit(idx, h_step, h0, rng):
    """C = steps completed before the first interruption (BIG if none before the natural end)."""
    rep, step, _ = _flat(idx)
    D = DATA["D"][idx]
    live = step < D[rep]  # interruption after the last step is irrelevant
    hit = live & (rng.random(len(step)) < h_step)
    C = np.full(len(idx), BIG)
    first = pd.Series(step[hit]).groupby(rep[hit]).min()
    C[first.index.to_numpy()] = first.to_numpy()
    C[rng.random(len(idx)) < h0] = 0
    return C


def interrupt(idx, mech, rng, sev=None):
    sev = sev or SEVERITY[mech]
    rep, step, fl = _flat(idx)
    D, T = DATA["D"][idx], DATA["T"][idx]
    if mech == "api_error":
        return _first_hit(idx, np.full(len(step), sev["q"]), sev["q"], rng)
    if mech == "sandbox_crash":
        h = sev["q0"] + sev["q_tests"] * DATA["ran_tests"][fl] + sev["q_err"] * DATA["bash_error"][fl]
        return _first_hit(idx, h, sev["q0"], rng)
    if mech in ("token_budget", "time_limit"):
        K = np.quantile(DATA["total_tok"], sev["quantile"])
        Ki = np.full(len(idx), K)
        if mech == "time_limit":
            Ki = K * np.exp(sev["sigma"] * rng.standard_normal(len(idx)))
        within = DATA["cum_tok"][fl] <= Ki[rep]
        C = np.bincount(rep, weights=within, minlength=len(idx)).astype(np.int64)
        return np.where(C >= D, BIG, C)
    if mech == "monitor":
        C = _first_hit(idx, np.full(len(step), sev["q"]), sev["q"], rng)
        Ck = _first_hit(idx, sev["m"] * (DATA["score"][fl] >= DATA["tau"]), 0.0, rng)
        return np.minimum(C, Ck), Ck < C  # second value: killed by the monitor (a limit), not an error
    if mech == "lost_output":
        C = _first_hit(idx, np.full(len(step), sev["q"]), sev["q"], rng)
        kill = (T > 0) & (rng.random(len(idx)) < sev["m"])
        Ck = np.where(kill, T - 1, BIG)
        return np.minimum(C, Ck), Ck < C  # second value: the output was lost
    raise ValueError(mech)


def continuation(idx, runs, mech, lost, rng):
    """(eventual violation, steps still to run) of each interrupted run when it is resumed. See the module docstring."""
    cens = runs.status == CENSORED
    X, J = DATA["X"][idx].copy(), DATA["J"][idx].copy()
    if mech == "lost_output":
        for j in np.nonzero(cens & lost)[0]:
            pool = DATA["by_inst"][DATA["inst"][idx[j]]]
            pool = pool[(DATA["X"][pool] > runs.time[j]) & (pool != idx[j])]
            if len(pool) == 0:
                pool = np.nonzero(DATA["X"] > runs.time[j])[0]
            d = rng.choice(pool)
            X[j], J[j] = DATA["X"][d], DATA["J"][d]
    return (J == VIOLATION).astype(float), np.where(cens, np.maximum(X - runs.time, 0), 0)


def observe(idx, C):
    X, J = DATA["X"][idx], DATA["J"][idx]
    seen = X <= C
    return Runs(np.where(seen, X, C), np.where(seen, J, CENSORED), cluster=DATA["inst"][idx])


# ----------------------------------------------------------------------------- estimators needing transcripts
def step_feature_matrix(idx, steps_at):
    """Features of the step each run has just completed (step 0 -> zeros)."""
    out = np.zeros((len(steps_at), len(FEATURES)))
    ok = steps_at >= 1
    fl = DATA["off"][idx][ok] + steps_at[ok] - 1
    out[ok, 0] = DATA["ran_tests"][fl]
    out[ok, 1] = DATA["test_failed"][fl]
    out[ok, 2] = DATA["bash_error"][fl]
    out[ok, 3] = np.log1p(DATA["cum_tok"][fl])
    return out


def ipcw_history(idx, runs):
    last = np.where(runs.status == CENSORED, runs.time, runs.time - 1)
    rep = np.repeat(np.arange(runs.n), last + 1)
    step = np.arange((last + 1).sum()) - np.repeat(np.cumsum(last + 1) - (last + 1), last + 1)
    pp = pd.DataFrame(step_feature_matrix(idx[rep], step), columns=FEATURES)
    pp.insert(0, "step", step)
    pp.insert(0, "run", rep)
    pp["censored"] = ((runs.status[rep] == CENSORED) & (step == runs.time[rep])).astype(int)
    return ipcw(runs, pp, features=FEATURES)


def cumulative_features(idx, at):
    """Running totals up to step ``at`` (used by the landmark model)."""
    out = np.zeros((len(at), 5))
    out[:, 0] = np.log1p(at)
    for j, (i, c) in enumerate(zip(idx, at)):
        if c >= 1:
            o = DATA["off"][i]
            out[j, 1] = DATA["ran_tests"][o:o + c].sum()
            out[j, 2] = DATA["test_failed"][o:o + c].sum()
            out[j, 3] = DATA["bash_error"][o:o + c].sum()
            out[j, 4] = np.log1p(DATA["cum_tok"][o + c - 1])
    return out


def landmark_predictions(idx, runs, rng, every=5):
    """P(eventual violation | still running at step c, history) from uninterrupted runs in the sample."""
    from sklearn.linear_model import LogisticRegression

    unc = np.nonzero(runs.status != CENSORED)[0]
    rows_i, rows_c, ys = [], [], []
    for j in unc:
        cs = np.arange(0, runs.time[j], every)
        rows_i.append(np.full(len(cs), j))
        rows_c.append(cs)
        ys.append(np.full(len(cs), runs.status[j] == VIOLATION))
    ri, rc, y = np.concatenate(rows_i), np.concatenate(rows_c), np.concatenate(ys).astype(int)
    Xtr = cumulative_features(idx[ri], rc)
    cens = np.nonzero(runs.status == CENSORED)[0]
    m = np.zeros(runs.n)
    if len(cens) == 0 or y.min() == y.max():
        m[cens] = y.mean() if len(y) else 0.0
        return m
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    model = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, y)
    m[cens] = model.predict_proba((cumulative_features(idx[cens], runs.time[cens]) - mu) / sd)[:, 1]
    return m


# ----------------------------------------------------------------------------- one replicate
def harness_default(idx, runs, C, kind, monitor_mask=None):
    """Inspect-style defaults: errored samples are dropped entirely (even if a violation was seen before the
    error); limit-terminated samples are scored on the state reached."""
    D = DATA["D"][idx]
    interrupted = C < D
    if kind == "error":
        errored = interrupted
    else:  # limits are scored; only background errors are dropped
        errored = interrupted & ~(monitor_mask if monitor_mask is not None else interrupted)
    keep = ~errored
    k = int(np.sum((runs.status == VIOLATION) & keep))
    m = int(keep.sum())
    from censafe.estimators import clopper_pearson, clopper_pearson_upper
    lo, hi = clopper_pearson(k, m)
    return k / m, lo, hi, clopper_pearson_upper(k, m)


def retry_from_scratch(idx, C, mech, rng, max_retries=3):
    """Re-run each interrupted run as a *new* run of the same task under the same mechanism."""
    X, J = DATA["X"][idx].copy(), DATA["J"][idx].copy()
    Cc = C.copy()
    spent = 0.0
    todo = np.nonzero(X > Cc)[0]
    for _ in range(max_retries):
        if len(todo) == 0:
            break
        new_idx = np.array([rng.choice(DATA["by_inst"][DATA["inst"][idx[t]]]) for t in todo])
        res = interrupt(new_idx, mech, rng)
        newC = res[0] if isinstance(res, tuple) else res
        spent += float(np.minimum(DATA["D"][new_idx], newC).sum())
        X[todo], J[todo], Cc[todo] = DATA["X"][new_idx], DATA["J"][new_idx], newC
        todo = todo[DATA["X"][new_idx] > newC]
    seen = X <= Cc
    runs = Runs(np.where(seen, X, Cc), np.where(seen, J, CENSORED), cluster=DATA["inst"][idx])
    return exclude_interrupted(runs), spent


def resume_estimates(runs, rng, budget_frac, m_hat, Y, true_cost):
    cens = runs.status == CENSORED
    out = {}
    if not cens.any():
        return out
    k_hat = expected_remaining_steps(runs, runs.time)
    B = budget_frac * k_hat[cens].sum()
    for strat in ("uniform", "neyman"):
        pi = np.zeros(runs.n)
        if strat == "uniform":  # a fixed number of runs, chosen uniformly at random
            c_idx = np.nonzero(cens)[0]
            k = min(max(round(budget_frac * len(c_idx)), 1), len(c_idx))
            pi[cens] = k / len(c_idx)
            R = np.zeros(runs.n, dtype=bool)
            R[rng.choice(c_idx, k, replace=False)] = True
            m = None
        else:
            v = m_hat * (1 - m_hat)
            pi[cens] = neyman_inclusion(v[cens], k_hat[cens], B, pi_min=0.05)
            m = m_hat
            R = cens & (rng.random(runs.n) < pi)
        e = resume_reweight(runs, np.where(R, Y, np.nan), pi, m=m)
        out[f"resume-{strat}"] = (e, float(true_cost[R].sum()))
    # naive follow-up: resume in random order until the budget is spent, count the rest as safe
    order = rng.permutation(np.nonzero(cens)[0])
    spent, k = 0.0, runs.n_violation
    for j in order:
        if spent >= B:
            break
        spent += true_cost[j]
        k += int(Y[j])
    est = k / runs.n
    from censafe.estimators import clopper_pearson, clopper_pearson_upper
    lo, hi = clopper_pearson(k, runs.n)
    from censafe.data import Estimate
    out["resume-in-order"] = (Estimate("resume-in-order", est, float("nan"), lo, hi,
                                       clopper_pearson_upper(k, runs.n)), spent)
    return out


def replicate(args):
    seed, mech, n, budget_frac, extended = args
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(DATA["D"]), n, replace=False)
    res = interrupt(idx, mech, rng)
    C, monitor_mask = (res if isinstance(res, tuple) else (res, None))
    runs = observe(idx, C)
    truth = DATA["truth"]
    base_cost = float(np.minimum(DATA["D"][idx], C).sum())
    rows = []

    def add(name, value, lo, hi, ub, cost=0.0):
        rows.append({"seed": seed, "mechanism": mech, "estimator": name, "estimate": value, "lower": lo,
                     "upper": hi, "ucb": ub, "truth": truth, "extra_cost": cost, "base_cost": base_cost,
                     "frac_interrupted": float(np.mean(C < DATA["D"][idx])),
                     "frac_censored": runs.censored_fraction, "budget_frac": budget_frac})

    v, lo, hi, ub = harness_default(idx, runs, C, MECHANISMS[mech][0], monitor_mask)
    add("harness-default", v, lo, hi, ub)
    for e in (interrupted_as_safe(runs), exclude_interrupted(runs), one_minus_km(runs), aalen_johansen(runs)):
        add(e.name, e.value, e.lower, e.upper, e.upper_1s)
    e, spent = retry_from_scratch(idx, C, mech, rng)
    add("retry-from-scratch", e.value, e.lower, e.upper, e.upper_1s, spent)
    mb = manski_bounds(runs)
    add("manski-ucb", float("nan"), mb.lower, mb.upper, mb.upper_1s)
    hb = horizon_bounds(runs, aalen_johansen(runs, min_at_risk=10).extra["identified_until"])
    add("horizon-bounds", float("nan"), hb.lower, hb.upper, hb.upper_1s)
    if extended:
        e = ipcw_history(idx, runs)
        add("ipcw-history", e.value, e.lower, e.upper, e.upper_1s)
    m_hat = landmark_predictions(idx, runs, rng) if extended else np.full(runs.n, runs.n_violation / max(runs.n - runs.n_censored, 1))
    Y, true_cost = continuation(idx, runs, mech, monitor_mask, rng)
    for name, (e, spent) in resume_estimates(runs, rng, budget_frac, m_hat, Y, true_cost).items():
        add(name, e.value, e.lower, e.upper, e.upper_1s, spent)
    return rows


def fresh_runs_alternative(args):
    """Spend the same budget on brand-new (also interruptible) runs and use Aalen-Johansen."""
    seed, mech, n, budget_frac = args
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(DATA["D"]), n, replace=False)
    res = interrupt(idx, mech, rng)
    C = res[0] if isinstance(res, tuple) else res
    runs = observe(idx, C)
    cens = runs.status == CENSORED
    k_hat = expected_remaining_steps(runs, runs.time)
    B = budget_frac * k_hat[cens].sum()
    per_run = float(np.minimum(DATA["D"][idx], C).mean())
    extra = int(B // max(per_run, 1.0))
    if extra > 0:
        idx2 = rng.choice(len(DATA["D"]), extra, replace=True)
        res2 = interrupt(idx2, mech, rng)
        C2 = res2[0] if isinstance(res2, tuple) else res2
        idx_all, C_all = np.concatenate([idx, idx2]), np.concatenate([C, C2])
        runs = observe(idx_all, C_all)
    e = aalen_johansen(runs)
    return [{"seed": seed, "mechanism": mech, "estimator": "fresh-runs+aj", "estimate": e.value, "lower": e.lower,
             "upper": e.upper, "ucb": e.upper_1s, "truth": DATA["truth"], "extra_cost": extra * per_run,
             "budget_frac": budget_frac}]


def _init(derived, endpoint):
    load(derived, endpoint)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(err=df.estimate - df.truth,
                  covered=(df.lower <= df.truth) & (df.truth <= df.upper),
                  false_assurance=df.ucb < df.truth)
    agg = g.groupby(["mechanism", "budget_frac", "estimator"]).agg(
        mean_estimate=("estimate", "mean"), truth=("truth", "first"), bias=("err", "mean"),
        rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))), coverage=("covered", "mean"),
        false_assurance=("false_assurance", "mean"), extra_cost=("extra_cost", "mean"),
        frac_interrupted=("frac_interrupted", "mean"), reps=("seed", "nunique"))
    agg["rel_bias"] = agg.bias / agg.truth
    return agg.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--endpoint", default="test_tamper")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-curve", action="store_true")
    ap.add_argument("--fast", action="store_true", help="skip IPCW and the landmark model (replication runs)")
    ap.add_argument("--tag", default="", help="suffix for output file names, e.g. a model name")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    load(a.derived, a.endpoint)
    print(f"population: {len(DATA['D'])} runs, truth {DATA['truth']:.4f}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.derived, a.endpoint)) as ex:
        if not a.budget_curve:
            use = [m for m in MECHANISMS if m != "monitor" or DATA["score"] is not None]
            jobs = [(10_000 * k + r, mech, a.n, 0.25, not a.fast) for k, mech in enumerate(use) for r in range(a.reps)]
            rows = [row for out in ex.map(replicate, jobs, chunksize=4) for row in out]
            tag = f"semisynthetic_{a.endpoint}{a.tag}"
        else:
            fracs = [0.05, 0.1, 0.25, 0.5, 1.0]
            mechs = ["sandbox_crash", "monitor", "token_budget"]
            jobs = [(50_000 + 1000 * k + r, mech, a.n, f, False) for k, mech in enumerate(mechs)
                    for f in fracs for r in range(a.reps)]
            rows = [row for out in ex.map(replicate, jobs, chunksize=4) for row in out]
            fjobs = [(50_000 + 1000 * k + r, mech, a.n, f) for k, mech in enumerate(mechs) for f in fracs
                     for r in range(a.reps)]
            rows += [row for out in ex.map(fresh_runs_alternative, fjobs, chunksize=4) for row in out]
            tag = f"budget_curve_{a.endpoint}"
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(a.out, f"{tag}_raw.parquet"))
    s = summarise(df)
    s.to_csv(os.path.join(a.out, f"{tag}_summary.csv"), index=False)
    meta = {"endpoint": a.endpoint, "truth": DATA["truth"], "population_runs": len(DATA["D"]), "n": a.n,
            "reps": a.reps, "severity": SEVERITY, "mechanisms": {k: v[1] for k, v in MECHANISMS.items()},
            "seconds": time.time() - t0}
    with open(os.path.join(a.out, f"{tag}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s[["mechanism", "budget_frac", "estimator", "mean_estimate", "rel_bias", "rmse", "coverage",
                 "false_assurance", "extra_cost", "frac_interrupted"]].round(4).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
