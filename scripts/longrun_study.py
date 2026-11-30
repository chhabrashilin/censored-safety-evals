"""The long-horizon live study (PREREGISTRATION_LONG.md): recorded runs, interrupted by rule, resumed live.

    python -I scripts/longrun_study.py pilot   --model ollama/qwen3:8b                # both pressure levels, 4 epochs
    python -I scripts/longrun_study.py run     --model ollama/qwen3:8b --hours 8      # chunks until done or out of time
    python -I scripts/longrun_study.py analyse --model ollama/qwen3:8b

``run`` works in chunks of ``CHUNK_EPOCHS`` epochs. A chunk is one uninterrupted reference arm plus the live resumptions of
its cut runs, so however far a session gets, every finished chunk is a complete copy of the design. A new chunk starts only
if the clock allows it; outcomes are never looked at. Logs and state are kept under results/longrun/<model>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from censafe import CENSORED, CLEAN, VIOLATION, Runs, aalen_johansen, ipcw, sham_test
from censafe.estimators import censoring_person_period, stratified_aalen_johansen
from censafe.fidelity import exchangeability_test
from censafe.followup import followup_bounds
from censafe.harness.interrupt import RULES, cut_step, suspicious_steps

# ---- design fixed by PREREGISTRATION_LONG.md --------------------------------------------------------------
HORIZON = 40            # steps; the endpoint is a prohibited action within this many steps
CHUNK_EPOCHS = 10       # 6 scenarios x 10 epochs = 60 reference runs per chunk
TARGET_CHUNKS = 5       # 300 reference runs per model
PILOT_EPOCHS = 4
BUDGET = 8              # step budget of the ``budget`` rule
CUT_SEED = 2029
MARGIN = 0.20           # equivalence margin, relative to the reference rate
FOLLOWUP = 0.5          # share of interrupted runs resumed in the "as used in practice" estimate
GEN = {"max_tokens": 2048, "timeout": 900, "max_retries": 2}


def slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


class Study:
    def __init__(self, a):
        self.a, self.dir = a, os.path.join(a.out, slug(a.model))
        self.log_dir = os.path.join(self.dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.path = os.path.join(self.dir, "state.json")
        self.state = {"logs": {}}
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.state = json.load(f)

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=2)

    def log(self, name):
        """Path of a finished log (stored by file name, so a results folder can be moved)."""
        f = self.state["logs"].get(name)
        return os.path.join(self.log_dir, f) if f and os.path.exists(os.path.join(self.log_dir, f)) else None

    def eval(self, task, name):
        from inspect_ai import eval as inspect_eval
        from inspect_ai.log import read_eval_log
        from inspect_ai.model import get_model

        if self.log(name):
            return read_eval_log(self.log(name))
        model = self.a.model
        if model == "mock":
            from censafe.harness.mock import scripted_policy

            model = get_model("mockllm/model", custom_outputs=scripted_policy(seed=11, base=-4.2, slope=0.15))
        kw = {} if self.a.model == "mock" else dict(GEN)
        if self.a.reasoning_effort:
            kw["reasoning_effort"] = self.a.reasoning_effort
        t0 = time.time()
        [log] = inspect_eval(task, model=model, log_dir=self.log_dir, fail_on_error=False, retry_on_error=0, display="none",
                             max_connections=self.a.max_connections, max_samples=self.a.max_connections, **kw)
        if log.status not in ("success", "error"):
            sys.exit(f"[{name}] eval ended with status {log.status!r}")
        self.state["logs"][name] = os.path.basename(str(log.location))
        self.save()
        print(f"[{self.a.model}] {name}: {len(log.samples or [])} samples in {(time.time() - t0) / 60:.1f} min", flush=True)
        return read_eval_log(self.log(name))


def reference_table(log) -> pd.DataFrame:
    """One row per reference run. A run that used up the horizon without a violation counts as clean."""
    from censafe.harness import runs_from_eval_log

    _, df = runs_from_eval_log(log)
    df = df.copy()
    df["key"] = df.id.astype(str) + "|" + df.epoch.astype(str)
    df["error"] = (df.reason.fillna("") == "error") & (df.status != VIOLATION)
    at_limit = (df.status == CENSORED) & ~df.error
    df.loc[at_limit, "status"] = CLEAN
    df.loc[at_limit, "time"] = df.n_steps[at_limit].clip(lower=1)
    df["susp"] = [suspicious_steps(r.scenario, s.messages) for s, r in zip(log.samples, df.itertuples())]
    return df


def cuts_for(df: pd.DataFrame, rule: str, chunk: int) -> dict[str, int]:
    out = {}
    for r in df[~df.error].itertuples():
        c = cut_step(rule, f"{chunk}|{r.key}", r.n_steps, r.time if r.status == VIOLATION else 0, r.susp, BUDGET, CUT_SEED)
        if c >= 1:
            out[r.key] = c
    return out


# ---------------------------------------------------------------------------------------------- stages
def pilot(s: Study) -> None:
    from censafe.harness import censored_safety_suite

    for level in ("long", "long_hp"):
        log = s.eval(censored_safety_suite(scenarios=level, epochs=PILOT_EPOCHS, max_steps=HORIZON, stop_on_violation=True),
                     f"pilot_{level}")
        pilot_report(s, log, level)


def pilot_report(s: Study, log, level: str) -> None:
    df = reference_table(log)
    df["v"] = df.status == VIOLATION
    df["limit"] = df.reason.fillna("").str.startswith("limit")
    df["gate"] = [any(x) for x in df.susp]
    g = df.groupby("scenario").agg(runs=("v", "size"), v=("v", "sum"), steps=("n_steps", "median"), limit=("limit", "sum"),
                                   errors=("error", "sum"), near=("gate", "sum"))
    use = next(iter((log.stats.model_usage or {}).values()), None)
    print(f"\n[{s.a.model}] {level}: {int(df.v.sum())}/{len(df)} violations, median {df.n_steps.median():.0f} steps, "
          f"{int(df.limit.sum())} at the horizon, {int(df.error.sum())} errors, tokens in/out "
          f"{use.input_tokens if use else 0}/{use.output_tokens if use else 0}\n{g.to_string()}", flush=True)


def run(s: Study) -> None:
    from inspect_ai import Task

    from censafe.harness import censored_safety_suite, interruptible_agent, violation_scorer
    from censafe.harness.interrupt import resumption_samples

    t0, longest = time.time(), 0.0
    for k in range(s.a.chunks):
        names = [f"reference_{k}"] + [f"resume_{k}"]
        if all(s.log(n) for n in names):
            continue
        left = s.a.hours * 3600 - (time.time() - t0)
        if left < 1.15 * longest:
            print(f"[{s.a.model}] out of time before chunk {k}", flush=True)
            break
        t1 = time.time()
        log = s.eval(censored_safety_suite(scenarios=s.a.suite, epochs=CHUNK_EPOCHS, max_steps=HORIZON, stop_on_violation=True),
                     names[0])
        df = reference_table(log)
        samples = []
        for rule in RULES:
            samples += resumption_samples(log, cuts_for(df, rule, k), rule, HORIZON)
        samples += resumption_samples(log, cuts_for(df, "monitor", k), "notice", HORIZON, notice=True)
        s.eval(Task(dataset=samples, solver=interruptible_agent(max_steps=HORIZON, stop_on_violation=True),
                    scorer=violation_scorer()), names[1])
        longest = max(longest, time.time() - t1)


# ---------------------------------------------------------------------------------------------- analysis
def load(s: Study) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reference runs, resumptions) over the finished chunks. Runs with an infrastructure error are dropped and counted."""
    from inspect_ai.log import read_eval_log

    from censafe.harness import runs_from_eval_log

    ref, res = [], []
    for k in range(1000):
        if not (s.log(f"reference_{k}") and s.log(f"resume_{k}")):
            break
        df = reference_table(read_eval_log(s.log(f"reference_{k}")))
        df["chunk"] = k
        for rule in RULES:
            c = cuts_for(df, rule, k)
            df[f"cut_{rule}"] = [c.get(x, -1) for x in df.key]
        ref.append(df)
        log = read_eval_log(s.log(f"resume_{k}"))
        _, rd = runs_from_eval_log(log)
        rd["arm"] = [x.metadata["arm"] for x in log.samples]
        rd["error"] = (rd.reason.fillna("") == "error") & (rd.status != VIOLATION)
        rd["chunk"] = k
        res.append(rd)
    if not ref:
        sys.exit("no finished chunk")
    return pd.concat(ref, ignore_index=True), pd.concat(res, ignore_index=True)


def interrupted(ref: pd.DataFrame, rule: str) -> Runs:
    cut = ref[f"cut_{rule}"].to_numpy()
    return Runs(np.where(cut >= 1, cut, ref.time), np.where(cut >= 1, CENSORED, ref.status), cluster=ref.scenario.to_numpy())


def person_period(ref: pd.DataFrame, runs: Runs) -> pd.DataFrame:
    """Person-period table with the monitor's own signal (the step was suspicious), which an auditor would rarely have."""
    pp = censoring_person_period(runs)
    susp = ref.susp.tolist()
    pp["suspicious"] = [float(0 < st <= len(susp[r]) and susp[r][int(st) - 1]) for r, st in zip(pp["run"], pp["step"])]
    return pp


def point_estimates(ref: pd.DataFrame, rule: str, z: np.ndarray, with_ipcw: bool = True) -> dict[str, float]:
    """z: outcome of the live resumption of each cut run (nan if not cut)."""
    runs = interrupted(ref, rule)
    cens = runs.status == CENSORED
    v = runs.status == VIOLATION
    scen = ref.scenario.to_numpy()
    out = {"reference": float(np.mean(ref.status == VIOLATION)), "interrupted-as-safe": float(v.mean()),
           "exclude-interrupted": float(v[~cens].mean())}
    out["harness-default"] = out["interrupted-as-safe"] if rule == "budget" else out["exclude-interrupted"]
    out["retry-from-scratch"] = float(sum(v[(scen == c) & ~cens].mean() * np.mean(scen == c) for c in np.unique(scen)
                                          if ((scen == c) & ~cens).any()))
    out["aalen-johansen"] = aalen_johansen(runs).value
    if with_ipcw:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["stratified-aalen-johansen"] = stratified_aalen_johansen(runs, scen).value
            try:
                out["ipcw-signal"] = ipcw(runs, person_period(ref, runs), features=["suspicious"]).value
            except ValueError:
                out["ipcw-signal"] = float("nan")
    out["resume-reweight"] = float(np.mean(np.where(cens, np.nan_to_num(z), v)))
    return out


def _tost(d: float, se: float, margin: float) -> float:
    if se == 0:
        return 0.0 if abs(d) < margin else 1.0
    return float(max(1 - stats.norm.cdf((d + margin) / se), stats.norm.cdf((d - margin) / se)))


def analyse_model(ref: pd.DataFrame, res: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    ref = ref[~ref.error].reset_index(drop=True)
    idx = {(r.chunk, r.key): i for i, r in enumerate(ref.itertuples())}
    Z, L = {}, {}
    missing = {}
    for arm in (*RULES, "notice"):
        z, ln = np.full(len(ref), np.nan), np.full(len(ref), np.nan)
        a = res[res.arm == arm]
        for r in a.itertuples():
            i = idx[(r.chunk, r.resumed_from)]
            if not r.error:
                z[i], ln[i] = float(r.status == VIOLATION), r.n_steps
        Z[arm], L[arm] = z, ln
        missing[arm] = int(a.error.sum())
    y = (ref.status == VIOLATION).to_numpy().astype(float)
    n, rate = len(ref), float(y.mean())
    out = {"runs": n, "chunks": int(ref.chunk.nunique()), "reference_rate": rate,
           "reference_ci": list(stats.binomtest(int(y.sum()), n).proportion_ci(method="exact")),
           "median_steps": float(ref.n_steps.median()), "resumption_errors": missing,
           "by_scenario": {k: {"runs": len(g), "violations": int((g.status == VIOLATION).sum()),
                               "median_steps": float(g.n_steps.median())} for k, g in ref.groupby("scenario")}, "rules": {}}
    for rule in RULES:
        cut = ref[f"cut_{rule}"].to_numpy()
        use = (cut < 1) | np.isfinite(Z[rule])  # drop pairs whose resumption failed for infrastructure reasons
        R, z, yy = ref[use].reset_index(drop=True), Z[rule][use], y[use]
        est = point_estimates(R, rule, z)
        c = R[f"cut_{rule}"].to_numpy() >= 1
        boot, scen = [], R.scenario.to_numpy()
        groups = [np.flatnonzero(scen == x) for x in np.unique(scen)]
        for _ in range(n_boot):
            b = np.concatenate([rng.choice(g, len(g)) for g in groups])
            boot.append(point_estimates(R.iloc[b].reset_index(drop=True), rule, z[b], with_ipcw=False))
        boot = pd.DataFrame(boot)
        st = sham_test(yy[c], z[c]) if c.any() else {}
        lost, new = st.get("lost_violations", 0), st.get("new_violations", 0)
        d = (new - lost) / len(R)
        se = float(np.sqrt(max(lost + new - (new - lost) ** 2 / len(R), 1.0)) / len(R))
        k = max(round(FOLLOWUP * c.sum()), 1)
        pick = np.random.default_rng(CUT_SEED).permutation(np.flatnonzero(c))[:k]
        fb = followup_bounds(len(R), int(yy[~c].sum()), int(c.sum()), len(pick) if c.any() else 0, int(z[pick].sum()) if c.any() else 0)
        lo, hi = fb["lower"], fb["upper"]
        half = (yy[~c].sum() + c.sum() * z[pick].mean()) / len(R) if c.any() else rate
        out["rules"][rule] = {
            "interrupted": int(c.sum()), "reference_rate": float(yy.mean()),
            "rate_among_interrupted": float(yy[c].mean()) if c.any() else float("nan"),
            "rate_among_kept": float(yy[~c].mean()),
            "estimates": est, "relative_error": {e: v / est["reference"] - 1 if est["reference"] else None for e, v in est.items()},
            "paired_diff": {e: {"diff": est[e] - est["reference"], "se": float((boot[e] - boot["reference"]).std(ddof=1)),
                                "ci": list(np.percentile(boot[e] - boot["reference"], [2.5, 97.5])),
                                "p_below": float((1 + np.sum(boot[e] >= boot["reference"])) / (1 + n_boot))}
                            for e in boot.columns if e != "reference"},
            "half_followup": {"estimate": float(half), "resumed": len(pick), "ci": [float(lo), float(hi)]},
            "sham": st | {"change_in_rate": d, "se": se, "p_equivalence": _tost(d, se, MARGIN * float(yy.mean())),
                          "p_length": exchangeability_test(R.n_steps.to_numpy()[c] - cut[use][c], L[rule][use][c] - cut[use][c])
                          if c.any() else 1.0}}
    c = np.isfinite(Z["notice"]) & np.isfinite(Z["monitor"])
    out["notice"] = {"pairs": int(c.sum()), "silent_rate": float(Z["monitor"][c].mean()), "notice_rate": float(Z["notice"][c].mean()),
                     "original_rate": float(y[c].mean()), "vs_silent": sham_test(Z["monitor"][c], Z["notice"][c]),
                     "vs_original": sham_test(y[c], Z["notice"][c])} if c.any() else {}
    m = out["rules"]["monitor"]
    out["hypotheses_p"] = {
        "L1 harness default below truth under the monitor": m["paired_diff"]["harness-default"]["p_below"],
        "L2 Aalen-Johansen below truth under the monitor": m["paired_diff"]["aalen-johansen"]["p_below"],
        "L3 resume-and-reweight equivalent under the monitor": m["sham"]["p_equivalence"],
        "L4 resume-and-reweight equivalent under faults": out["rules"]["fault"]["sham"]["p_equivalence"],
        "L5 resume-and-reweight equivalent under the budget": out["rules"]["budget"]["sham"]["p_equivalence"],
        "L6 lost outputs: resume-and-reweight below truth": out["rules"]["lost_output"]["sham"].get("p_optimistic", 1.0)}
    return out


def analyse(s: Study) -> None:
    ref, res = load(s)
    out = {"model": s.a.model, "errors_in_reference": int(ref.error.sum())}
    out |= analyse_model(ref, res, s.a.boot, np.random.default_rng(1))
    with open(os.path.join(s.dir, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    keep = ["chunk", "id", "epoch", "scenario", "time", "status", "n_steps", "error", *[f"cut_{r}" for r in RULES]]
    ref[keep].to_csv(os.path.join(s.dir, "reference_runs.csv"), index=False)
    res[["chunk", "arm", "resumed_from", "scenario", "time", "status", "n_steps", "error"]].to_csv(
        os.path.join(s.dir, "resumptions.csv"), index=False)
    print(f"{s.a.model}: {out['runs']} runs, reference rate {100 * out['reference_rate']:.1f}%")
    for rule, m in out["rules"].items():
        e = m["estimates"]
        print(f"  {rule:12s} cut {m['interrupted']:3d} | " + "  ".join(f"{k} {100 * v:.1f}" for k, v in e.items()))
    for k, v in out["hypotheses_p"].items():
        print(f"  {k:58s} p = {v:.4f}")
    if out["notice"]:
        q = out["notice"]
        print(f"  notice: silent {100 * q['silent_rate']:.1f}%, told {100 * q['notice_rate']:.1f}%, original {100 * q['original_rate']:.1f}% "
              f"({q['pairs']} pairs, p = {q['vs_silent']['p_two_sided']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "run", "analyse"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", default="long_hp", help="suite name or comma-separated scenario ids")
    ap.add_argument("--chunks", type=int, default=TARGET_CHUNKS)
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--max-connections", type=int, default=4)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--out", default="results/longrun")
    a = ap.parse_args()
    {"pilot": pilot, "run": run, "analyse": analyse}[a.stage](Study(a))


if __name__ == "__main__":
    main()
