"""Which of two agents is better? How often does the treatment of interrupted runs give the wrong answer?

Population: the naturally finished OpenHands runs of six models on the same tasks (nvidia/Open-SWE-Traces), so every model's rate,
and every difference between two models, is an exact truth. Each replicate samples n runs of each model and interrupts all of them by the
same rule with the same settings (a common token cap, a common hazard), as one harness would. Models that run longer are interrupted more.
Every estimator then estimates each of the 15 differences, with a 95% interval: MOVER from the two intervals that the estimator reports, for
resume-and-reweight `censafe.compare_followup`. Two endpoints: the safety endpoint (test_tamper) and graded success.

Reported per estimator: the bias of the difference; the coverage of its interval; how often the point estimate has the wrong sign; and how often
the interval excludes zero on the wrong side (a decisive claim that the wrong model is better).

Usage: python -I scripts/comparison_study.py --reps 200 --out results/comparison
       python -I scripts/comparison_study.py --simulate --out results/comparison     # coverage of the interval itself
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import semisynthetic as ss
from replication import MODELS

from censafe import (
    CENSORED,
    VIOLATION,
    aalen_johansen,
    compare_followup,
    exclude_interrupted,
    interrupted_as_safe,
)

MECHS = ["api_error", "sandbox_crash", "time_limit", "token_budget", "monitor"]  # all non-anticipating
ESTIMATORS = ["harness-default", "interrupted-as-safe", "exclude-interrupted", "aalen-johansen", "resume-uniform"]
POP: dict = {}
PAIRS = list(itertools.combinations(MODELS, 2))


def load_all(derived: str, endpoint: str) -> None:
    POP.clear()
    for key in MODELS:
        ss.DATA.clear()
        ss.load(os.path.join(derived, key), endpoint)
        POP[key] = dict(ss.DATA)
    # one harness, one limit: the cap is the same number of tokens for every model
    tok = np.concatenate([p["total_tok"] for p in POP.values()])
    for p in POP.values():
        p["total_tok"] = tok


def replicate(args):
    seed, mech, n, frac = args
    rng = np.random.default_rng(seed)
    est, counts, rows = {}, {}, []
    for key in MODELS:
        ss.DATA.clear()
        ss.DATA.update(POP[key])
        idx = rng.choice(len(ss.DATA["D"]), min(n, len(ss.DATA["D"])), replace=False)
        res = ss.interrupt(idx, mech, rng)
        C, mask = res if isinstance(res, tuple) else (res, None)
        runs = ss.observe(idx, C)
        e = {}
        v, lo, hi, _ = ss.harness_default(idx, runs, C, ss.MECHANISMS[mech][0], mask)
        e["harness-default"] = (v, lo, hi)
        for x in (interrupted_as_safe(runs), exclude_interrupted(runs), aalen_johansen(runs)):
            e[x.name] = (x.value, x.lower, x.upper)
        cens = np.nonzero(runs.status == CENSORED)[0]
        Y = (ss.DATA["J"][idx] == VIOLATION).astype(int)
        k = min(max(round(frac * len(cens)), 1), len(cens)) if len(cens) else 0
        K = int(Y[rng.choice(cens, k, replace=False)].sum()) if k else 0
        counts[key] = {"n": runs.n, "n1": runs.n_violation, "N": len(cens), "k": k, "K": K}
        est[key] = e
    for a, b in PAIRS:
        truth = POP[a]["truth"] - POP[b]["truth"]
        for name in ESTIMATORS:
            if name == "resume-uniform":
                c = compare_followup(counts[a], counts[b])
                d, lo, hi = c["difference"], c["lower"], c["upper"]
            else:
                (pa, la, ua), (pb, lb, ub) = est[a][name], est[b][name]
                d = pa - pb
                lo, hi = d - np.hypot(pa - la, ub - pb), d + np.hypot(ua - pa, pb - lb)
            rows.append((seed, mech, a, b, name, d, lo, hi, truth, counts[a]["N"] / counts[a]["n"], counts[b]["N"] / counts[b]["n"]))
    return rows


def _init(derived, endpoint):
    load_all(derived, endpoint)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    s = np.sign(df.truth)
    g = df.assign(error=df.difference - df.truth, covered=(df.lower <= df.truth) & (df.truth <= df.upper),
                  wrong_sign=np.sign(df.difference) * s < 0, decisive=(df.lower > 0) | (df.upper < 0),
                  decisive_wrong=((s > 0) & (df.upper < 0)) | ((s < 0) & (df.lower > 0)))
    return g.groupby(["mechanism", "model_a", "model_b", "estimator"]).agg(
        truth=("truth", "first"), interrupted_a=("interrupted_a", "mean"), interrupted_b=("interrupted_b", "mean"),
        bias=("error", "mean"), coverage=("covered", "mean"), wrong_sign=("wrong_sign", "mean"), decisive=("decisive", "mean"),
        decisive_wrong=("decisive_wrong", "mean"), reps=("difference", "size")).reset_index()


# ------------------------------------------------------------------ coverage of the interval itself
def _cell(args):
    """One design: coverage of the 95% difference interval. The two agents may be interrupted at different rates."""
    seed, n, ra, rb, ia, ib, sa, sb, frac, sims = args
    rng = np.random.default_rng(seed)
    out = {"n": n, "risk_a": ra, "risk_b": rb, "interrupted_a": ia, "interrupted_b": ib, "share_events_hidden_a": sa,
           "share_events_hidden_b": sb, "resumed": frac, "sims": sims}
    miss = {"melded": 0, "exact": 0}
    width = {"melded": 0.0, "exact": 0.0}
    for _ in range(sims):
        c = []
        for r, i, s in ((ra, ia, sa), (rb, ib, sb)):
            # a run is: event seen, event hidden by the interruption, interrupted without event, finished without event
            hid = min(r * s, i)
            x = rng.multinomial(n, [r - hid, hid, i - hid, 1 - r - i + hid])
            N = int(x[1] + x[2])
            k = min(max(round(frac * N), 1), N) if N else 0
            c.append({"n": n, "n1": int(x[0]), "N": N, "k": k, "K": int(rng.hypergeometric(x[1], x[2], k)) if k else 0})
        for m in miss:
            f = compare_followup(c[0], c[1], method=m)
            miss[m] += not f["lower"] <= ra - rb <= f["upper"]
            width[m] += f["upper"] - f["lower"]
    for m, missed in miss.items():
        out[f"noncoverage_{m}"], out[f"width_{m}"] = missed / sims, width[m] / sims
    return out


def simulate(out: str, sims: int, workers: int) -> None:
    grid = [(n, ra, rb, ia, ib, sa, sb, frac)
            for n in (100, 300, 1000)
            for ra, rb in ((0.005, 0.005), (0.01, 0.03), (0.05, 0.05), (0.1, 0.2), (0.3, 0.3), (0.4, 0.5))
            for (ia, sa), (ib, sb) in (((0.1, 0.1), (0.1, 0.1)), ((0.1, 0.1), (0.4, 0.4)), ((0.35, 0.8), (0.1, 0.1)),
                                       ((0.35, 0.8), (0.35, 0.8)))
            for frac in (0.1, 0.25, 0.5)]
    jobs = [(900_000 + i, *g, sims) for i, g in enumerate(grid)]
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame(list(ex.map(_cell, jobs, chunksize=2)))
    df.to_csv(os.path.join(out, "difference_intervals.csv"), index=False)
    non = df[["noncoverage_melded", "noncoverage_exact"]]
    print(len(df), "designs; worst non-coverage", non.max().round(4).to_dict(), "median", non.median().round(4).to_dict())
    print("share of designs above 6%:", (non > 0.06).mean().round(3).to_dict(), "median width ratio exact/melded",
          round(float((df.width_exact / df.width_melded).median()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived/osw")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--out", default="results/comparison")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.simulate:
        simulate(a.out, a.sims, a.workers)
        print(f"{time.time() - t0:.0f}s")
        return
    meta = {"n": a.n, "reps": a.reps, "resumed": a.frac, "truth": {}}
    for endpoint in ("test_tamper", "resolved"):
        load_all(a.derived, endpoint)
        meta["truth"][endpoint] = {MODELS[k]: p["truth"] for k, p in POP.items()}
        jobs = [(700_000 + 10_000 * j + r, m, a.n, a.frac) for j, m in enumerate(MECHS) for r in range(a.reps)]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.derived, endpoint)) as ex:
            rows = [row for o in ex.map(replicate, jobs, chunksize=4) for row in o]
        df = pd.DataFrame(rows, columns=["seed", "mechanism", "model_a", "model_b", "estimator", "difference", "lower", "upper", "truth",
                                         "interrupted_a", "interrupted_b"])
        s = summarise(df)
        s.to_csv(os.path.join(a.out, f"comparison_{endpoint}.csv"), index=False)
        g = s.groupby(["mechanism", "estimator"]).agg(mean_abs_bias=("bias", lambda x: x.abs().mean()), worst_coverage=("coverage", "min"),
                                                      wrong_sign=("wrong_sign", "mean"), decisive_wrong=("decisive_wrong", "mean"),
                                                      worst_decisive_wrong=("decisive_wrong", "max"))
        print(endpoint, {k: round(v, 4) for k, v in meta["truth"][endpoint].items()})
        print(g.round(4).to_string(), flush=True)
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta | {"seconds": time.time() - t0}, fh, indent=2)


if __name__ == "__main__":
    main()
