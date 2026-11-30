"""How strongly must interruptions depend on behaviour before it matters, and when does the audit notice?

In the replay study a suspicion monitor kills a run after a suspicious step with probability 0.5. Here that probability
m runs from 0 (random API errors only) to 1. For each m: the bias and failed guarantees of every estimator, and how
often the resumption audit fires when 10%, 25% or 50% of the interrupted runs are resumed.

Usage: python -I scripts/coupling_study.py --endpoint test_tamper --reps 300 --workers 3 --out results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import semisynthetic as ss

from censafe import CENSORED, aalen_johansen, interrupted_as_safe, resume_reweight
from censafe.resume import resumption_audit

M = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
FRACS = (0.10, 0.25, 0.50)


def replicate(args):
    seed, m, n = args
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ss.DATA["D"]), n, replace=False)
    C, monitor = ss.interrupt(idx, "monitor", rng, {"q": ss.SEVERITY["monitor"]["q"], "m": m})
    runs = ss.observe(idx, C)
    truth = ss.DATA["truth"]
    cens = np.nonzero(runs.status == CENSORED)[0]
    Y, _ = ss.continuation(idx, runs, "monitor", monitor, rng)
    rows = []

    def add(name, value, ub, **kw):
        rows.append({"seed": seed, "m": m, "estimator": name, "estimate": value, "ucb": ub, "truth": truth,
                     "frac_censored": runs.censored_fraction, **kw})

    v, _, _, ub = ss.harness_default(idx, runs, C, "limit", monitor)
    add("harness-default", v, ub)
    for e in (interrupted_as_safe(runs), aalen_johansen(runs)):
        add(e.name, e.value, e.upper_1s)
    order = rng.permutation(cens)
    for f in FRACS:
        k = max(round(f * len(cens)), 1)
        sel = np.zeros(n, bool)
        sel[order[:k]] = True
        resumed = np.where(sel, Y, np.nan)
        rr = resume_reweight(runs, resumed, np.where(runs.status == CENSORED, f, 0.0))
        add(f"resume-reweight@{f:g}", rr.value, rr.upper_1s, lower=rr.lower, upper=rr.upper,
            audit=resumption_audit(runs, resumed, sel)["aj_optimistic"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--endpoint", default="test_tamper")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    t0 = time.time()
    ss.load(a.derived, a.endpoint)
    jobs = [(120_000 + r, m, a.n) for m in M for r in range(a.reps)]  # same seeds across m: same sampled runs
    with ProcessPoolExecutor(a.workers, initializer=ss._init, initargs=(a.derived, a.endpoint)) as ex:
        df = pd.DataFrame([r for rs in ex.map(replicate, jobs, chunksize=4) for r in rs])
    df.to_parquet(os.path.join(a.out, f"coupling_{a.endpoint}_raw.parquet"), index=False)
    g = df.assign(rel=(df.estimate - df.truth) / df.truth, fail=df.ucb < df.truth,
                  covered=(df.lower <= df.truth) & (df.truth <= df.upper)).groupby(["m", "estimator"])
    s = g.agg(rel_bias=("rel", "mean"), failed_guarantee=("fail", "mean"), audit_fires=("audit", "mean"),
              coverage=("covered", "mean"), frac_interrupted=("frac_censored", "mean"), reps=("seed", "nunique")).reset_index()
    s.loc[~s.estimator.str.startswith("resume"), ["audit_fires", "coverage"]] = np.nan
    s.to_csv(os.path.join(a.out, f"coupling_{a.endpoint}_summary.csv"), index=False)
    with open(os.path.join(a.out, f"coupling_{a.endpoint}_meta.json"), "w") as fh:
        json.dump({"endpoint": a.endpoint, "truth": ss.DATA["truth"], "n": a.n, "reps": a.reps, "m": M, "fracs": FRACS,
                   "background_hazard": ss.SEVERITY["monitor"]["q"], "seconds": round(time.time() - t0)}, fh, indent=2)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
