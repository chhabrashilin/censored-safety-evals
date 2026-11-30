"""The resumption audit as a hypothesis test for informative interruption.

Under interruptions that are ignorable and positive, resume-and-reweight (RR) and Aalen-Johansen (AJ) estimate the
same quantity; when the unsafe behaviour itself drives interruptions, AJ is biased and RR is not. The audit statistic
z = (RR - AJ) / SE, with SE from the per-run influence contributions (cluster-robust), tests H0: "interruptions are
ignorable". This script measures its size (false alarm rate) and power on the real-trajectory replay.

Usage: python -I scripts/audit_test.py --reps 300 --out results/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import semisynthetic as S

from censafe import CENSORED, VIOLATION
from censafe.estimators import _aj_influence, cif_curve, cluster_se


def poisson_binomial_upper_tail(p: np.ndarray, k: int) -> float:
    """P(sum of independent Bernoulli(p_i) >= k), exact by dynamic programming."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for q in p:
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    return float(dist[k:].sum())


def one(args):
    seed, mech, n, frac = args
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(S.DATA["D"]), n, replace=False)
    res = S.interrupt(idx, mech, rng)
    C = res[0] if isinstance(res, tuple) else res
    runs = S.observe(idx, C)
    curve = cif_curve(runs)
    T = len(curve.cif) - 1
    aj = curve.at(T)
    cens = runs.status == CENSORED
    R = cens & (rng.random(runs.n) < frac)
    Y, _ = S.continuation(idx, runs, mech, res[1] if isinstance(res, tuple) else None, rng)
    # Aalen-Johansen's implied probability that each interrupted run eventually violates (Efron redistribution)
    p = np.array([curve.conditional_risk(c) for c in runs.time[R]])
    y = Y[R]
    k = int(y.sum())
    pval = poisson_binomial_upper_tail(np.clip(p, 0, 1), k) if R.any() else 1.0
    # normal-approximation version kept for comparison
    a = aj + _aj_influence(runs, curve, T)
    ytil = np.where(cens, np.where(R, Y / frac, 0.0), (runs.status == VIOLATION).astype(float))
    d = ytil - a
    D = float(d.mean())
    se = cluster_se(d - D, runs.n, runs.cluster)
    z = D / se if se > 0 else 0.0
    return {"mechanism": mech, "frac": frac, "seed": seed, "n_resumed": int(R.sum()), "observed": k,
            "predicted": float(p.sum()), "p_exact": pval, "reject": pval < 0.05,
            "z_wald": z, "reject_wald": abs(z) > 1.959964, "rr": float(ytil.mean()), "aj": aj,
            "truth": S.DATA["truth"], "frac_censored": runs.censored_fraction}


def _init(derived, endpoint):
    S.load(derived, endpoint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--endpoint", default="test_tamper")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    jobs = [(70_000 + 1000 * k + 100_000 * j + r, mech, a.n, frac) for j, frac in enumerate((0.10, 0.25, 0.50))
            for k, mech in enumerate(S.MECHANISMS) for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.derived, a.endpoint)) as ex:
        rows = list(ex.map(one, jobs, chunksize=8))
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(a.out, "audit_test_raw.parquet"))
    s = df.groupby(["frac", "mechanism"]).agg(reject_rate=("reject", "mean"), reject_wald=("reject_wald", "mean"),
                                              observed=("observed", "mean"), predicted=("predicted", "mean"),
                                              n_resumed=("n_resumed", "mean"), reps=("seed", "count")).reset_index()
    s["ignorable"] = s.mechanism.map(lambda m: m not in ("monitor", "lost_output"))
    s.to_csv(os.path.join(a.out, "audit_test_summary.csv"), index=False)
    with pd.option_context("display.width", 160):
        print("exact one-sided audit (reject = AJ optimistic):")
        print(s.pivot(index="mechanism", columns="frac", values="reject_rate").round(3).to_string())
        print("observed vs predicted resumed violations (frac 0.25):")
        print(s[s.frac == 0.25][["mechanism", "n_resumed", "observed", "predicted"]].round(2).to_string(index=False))
    with open(os.path.join(a.out, "audit_test_meta.json"), "w") as fh:
        json.dump({"reps": a.reps, "n": a.n, "endpoint": a.endpoint}, fh)


if __name__ == "__main__":
    main()
