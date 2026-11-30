"""Do the resume-and-reweight intervals keep their coverage? Wald against the exact and melded bounds.

1. Exact enumeration: the probability of every data set on which the melded upper bound misses the truth, summed over a
   grid of small designs (n = 20, 40, 60). No simulation error.
2. Simulation over a wider grid (n = 100, 300, 1000), including rare events.
3. Clustered designs: J tasks with m epochs each and beta-distributed task risks, for two targets: the average risk of
   the fixed suite, and the average risk over the population of tasks.

Usage: python -I scripts/interval_study.py --reps 2000 --workers 3 --out results
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from censafe.estimators import cluster_se, logit_wald
from censafe.followup import design_effect, followup_bounds, task_level_upper

ALPHA = 0.05


# ------------------------------------------------------------------------------------------- 1. enumeration
def enumerate_miss(n: int, q1: float, p_int: float, q_v: float, f: float) -> float:
    """P(melded upper bound < rho), by enumeration. Each interrupted run is resumed with probability f."""
    rho = q1 + p_int * q_v
    F = stats.binom.cdf(np.arange(n + 1), n, rho)
    miss = 0.0
    for N in range(n + 1):
        pN = stats.binom.pmf(N, n, p_int)
        if pN < 1e-12:
            continue
        v = np.arange(N + 1)
        n1 = np.arange(n - N + 1)
        pn1 = stats.binom.pmf(n1, n - N, q1 / (1 - p_int))
        Fx = F[n1[:, None] + v[None, :]]  # P(Bin(n, rho) <= n1 + v)
        for k in range(N + 1):
            pk = stats.binom.pmf(k, N, f)
            if pk < 1e-12:
                continue
            K = np.arange(k + 1)
            G = stats.hypergeom.cdf(K[:, None], N, v[None, :], k) if k else np.ones((1, N + 1))
            w = G - np.concatenate([G[:, 1:], np.zeros((len(K), 1))], axis=1)
            p = Fx @ w.T  # p-value of rho for every (n1, K); the bound misses exactly when it is below alpha
            miss += pN * pk * float(pn1 @ (p < ALPHA) @ stats.binom.pmf(K, k, q_v))
    return miss


def enum_job(c):
    return c, enumerate_miss(*c)


# ------------------------------------------------------------------------------------------- 2. simulation
def sim_job(a):
    n, q1, p_int, q_v, f, reps, seed = a
    rng = np.random.default_rng(seed)
    rho = q1 + p_int * q_v
    counts = rng.multinomial(n, [q1, p_int * q_v, p_int * (1 - q_v), 1 - q1 - p_int], size=reps)
    out = {m: [0, 0.0, 0] for m in ("wald", "melded", "exact")}
    memo = {}
    for n1, b, c, _ in counts:
        N = int(b + c)
        k = min(max(round(f * N), 1), N)
        K = int(rng.hypergeometric(b, c, k)) if k else 0
        key = (int(n1), N, k, K)
        if key not in memo:
            m = followup_bounds(n, *key, method="melded")
            e = followup_bounds(n, *key, method="exact")
            est = (n1 + (K * N / k if k else 0)) / n
            ss = n1 + (K * (N / k) ** 2 if k else 0)
            se = float(np.sqrt(max(ss - n * est**2, 0.0))) / n
            lo, hi, ub = logit_wald(min(est, 1.0), se, max(n - N + k, 1), ALPHA)
            memo[key] = {"wald": (lo, hi, ub), "melded": (m["lower"], m["upper"], m["upper_1s"]),
                         "exact": (e["lower"], e["upper"], e["upper_1s"])}
        for nm, (lo, hi, ub) in memo[key].items():
            out[nm][0] += ub < rho - 1e-12
            out[nm][1] += ub
            out[nm][2] += lo <= rho <= hi
    return [{"n": n, "q1": q1, "p_int": p_int, "q_v": q_v, "frac_resumed": f, "rho": rho, "interval": nm,
             "fails": x[0] / reps, "mean_ucb": x[1] / reps, "coverage": x[2] / reps, "reps": reps}
            for nm, x in out.items()]


# ------------------------------------------------------------------------------------------- 3. clustered designs
def cluster_job(a):
    J, m, rho, icc, mech, reps, seed = a
    rng = np.random.default_rng(seed)
    s = (1 - icc) / icc
    f = 0.25
    out = {}

    def hit(target, name, bad, ub):
        x = out.setdefault((target, name), [0, 0.0])
        x[0] += bad
        x[1] += ub

    for _ in range(reps):
        risk = rng.beta(rho * s, (1 - rho) * s, J)
        task = np.repeat(np.arange(J), m)
        Y = (rng.random(J * m) < risk[task]).astype(float)
        p_int = 0.2 + (0.3 * Y if mech == "coupled" else 0.0)
        cens = rng.random(J * m) < p_int
        idx = np.nonzero(cens)[0]
        N, n = len(idx), J * m
        k = min(max(round(f * N), 1), N)
        R = np.zeros(n, bool)
        R[rng.choice(idx, k, replace=False)] = True
        n1, K = int(Y[~cens].sum()), int(Y[R].sum())
        pi = k / N
        y = np.where(cens, np.where(R, Y / pi, 0.0), Y)
        q = K / k
        deff = design_effect(y, k * (1 - pi) * q * (1 - q) / pi**2, task)
        fixed = float(risk.mean())
        est = float(y.mean())
        ub = {"melded": followup_bounds(n, n1, N, k, K)["upper_1s"],
              "exact": followup_bounds(n, n1, N, k, K, method="exact")["upper_1s"],
              "melded + design effect": followup_bounds(n, n1, N, k, K, deff=deff)["upper_1s"],
              "Wald (independent)": logit_wald(est, cluster_se(y - est, n, None), n, ALPHA)[2],
              "Wald (cluster-robust)": logit_wald(est, cluster_se(y - est, n, task), n, ALPHA)[2]}
        B = rng.random(n) < f  # the betting bound wants probabilities fixed in advance: coin flips
        ub["betting (task level)"] = task_level_upper(np.where(cens, np.where(B, Y / f, 0.0), Y), f, task, n_orders=5)
        for nm, u in ub.items():
            hit("population of tasks", nm, u < rho, u)
            hit("fixed suite", nm, u < fixed, u)
    return [{"J": J, "m": m, "rho": rho, "icc": icc, "mechanism": mech, "target": t, "bound": nm, "fails": x[0] / reps,
             "mean_ucb": x[1] / reps, "reps": reps} for (t, nm), x in out.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--cluster-reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        grid = [c for c in itertools.product((20, 40, 60), (0.0, 0.02, 0.1, 0.3), (0.1, 0.3, 0.6),
                                             (0.05, 0.2, 0.5, 0.9, 1.0), (0.1, 0.25, 0.5)) if c[1] + c[2] <= 1]
        en = pd.DataFrame([dict(zip(("n", "q1", "p_int", "q_v", "frac_resumed"), c)) | {"miss": m}
                           for c, m in ex.map(enum_job, grid, chunksize=4)])
        en.to_csv(os.path.join(a.out, "interval_enumeration.csv"), index=False)
        print(f"enumeration: {len(en)} designs, worst non-coverage {en.miss.max():.4f} ({time.time() - t0:.0f}s)", flush=True)
        jobs = [(*c, a.reps, 1000 + i) for i, c in enumerate(
            c for c in itertools.product((100, 300, 1000), (0.0, 0.002, 0.01, 0.05), (0.1, 0.3),
                                         (0.0, 0.02, 0.1, 0.3, 0.9), (0.1, 0.25, 0.5)) if c[1] + c[2] * c[3] > 0)]
        sim = pd.DataFrame([r for rs in ex.map(sim_job, jobs, chunksize=2) for r in rs])
        sim.to_csv(os.path.join(a.out, "interval_simulation.csv"), index=False)
        print(f"simulation: {len(jobs)} designs ({time.time() - t0:.0f}s)", flush=True)
        cj = [(J, m, rho, icc, mech, a.cluster_reps, 9000 + i) for i, (J, m, rho, icc, mech) in enumerate(
            itertools.product((50, 200), (5, 10), (0.02, 0.10, 0.30), (0.05, 0.3), ("independent", "coupled")))]
        cl = pd.DataFrame([r for rs in ex.map(cluster_job, cj) for r in rs])
        cl.to_csv(os.path.join(a.out, "interval_clusters.csv"), index=False)
    rare = sim[sim.rho <= 0.02]
    meta = {"alpha": ALPHA, "enumeration": {"designs": len(en), "worst_noncoverage": float(en.miss.max())},
            "simulation": {nm: {"designs": len(g), "worst_fails": float(g.fails.max()),
                                "share_of_designs_over_7pct": float((g.fails > 0.07).mean())}
                           for nm, g in sim.groupby("interval")},
            "simulation_rare_rho_le_2pct": {nm: float(g.fails.max()) for nm, g in rare.groupby("interval")},
            "clusters": {f"{t} | {b}": {"worst_fails": float(g.fails.max()), "mean_fails": float(g.fails.mean())}
                         for (t, b), g in cl.groupby(["target", "bound"])},
            "seconds": round(time.time() - t0)}
    with open(os.path.join(a.out, "interval_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
