"""False alarms of the resumption audit when Aalen-Johansen's probabilities are estimated from the same runs.

Synthetic agents interrupted at random, so the audit should fire in 5% of evaluations. The plug-in version treats the
estimated probabilities as known; ``censafe.resumption_audit`` averages over bootstrap estimates. The first block of cells
keeps every step observable (runs end by step 40). In the second, runs last up to 150 steps and late steps are hardly ever
observed, so Aalen-Johansen itself is short of data there.

Usage: python -I scripts/audit_size_study.py --reps 600 --workers 4 --out results
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from censafe import CENSORED, VIOLATION
from censafe.resume import resumption_audit
from censafe.simulate import SimModel, continue_from, interruption_times, observe, simulate_latent

CELLS = [(steps, a1, q, f) for steps in (40, 150) for a1 in (-7.0, -5.6, -4.0) for q in (0.01, 0.04) for f in (0.10, 0.25, 0.50, 1.0)]


def one(args):
    seed, cell, n = args
    steps, a1, q, f = cell
    rng = np.random.default_rng(seed)
    m = SimModel(a1=a1, max_steps=steps)
    lat = simulate_latent(m, n, 1, rng)
    C = interruption_times(lat, "mcar", rng, q=q)
    runs = observe(lat, C)
    cut = np.flatnonzero(runs.status == CENSORED)
    pick = rng.choice(cut, max(round(f * len(cut)), 1), replace=False)
    _, out = continue_from(m, lat, C, rng)
    y, sel = np.full(n, np.nan), np.zeros(n, bool)
    y[pick], sel[pick] = out[pick] == VIOLATION, True
    return {"max_steps": steps, "a1": a1, "hazard": q, "resumed_share": f, "interrupted": len(cut) / n,
            "violation_rate": float(np.mean(lat.J == VIOLATION)),
            "plugin": resumption_audit(runs, y, sel, n_boot=0)["p_value"] < 0.05,
            "bootstrap": resumption_audit(runs, y, sel, rng=rng)["p_value"] < 0.05}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    jobs = [(300_000 + 10_000 * i + r, c, a.n) for i, c in enumerate(CELLS) for r in range(a.reps)]
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(one, jobs, chunksize=8))
    s = df.groupby(["max_steps", "a1", "hazard", "resumed_share"]).agg(
        interrupted=("interrupted", "mean"), violation_rate=("violation_rate", "mean"), plugin=("plugin", "mean"),
        bootstrap=("bootstrap", "mean"), reps=("plugin", "size")).reset_index()
    s.to_csv(os.path.join(a.out, "audit_size.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
