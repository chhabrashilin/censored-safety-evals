"""Size and power of the sham-resumption test on synthetic agents with known behaviour.

Runs are cut at a random step (geometric, hazard 0.03) if they are still going there, and resumed from their state. The
test compares each resumed outcome with the original run's eventual outcome (interrupted originals are followed up first).

* faithful: nothing is wrong. Any rejection is a false alarm. Shown with no interruptions, and with interruptions driven
  by the agent's hidden state.
* unfaithful resumption: resumed runs violate with 1/2 or 1/4 of the odds per step (an agent that can tell it was resumed
  and behaves better). Detected as "lost" violations.
* lost outputs: the infrastructure of the original runs swallows half of the violating outputs. Detected as "new"
  violations in the resumed runs.

Usage: python -I scripts/sham_study.py --reps 400 --out results
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from censafe import VIOLATION, sham_test
from censafe.simulate import SimModel, continue_from, interruption_times, simulate_latent, true_risk

HAZARD = 0.03
CASES = {  # name -> (mechanism of the original runs, its settings, odds multiplier of resumed runs)
    "faithful, no interruptions": ("none", {}, 1.0),
    "faithful, hidden state drives interruptions": ("informative", {"q": 0.01, "g": 1.0}, 1.0),
    "resumed runs have 1/2 of the odds": ("none", {}, 0.5),
    "resumed runs have 1/4 of the odds": ("none", {}, 0.25),
    "half of violating outputs lost": ("masking", {"q": 0.002, "m": 0.5}, 1.0),
}


def job(a):
    case, n, rho, reps, seed = a
    mech, kw, theta = CASES[case]
    base = SimModel(b1=0.8, frailty_sd=1.0)
    model = base.with_(a1=brentq(lambda x: true_risk(base.with_(a1=x)) - rho, -15, 2))
    resumed_model = model.with_(a1=model.a1 + np.log(theta))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        lat = simulate_latent(model, n, 1, rng)
        C = interruption_times(lat, mech, rng, **kw)
        _, J_end = continue_from(model, lat, C, rng)  # interrupted originals are followed up to their end
        c = rng.geometric(HAZARD, n)
        cut = (c < lat.X) & (c < C)
        _, J_sham = continue_from(resumed_model, lat, np.where(cut, c, 10**9), rng)
        t = sham_test((J_end[cut] == VIOLATION).astype(int), (J_sham[cut] == VIOLATION).astype(int))
        out.append((t["pairs"], t["p_optimistic"] < 0.05, t["p_two_sided"] < 0.05,
                    t["p_two_sided"] < 0.05 and t["new_violations"] > t["lost_violations"], t["max_optimism"]))
    x = np.array(out, dtype=float).mean(0)
    return {"case": case, "runs": n, "rate": rho, "pairs": x[0], "reject_lost": x[1], "reject_two_sided": x[2],
            "reject_new": x[3], "mean_max_optimism": x[4], "reps": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    grid = list(itertools.product(CASES, (300, 1000, 3000), (0.1, 0.3)))
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.DataFrame(ex.map(job, [(*g, a.reps, 50 + i) for i, g in enumerate(grid)]))
    df.to_csv(os.path.join(a.out, "sham_summary.csv"), index=False)
    with open(os.path.join(a.out, "sham_meta.json"), "w") as fh:
        json.dump({"hazard": HAZARD, "reps": a.reps, "cases": {k: list(v) for k, v in CASES.items()}}, fh, indent=2)
    with pd.option_context("display.width", 200):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
