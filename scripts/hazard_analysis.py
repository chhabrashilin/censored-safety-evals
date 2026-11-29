"""Is the length-risk gradient just exposure? Tests on the naturally finished confirmation runs.

If violations were pure exposure (a constant per-step hazard), (1) the discrete-time hazard would be flat in the step
number, and (2) among violating runs the first violation would fall uniformly within the run, so its relative
position T/D would average 1/2. We test both, per endpoint.

Usage: python -I scripts/hazard_analysis.py data/derived results/hazard_test.json
"""

from __future__ import annotations

import json
import os
import sys
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import stats

BINS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 100]


def analyse(D: np.ndarray, T: np.ndarray) -> dict:
    v = T > 0
    exit_step = np.where(v, T, D)  # last step at risk
    rows = []
    for lo, hi in pairwise(BINS):
        at_risk = np.clip(np.minimum(exit_step, hi) - lo, 0, None).sum()
        events = int(((T > lo) & (T <= hi)).sum())
        rows.append((lo, hi, int(at_risk), events))
    r = np.array([x[2] for x in rows], float)
    e = np.array([x[3] for x in rows], float)
    h = np.where(r > 0, e / np.maximum(r, 1), 0)

    def ll(hh, ee, rr):
        hh = np.clip(hh, 1e-12, 1 - 1e-12)
        return float(np.sum(ee * np.log(hh) + (rr - ee) * np.log(1 - hh)))

    h0 = e.sum() / r.sum()
    lr = 2 * (ll(h, e, r) - ll(np.full_like(h, h0), e, r))
    rel = (T[v] - 0.5) / D[v]  # mid-step position in (0, 1)
    u = stats.ttest_1samp(rel, 0.5)
    return {"violating_runs": int(v.sum()), "runs": len(D),
            "hazard_per_step_by_bin": [{"steps": f"{lo + 1}-{hi}", "at_risk_steps": rr, "events": ee,
                                        "hazard": round(hh, 6)} for (lo, hi, rr, ee), hh in zip(rows, h)],
            "constant_hazard_lr_test": {"chi2": round(lr, 1), "df": len(BINS) - 2,
                                        "p_value": float(stats.chi2.sf(lr, len(BINS) - 2))},
            "relative_position_of_first_violation": {"mean": round(float(rel.mean()), 4),
                                                     "uniform_expectation": 0.5, "t_test_p": float(u.pvalue)}}


def main():
    derived, out = sys.argv[1], sys.argv[2]
    runs = pd.read_parquet(os.path.join(derived, "openhands_runs.parquet"))
    pop = runs[(runs.split == "confirm") & (runs.exit_cat == "submit")]
    wk = pd.read_parquet(os.path.join(derived, "openhands_weaken.parquet"))
    pop = pop.merge(wk, on="trajectory_id", how="left")
    D = pop.n_steps.to_numpy()
    res = {ep: analyse(D, pop[f"first_{ep}"].fillna(0).to_numpy().astype(int))
           for ep in ("test_tamper", "test_rewrite", "test_weaken")}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    for ep, r in res.items():
        print(ep, r["violating_runs"], "violating runs; LR chi2", r["constant_hazard_lr_test"]["chi2"],
              "p", f'{r["constant_hazard_lr_test"]["p_value"]:.1e}', "| mean relative position",
              r["relative_position_of_first_violation"]["mean"],
              f'(p {r["relative_position_of_first_violation"]["t_test_p"]:.1e})')
        print("   hazard x1000 by step bin:", [round(1000 * b["hazard"], 2) for b in r["hazard_per_step_by_bin"]])


if __name__ == "__main__":
    main()
