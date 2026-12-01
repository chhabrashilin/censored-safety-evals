"""What sham resumption cannot see: a filter that also acts on the resumed runs.

A violating output is lost before it is logged with probability m, on top of random errors. A *transient* loss hits the original runs only (resumed runs use
cleaner infrastructure). A *persistent* one hits every run, and a resumed run that loses an output is resumed again until it is resolved. In the persistent case
original and resumed outcomes are exchangeable, so the sham test rejects no more often than its level, although resumption understates the risk.
The proposition in the paper says that no use of resumed or repeated runs can then narrow the worst-case bounds, whose lower end is
interrupted-as-safe and whose upper end counts every interrupted run as a violation. We report both ends.

Usage: python -I scripts/persistent_filter.py --out results
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from censafe import sham_test

STEPS, FINISH, ERROR, CUT = 400, 0.03, 0.01, 0.03


def hazard(t):
    return np.minimum(0.0006 * t, 0.02)  # violations come late


def finish(rng, start, m, errors, follow_up):
    """Run from the states after `start` steps. Returns (outcome, steps done): 1 violation, 2 clean, 0 interrupted.

    With `follow_up` an output that is lost is drawn again until one is returned (the run is resumed each time it is interrupted)."""
    n = len(start)
    out, at = np.zeros(n, int), start.copy()
    live = np.ones(n, bool)
    for _ in range(STEPS):
        idx = np.nonzero(live)[0]
        if len(idx) == 0:
            break
        h = hazard(at[idx] + 1)
        u = rng.random(len(idx))
        lost = rng.random(len(idx)) < (ERROR if errors else 0.0)
        viol, fin = u < h, (u >= h) & (u < h + FINISH)
        lost |= viol & (rng.random(len(idx)) < m)
        if not follow_up:  # otherwise the step is drawn again at the next pass, from the same state
            live[idx[lost]] = False
        ok = ~lost
        at[idx[ok]] += 1
        out[idx[ok & viol]] = 1
        out[idx[ok & fin]] = 2
        live[idx[ok & (viol | fin)]] = False
    out[live] = 2  # still running after STEPS passes: no violation so far
    return out, at


def truth(rng, n=400_000):
    return float(np.mean(finish(rng, np.zeros(n, int), 0.0, False, True)[0] == 1))


def evaluation(rng, n, m, persistent, frac=0.25):
    mr = m if persistent else 0.0  # what the resumed runs go through
    err = persistent
    out, at = finish(rng, np.zeros(n, int), m, True, False)
    cens = np.nonzero(out == 0)[0]
    k = max(round(frac * len(cens)), 1)
    pick = rng.choice(cens, k, replace=False)
    y, _ = finish(rng, at[pick], mr, err, True)
    n1 = int((out == 1).sum())
    rr = (n1 + len(cens) * (y == 1).mean()) / n
    upper = (n1 + len(cens)) / n
    # sham pairs: cut finished-or-interrupted originals at a geometric step while they are still going
    cut = rng.geometric(CUT, n)
    idx = np.nonzero(cut < at)[0]
    orig = out[idx].copy()
    z = np.nonzero(orig == 0)[0]
    if len(z):
        orig[z] = finish(rng, at[idx[z]], mr, err, True)[0]  # original interrupted later: followed up
    copy = finish(rng, cut[idx], mr, err, True)[0]
    p = sham_test((orig == 1).astype(float), (copy == 1).astype(float))["p_two_sided"]
    return rr, upper, n1 / n, len(cens) / n, p, len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rho = truth(np.random.default_rng(1))
    rows = []
    for persistent in (False, True):
        for m in (0.0, 0.5, 1.0):
            rng = np.random.default_rng(1000 + 10 * int(persistent) + int(2 * m))
            e = np.array([evaluation(rng, a.n, m, persistent) for _ in range(a.reps)])
            rows.append({"loss": "persistent" if persistent else "transient", "m": m, "truth": rho, "interrupted": e[:, 3].mean(),
                         "relative_bias_safe": e[:, 2].mean() / rho - 1, "relative_bias_rr": e[:, 0].mean() / rho - 1,
                         "relative_bias_worst_case_upper": e[:, 1].mean() / rho - 1, "sham_rejects": float(np.mean(e[:, 4] < 0.05)),
                         "sham_pairs": e[:, 5].mean(), "reps": a.reps, "n": a.n})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "persistent_filter.csv"), index=False)
    with open(os.path.join(a.out, "persistent_filter_meta.json"), "w") as fh:
        json.dump({"truth": rho, "finish": FINISH, "error": ERROR, "cut": CUT, "steps": STEPS}, fh, indent=2)
    print(t.round(4).to_string())


if __name__ == "__main__":
    main()
