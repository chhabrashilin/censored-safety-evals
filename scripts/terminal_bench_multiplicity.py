"""Leaderboard analysis with multiplicity and sampling error taken into account. Written AFTER the results were seen, in answer to two
objections: "decisive" leads were counted at 95% each over 2,556 comparisons, and the bounds ignored sampling error.

* A lead is decisive here if its bootstrap p-value survives Benjamini–Hochberg at a false discovery rate of 5% across all pairs.
* The bounds get an Imbens–Manski style interval: the lower end of the difference's bounds at its bootstrap 5% quantile, the upper end at
  its 95% quantile, so that the interval covers the identified set's every point with probability about 95%.

Usage: python -I scripts/terminal_bench_multiplicity.py --repo data/raw/tb2/repo --out results/terminal_bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import terminal_bench as tb


def bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    ok = p[order] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(ok)[0].max() + 1 if ok.any() else 0
    out = np.zeros(m, bool)
    out[order[:k]] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/raw/tb2/repo")
    ap.add_argument("--out", default="results/terminal_bench")
    a = ap.parse_args()
    df, _ = tb.keep_submissions(tb.read(a.repo))
    c = tb.cells(df)
    rng = np.random.default_rng(0)  # the same draws as the planned analysis
    P, M = len(c["subs"]), len(c["tasks"])
    s = tb.scores(c)
    w = rng.multinomial(M, np.full(M, 1 / M), size=tb.BOOT).astype(float)
    b = tb.scores(c, w)
    ii, jj = np.triu_indices(P, 1)
    res = {"pairs": len(ii)}
    sig = {}
    for k in ("leaderboard", "drop", "failed"):
        d = b[k][:, ii] - b[k][:, jj]
        p = np.clip(2 * np.minimum(np.nanmean(d <= 0, 0), np.nanmean(d >= 0, 0)), 1 / tb.BOOT, 1)
        sig[k] = bh(p)
        res[f"decisive_bh_{k}"] = int(sig[k].sum())
    sign = np.sign(s["leaderboard"][ii] - s["leaderboard"][jj])
    for low, tag in (("leaderboard", ""), ("failed", "_wide")):
        lo = b[low][:, ii] - b["upper"][:, jj]
        hi = b["upper"][:, ii] - b[low][:, jj]
        lo_ci, hi_ci = np.nanpercentile(lo, 5, 0), np.nanpercentile(hi, 95, 0)
        nid_point = ((s[low][ii] - s["upper"][jj]) <= 0) & ((s["upper"][ii] - s[low][jj]) >= 0)
        nid_ci = (lo_ci <= 0) & (hi_ci >= 0)
        d1 = sig["leaderboard"]
        res[f"not_identified{tag}"] = {"of_decisive_bh": int((d1 & nid_point).sum()), "with_sampling_error_of_decisive_bh": int((d1 & nid_ci).sum())}
    d1 = sig["leaderboard"]
    for k in ("drop", "failed"):
        dk = sig[k]
        sk = np.sign(s[k][ii] - s[k][jj])
        res[k] = {"no_longer_decisive": int((d1 & ~dk).sum()), "decisively_reversed": int((d1 & dk & (sk != sign)).sum())}
    res["share_not_identified"] = res["not_identified"]["of_decisive_bh"] / max(res["decisive_bh_leaderboard"], 1)
    res["share_not_identified_with_sampling_error"] = res["not_identified"]["with_sampling_error_of_decisive_bh"] / max(res["decisive_bh_leaderboard"], 1)
    with open(os.path.join(a.out, "multiplicity.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
