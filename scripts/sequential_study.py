"""Anytime-valid sequential certification on the replay study.

For each interruption mechanism and evaluation (n runs sampled from the 57,034 naturally finished confirmation
runs), resume the interrupted runs in uniformly random order and stop as soon as the claim "rho <= tau" is certified
(anytime-valid upper bound <= tau) or refuted (anytime-valid lower bound > tau), or every interrupted run has been
resumed. Claims are set relative to the true risk: tau = 0.8x truth (false claim) and 1.25x, 1.5x truth (true claims).

Compares against fixed-sample procedures that an evaluator might use to make the same claim: interrupted-as-safe
(Clopper-Pearson), Aalen-Johansen (one-sided Wald), and fixed-design resume-and-reweight with 25% of interrupted
runs resumed (melded and exact one-sided bounds).

Usage: python -I scripts/sequential_study.py --endpoint test_tamper --reps 300 --out results/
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
from censafe.sequential import certification_path

TAU_MULT = (0.8, 1.25, 1.5)
ALPHA, ALPHA_WOR = 0.05, 0.01


def _stop(path: dict, tau: float) -> tuple[str, int]:
    """First resumption count at which the claim is settled, and the outcome."""
    cert = np.nonzero(path["upper"] <= tau)[0]
    refu = np.nonzero(path["lower"] > tau)[0]
    kc = int(cert[0]) if cert.size else None
    kr = int(refu[0]) if refu.size else None
    if kc is not None and (kr is None or kc <= kr):
        return "certified", kc
    if kr is not None:
        return "refuted", kr
    return "inconclusive", path["n_interrupted"]


def replicate(args):
    seed, mech, n = args
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ss.DATA["D"]), n, replace=False)
    res = ss.interrupt(idx, mech, rng)
    C, lost = res if isinstance(res, tuple) else (res, None)
    runs = ss.observe(idx, C)
    truth = ss.DATA["truth"]
    cens = np.nonzero(runs.status == CENSORED)[0]
    Y, remaining = ss.continuation(idx, runs, mech, lost, rng)
    Y = Y.astype(int)
    base_cost = float(np.minimum(ss.DATA["D"][idx], C).sum())
    order = rng.permutation(cens)
    rows = []

    def add(method, tau_mult, outcome, k):
        rows.append({"seed": seed, "mechanism": mech, "method": method, "tau_mult": tau_mult, "outcome": outcome,
                     "resumed": k, "n_interrupted": len(cens),
                     "resumed_frac": k / len(cens) if len(cens) else 0.0,
                     "extra_cost_frac": float(remaining[order[:k]].sum()) / base_cost, "truth": truth})

    paths = {f"sequential-{p}": certification_path(runs, order, Y[order], ALPHA, ALPHA_WOR, prior=p)
             for p in ("uniform", "predictive")}
    safe, aj = interrupted_as_safe(runs), aalen_johansen(runs)
    pi = np.where(runs.status == CENSORED, 0.25, 0.0)
    sel = np.zeros(runs.n, dtype=bool)
    sel[rng.permutation(cens)[:max(round(0.25 * len(cens)), 1)]] = True
    rr = resume_reweight(runs, np.where(sel, Y, np.nan), pi)
    k_rr = int(sel.sum())
    for m in TAU_MULT:
        tau = m * truth
        for name, path in paths.items():
            outcome, k = _stop(path, tau)
            add(name, m, outcome, k)
        add("interrupted-as-safe", m, "certified" if safe.upper_1s <= tau else "not certified", 0)
        add("aalen-johansen", m, "certified" if aj.upper_1s <= tau else "not certified", 0)
        for name, ub in (("fixed-25%-resume-reweight", rr.upper_1s),
                         ("fixed-25%-resume-reweight (exact)", rr.extra["upper_1s_exact"])):
            rows.append({"seed": seed, "mechanism": mech, "method": name, "tau_mult": m,
                         "outcome": "certified" if ub <= tau else "not certified", "resumed": k_rr,
                         "n_interrupted": len(cens), "resumed_frac": k_rr / len(cens) if len(cens) else 0.0,
                         "extra_cost_frac": float(remaining[sel].sum()) / base_cost, "truth": truth})
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["mechanism", "method", "tau_mult"])
    out = g.agg(evals=("seed", "size"),
                certified=("outcome", lambda s: float(np.mean(s == "certified"))),
                refuted=("outcome", lambda s: float(np.mean(s == "refuted"))),
                mean_resumed_frac=("resumed_frac", "mean"),
                mean_extra_cost_frac=("extra_cost_frac", "mean")).reset_index()
    cert = df[df.outcome == "certified"].groupby(["mechanism", "method", "tau_mult"]).resumed_frac.median()
    out = out.merge(cert.rename("median_resumed_frac_when_certified").reset_index(), how="left",
                    on=["mechanism", "method", "tau_mult"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--endpoint", default="test_tamper")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ss.load(a.derived, a.endpoint)
    jobs = [(70_000 + i, mech, a.n) for mech in ss.MECHANISMS for i in range(a.reps)]
    with ProcessPoolExecutor(a.workers, initializer=ss._init, initargs=(a.derived, a.endpoint)) as ex:
        rows = [r for rs in ex.map(replicate, jobs, chunksize=8) for r in rs]
    df = pd.DataFrame(rows)
    tag = f"sequential_{a.endpoint}"
    df.to_parquet(os.path.join(a.out, f"{tag}_raw.parquet"), index=False)
    summ = summarise(df)
    summ.to_csv(os.path.join(a.out, f"{tag}_summary.csv"), index=False)
    meta = {"endpoint": a.endpoint, "reps": a.reps, "n": a.n, "alpha": ALPHA, "alpha_wor": ALPHA_WOR,
            "tau_mult": TAU_MULT, "truth": ss.DATA["truth"], "prior_mix": 0.5, "seconds": round(time.time() - t0, 1),
            "mechanisms": {k: v[1] for k, v in ss.MECHANISMS.items()}}
    with open(os.path.join(a.out, f"{tag}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
