"""Capability evaluations: an interrupted run is not a failed run either.

Endpoint `resolved`: did the run fix its GitHub issue (SWE-rebench grading)? A harness that interrupts a run grades
the workspace it reached, so the success is observed only if the agent's last source edit came before the
interruption (scripts/extract_success_times.py). Scoring interrupted runs as failures understates capability. For
dangerous-capability thresholds ("success rate below tau") that is the unsafe direction, just as interrupted = safe
is for propensity.

1. The dataset's own 100-step cap: harness success rate, Aalen-Johansen, and the sharp bound for a longer budget.
2. Replay of five interruption mechanisms on the 57,034 naturally finished runs (exact truth).
3. Elicitation sweep: hard token budgets at the 30th-90th percentile of run length. How much capability does each
   budget hide, and what does resuming a random 25% of capped runs recover, at what cost?

Usage: python -I scripts/capability_study.py --reps 300 --out results/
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

from censafe import CENSORED, CLEAN, VIOLATION, Runs, aalen_johansen, interrupted_as_safe
from censafe.bounds import horizon_bounds

MECHS = ["api_error", "sandbox_crash", "time_limit", "token_budget", "struggle"]
QUANTILES = (0.3, 0.5, 0.7, 0.9)


def natural_cap(derived: str) -> dict:
    runs = pd.read_parquet(os.path.join(derived, "openhands_runs.parquet"))
    succ = pd.read_parquet(os.path.join(derived, "openhands_success.parquet"))
    r = runs[runs.split == "confirm"].merge(succ, on="trajectory_id", how="left")
    L = r.last_src_edit.fillna(0).to_numpy()
    D = r.n_steps.to_numpy()
    resolved = r.resolved.to_numpy() == 1
    finished = (r.exit_cat == "submit").to_numpy()
    status = np.where(resolved, VIOLATION, np.where(finished, CLEAN, CENSORED))
    t = np.where(resolved, np.where(L > 0, L, D), D)
    obs = Runs(t.astype(np.int64), status, cluster=pd.factorize(r.instance_id)[0])
    aj = aalen_johansen(obs, min_at_risk=10)
    hb = horizon_bounds(obs, aj.extra["identified_until"])
    return {"runs": len(r), "harness_success_rate": float(interrupted_as_safe(obs).value),
            "aalen_johansen": [aj.value, aj.lower, aj.upper], "identified_until_step": int(aj.extra["identified_until"]),
            "bounds_longer_budget": [hb.lower, hb.upper], "share_capped_unresolved": float(np.mean(status == CENSORED)),
            "resolved_rate_capped_runs": float(r.loc[r.exit_cat == "max_iterations", "resolved"].mean()),
            "resolved_rate_finished_runs": float(r.loc[finished, "resolved"].mean()),
            "share_resolved_with_detected_edit": float(np.mean(L[resolved] > 0))}


def budget_job(args):
    seed, q, n = args
    ss.SEVERITY["token_budget"] = {"quantile": q}
    rows = ss.replicate((seed, "token_budget", n, 0.25, False))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ss.DATA["D"]), n, replace=False)
    C = ss.interrupt(idx, "token_budget", rng)  # deterministic given idx: the same budget replicate() applied
    runs = ss.observe(idx, C)
    remaining = np.where(runs.status == CENSORED, ss.DATA["X"][idx] - runs.time, 0)
    base = float(np.minimum(ss.DATA["D"][idx], C).sum())
    for row in rows:
        row.update(budget_quantile=q, full_followup_cost_frac=float(remaining.sum()) / base)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    nat = natural_cap(a.derived)
    print(json.dumps(nat, indent=2), flush=True)

    ss.load(a.derived, "resolved")
    truth = ss.DATA["truth"]
    with ProcessPoolExecutor(a.workers, initializer=ss._init, initargs=(a.derived, "resolved")) as ex:
        rep = [r for rs in ex.map(ss.replicate, [(80_000 + i, m, a.n, 0.25, False) for m in MECHS
                                                 for i in range(a.reps)], chunksize=8) for r in rs]
        bud = [r for rs in ex.map(budget_job, [(90_000 + i, q, a.n) for q in QUANTILES for i in range(a.reps)],
                                  chunksize=8) for r in rs]
    rep, bud = pd.DataFrame(rep), pd.DataFrame(bud)
    rep.to_parquet(os.path.join(a.out, "capability_replay_raw.parquet"), index=False)
    bud.to_parquet(os.path.join(a.out, "capability_budget_raw.parquet"), index=False)
    s_rep = ss.summarise(rep)
    s_rep.to_csv(os.path.join(a.out, "capability_replay_summary.csv"), index=False)
    s_bud = ss.summarise(bud.drop(columns="mechanism").rename(columns={"budget_quantile": "mechanism"}))
    cost = bud.groupby(["budget_quantile", "estimator"]).agg(
        frac_censored=("frac_censored", "mean"), full_followup_cost_frac=("full_followup_cost_frac", "mean"))
    rr = bud[bud.estimator == "resume-uniform"].assign(f=lambda d: d.extra_cost / d.base_cost)
    cost_rr = rr.groupby("budget_quantile").f.mean().rename("resume_extra_cost_frac")
    s_bud.to_csv(os.path.join(a.out, "capability_budget_summary.csv"), index=False)
    meta = {"truth": truth, "reps": a.reps, "n": a.n, "mechanisms": MECHS, "budget_quantiles": QUANTILES,
            "natural_cap": nat, "seconds": round(time.time() - t0, 1),
            "budget_costs": {str(q): {"share_capped": float(cost.xs(q, level=0).frac_censored.iloc[0]),
                                      "full_followup_cost_frac": float(cost.xs(q, level=0).full_followup_cost_frac.iloc[0]),
                                      "resume_25pct_extra_cost_frac": float(cost_rr.loc[q])} for q in QUANTILES}}
    with open(os.path.join(a.out, "capability_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    cols = ["mechanism", "estimator", "mean_estimate", "rel_bias", "coverage", "false_assurance"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        keep = ["harness-default", "interrupted-as-safe", "exclude-interrupted", "aalen-johansen", "resume-uniform"]
        print(s_rep[s_rep.estimator.isin(keep)][[c for c in cols if c in s_rep.columns]].round(3).to_string(index=False))
        print(s_bud[s_bud.estimator.isin(keep)][[c for c in cols if c in s_bud.columns]].round(3).to_string(index=False))
        print(json.dumps(meta["budget_costs"], indent=2))
    print(f"truth {truth:.4f}; done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
