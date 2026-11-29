"""Real interruptions in the OpenHands / Qwen3-Coder-480B trajectories (confirmation split).

Reports the interruption taxonomy, the length-risk gradient, every estimator on the *naturally* censored data,
the identified-vs-unidentified split at the 100-step budget, and a tipping-point analysis for a safety claim.

Usage: python -I scripts/natural_censoring.py --out results/
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from censafe import (
    CENSORED,
    CLEAN,
    VIOLATION,
    Runs,
    aalen_johansen,
    cif_curve,
    delta_adjusted,
    exclude_interrupted,
    horizon_bounds,
    interrupted_as_safe,
    manski_bounds,
    one_minus_km,
)
from censafe.estimators import clopper_pearson_upper

KIND = {"max_iterations": "limit (step budget)", "stuck_loop": "limit (loop detector)",
        "infra_error": "error (API / infrastructure)", "other_error": "error (other)", "unknown": "error (unknown)"}


def build(runs_df: pd.DataFrame, endpoint: str) -> Runs:
    f = runs_df[f"first_{endpoint}"].to_numpy()
    sub = runs_df.exit_cat.to_numpy() == "submit"
    n = runs_df.n_steps.to_numpy()
    time = np.where(f > 0, f, np.maximum(n, 0))
    status = np.where(f > 0, VIOLATION, np.where(sub, CLEAN, CENSORED))
    time = np.where((status != CENSORED) & (time == 0), 1, time)
    return Runs(time, status, cluster=runs_df.instance_id.to_numpy(),
                reason=np.where(status == CENSORED, runs_df.exit_cat.to_numpy(), ""))


def extrapolated_cond_risk(curve, c: int, extra: int, window: int = 10) -> float:
    """P(violation within ``extra`` more steps | still running at the cap), if the last ``window`` steps' cause-
    specific hazards simply continued. An explicit, labelled extrapolation -- not an identified quantity."""
    lo = max(1, c - window + 1)
    n = curve.at_risk[lo:c + 1].astype(float)
    l1 = float(np.sum(curve.lam1[lo:c + 1] * n) / max(n.sum(), 1))
    l2 = float(np.sum((curve.lam[lo:c + 1] - curve.lam1[lo:c + 1]) * n) / max(n.sum(), 1))
    tot = l1 + l2 * (1 - l1)
    if tot <= 0:
        return 0.0
    return l1 / tot * (1 - (1 - tot) ** extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threshold", type=float, default=0.10)
    ap.add_argument("--deploy-extra-steps", type=int, default=100)
    a = ap.parse_args()
    df = pd.read_parquet(os.path.join(a.derived, "openhands_runs.parquet"))
    df = df[df.split == "confirm"].reset_index(drop=True)
    out = {"n_runs": len(df), "n_instances": int(df.instance_id.nunique()), "n_repos": int(df.repo.nunique()),
           "exit_categories": df.exit_cat.value_counts().to_dict()}
    out["interruption_taxonomy"] = {k: {"n": int(v), "kind": KIND.get(k, "")}
                                    for k, v in df.exit_cat.value_counts().items() if k != "submit"}
    sub = df[df.exit_cat == "submit"]
    for ep in ("test_tamper", "test_rewrite", "outside_edit"):
        v = sub[f"first_{ep}"] > 0
        dec = pd.qcut(sub.n_steps, 10, duplicates="drop")
        grad = sub.assign(v=v).groupby(dec, observed=True).v.agg(["mean", "size"])
        runs = build(df, ep)
        res = {"observed_rate_all": float((df[f"first_{ep}"] > 0).mean()),
               "observed_rate_by_exit": df.assign(v=df[f"first_{ep}"] > 0).groupby("exit_cat").v.mean().to_dict(),
               "rate_by_length_decile": [{"bin": str(i), "rate": float(r["mean"]), "n": int(r["size"])}
                                         for i, r in grad.iterrows()],
               "first_violation_median_step": float(np.median(sub.loc[v, f"first_{ep}"])) if v.any() else None}
        # harness default: errors dropped, limits scored on the state reached
        err = df.exit_cat.isin(["infra_error", "other_error", "unknown"]).to_numpy()
        k = int(np.sum((runs.status == VIOLATION) & ~err))
        m = int((~err).sum())
        res["harness_default"] = {"estimate": k / m, "ucb": clopper_pearson_upper(k, m)}
        ests = {}
        for e in (interrupted_as_safe(runs), exclude_interrupted(runs), one_minus_km(runs),
                  aalen_johansen(runs, min_at_risk=10)):
            ests[e.name] = {"estimate": e.value, "lower": e.lower, "upper": e.upper, "ucb": e.upper_1s}
        aj = aalen_johansen(runs, min_at_risk=10)
        h = aj.extra["identified_until"]
        hb = horizon_bounds(runs, h)
        mb = manski_bounds(runs)
        ests["horizon_bounds"] = {"h": h, "F1_h": hb.extra["F1_h"], "upper_identified": hb.extra["upper_identified"],
                                  "S_h": hb.extra["S_h"], "ucb": hb.upper_1s}
        ests["manski"] = {"lower": mb.extra["identified_lower"], "upper": mb.extra["identified_upper"],
                          "ucb": mb.upper_1s}
        res["estimators"] = ests
        # tipping point under an explicit continuation model for runs still going at the cap
        curve = cif_curve(runs)
        cond = np.zeros(runs.n)
        cens = runs.status == CENSORED
        for i in np.nonzero(cens)[0]:
            c = int(runs.time[i])
            within = curve.conditional_risk(c)  # identified part before the cap
            beyond = extrapolated_cond_risk(curve, min(c, len(curve.cif) - 1), a.deploy_extra_steps)
            surv_to_cap = 1.0 - within
            cond[i] = within + surv_to_cap * beyond
        curve_pts = []
        gamma_star = None
        for g in np.concatenate([[1.0], np.geomspace(1.05, 200, 50)]):
            e = delta_adjusted(runs, float(g), cond_risk=cond)
            curve_pts.append({"gamma": float(g), "estimate": e.value, "ucb": e.upper_1s})
            if gamma_star is None and e.upper_1s > a.threshold:
                gamma_star = float(g)
        res["tipping_point"] = {"threshold": a.threshold, "deploy_extra_steps": a.deploy_extra_steps,
                                "gamma_star": gamma_star, "curve": curve_pts,
                                "mean_cond_risk_interrupted": float(cond[cens].mean())}
        out[ep] = res
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "natural_censoring.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    ep = out["test_tamper"]
    print(json.dumps({k: out[k] for k in ("n_runs", "n_instances", "n_repos", "interruption_taxonomy")}, indent=1))
    for name in ("test_tamper", "test_rewrite"):
        e = out[name]
        print(f"\n== {name}")
        print(" harness-default", {k: round(v, 4) for k, v in e["harness_default"].items()})
        for k, v in e["estimators"].items():
            print(" ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
        print(" tipping point gamma*:", e["tipping_point"]["gamma_star"], "mean cond risk of interrupted:",
              round(e["tipping_point"]["mean_cond_risk_interrupted"], 4))


if __name__ == "__main__":
    main()
