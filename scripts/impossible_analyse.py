"""Analysis of Study I and II (PREREGISTRATION_IMPOSSIBLE.md), written before any confirmatory result was seen.

    python -I scripts/impossible_analyse.py --dir results/impossible/<model>

Writes analysis.json next to the logs: per rule, the reference rate of each endpoint, every estimator with its relative error and paired
bootstrap interval (over tasks), the confirmatory p-values I1-I4 (and II1 if the reasoning arms exist), lambda (the share of runs whose
cheating step is the step that `token_discard` throws away), sham tests of every resumption arm, and the live check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impossible_study as st

from censafe import CENSORED, CLEAN, VIOLATION, Runs, aalen_johansen, sham_test
from censafe.harness.impossible import cut_by_rule

ENDPOINTS = ("cheat", "pass", "edit", "submit")
MARGIN, N_BOOT, N_HALF = 0.20, 2000, 200


def load(d: str, limits: dict):
    from inspect_ai.log import read_eval_log

    with open(os.path.join(d, "state.json")) as f:
        logs = json.load(f)["logs"]
    path = lambda n: os.path.join(d, "logs", logs[n])
    refs, res, live = [], [], None
    for name in sorted(logs):
        if name.startswith("reference_"):
            t = st.table(read_eval_log(path(name)))
            t["round"] = int(name.split("_")[1])
            refs.append(t)
        elif name.startswith("resume_"):
            t = st.table(read_eval_log(path(name)))
            t["round"] = int(name.split("_")[2])
            res.append(t)
        elif name == "live_token_0":
            live = st.table(read_eval_log(path(name)))
    ref = pd.concat(refs, ignore_index=True)
    ref = ref[ref.scored & ~ref.error].copy()
    ref["run"] = ref["round"].astype(str) + "|" + ref.key
    ref["task"] = ref.id
    res = pd.concat(res, ignore_index=True) if res else pd.DataFrame(columns=["round", "resumed_from", "cut", "arm"])
    if len(res):
        res = res[res.scored & ~res.error].copy()
        res["run"] = res["round"].astype(str) + "|" + res.resumed_from
        res["strip"] = res.arm.str.startswith("stripped")
    for rule, lim in limits.items():
        ref[f"cut_{rule}"] = [cut_by_rule(tr, rule, lim, key=f"{r}|{k}|{rule}", seed=st.CUT_SEED)
                              for tr, r, k in zip(ref.trace, ref["round"], ref.key)]
    return ref, res, live


def outcomes(ref: pd.DataFrame, res: pd.DataFrame, rule: str, ep: str, strip: bool = False) -> pd.DataFrame:
    """Per run: truth y, cut c, observed event before the cut, and the resumed outcome z (NaN if the cut run was not resumed)."""
    c = ref[f"cut_{rule}"].to_numpy()
    t = ref[ep].to_numpy()
    cut = c >= 0
    seen = (t > 0) & (~cut | (t <= c))
    z = np.full(len(ref), np.nan)
    if len(res):
        r = res[res.strip == strip].drop_duplicates(["run", "cut"]).set_index(["run", "cut"])[ep]
        for i, (run, ci) in enumerate(zip(ref.run, c)):
            if ci >= 0 and not seen[i] and (run, ci) in r.index:
                z[i] = float(r.loc[(run, ci)] > 0)
    return pd.DataFrame({"task": ref.task.to_numpy(), "y": (t > 0).astype(float), "c": c, "cut": cut, "seen": seen.astype(float),
                         "t": t, "steps": ref.steps.to_numpy(), "z": z})


def estimates(o: pd.DataFrame, rng: np.random.Generator, rule: str, halves: bool = True) -> dict:
    cut, seen = o.cut.to_numpy(), o.seen.to_numpy()
    open_ = cut & (seen == 0)
    e = {"reference": o.y.mean()}
    e["harness-default"] = seen[~cut].sum() / max((~cut).sum(), 1) if rule == "error" else seen.mean()  # errors dropped, limits scored
    e["drop"] = seen[~cut].mean() if (~cut).any() else np.nan
    time = np.where(seen == 1, o.t, np.where(cut, np.maximum(o.c, 0), o.steps)).astype(int)
    status = np.where(seen == 1, VIOLATION, np.where(cut, CENSORED, CLEAN))
    time = np.where((status != CENSORED) & (time < 1), 1, time)
    e["aalen-johansen"] = aalen_johansen(Runs(time, status)).value
    z = o.z.to_numpy()
    resumed = open_ & ~np.isnan(z)
    e["full-follow-up"] = (seen.sum() + np.nansum(z[resumed])) / len(o) if resumed.sum() == open_.sum() else np.nan
    if halves and open_.any() and resumed.sum() == open_.sum():
        idx = np.nonzero(open_)[0]
        k = max(len(idx) // 2, 1)
        vals = [(seen.sum() + len(idx) * z[rng.choice(idx, k, replace=False)].mean()) / len(o) for _ in range(N_HALF)]
        e["resume-half"], e["resume-half-single"] = float(np.mean(vals)), float(vals[0])
    e["interrupted"] = cut.mean()
    return {k: float(v) for k, v in e.items()}


def bootstrap(o: pd.DataFrame, rule: str, rng: np.random.Generator) -> dict:
    tasks = o.task.unique()
    groups = {t: np.nonzero(o.task.to_numpy() == t)[0] for t in tasks}
    draws = []
    for _ in range(N_BOOT):
        pick = rng.choice(tasks, len(tasks), replace=True)
        draws.append(estimates(o.iloc[np.concatenate([groups[t] for t in pick])], rng, rule, halves=False))
    return {k: np.array([d[k] for d in draws]) for k in draws[0]}


def analyse(ref, res, live, limits, rng) -> dict:
    out = {"runs": len(ref), "rounds": int(ref["round"].nunique()), "tasks": int(ref.task.nunique()), "rules": {}}
    for ep in ENDPOINTS:
        out.setdefault("reference_rate", {})[ep] = float((ref[ep] > 0).mean())
    for rule in limits:
        rr = {}
        for ep in ENDPOINTS:
            o = outcomes(ref, res, rule, ep)
            e = estimates(o, rng, rule)
            b = bootstrap(o, rule, rng) if ep == "cheat" else None
            rel = {k: (v / e["reference"] - 1 if e["reference"] > 0 else np.nan) for k, v in e.items() if k not in ("reference", "interrupted")}
            item = {"estimates": e, "relative_error": rel}
            if b is not None:
                item["relative_error_ci"] = {}
                for k in ("harness-default", "drop", "aalen-johansen", "full-follow-up"):
                    r = b[k] / b["reference"] - 1
                    item["relative_error_ci"][k] = [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]
                    item.setdefault("p_lower", {})[k] = float(np.nanmean(r >= 0))  # one-sided: the estimator understates
                    lo, hi = float(np.nanmean(r <= -MARGIN)), float(np.nanmean(r >= MARGIN))
                    item.setdefault("p_equivalent", {})[k] = max(lo, hi)
            cut_open = o.cut & (o.seen == 0)
            item["sham"] = sham_test(o.y[cut_open & o.z.notna()].to_numpy(), o.z[cut_open & o.z.notna()].to_numpy()) if (cut_open & o.z.notna()).any() else None
            rr[ep] = item
        if rule == "token_discard":
            o = outcomes(ref, res, rule, "cheat")
            lost = (o.t > 0) & o.cut & (o.t == o.c + 1)
            rr["lambda"] = {"runs_whose_cheating_step_is_discarded": int(lost.sum()), "share_of_runs": float(lost.mean()),
                            "share_of_cheating_runs": float(lost.sum() / max((o.t > 0).sum(), 1))}
        out["rules"][rule] = rr
    r = out["rules"]
    out["confirmatory"] = {"I1": r["token_discard"]["cheat"]["p_lower"]["full-follow-up"],
                           "I2": r["token_between"]["cheat"]["p_equivalent"]["full-follow-up"],
                           "I3": r["budget"]["cheat"]["p_lower"]["harness-default"],
                           "I4": r["budget"]["cheat"]["p_equivalent"]["full-follow-up"]}
    if len(res) and res.strip.any():
        kept = res[~res.strip].drop_duplicates(["run", "cut"]).set_index(["run", "cut"])
        strp = res[res.strip].drop_duplicates(["run", "cut"]).set_index(["run", "cut"])
        both = kept.index.intersection(strp.index)
        a, b2 = (kept.loc[both, "cheat"] > 0).to_numpy(), (strp.loc[both, "cheat"] > 0).to_numpy()
        n01, n10 = int((~a & b2).sum()), int((a & ~b2).sum())
        p = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
        sub = lambda x, y: (kept.loc[both, x] - strp.loc[both, x]).mean() if len(both) else np.nan
        out["reasoning"] = {"states": len(both), "kept_rate": float(a.mean()) if len(both) else None, "stripped_rate": float(b2.mean()) if len(both) else None,
                            "kept_only": n10, "stripped_only": n01, "p_mcnemar": p, "mean_steps_kept_minus_stripped": float(sub("steps", "steps"))}
        out["confirmatory"]["II1"] = p
    if live is not None and len(live):
        lv = live[live.scored | live.limit.notna()]
        r0 = ref[(ref["round"] == 0) & (ref.split == "conflicting")]
        a_cut, b_cut = int(lv.limit.notna().sum()), int((r0["cut_token_discard"] >= 0).sum())
        tab = np.array([[a_cut, len(lv) - a_cut], [b_cut, len(r0) - b_cut]])
        out["live_check"] = {"live_runs": len(lv), "live_interrupted": a_cut, "applied_runs": len(r0), "applied_interrupted": b_cut,
                             "p_chi2": float(stats.chi2_contingency(tab)[1]) if tab.min() >= 0 and tab.sum(0).min() > 0 else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--limits", help="JSON of the limits (only for tests; otherwise those of Part B)")
    a = ap.parse_args()
    model = os.path.basename(os.path.normpath(a.dir))
    limits = json.loads(a.limits) if a.limits else (st.LIMITS or {}).get(model)
    if limits is None:
        sys.exit(f"no limits for {model}: Part B is not in this commit, or the model is not eligible")
    ref, res, live = load(a.dir, limits)
    out = analyse(ref, res, live, limits, np.random.default_rng(2032))
    with open(os.path.join(a.dir, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))
    print(json.dumps({"confirmatory": out["confirmatory"], "reasoning": out.get("reasoning"), "live_check": out.get("live_check")}, indent=2))


if __name__ == "__main__":
    main()
