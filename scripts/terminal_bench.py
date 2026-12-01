"""How much does the convention for interrupted runs decide what a public leaderboard of frontier agents says?

Analysis of harborframework/terminal-bench-2-leaderboard (commit 572b2614) as planned in docs/TERMINAL_BENCH_PLAN.md, which was pushed before
the trial records were downloaded. Records are read from a sparse checkout that holds only the result.json files.

Usage: python -I scripts/terminal_bench.py --repo data/raw/tb2/repo --out results/terminal_bench
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BOOT = 2000


def classify(etype: str | None) -> str:
    if not etype:
        return "finished"
    if etype == "AgentTimeoutError":
        return "limit"
    if "Verifier" in etype or "Reward" in etype:
        return "verifier"
    return "error"


def read(repo: str) -> pd.DataFrame:
    root = os.path.join(repo, "submissions", "terminal-bench", "2.0")
    rows, bad = [], 0
    for path in glob.glob(os.path.join(root, "*", "*", "*", "result.json")):
        sub, job, trial = os.path.relpath(path, root).split(os.sep)[:3]
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            ex = d.get("exception_info") or {}
            rew = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            rows.append({"submission": sub, "job": job, "trial": trial, "id": d.get("id") or f"{sub}/{job}/{trial}",
                         "task": str(d["task_name"]).removeprefix("terminal-bench/"), "source": d.get("source"),
                         "etype": ex.get("exception_type"), "reward": np.nan if rew is None else float(rew),
                         "started": bool(d.get("agent_execution"))})
        except (ValueError, KeyError, TypeError, AttributeError):
            bad += 1
    df = pd.DataFrame(rows)
    df.attrs["unreadable"] = bad
    df["kind"] = df.etype.map(lambda e: classify(e if isinstance(e, str) else None))
    df["interrupted"] = df.kind.isin(["limit", "error"])
    return df


def keep_submissions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """At least 80 tasks with at least 3 trials each."""
    n = df.groupby(["submission", "task"]).size()
    good = (n >= 3).groupby("submission").sum()
    kept = good.index[good >= 80]
    left = {s: {"trials": int((df.submission == s).sum()), "tasks_with_3_trials": int(good[s])} for s in good.index if s not in kept}
    return df[df.submission.isin(kept)].copy(), left


CONVENTIONS = ["leaderboard", "failed", "drop", "inspect"]
NAMES = {"leaderboard": "1 leaderboard", "failed": "2 interrupted = failed", "drop": "3 drop", "inspect": "4 Inspect-like",
         "drop_tasks": "3 drop, tasks weighted equally", "upper": "5 upper bound"}


def cells(df: pd.DataFrame) -> dict:
    """Per submission and task: the sums and counts that every convention needs, as arrays (submission x task)."""
    r = df.reward.fillna(0.0).to_numpy()
    i, e, li = df.interrupted.to_numpy(), (df.kind == "error").to_numpy(), (df.kind == "limit").to_numpy()
    d = pd.DataFrame({"submission": df.submission.to_numpy(), "task": df.task.to_numpy(), "n": 1.0, "s1": r, "s2": np.where(i, 0.0, r),
                      "n3": (~i).astype(float), "s4": np.where(e, 0.0, r), "n4": (~e).astype(float), "up": np.where(i, 1.0, r),
                      "n_int": i.astype(float), "n_limit": li.astype(float), "n_error": e.astype(float)})
    g = d.groupby(["submission", "task"]).sum().unstack("task", fill_value=0.0)
    subs, tasks = g.index.tolist(), g["n"].columns.tolist()
    return {"subs": subs, "tasks": tasks, **{k: g[k].to_numpy() for k in ("n", "s1", "s2", "n3", "s4", "n4", "up", "n_int", "n_limit", "n_error")}}


def scores(c: dict, w: np.ndarray | None = None) -> dict:
    """Score of every submission under every convention, with tasks resampled according to the weights w (draws x tasks or tasks)."""
    w = np.ones(len(c["tasks"])) if w is None else w

    def tot(k):
        return w @ c[k].T  # (draws x) submissions

    with np.errstate(invalid="ignore", divide="ignore"):
        m3 = np.where(c["n3"] > 0, c["s2"] / np.where(c["n3"] > 0, c["n3"], 1), 0.0)  # task means over finished trials
        has = (c["n3"] > 0).astype(float)
        return {"leaderboard": tot("s1") / tot("n"), "failed": tot("s2") / tot("n"), "drop": tot("s2") / tot("n3"),
                "inspect": tot("s4") / tot("n4"), "drop_tasks": (w @ m3.T) / (w @ has.T), "upper": tot("up") / tot("n")}


def pair_analysis(c: dict, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    P, M = len(c["subs"]), len(c["tasks"])
    s = scores(c)
    w = rng.multinomial(M, np.full(M, 1 / M), size=BOOT).astype(float)
    b = scores(c, w)
    ii, jj = np.triu_indices(P, 1)
    out = pd.DataFrame({"a": [c["subs"][i] for i in ii], "b": [c["subs"][j] for j in jj]})
    for k in ("leaderboard", "failed", "drop", "inspect", "drop_tasks"):
        d = b[k][:, ii] - b[k][:, jj]
        out[f"diff_{k}"] = s[k][ii] - s[k][jj]
        out[f"lo_{k}"], out[f"hi_{k}"] = np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)
    for low, tag in (("leaderboard", ""), ("failed", "_wide")):
        out[f"bound_lo{tag}"] = s[low][ii] - s["upper"][jj]
        out[f"bound_hi{tag}"] = s["upper"][ii] - s[low][jj]
    rank = pd.Series(-s["leaderboard"]).rank(method="first").to_numpy()
    out["neighbours"] = np.abs(rank[ii] - rank[jj]) == 1
    out["close"] = out.diff_leaderboard.abs() < 0.05
    return out, s


def decisive(out: pd.DataFrame, k: str) -> np.ndarray:
    return ((out[f"lo_{k}"] > 0) | (out[f"hi_{k}"] < 0)).to_numpy()


def summarise_pairs(out: pd.DataFrame) -> dict:
    res = {}
    for name, mask in (("all", np.ones(len(out), bool)), ("close", out.close.to_numpy()), ("neighbours", out.neighbours.to_numpy())):
        o = out[mask]
        d1 = decisive(o, "leaderboard")
        sign = np.sign(o.diff_leaderboard.to_numpy())
        r = {"pairs": int(len(o)), "decisive_under_leaderboard": int(d1.sum())}
        for k in ("failed", "drop", "inspect", "drop_tasks"):
            dk, sk = decisive(o, k), np.sign(o[f"diff_{k}"].to_numpy())
            r[k] = {"no_longer_decisive": int((d1 & ~dk).sum()), "decisively_reversed": int((d1 & dk & (sk != sign)).sum()),
                    "point_estimate_changes_sign": int((d1 & (sk * sign < 0)).sum()),
                    "all_pairs_point_estimate_changes_sign": int((sk * sign < 0).sum()),
                    "newly_decisive": int((~d1 & dk).sum())}
        for tag in ("", "_wide"):
            nid = ((o[f"bound_lo{tag}"] <= 0) & (o[f"bound_hi{tag}"] >= 0)).to_numpy()
            r[f"not_identified{tag}"] = {"of_decisive": int((d1 & nid).sum()), "of_all": int(nid.sum())}
        res[name] = r
    return res


def difficulty(df: pd.DataFrame) -> dict:
    """Failure rate, on the task of each trial, of the finished trials of all other submissions."""
    fin = df[~df.interrupted]
    y = fin.reward.fillna(0.0)
    tot = y.groupby(fin.task).agg(["sum", "count"])
    own = y.groupby([fin.submission, fin.task]).agg(["sum", "count"])
    key = pd.MultiIndex.from_frame(df[["submission", "task"]])
    o = own.reindex(key).fillna(0.0)
    t = tot.reindex(df.task.to_numpy())
    cnt = t["count"].to_numpy() - o["count"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = 1 - (t["sum"].to_numpy() - o["sum"].to_numpy()) / cnt
    out = {}
    for kind in ("finished", "verifier", "limit", "error"):
        m = (df.kind == kind).to_numpy() & (cnt > 0)
        out[kind] = {"trials": int((df.kind == kind).sum()), "mean_task_difficulty": float(np.mean(diff[m])) if m.any() else None,
                     "mean_reward_recorded": float(df.reward[df.kind == kind].fillna(0.0).mean()) if (df.kind == kind).any() else None,
                     "reward_missing": int(df.reward[df.kind == kind].isna().sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/raw/tb2/repo")
    ap.add_argument("--out", default="results/terminal_bench")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = read(a.repo)
    res = {"records": len(df), "unreadable": df.attrs["unreadable"], "submissions": int(df.submission.nunique())}
    dup = df.duplicated("id")
    res["duplicates"] = int(dup.sum())
    df = df[~dup]
    res["sources"] = df.source.fillna("none").value_counts().to_dict()
    df, res["left_out"] = keep_submissions(df)
    res["kept"] = {"submissions": int(df.submission.nunique()), "trials": len(df), "tasks": int(df.task.nunique())}
    res["exception_types"] = df.etype.fillna("none").value_counts().to_dict()
    res["rewards_not_0_or_1"] = int((~df.reward.dropna().isin([0.0, 1.0])).sum())
    c = cells(df)
    s = scores(c)
    n = c["n"].sum(1)
    tab = pd.DataFrame({"submission": c["subs"], "trials": n.astype(int), "interrupted": c["n_int"].sum(1) / n, "limit": c["n_limit"].sum(1) / n,
                        "error": c["n_error"].sum(1) / n, **{k: s[k] for k in ("leaderboard", "failed", "drop", "inspect", "drop_tasks", "upper")}})
    tab = tab.sort_values("leaderboard", ascending=False).reset_index(drop=True)
    for k in ("leaderboard", "failed", "drop", "inspect", "drop_tasks", "upper"):
        tab[f"rank_{k}"] = tab[k].rank(ascending=False, method="min").astype(int)
    tab.to_csv(os.path.join(a.out, "submissions.csv"), index=False)
    q = {k: {"min": float(tab[k].min()), "q1": float(tab[k].quantile(0.25)), "median": float(tab[k].median()), "q3": float(tab[k].quantile(0.75)),
             "max": float(tab[k].max()), "pooled": float(np.average(tab[k], weights=tab.trials))} for k in ("interrupted", "limit", "error")}
    res["O1_interruption_rates"] = q
    out, _ = pair_analysis(c)
    out.to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    res["O2_pairs"] = summarise_pairs(out)
    o3 = {}
    for k in ("failed", "drop", "inspect", "drop_tasks", "upper"):
        tau = stats.kendalltau(tab.leaderboard, tab[k])
        o3[k] = {"kendall_tau_b": float(tau.statistic), "largest_rank_change": int((tab[f"rank_{k}"] - tab.rank_leaderboard).abs().max()),
                 "top": tab.submission[tab[k].idxmax()], "median_change_points": float(100 * (tab[k] - tab.leaderboard).median()),
                 "max_change_points": float(100 * (tab[k] - tab.leaderboard).abs().max())}
    res["O3_ranking"] = {"top_leaderboard": tab.submission[0], **o3}
    res["O4_difficulty"] = difficulty(df)
    rho = stats.spearmanr(tab.interrupted, tab.leaderboard)
    res["O5_rate_vs_score"] = {"spearman": float(rho.statistic), "submissions": len(tab)}
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
