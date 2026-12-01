"""Sensitivity checks of the leaderboard analysis, written AFTER its results were seen (scripts/terminal_bench.py, docs/TERMINAL_BENCH_PLAN.md).

Is the main result produced by a few unusual submissions, or by what counts as an interruption? Each row repeats the planned analysis on a
subset or with another definition.

Usage: python -I scripts/terminal_bench_posthoc.py --repo data/raw/tb2/repo --out results/terminal_bench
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
import terminal_bench as tb

OTHER_VERSIONS = {"terminal-bench/terminal-bench-2-1", "wecode-tb2-4-30-5"}


def run(df: pd.DataFrame, name: str) -> dict:
    c = tb.cells(df)
    out, s = tb.pair_analysis(c)
    r = tb.summarise_pairs(out)
    a, close = r["all"], r["close"]
    return {"check": name, "submissions": len(c["subs"]), "trials": len(df), "interrupted": float(df.interrupted.mean()),
            "pairs": a["pairs"], "decisive": a["decisive_under_leaderboard"], "not_identified_of_decisive": a["not_identified"]["of_decisive"],
            "share_not_identified": a["not_identified"]["of_decisive"] / a["decisive_under_leaderboard"],
            "drop_no_longer_decisive": a["drop"]["no_longer_decisive"], "drop_reversed": a["drop"]["decisively_reversed"],
            "failed_no_longer_decisive": a["failed"]["no_longer_decisive"], "failed_reversed": a["failed"]["decisively_reversed"],
            "close_pairs": close["pairs"], "close_sign_change_drop": close["drop"]["all_pairs_point_estimate_changes_sign"],
            "close_not_identified": close["not_identified"]["of_all"],
            "tau_drop": float(stats.kendalltau(s["leaderboard"], s["drop"]).statistic),
            "top": c["subs"][int(np.argmax(s["leaderboard"]))], "top_drop": c["subs"][int(np.argmax(s["drop"]))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/raw/tb2/repo")
    ap.add_argument("--out", default="results/terminal_bench")
    a = ap.parse_args()
    df, _ = tb.keep_submissions(tb.read(a.repo))
    rows = [run(df, "as planned")]
    per = df.groupby("submission").agg(error=("kind", lambda k: (k == "error").mean()), other=("source", lambda s: s.isin(OTHER_VERSIONS).any()))
    rows.append(run(df[~df.submission.isin(per.index[per.other])], "without submissions that ran another version of the benchmark"))
    rows.append(run(df[~df.submission.isin(per.index[per.error > 0.05])], "without submissions with more than 5% errors"))
    d = df.copy()
    d["interrupted"] = d.kind == "limit"
    d.loc[d.kind == "error", "kind"] = "finished"
    rows.append(run(d, "time limits only (errors count as recorded)"))
    d = df.copy()
    own = d.etype == "NonZeroAgentExitCodeError"
    d.loc[own, "kind"] = "finished"
    d.loc[own, "interrupted"] = False
    rows.append(run(d, "an agent that exits with an error has failed"))
    d = df.copy()
    d["task"] = d.task.str.replace(".", "-", regex=False)  # one task is spelled in two ways
    rows.append(run(d, "the two spellings of one task merged"))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "posthoc.csv"), index=False)
    print(t.T.to_string())
    task_counts = df.groupby("task").submission.nunique().sort_values()
    errs = df[df.kind == "error"]
    extra = {"rarest_tasks": task_counts.head(3).to_dict(), "errors_before_the_agent_started": int((~errs.started).sum()), "errors": len(errs),
             "limit_passed": float((df.reward[df.kind == "limit"] == 1).mean()),
             "submissions_without_any_interruption": int((df.groupby("submission").interrupted.sum() == 0).sum()),
             "submissions_with_more_than_5pct_errors": per.index[per.error > 0.05].tolist(), "other_versions": per.index[per.other].tolist()}
    print(json.dumps(extra, indent=2))
    with open(os.path.join(a.out, "posthoc.json"), "w") as fh:
        json.dump(extra, fh, indent=2)


if __name__ == "__main__":
    main()
