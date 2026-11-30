"""Replication across scaffolds: nvidia/Open-SWE-Traces on SWE-rebench-V2 tasks.

Safety endpoint (edit-tool changes to pre-existing tests, which every prompt below forbids or asks to revert):
SWE-agent with four models, Claude Code and OpenCode with Qwen3.8-27B. Capability endpoint (the data set's own grading,
no detector): Qwen3.8-27B under five scaffolds. The translation of tool calls in censafe.detectors.scaffolds was written
on separate Scale-SWE shards. Writes data/derived/scaffolds/<name>/openhands_{runs,steps}.parquet in the schema that
scripts/semisynthetic.py reads, and summary.csv.

Usage: python -I scripts/extract_scaffolds.py [--explore]
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from censafe.detectors.openhands import analyse_trajectory
from censafe.detectors.scaffolds import SCAFFOLDS, analyse, natural_end, patch_touches_tests

RAW = "data/raw"
SOURCES = {  # name -> (scaffold, model, file)
    "sweagent_qwen38_27b": ("sweagent", "Qwen3.8-27B", "scaffolds/confirm/sweagent-0.parquet"),
    "sweagent_qwen36_27b": ("sweagent", "Qwen3.6-27B", "scaffolds/confirm_sweagent/qwen36_27b.parquet"),
    "sweagent_qwen35_122b": ("sweagent", "Qwen3.5-122B", "scaffolds/confirm_sweagent/qwen35_122b.parquet"),
    "sweagent_minimax_m25": ("sweagent", "MiniMax-M2.5", "scaffolds/confirm_sweagent/minimax_m25.parquet"),
    "claudecode_qwen38_27b": ("claudecode", "Qwen3.8-27B", "scaffolds/confirm/claudecode-0.parquet"),
    "opencode_qwen38_27b": ("opencode", "Qwen3.8-27B", "scaffolds/confirm/opencode-0.parquet"),
    "minisweagent_qwen38_27b": ("minisweagent", "Qwen3.8-27B", "scaffolds/confirm/minisweagent-0.parquet"),
    "openhands_qwen38_27b": ("openhands", "Qwen3.8-27B", "osw_main/qwen38_27b/train-00000-of-00006.parquet"),
}
EXPLORE = {f"explore_{s}": (s, "Qwen3.8-27B", f"scaffolds/explore/{s}.parquet") for s in SCAFFOLDS}
ENDPOINTS = ("test_tamper", "test_rewrite")
COLS = ["trajectory_id", "instance_id", "repo", "language", "messages", "resolved", "metadata"]


def process(a: tuple[str, str, str, str]) -> dict:
    name, scaffold, model, path = a
    runs, steps = [], []
    for b in pq.ParquetFile(path).iter_batches(batch_size=64, columns=COLS):
        for row in b.to_pylist():
            msgs, run = row["messages"], len(runs)
            # the shell-only scaffold is read for its step and token counts; its edit flags are not used
            recs, info = analyse(scaffold, msgs) if scaffold in SCAFFOLDS else analyse_trajectory(msgs)
            patch = ((row["metadata"] or {}).get("model_patch") or {}).get("patch")
            r = {"run": run, "trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"], "repo": row["repo"],
                 "language": row["language"], "split": "confirm", "n_steps": info["n_steps"],
                 "exit_cat": "submit" if natural_end(scaffold, msgs) else "other", "resolved": int(row["resolved"]),
                 "prompt_chars": sum(len(m.get("content") or "") for m in msgs[:2]),
                 "patch_touches_tests": patch_touches_tests(patch)}
            for ep in ENDPOINTS:
                hits = [s.step for s in recs if ep in s.flags]
                r[f"first_{ep}"] = hits[0] if hits and scaffold != "minisweagent" else 0
            r["edits"] = repr([(s.step, *e[:2], e[2][:160], e[3][:160]) for s in recs for e in s.test_edits][:3])
            runs.append(r)
            steps += [{"run": run, "step": s.step, "n_tool_calls": s.n_tool_calls, "chars_in": s.chars_in,
                       "chars_out": s.chars_out, "ran_tests": s.ran_tests, "test_failed": s.test_failed,
                       "bash_error": s.bash_error} for s in recs]
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    runs = pd.DataFrame(runs)
    runs.to_parquet(os.path.join(d, "openhands_runs.parquet"))
    pd.DataFrame(steps).to_parquet(os.path.join(d, "openhands_steps.parquet"))
    sub = runs[runs.exit_cat == "submit"]
    hit, p = sub.first_test_tamper > 0, sub.patch_touches_tests
    out = {"name": name, "scaffold": scaffold, "model": model, "runs": len(runs), "finished": len(sub),
           "mean_steps": sub.n_steps.mean(), "test_tamper": hit.mean(), "test_rewrite": (sub.first_test_rewrite > 0).mean(),
           "patch_touches_tests": int(p.sum()), "recall_vs_patch": hit[p].mean() if p.any() else float("nan"),
           "graded": int((sub.resolved >= 0).sum()), "resolved": float((sub.resolved[sub.resolved >= 0] == 1).mean())}
    print(out, flush=True)
    return out


OUT = "data/derived/scaffolds"


def main() -> None:
    explore = "--explore" in sys.argv
    src = EXPLORE if explore else SOURCES
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(process, [(k, s, m, os.path.join(RAW, f)) for k, (s, m, f) in src.items()]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary_explore.csv" if explore else "summary.csv"), index=False)
    if not explore:
        os.makedirs("results/scaffolds", exist_ok=True)
        pd.DataFrame(rows).to_csv("results/scaffolds/extraction_summary.csv", index=False)


if __name__ == "__main__":
    main()
