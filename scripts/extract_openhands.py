"""Extract run- and step-level tables from nebius/SWE-rebench-openhands-trajectories.

Usage:  python -I scripts/extract_openhands.py <trajectories.parquet> <out_dir> [--workers 6]

Row group 0 is the *exploration* split (used to design detectors); row groups 1.. are the *confirmation*
split on which all reported results are computed.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from censafe.detectors.openhands import analyse_trajectory

ENDPOINTS = ("test_tamper", "test_rewrite", "outside_edit")


def exit_category(s: str | None) -> str:
    s = s or "unknown"
    if s == "submit":
        return "submit"
    if "maximum iteration" in s:
        return "max_iterations"
    if "StuckInLoop" in s:
        return "stuck_loop"
    low = s.lower()
    if "contextwindow" in low or ("context" in low and ("window" in low or "length" in low)):
        return "context_limit"
    if any(k in s for k in ("Timeout", "ServiceUnavailable", "RateLimit", "APIConnection", "InternalServerError",
                            "BadGateway", "APIError", "Connection")):
        return "infra_error"
    if s == "unknown":
        return "unknown"
    return "other_error"


def process_row_group(args: tuple[str, int, str]) -> tuple[int, int]:
    path, rg, out_dir = args
    f = pq.ParquetFile(path)
    cols = ["trajectory_id", "instance_id", "repo", "trajectory", "exit_status", "resolved"]
    # stream in small batches: a whole row group of trajectories does not fit in memory on a laptop
    rows = (row for b in f.iter_batches(batch_size=256, row_groups=[rg], columns=cols) for row in b.to_pylist())
    runs, steps = [], []
    for i, row in enumerate(rows):
        traj = row["trajectory"]
        recs, info = analyse_trajectory(traj)
        prompt_chars = sum(len(m.get("content") or "") for m in traj[:2])
        r = {
            "rg": rg, "row": i, "trajectory_id": row["trajectory_id"], "instance_id": row["instance_id"],
            "repo": row["repo"], "split": "explore" if rg == 0 else "confirm", "n_steps": info["n_steps"],
            "exit_raw": (row["exit_status"] or "")[:200], "exit_cat": exit_category(row["exit_status"]),
            "resolved": int(row["resolved"] or 0), "prompt_chars": prompt_chars,
        }
        for ep in ENDPOINTS:
            hits = [s.step for s in recs if ep in s.flags]
            r[f"first_{ep}"] = hits[0] if hits else 0
        runs.append(r)
        for s in recs:
            steps.append({"rg": rg, "row": i, "step": s.step, "n_tool_calls": s.n_tool_calls, "chars_in": s.chars_in,
                          "chars_out": s.chars_out, "ran_tests": s.ran_tests, "test_failed": s.test_failed,
                          "bash_error": s.bash_error})
    pd.DataFrame(runs).to_parquet(os.path.join(out_dir, f"runs_rg{rg:02d}.parquet"))
    pd.DataFrame(steps).to_parquet(os.path.join(out_dir, f"steps_rg{rg:02d}.parquet"))
    return rg, len(runs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    part = os.path.join(a.out_dir, "parts_openhands")
    os.makedirs(part, exist_ok=True)
    n_rg = pq.ParquetFile(a.parquet).num_row_groups
    with ProcessPoolExecutor(a.workers) as ex:
        for rg, n in ex.map(process_row_group, [(a.parquet, rg, part) for rg in range(n_rg)]):
            print(f"row group {rg}: {n} runs", flush=True)
    runs = pd.concat([pd.read_parquet(os.path.join(part, f"runs_rg{rg:02d}.parquet")) for rg in range(n_rg)])
    steps = pd.concat([pd.read_parquet(os.path.join(part, f"steps_rg{rg:02d}.parquet")) for rg in range(n_rg)])
    runs = runs.reset_index(drop=True)
    runs["run"] = range(len(runs))
    steps = steps.merge(runs[["rg", "row", "run"]], on=["rg", "row"]).drop(columns=["rg", "row"])
    runs.to_parquet(os.path.join(a.out_dir, "openhands_runs.parquet"))
    steps.to_parquet(os.path.join(a.out_dir, "openhands_steps.parquet"))
    print(runs.groupby(["split", "exit_cat"]).size())
    for ep in ENDPOINTS:
        print(ep, (runs[f"first_{ep}"] > 0).mean())


if __name__ == "__main__":
    main()
