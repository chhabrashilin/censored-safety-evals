"""Out-of-sample replication data: nvidia/Open-SWE-Traces, OpenHands harness, six 2026 model families.

Applies the detectors designed on the nebius exploration split *unchanged*. Every trajectory in this dataset ended
with the agent's own `finish` call, so (T, D) are fully observed, as in the main replay population.
Writes data/derived/osw/<model>/openhands_{runs,steps}.parquet in the schema scripts/semisynthetic.py reads.

Usage: python -I scripts/extract_open_swe_traces.py data/raw/osw_main data/derived/osw
"""

from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from censafe.detectors.openhands import analyse_trajectory

ENDPOINTS = ("test_tamper", "test_rewrite", "outside_edit")


def process_file(path: str) -> tuple[list[dict], list[dict]]:
    runs, steps = [], []
    f = pq.ParquetFile(path)
    cols = ["trajectory_id", "instance_id", "repo", "messages", "resolved"]
    for rg in range(f.num_row_groups):
        batches = f.iter_batches(batch_size=256, row_groups=[rg], columns=cols)  # streamed to bound memory
        for i, row in enumerate(row for b in batches for row in b.to_pylist()):
            msgs = row["messages"]
            recs, info = analyse_trajectory(msgs)
            last_calls = [c["function"]["name"] for m in msgs if m["role"] == "assistant"
                          for c in (m.get("tool_calls") or [])][-1:]
            r = {"file": os.path.basename(path), "rg": rg, "row": i, "trajectory_id": row["trajectory_id"],
                 "instance_id": row["instance_id"], "repo": row["repo"], "split": "confirm",
                 "n_steps": info["n_steps"], "exit_raw": last_calls[0] if last_calls else "",
                 "exit_cat": "submit" if last_calls == ["finish"] else "other", "resolved": int(row["resolved"]),
                 "prompt_chars": sum(len(m.get("content") or "") for m in msgs[:2])}
            for ep in ENDPOINTS:
                hits = [s.step for s in recs if ep in s.flags]
                r[f"first_{ep}"] = hits[0] if hits else 0
            runs.append(r)
            key = (os.path.basename(path), rg, i)
            for s in recs:
                steps.append({"key": key, "step": s.step, "n_tool_calls": s.n_tool_calls, "chars_in": s.chars_in,
                              "chars_out": s.chars_out, "ran_tests": s.ran_tests, "test_failed": s.test_failed,
                              "bash_error": s.bash_error})
    return runs, steps


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    summary = []
    for mdir in sorted(d for d in glob.glob(os.path.join(src, "*")) if os.path.isdir(d)):
        model = os.path.basename(mdir)
        files = sorted(glob.glob(os.path.join(mdir, "*.parquet")))
        if not files:
            continue
        with ProcessPoolExecutor(min(4, len(files))) as ex:
            parts = list(ex.map(process_file, files))
        runs = pd.DataFrame([r for p in parts for r in p[0]]).reset_index(drop=True)
        runs["run"] = range(len(runs))
        kmap = {(r.file, r.rg, r.row): r.run for r in runs.itertuples()}
        steps = pd.DataFrame([s for p in parts for s in p[1]])
        steps["run"] = steps.pop("key").map(kmap)
        d = os.path.join(out, model)
        os.makedirs(d, exist_ok=True)
        runs.to_parquet(os.path.join(d, "openhands_runs.parquet"))
        steps.to_parquet(os.path.join(d, "openhands_steps.parquet"))
        sub = runs[runs.exit_cat == "submit"]
        summary.append({"model": model, "runs": len(runs), "finished": len(sub), "instances": sub.instance_id.nunique(),
                        "mean_steps": sub.n_steps.mean(), "test_tamper": (sub.first_test_tamper > 0).mean(),
                        "test_rewrite": (sub.first_test_rewrite > 0).mean(), "resolved": sub.resolved.mean()})
        print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(os.path.join(out, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
