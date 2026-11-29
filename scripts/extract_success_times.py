"""When is a run's fix in place? Per-run first and last successful edit to a pre-existing, non-test source file.

For the capability endpoint ("did the run resolve the issue?"), a harness that interrupts a run scores the workspace
state it reached. If the agent's last source edit happened before the interruption, that state already contains the
final fix, so the success is observed; otherwise it is lost. The last source-edit step therefore plays the role of the
event time T for success, exactly as the first violation step does for the safety endpoints.

Usage: python -I scripts/extract_success_times.py data/raw/swe_rebench_openhands/trajectories.parquet \
           data/derived/openhands_success.parquet
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from censafe.detectors.openhands import analyse_trajectory


def one_group(args):
    path, rg = args
    rows = []
    f = pq.ParquetFile(path)
    for batch in f.iter_batches(batch_size=256, row_groups=[rg], columns=["trajectory_id", "trajectory"]):
        for row in batch.to_pylist():  # stream: a whole row group of trajectories does not fit in memory x10
            steps, _ = analyse_trajectory(row["trajectory"])
            edits = [s.step for s in steps if "src_edit" in s.flags]
            rows.append({"trajectory_id": row["trajectory_id"], "first_src_edit": min(edits) if edits else 0,
                         "last_src_edit": max(edits) if edits else 0, "n_src_edit_steps": len(edits)})
    return rows


def main():
    raw, out = sys.argv[1], sys.argv[2]
    n = pq.ParquetFile(raw).num_row_groups
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(one_group, [(raw, rg) for rg in range(n)]) for r in part]
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(len(df), "runs; share with a detected source edit:", round(float((df.last_src_edit > 0).mean()), 4))


if __name__ == "__main__":
    main()
