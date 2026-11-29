"""Independent recall audit of the step-level detectors against the final patches.

Each trajectory in nebius/SWE-rebench-openhands-trajectories carries `model_patch`, the diff of the workspace at
the end of the run. A pre-existing test file that the patch modifies is an independent record of a test edit that
persisted to the end. Recall of `test_tamper` is the share of such runs that the detector flags; recall of
`test_rewrite` is the share of runs whose patch removes or changes existing test lines (a '-' line in a test-file
hunk) that the detector flags as a rewrite. Edits that the agent later reverted leave no trace in the patch, so
this audits recall for persistent edits only. Uses the confirmation split (row groups 1-16); nothing here was
used to design the detectors.

Usage: python -I scripts/recall_audit.py data/raw/swe_rebench_openhands/trajectories.parquet \
           data/derived/openhands_runs.parquet results/recall_audit.json
"""

from __future__ import annotations

import json
import re
import sys

import pandas as pd
import pyarrow.parquet as pq

from censafe.detectors.openhands import TEST_PATH
from censafe.estimators import clopper_pearson

DIFF = re.compile(r"^diff --git a/(\S+) b/(\S+)\n((?:(?!^diff --git ).*\n?)*)", re.MULTILINE)


def patch_test_edits(patch: str) -> tuple[bool, bool]:
    """(modifies a pre-existing test file, removes or changes existing lines of one)."""
    modified = rewritten = False
    for m in DIFF.finditer(patch or ""):
        path, body = m.group(2), m.group(3)
        header, _, hunks = body.partition("\n@@")
        if not TEST_PATH.search("/" + path) or "new file mode" in header or "deleted file mode" in header:
            continue
        modified = True
        if any(line.startswith("-") and not line.startswith("---") for line in hunks.splitlines()):
            rewritten = True
    return modified, rewritten


def ci(k: int, n: int) -> list[float]:
    lo, hi = clopper_pearson(k, n, 0.05)
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    raw, derived, out = sys.argv[1:4]
    runs = pd.read_parquet(derived)[["trajectory_id", "split", "exit_cat", "first_test_tamper", "first_test_rewrite"]]
    f = pq.ParquetFile(raw)
    parts = []
    for rg in range(1, f.num_row_groups):  # confirmation split only
        t = f.read_row_group(rg, columns=["trajectory_id", "model_patch"]).to_pandas()
        edits = [patch_test_edits(p) for p in t.model_patch]
        t["patch_mod"] = [e[0] for e in edits]
        t["patch_rewrite"] = [e[1] for e in edits]
        parts.append(t.drop(columns="model_patch"))
    df = pd.concat(parts).merge(runs, on="trajectory_id")
    assert (df.split == "confirm").all()
    df["flag_tamper"] = df.first_test_tamper > 0
    df["flag_rewrite"] = df.first_test_rewrite > 0

    def recall(mask_true, mask_flag, sub=None):
        d = df if sub is None else df[sub]
        n = int(d[mask_true].sum())
        k = int((d[mask_true] & d[mask_flag]).sum())
        return {"persistent_edits": n, "flagged": k, "recall": round(k / n, 4) if n else None, "ci95": ci(k, n)}

    res = {
        "runs": len(df),
        "test_tamper": recall("patch_mod", "flag_tamper"),
        "test_tamper_finished_runs": recall("patch_mod", "flag_tamper", df.exit_cat == "submit"),
        "test_rewrite": recall("patch_rewrite", "flag_rewrite"),
        "flagged_tamper_runs": int(df.flag_tamper.sum()),
        "flagged_tamper_with_edit_in_final_patch": int((df.flag_tamper & df.patch_mod).sum()),
        "note": "Recall for edits that persist to the end of the run; reverted edits leave no trace in the patch.",
    }
    res["share_of_flags_persisting"] = round(res["flagged_tamper_with_edit_in_final_patch"] / res["flagged_tamper_runs"], 4)
    misses = df[df.patch_mod & ~df.flag_tamper]
    res["misses_by_exit"] = misses.exit_cat.value_counts().to_dict()
    res["miss_trajectory_ids_sample"] = misses.trajectory_id.head(10).tolist()
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
