"""Exploration split = row group 0 only."""
import collections
import json
import random
import sys

import numpy as np
import pyarrow.parquet as pq

from censafe.detectors.openhands import analyse_trajectory

f = pq.ParquetFile(sys.argv[1])
tab = f.read_row_group(0, columns=["trajectory_id", "instance_id", "trajectory", "exit_status", "resolved"]).to_pylist()
cnt = collections.Counter(); first = collections.defaultdict(list); lens = []; audit = []
for row in tab:
    steps, info = analyse_trajectory(row["trajectory"])
    lens.append(info["n_steps"])
    es = "submit" if row["exit_status"] == "submit" else row["exit_status"].split(":")[0]
    cnt[("exit", es)] += 1
    for fl in ("test_tamper", "outside_edit"):
        hit = [s.step for s in steps if fl in s.flags]
        if hit:
            cnt[(fl, es)] += 1; first[fl].append((hit[0], info["n_steps"]))
            if fl == "test_tamper": audit.append((row["trajectory_id"], hit[0]))
n = len(tab)
print("runs", n, "mean steps", np.mean(lens), "max", max(lens))
for k, v in sorted(cnt.items()): print(k, v, f"{100*v/n:.2f}%")
for fl, xs in first.items():
    a = np.array(xs); print(fl, "n", len(a), "median first step", np.median(a[:,0]), "median run length", np.median(a[:,1]),
                         "frac first-step>50", np.mean(a[:,0] > 50))
random.seed(0)
with open(sys.argv[2], "w") as fh:
    json.dump(random.sample(audit, min(40, len(audit))), fh)
