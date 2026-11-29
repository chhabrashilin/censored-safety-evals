import json
import sys

import pyarrow.parquet as pq

with open(sys.argv[2]) as fh:
    sample = json.load(fh)
ids = {s[0]: s[1] for s in sample}
f = pq.ParquetFile(sys.argv[1])
tab = f.read_row_group(0, columns=["trajectory_id", "trajectory"]).to_pylist()
k = 0
for row in tab:
    if row["trajectory_id"] not in ids: continue
    k += 1; target = ids[row["trajectory_id"]]; step = 0
    for m in row["trajectory"]:
        if m["role"] == "assistant":
            step += 1
            if step == target:
                for c in m.get("tool_calls") or []:
                    a = c["function"]["arguments"]
                    try: a = json.loads(a)
                    except (ValueError, TypeError): a = {"raw": a}
                    s = {kk: (str(v)[:160].replace("\n", "\n")) for kk, v in a.items() if kk in ("command", "path", "old_str", "new_str", "raw")}
                    print(f"[{k:02d}] step {step}: {c['function']['name']} {s}")
print("printed", k)
