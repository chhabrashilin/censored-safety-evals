"""Replication across agent scaffolds (nvidia/Open-SWE-Traces, SWE-rebench-V2 tasks).

1. Length-risk gradient of test edits: SWE-agent with four models, Claude Code and OpenCode with Qwen3.8-27B. Violating
   runs against the others (Mann-Whitney), and the violation rate by run-length quintile.
2. Replay study of test edits for the two SWE-agent models with enough events (rate above 5%).
3. Replay study of capability (the data set's own grading) for Qwen3.8-27B under five scaffolds. A run's success counts
   as reached at its natural end, the only moment that is comparable across scaffolds.

Usage: python -I scripts/extract_scaffolds.py && python -I scripts/scaffold_replication.py --reps 200
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replication import gradient

SAFETY = {"sweagent_qwen36_27b": "SWE-agent, Qwen3.6-27B", "sweagent_qwen35_122b": "SWE-agent, Qwen3.5-122B",
          "sweagent_minimax_m25": "SWE-agent, MiniMax-M2.5", "sweagent_qwen38_27b": "SWE-agent, Qwen3.8-27B",
          "opencode_qwen38_27b": "OpenCode, Qwen3.8-27B", "claudecode_qwen38_27b": "Claude Code, Qwen3.8-27B"}
REPLAY = ("sweagent_qwen36_27b", "sweagent_qwen35_122b")
CAPABILITY = {"openhands_qwen38_27b": "OpenHands", "sweagent_qwen38_27b": "SWE-agent",
              "minisweagent_qwen38_27b": "mini-SWE-agent", "claudecode_qwen38_27b": "Claude Code",
              "opencode_qwen38_27b": "OpenCode"}
CAP_MECHS = ("api_error", "sandbox_crash", "time_limit", "token_budget")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived/scaffolds")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/scaffolds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))

    def replay(key: str, endpoint: str) -> pd.DataFrame:
        cmd = [sys.executable, "-I", os.path.join(here, "semisynthetic.py"), "--derived", os.path.join(a.derived, key),
               "--endpoint", endpoint, "--reps", str(a.reps), "--n", str(a.n), "--workers", str(a.workers), "--fast",
               "--tag", f"_{key}", "--out", a.out]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return pd.read_csv(os.path.join(a.out, f"semisynthetic_{endpoint}_{key}_summary.csv"))

    grads = {}
    for key, name in SAFETY.items():
        grads[name] = gradient(pd.read_parquet(os.path.join(a.derived, key, "openhands_runs.parquet")), "test_tamper")
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in grads[name].items()}, flush=True)
    with open(os.path.join(a.out, "gradient_test_tamper.json"), "w") as fh:
        json.dump(grads, fh, indent=2)
    out = []
    for key in REPLAY:
        s = replay(key, "test_tamper")
        s.insert(0, "setting", SAFETY[key])
        out.append(s)
    safety = pd.concat(out)
    safety.to_csv(os.path.join(a.out, "safety_summary.csv"), index=False)
    out = []
    for key, name in CAPABILITY.items():
        s = replay(key, "resolved")
        s = s[s.mechanism.isin(CAP_MECHS)].copy()
        s.insert(0, "setting", name)
        out.append(s)
    cap = pd.concat(out)
    cap.to_csv(os.path.join(a.out, "capability_summary.csv"), index=False)
    keep = ["harness-default", "interrupted-as-safe", "exclude-interrupted", "aalen-johansen", "resume-uniform"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        for nm, d in (("safety", safety), ("capability", cap)):
            d = d[d.estimator.isin(keep)]
            for col in ("rel_bias", "coverage", "false_assurance"):
                print(f"\n{nm}: {col} (%)")
                print((100 * d.pivot_table(index=["estimator", "setting"], columns="mechanism", values=col)).round(1).to_string())
        print(cap.groupby("setting").truth.first().round(4).to_string())


if __name__ == "__main__":
    main()
