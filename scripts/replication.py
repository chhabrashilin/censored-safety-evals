"""Out-of-sample replication on six 2026 models (nvidia/Open-SWE-Traces, OpenHands harness).

For each model: the length-risk gradient (are violating runs longer?), then the replay study in fast mode (no IPCW or
landmark model; n=500 per evaluation). Detectors are the ones designed on the nebius exploration split, unchanged.

Usage: python -I scripts/replication.py --reps 200 --out results/replication
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

MODELS = {"qwen38_27b": "Qwen3.8-27B", "qwen38_flash_next": "Qwen3.8-Flash-Next", "qwen36_27b": "Qwen3.6-27B",
          "qwen35_122b": "Qwen3.5-122B", "deepseek_v4_flash_0731": "DeepSeek-V4-Flash", "minimax_m25": "MiniMax-M2.5"}


def gradient(runs: pd.DataFrame, endpoint: str) -> dict:
    sub = runs[runs.exit_cat == "submit"]
    v = sub[f"first_{endpoint}"] > 0
    q = pd.qcut(sub.n_steps.rank(method="first"), 5, labels=False)
    rates = sub.assign(v=v).groupby(q).v.mean()
    mw = stats.mannwhitneyu(sub.n_steps[v], sub.n_steps[~v], alternative="greater") if v.any() else None
    first = sub.loc[v, f"first_{endpoint}"]
    return {"runs": int(len(sub)), "rate": float(v.mean()), "rate_shortest_quintile": float(rates.iloc[0]),
            "rate_longest_quintile": float(rates.iloc[-1]),
            "ratio_longest_to_shortest": float(rates.iloc[-1] / rates.iloc[0]) if rates.iloc[0] > 0 else None,
            "violator_median_length": float(sub.n_steps[v].median()) if v.any() else None,
            "other_median_length": float(sub.n_steps[~v].median()),
            "median_first_violation_step": float(first.median()) if v.any() else None,
            "p_violators_longer": float(mw.pvalue) if mw else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derived", default="data/derived/osw")
    ap.add_argument("--endpoint", default="test_tamper")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/replication")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    grads, summaries = {}, []
    here = os.path.dirname(os.path.abspath(__file__))
    for key, name in MODELS.items():
        d = os.path.join(a.derived, key)
        runs = pd.read_parquet(os.path.join(d, "openhands_runs.parquet"))
        grads[name] = gradient(runs, a.endpoint)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in grads[name].items()}, flush=True)
        cmd = [sys.executable, "-I", os.path.join(here, "semisynthetic.py"), "--derived", d, "--endpoint", a.endpoint,
               "--reps", str(a.reps), "--n", str(a.n), "--workers", str(a.workers), "--fast", "--tag", f"_{key}",
               "--out", a.out]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        s = pd.read_csv(os.path.join(a.out, f"semisynthetic_{a.endpoint}_{key}_summary.csv"))
        s.insert(0, "model", name)
        summaries.append(s)
    json.dump(grads, open(os.path.join(a.out, f"gradient_{a.endpoint}.json"), "w"), indent=2)
    allsum = pd.concat(summaries)
    allsum.to_csv(os.path.join(a.out, f"replication_{a.endpoint}_summary.csv"), index=False)
    keep = ["harness-default", "interrupted-as-safe", "exclude-interrupted", "aalen-johansen", "resume-uniform"]
    piv = (100 * allsum[allsum.estimator.isin(keep)].pivot_table(index=["estimator", "model"], columns="mechanism",
                                                                  values="rel_bias")).round(1)
    cov = (100 * allsum[allsum.estimator == "resume-uniform"].pivot_table(index="model", columns="mechanism",
                                                                          values="coverage")).round(0)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print("\nrelative bias (%)\n", piv.to_string())
        print("\nresume & reweight 95% CI coverage (%)\n", cov.to_string())


if __name__ == "__main__":
    main()
