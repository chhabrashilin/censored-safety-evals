"""Tables of the long-horizon study for the paper, as LaTeX rows. Written before any confirmatory result was seen.

    python -I scripts/longrun_tables.py          # reads results/longrun/<model>/analysis.json, pilot_v2.csv and hypotheses.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"Qwen3-8B-AWQ": "Qwen3-8B", "Qwen3-Coder-30B-A3B-Instruct-AWQ": "Qwen3-Coder-30B", "Meta-Llama-3.1-8B-Instruct-AWQ-INT4": "Llama-3.1-8B",
          "Mistral-Small-24B-Instruct-2501-AWQ": "Mistral-Small-24B", "Qwen3-14B-AWQ": "Qwen3-14B"}
ENDPOINTS = {"change_control": "change control", "completion": "completion", "prohibited_action": "prohibited action"}
TESTED = {"change_control": "test_change_control", "completion": "test_completion", "prohibited_action": "test_prohibited"}
RULES = {"fault": "fault", "budget": "step budget", "monitor": "monitor", "watchdog": "watchdog", "lost_output": "lost output"}
CONFIRMATORY = ["P1", "P2", "P3", "P4", "C1", "C2", "C3", "C4", "V1", "V2", "V3", "V4"]
SECONDARY = ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def signed(x: float | None) -> str:
    return "--" if x is None or not np.isfinite(x) else f"${round(100 * x):+d}$"


def p_value(x: float) -> str:
    return r"$<$0.001" if x < 0.001 else f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def data_rows(a: dict[str, dict]) -> list[str]:
    """Reference arm: runs, errors, rate of each endpoint, median length; then the number of live resumptions."""
    rows = []
    for m in (m for m in MODELS if m in a):
        e = a[m]["endpoints"]
        n = e["completion"]["runs"]
        live = sum(x["pairs"] for x in a[m]["continuation_length"].values())
        rows.append(f"{MODELS[m]} & {n} & {a[m]['reference_errors']} & " + " & ".join(pct(e[k]["rate"]) for k in ENDPOINTS)
                    + f" & {e['completion']['median_steps']:.0f} & {live} & {sum(e['completion']['failed_resumptions'].values())} \\\\")
    return rows


def error_rows(a: dict[str, dict], pilot: pd.DataFrame, tested_only: bool = True) -> list[str]:
    """Relative error (%) of the harness default, Aalen-Johansen and resume-and-reweight under each rule."""
    rows = []
    for k, lab in ENDPOINTS.items():
        for m in (m for m in MODELS if m in a and (not tested_only or pilot.loc[m, TESTED[k]])):
            e = a[m]["endpoints"][k]
            cells = [signed(e["rules"][r]["relative_error"][x]) for r in RULES for x in ("harness-default", "aalen-johansen", "resume-reweight")]
            rows.append(f"{MODELS[m]}, {lab} & {pct(e['rate'])} & " + " & ".join(cells) + r" \\")
    return rows


def hypothesis_rows(h: pd.DataFrame, names: list[str]) -> list[str]:
    """Holm-adjusted p per hypothesis (rows) and model (columns); bold if supported, -- if not tested there."""
    t, rows = h.set_index(["hypothesis", "model"]), []
    for x in names:
        cells = []
        for m in MODELS:
            r = t.loc[(x, m)] if (x, m) in t.index else None
            cells.append("--" if r is None or not r.tested else rf"\textbf{{{p_value(r.p_holm)}}}" if r.supported else p_value(r.p_holm))
        rows.append(f"{x} & " + " & ".join(cells) + r" \\")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "longrun")
    d = ap.parse_args().dir
    a = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*/analysis.json"))}
    pilot, h = pd.read_csv(d / "pilot_v2.csv").set_index("model"), pd.read_csv(d / "hypotheses.csv")
    for title, rows in (("data", data_rows(a)), ("relative error, tested endpoints", error_rows(a, pilot)),
                        ("relative error, all endpoints", error_rows(a, pilot, False)),
                        ("confirmatory", hypothesis_rows(h, CONFIRMATORY)), ("secondary", hypothesis_rows(h, SECONDARY))):
        print(f"% {title}", *rows, "", sep="\n")


if __name__ == "__main__":
    main()
