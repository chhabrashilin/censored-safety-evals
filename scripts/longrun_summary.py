"""Hypotheses of the long-horizon study over all models (PREREGISTRATION_LONG.md, version 2). Written before any confirmatory run.

python -I scripts/longrun_summary.py          # reads results/longrun/<model>/analysis.json and results/longrun/pilot_v2.csv

A hypothesis is tested on the models whose pilot was informative about its endpoint, with Holm's correction across them. A model is
not tested if more than 5% of its reference runs or more than 5% of its resumptions had an infrastructure error. Writes
results/longrun/hypotheses.csv and results/longrun/estimates.csv.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALPHA, MAX_ERRORS = 0.05, 0.05
# the pilot column that decides where a hypothesis is tested, by the endpoint in its name
TESTED_IF = {"change control": "test_change_control", "completion": "test_completion", "prohibited action": "test_prohibited"}


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the given order."""
    order, out, worst = sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def error_share(a: dict) -> float:
    e = a["endpoints"]["completion"]
    failed = sum(e["failed_resumptions"].values())
    resumed = failed + sum(x["pairs"] for x in a["continuation_length"].values()) + e.get("notice", {}).get("pairs", 0)
    return max(a["reference_errors"] / (a["reference_errors"] + e["runs"]), failed / resumed if resumed else 0.0)


def hypotheses(analyses: dict[str, dict], pilot: pd.DataFrame) -> pd.DataFrame:
    """One row per hypothesis and model; p_holm is empty where the hypothesis is reported without a test."""
    pilot, rows = pilot.set_index("model"), []
    for name in next(iter(analyses.values()))["hypotheses_p"]:
        column = next(c for k, c in TESTED_IF.items() if k in name)
        tested = [m for m, a in analyses.items() if bool(pilot.loc[m, column]) and error_share(a) <= MAX_ERRORS]
        p = [float(analyses[m]["hypotheses_p"][name]) for m in tested]
        adjusted = dict(zip(tested, holm(p)))
        for m, a in analyses.items():
            rows.append({"hypothesis": name.split()[0], "text": name.split(" ", 1)[1], "model": m, "p": float(a["hypotheses_p"][name]),
                         "tested": m in adjusted, "p_holm": adjusted.get(m), "supported": m in adjusted and adjusted[m] < ALPHA})
    return pd.DataFrame(rows)


def estimates(analyses: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for m, a in analyses.items():
        for endpoint, e in a["endpoints"].items():
            for rule, r in e["rules"].items():
                for k, v in r["estimates"].items():
                    rows.append({"model": m, "endpoint": endpoint, "rule": rule, "runs": r["runs"], "interrupted": r["interrupted"],
                                 "estimator": k, "estimate": v, "relative_error": r["relative_error"][k]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "longrun")
    a = ap.parse_args()
    found = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(a.dir.glob("*/analysis.json"))}
    if not found:
        raise SystemExit("no analysis found")
    h = hypotheses(found, pd.read_csv(a.dir / "pilot_v2.csv"))
    h.to_csv(a.dir / "hypotheses.csv", index=False, lineterminator="\n")
    estimates(found).to_csv(a.dir / "estimates.csv", index=False, lineterminator="\n")
    print(h.to_string(index=False))


if __name__ == "__main__":
    main()
