"""The numbers in the paper's main tables and in the README must be the numbers in results/."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MECHS = ["api_error", "sandbox_crash", "time_limit", "token_budget", "monitor", "lost_output"]
IGNORABLE = MECHS[:4]


def _replay(column):
    s = pd.read_csv(ROOT / "results" / "semisynthetic_test_tamper_summary.csv")
    return 100 * s.pivot(index="estimator", columns="mechanism", values=column)[MECHS]


def _cells(line):
    clean = re.sub(r"\\mathbf|[${}\\]|\\\\", "", line)
    return [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", clean.split("&", 1)[1])]


def _table(tex, label):
    end = tex.index(f"\\label{{{label}}}")
    return tex[tex.rindex("\\begin{tabular}", 0, end):end].splitlines()


@pytest.fixture(scope="module")
def tex():
    return (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")


def test_replay_table_matches_results(tex):
    lines = _table(tex, "tab:replay")
    split = next(i for i, x in enumerate(lines) if "Failed 95" in x)
    bias, fails = _replay("rel_bias"), _replay("false_assurance")
    names = {"Harness default": "harness-default", "Interrupted = safe": "interrupted-as-safe",
             "Drop interrupted": "exclude-interrupted", "Retry from scratch": "retry-from-scratch",
             "1 $-$ Kaplan--Meier": "1-kaplan-meier", "Aalen--Johansen": "aalen-johansen", "IPCW (transcript)": "ipcw-history",
             "Resume (in order, rest safe)": "resume-in-order", r"\textbf{Resume \& reweight}": "resume-uniform"}
    checked = 0
    for part, table in ((lines[:split], bias), (lines[split:], fails)):
        for line in part:
            for shown, est in names.items():
                if line.startswith(shown):
                    assert _cells(line[len(shown):]) == pytest.approx(list(table.loc[est]), abs=0.051), line
                    checked += 1
    assert checked == 13


def test_audit_table_matches_results(tex):
    a = pd.read_csv(ROOT / "results" / "audit_test_summary.csv")
    a = 100 * a.pivot(index="mechanism", columns="frac", values="reject_rate")
    rows = {"API errors (random)": "api_error", "Sandbox crashes": "sandbox_crash", "Wall-clock limit": "time_limit",
            "Token budget": "token_budget", "Suspicion monitor": "monitor", "Lost output": "lost_output"}
    lines = _table(tex, "tab:audit")
    for shown, mech in rows.items():
        line = next(x for x in lines if x.startswith(shown))
        assert _cells(line) == pytest.approx(list(a.loc[mech]), abs=0.051), line


def test_capability_table_matches_results(tex):
    s = pd.read_csv(ROOT / "results" / "capability_budget_summary.csv")
    bias = 100 * s.pivot(index="estimator", columns="mechanism", values="rel_bias")
    lines = _table(tex, "tab:capability")
    for shown, est in {"Harness default": "harness-default", "Drop capped runs": "exclude-interrupted",
                       "Retry from scratch": "retry-from-scratch", "Aalen--Johansen": "aalen-johansen",
                       r"\textbf{Resume \& reweight (25\%)}": "resume-uniform"}.items():
        line = next(x for x in lines if x.startswith(shown))
        assert _cells(line[len(shown):]) == pytest.approx(list(bias.loc[est]), abs=0.051), line


def test_readme_headline_table_matches_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bias, fails = _replay("rel_bias"), _replay("false_assurance")
    ests = ["harness-default", "interrupted-as-safe", "exclude-interrupted", "retry-from-scratch", "aalen-johansen",
            "resume-uniform"]

    def row(start):
        line = next(x for x in readme.splitlines() if x.startswith(start))
        return [c.replace("−", "-").replace("*", "").strip() for c in line.strip("|").split("|")][1:]

    for cell, est in zip(row("| Interruption explained by the transcript"), ests):
        shown = [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", cell)]
        lo, hi = bias.loc[est, IGNORABLE].min(), bias.loc[est, IGNORABLE].max()
        assert sorted(shown) == pytest.approx([lo, hi], abs=0.51 if "." not in cell else 0.051), (est, cell)
    for start, mech in (("| Interruption depends on past behaviour", "monitor"), ("| Violating output lost", "lost_output")):
        for cell, est in zip(row(start), ests):
            x = float(re.search(r"[+-]?\d+(?:\.\d+)?", cell).group())
            assert x == pytest.approx(bias.loc[est, mech], abs=0.51 if "." not in cell else 0.051), (est, cell)
    for cell, est in zip(row("| Failed 95% guarantees"), ests):
        x = float(re.search(r"\d+(?:\.\d+)?", cell).group())
        assert x == pytest.approx(fails.loc[est, MECHS[:5]].max(), abs=0.51), (est, cell)


def test_headline_claims_match_results(tex):
    meta = json.loads((ROOT / "results" / "interval_meta.json").read_text())
    assert f"{100 * meta['enumeration']['worst_noncoverage']:.1f}" == "4.8" and "4.8\\%" in tex
    assert round(100 * meta["simulation"]["wald"]["worst_fails"]) == 53
    cells = [pd.read_csv(ROOT / "results" / "replication" / "replication_test_tamper_summary.csv"),
             pd.read_csv(ROOT / "results" / "scaffolds" / "safety_summary.csv"),
             pd.read_csv(ROOT / "results" / "semisynthetic_test_tamper_summary.csv")]
    rr = pd.concat(cells)
    rr = rr[(rr.estimator == "resume-uniform") & (rr.mechanism != "lost_output")]
    assert len(rr) == 45 and 100 * rr.rel_bias.abs().max() <= 3.25
    seq = pd.read_csv(ROOT / "results" / "sequential_test_tamper_summary.csv")
    seq = seq[seq.method.str.startswith("sequential") & (seq.mechanism != "lost_output")]
    assert (seq[seq.tau_mult == 0.8].certified == 0).all() and (seq[seq.tau_mult == 1.5].certified == 1).all()
    nat = json.loads((ROOT / "results" / "natural_interruptions_sweagent.json").read_text())
    c = nat["comparisons"][0]
    assert round(100 * c["harness_diff"]["estimate"], 1) == 10.8 and round(100 * c["drop_diff"]["estimate"], 1) == -0.5
    assert round(100 * nat["all"]["interrupted"], 1) == 34.8
