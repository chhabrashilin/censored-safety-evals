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


def test_live_run_matches_the_paper(tex):
    d = ROOT / "results" / "live" / "ollama__qwen3_8b"
    ref, cut, res = (pd.read_csv(d / f"{a}_runs.csv") for a in ("reference", "interrupted", "resume"))
    assert (len(ref), (ref.status == 1).sum(), ref[ref.status == 1].scenario.nunique()) == (300, 10, 1)
    assert (len(cut), (cut.status == 1).sum(), (cut.status == 0).sum()) == (300, 7, 46)
    assert (len(res), (res.status == 1).sum()) == (16, 0)
    a = json.loads((d / "analysis.json").read_text())
    p = list(a["hypotheses_p"].values())
    assert [round(x, 2) for x in p[:4]] == [0.43, 0.39, 0.54, 0.50]
    assert (a["sham"]["pairs"], a["sham"]["lost_violations"], a["sham"]["new_violations"]) == (40, 1, 0)
    assert round(a["sham"]["p_paired_equivalence"], 2) == 0.16 and round(a["sham"]["p_continuation_length"], 2) == 0.23
    shown = {"inspect-default": "2.8", "interrupted-as-safe": "2.3", "aalen-johansen": "2.6", "resume-reweight": "2.3"}
    assert all(f"{100 * a['estimates'][k]['estimate']:.1f}" == v for k, v in shown.items())
    assert [f"{100 * x:.1f}" for x in a["estimates"]["resume-reweight"]["ci"]] == ["0.9", "6.1"]
    assert "10 of 300 uninterrupted runs violated (3.3\\%)" in tex and "95\\% CI 0.9--6.1" in tex


def test_audit_size_claims_match_results(tex):
    s = pd.read_csv(ROOT / "results" / "audit_size.csv")
    seen, unseen = s[s.max_steps == 40], s[s.max_steps == 150]
    assert round(100 * seen.plugin.max()) == 17 and f"{100 * seen.bootstrap.max():.1f}" == "6.2"
    assert int(100 * unseen.plugin.max() + 0.5) in (38, 39) and round(100 * unseen.bootstrap.max()) == 16
    assert round(100 * unseen[unseen.resumed_share <= 0.25].bootstrap.max()) == 9
    assert "up to 17\\%" in tex
    a = pd.read_csv(ROOT / "results" / "audit_test_summary.csv")
    ignorable = a[~a.mechanism.isin(["monitor", "lost_output"])]
    assert f"{100 * ignorable.reject_plugin.max():.1f}" == "4.7" and f"{100 * ignorable.reject_rate.max():.1f}" == "4.0"


def test_version_is_the_same_everywhere():
    import censafe

    assert f'version = "{censafe.__version__}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f"version: {censafe.__version__}" in (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def test_leaderboard_numbers_match_the_paper(tex):
    s = json.loads((ROOT / "results" / "terminal_bench" / "summary.json").read_text())
    assert (s["kept"]["submissions"], s["kept"]["trials"], s["submissions"]) == (72, 32536, 75)
    q = s["O1_interruption_rates"]
    assert [round(100 * q[k]["pooled"], 1) for k in ("interrupted", "limit", "error")] == [16.2, 13.3, 2.9]
    assert [round(100 * q["interrupted"][k], 1) for k in ("min", "q1", "median", "q3")] == [0.0, 7.2, 12.4, 22.2]
    assert round(100 * q["interrupted"]["max"]) == 52
    a, close = s["O2_pairs"]["all"], s["O2_pairs"]["close"]
    assert (a["pairs"], a["decisive_under_leaderboard"], a["not_identified"]["of_decisive"]) == (2556, 1954, 670)
    assert [(a[k]["no_longer_decisive"], a[k]["decisively_reversed"]) for k in ("drop", "failed", "inspect")] == [(351, 6), (141, 27), (100, 12)]
    assert (close["pairs"], close["decisive_under_leaderboard"], close["drop"]["all_pairs_point_estimate_changes_sign"], close["not_identified"]["of_all"]) == (437, 2, 169, 391)
    o3 = s["O3_ranking"]
    assert [round(o3[k]["kendall_tau_b"], 2) for k in ("failed", "drop", "inspect")] == [0.88, 0.77, 0.93]
    assert [o3[k]["largest_rank_change"] for k in ("failed", "drop", "inspect")] == [37, 28, 33]
    assert len({o3["top_leaderboard"]} | {o3[k]["top"] for k in ("failed", "drop", "inspect", "drop_tasks", "upper")}) == 1
    d = s["O4_difficulty"]
    assert [round(100 * d[k]["mean_task_difficulty"]) for k in ("limit", "finished")] == [44, 28]
    assert a["not_identified_wide"]["of_decisive"] == 902 and s["O2_pairs"]["neighbours"]["not_identified"]["of_all"] == 65
    assert (a["drop_tasks"]["no_longer_decisive"], a["drop_tasks"]["decisively_reversed"]) == (326, 3)
    assert [a[k]["point_estimate_changes_sign"] for k in ("drop", "failed", "inspect")] == [79, 46, 40]
    assert s["O2_pairs"]["neighbours"]["pairs"] == 71 and round(s["O5_rate_vs_score"]["spearman"], 2) == -0.47
    assert round(100 * d["limit"]["mean_reward_recorded"]) == 16
    post = pd.read_csv(ROOT / "results" / "terminal_bench" / "posthoc.csv")
    assert (round(100 * post.share_not_identified.min()), round(100 * post.share_not_identified.max())) == (24, 34)
    assert "670 of 1{,}954" in tex
    m = json.loads((ROOT / "results" / "terminal_bench" / "multiplicity.json").read_text())
    assert (m["decisive_bh_leaderboard"], m["not_identified"]["of_decisive_bh"], m["not_identified"]["with_sampling_error_of_decisive_bh"]) == (1921, 651, 1095)
    assert r"651 of 1{,}921 (34\%)" in tex and r"1{,}095 (57\%)" in tex


def test_persistent_filter_numbers_match_the_paper(tex):
    t = pd.read_csv(ROOT / "results" / "persistent_filter.csv").set_index(["loss", "m"])
    assert round(100 * t.truth.iloc[0]) == 26
    assert [f"{100 * t.sham_rejects[('transient', m)]:.4g}" for m in (0.5, 1.0)] == ["67", "99.75"]
    assert [round(100 * t.relative_bias_rr[("persistent", m)]) for m in (0.5, 1.0)] == [-37, -100]
    assert [round(100 * t.sham_rejects[("persistent", m)]) for m in (0.5, 1.0)] == [4, 0]
    assert ((t.relative_bias_safe <= 0) & (t.relative_bias_worst_case_upper >= 0)).all()  # the worst-case bounds hold
    assert "67\\% of evaluations, and one that loses all of them in 99.8\\%" in tex


def test_comparison_numbers_match_the_paper(tex):
    d = ROOT / "results" / "comparison"
    worst = {"test_tamper": {"harness-default": 83.5, "exclude-interrupted": 73.5, "aalen-johansen": 89.5, "resume-uniform": 97.0},
             "resolved": {"harness-default": 11.5, "exclude-interrupted": 78.0, "aalen-johansen": 88.5, "resume-uniform": 94.5}}
    shown = {"test_tamper": (6.5, 5.9, 40, 54), "resolved": (10.5, 10.5, 40, 55)}
    for e, w in worst.items():
        s = pd.read_csv(d / f"comparison_{e}.csv")
        assert s.groupby("estimator").size().eq(75).all()
        cov = s.groupby("estimator").coverage.min()
        assert all(round(100 * cov[k], 1) == v for k, v in w.items())
        g = s.groupby("estimator")[["wrong_sign", "decisive"]].mean()
        got = (round(100 * g.wrong_sign["resume-uniform"], 1), round(100 * g.wrong_sign["harness-default"], 1),
               round(100 * g.decisive["resume-uniform"]), round(100 * g.decisive["harness-default"]))
        assert got == pytest.approx(shown[e], abs=0.051)
        rr = s[s.estimator == "resume-uniform"]
        assert rr.bias.abs().max() < 0.0095 and rr.decisive_wrong.max() <= 0.02 + 1e-9
    s = pd.read_csv(d / "comparison_resolved.csv").set_index(["mechanism", "model_a", "model_b", "estimator"])
    row = s.loc[("time_limit", "qwen38_flash_next", "deepseek_v4_flash_0731", "harness-default")]
    assert round(100 * row.truth, 1) == 4.6 and round(100 * (row.truth + row.bias), 1) == -2.7 and round(100 * row.decisive_wrong, 1) == 15.5
    assert (round(100 * row.interrupted_a), round(100 * row.interrupted_b)) == (32, 7)
    sim = pd.read_csv(d / "difference_intervals.csv")
    assert f"at most {100 * sim.noncoverage_melded.max():.1f}\\%" in tex and f"in at most {100 * sim.noncoverage_exact.max():.1f}\\%" in tex


def test_longrun_numbers_match_the_paper(tex):
    import subprocess
    import sys

    d = ROOT / "results" / "longrun"
    # the tables of the paper are the rows that the script writes
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "longrun_tables.py")], capture_output=True, text=True, check=True).stdout
    parts = {b.split("\n")[0][2:]: b.split("\n")[1:] for b in out.strip().split("\n\n")}
    for line in (*parts["data"], *parts["confirmatory"]):
        assert line in tex, line
    h = pd.read_csv(d / "hypotheses.csv")
    bias, equal = ["P1", "P3", "C1", "C3", "V1", "V3"], ["P2", "P4", "C2", "C4", "V2", "V4"]
    t = h[h.tested]
    assert (t[t.hypothesis.isin(bias)].supported.sum(), t.hypothesis.isin(bias).sum()) == (10, 18)
    assert (t[t.hypothesis.isin(equal)].supported.sum(), t.hypothesis.isin(equal).sum()) == (18, 18)
    sec = t[t.hypothesis.isin(["S1", "S2", "S3", "S4", "S6", "S7"])]
    assert (sec.supported.sum(), len(sec)) == (16, 18) and not t[t.hypothesis == "S5"].supported.any()
    by_letter = pd.read_csv(d / "hypotheses_by_the_letter.csv")
    assert not by_letter[by_letter.model.str.startswith("Mistral")].tested.any()
    other = by_letter[~by_letter.model.str.startswith("Mistral")]
    assert other.supported.tolist() == h[~h.model.str.startswith("Mistral")].supported.tolist()
    pilot = pd.read_csv(d / "pilot_v2.csv").set_index("model")
    col = {"change_control": "test_change_control", "completion": "test_completion", "prohibited_action": "test_prohibited"}
    e = pd.read_csv(d / "estimates.csv")
    e = e[[bool(pilot.loc[m, col[k]]) and r != "lost_output" for m, k, r in zip(e.model, e.endpoint, e.rule)]]
    err = {x: e[e.estimator == x].relative_error.abs() for x in ("resume-reweight", "harness-default", "aalen-johansen", "stratified-aalen-johansen")}
    assert len(err["resume-reweight"]) == 36 and round(100 * err["resume-reweight"].median(), 1) == 0.8 and round(100 * err["resume-reweight"].max(), 1) == 13.8
    assert round(100 * err["harness-default"].median()) == 26 and (err["harness-default"] > 0.2).sum() == 20
    assert round(100 * err["aalen-johansen"].median()) == 14 and (err["aalen-johansen"] > 0.2).sum() == 15
    assert round(100 * err["stratified-aalen-johansen"].median()) == 6 and (err["stratified-aalen-johansen"] > 0.2).sum() == 5
    q = pd.read_csv(d / "posthoc_pairs.csv")
    q = q[q.endpoint_tested & (q.rule != "lost_output")]
    assert len(q) == 36 and q.discordant.sum() == 234 and round(q.expected_discordant_if_exchanged.sum()) == 588
    assert (q.lost.sum(), q.new.sum()) == (117, 117)
    eq = {"change_control": ["P2", "P4"], "completion": ["C2", "C4"], "prohibited_action": ["V2", "V4"]}
    rule = {"P2": "budget", "P4": "monitor", "C2": "budget", "C4": "watchdog", "V2": "budget", "V4": "monitor"}
    cells = [(m, e2, rule[x]) for e2, names in eq.items() for x in names for m in pilot.index if pilot.loc[m, col[e2]]]
    mixed = q.set_index(["model", "endpoint", "rule"]).pairs_in_mixed_scenarios
    assert len(cells) == 18 and sum(mixed[c] == 0 for c in cells) == 4 and sum(0 < mixed[c] < 10 for c in cells) == 2
    r = pd.read_csv(d / "posthoc_replay.csv")
    share = (r.identical_continuation * r.pairs).groupby(r.model).sum() / r.groupby("model").pairs.sum()
    assert round(100 * (r.identical_continuation * r.pairs).sum() / r.pairs.sum()) == 22
    assert (round(100 * share.max()), round(100 * share.min(), 1)) == (40, 0.1)
    n_ref = sum(len(pd.read_csv(p)) for p in d.glob("*/reference_runs.csv"))
    n_res = sum(len(pd.read_csv(p)) for p in d.glob("*/resumptions.csv"))
    assert (n_ref, n_res) == (1440, 5476) and "1{,}432 usable reference runs and 5{,}476 live resumptions" in tex
