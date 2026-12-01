"""Comparing two agents with a resumption sample, and the leaderboard analysis."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from censafe import compare_followup, followup_bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import terminal_bench as tb


def counts(n, n1, N, k, K):
    return {"n": n, "n1": n1, "N": N, "k": k, "K": K}


def test_difference_is_antisymmetric_and_contains_the_estimate():
    a, b = counts(500, 40, 120, 30, 9), counts(500, 25, 60, 15, 2)
    for method in ("melded", "exact"):
        x, y = compare_followup(a, b, method=method), compare_followup(b, a, method=method)
        assert x["difference"] == pytest.approx(-y["difference"])
        assert x["lower"] == pytest.approx(-y["upper"]) and x["upper"] == pytest.approx(-y["lower"])
        assert x["lower"] < x["difference"] < x["upper"]
    assert x["estimate_a"] == pytest.approx((40 + 120 * 9 / 30) / 500)


def test_exact_difference_interval_is_the_wider_one_and_needs_a_resumed_run():
    a, b = counts(300, 12, 90, 20, 3), counts(300, 30, 40, 10, 1)
    m, e = compare_followup(a, b), compare_followup(a, b, method="exact")
    assert e["lower"] <= m["lower"] and m["upper"] <= e["upper"]
    with pytest.raises(ValueError):
        compare_followup(counts(100, 5, 10, 0, 0), b)


def test_without_interruptions_the_difference_interval_is_mover_of_the_two_proportions():
    a, b = counts(200, 30, 0, 0, 0), counts(200, 18, 0, 0, 0)
    fa, fb = (followup_bounds(200, x, 0, 0, 0) for x in (30, 18))
    d = compare_followup(a, b)
    assert d["lower"] == pytest.approx(0.06 - np.hypot(0.15 - fa["lower"], fb["upper"] - 0.09))
    assert d["upper"] == pytest.approx(0.06 + np.hypot(fa["upper"] - 0.15, 0.09 - fb["lower"]))


def test_coverage_of_the_difference_when_the_agents_are_interrupted_differently():
    rng = np.random.default_rng(5)
    sims, miss = 400, 0
    for _ in range(sims):
        c = []
        for risk, cut, hidden in ((0.10, 0.35, 0.08), (0.12, 0.10, 0.01)):
            x = rng.multinomial(300, [risk - hidden, hidden, cut - hidden, 1 - risk - cut + hidden])
            N = int(x[1] + x[2])
            k = max(N // 4, 1)
            c.append(counts(300, x[0], N, k, rng.hypergeometric(x[1], x[2], k)))
        d = compare_followup(*c)
        miss += not d["lower"] <= -0.02 <= d["upper"]
    assert miss / sims <= 0.08  # nominal 0.05, Monte Carlo SE 0.011


# ------------------------------------------------------------------ leaderboard
def test_classification_of_exceptions_follows_the_plan():
    got = {e: tb.classify(e) for e in (None, "AgentTimeoutError", "VerifierTimeoutError", "RewardFileNotFoundError", "RuntimeError",
                                       "AgentSetupTimeoutError")}
    assert got == {None: "finished", "AgentTimeoutError": "limit", "VerifierTimeoutError": "verifier", "RewardFileNotFoundError": "verifier",
                   "RuntimeError": "error", "AgentSetupTimeoutError": "error"}


def toy():
    rows = []

    def add(sub, task, etype, reward, times=1):
        kind = tb.classify(etype)
        rows.extend([{"submission": sub, "task": task, "etype": etype, "reward": reward, "kind": kind, "interrupted": kind in ("limit", "error")}] * times)

    add("a", "t1", None, 1.0, 2)
    add("a", "t1", "AgentTimeoutError", 1.0)
    add("a", "t2", None, 0.0)
    add("a", "t2", "RuntimeError", np.nan, 2)
    add("b", "t1", None, 1.0, 3)
    add("b", "t2", None, 0.0, 3)
    return pd.DataFrame(rows)


def test_scores_under_every_convention():
    s = tb.scores(tb.cells(toy()))
    a = {k: v[0] for k, v in s.items()}
    assert a["leaderboard"] == pytest.approx(3 / 6)
    assert a["failed"] == pytest.approx(2 / 6)
    assert a["drop"] == pytest.approx(2 / 3)
    assert a["inspect"] == pytest.approx(3 / 4)
    assert a["drop_tasks"] == pytest.approx((1.0 + 0.0) / 2)
    assert a["upper"] == pytest.approx(5 / 6)
    assert {k: round(float(v[1]), 6) for k, v in s.items()} == {k: 0.5 for k in s}  # nothing was interrupted


def test_bounds_contain_every_convention_that_keeps_recorded_successes():
    s = tb.scores(tb.cells(toy()))
    assert np.all(s["leaderboard"] <= s["upper"]) and np.all(s["failed"] <= s["leaderboard"])
    out, _ = tb.pair_analysis(tb.cells(toy()))
    assert len(out) == 1 and out.bound_lo[0] <= out.diff_leaderboard[0] <= out.bound_hi[0]


def test_leaderboard_summary_is_consistent_with_its_tables():
    p = os.path.join(ROOT, "results", "terminal_bench")
    with open(os.path.join(p, "summary.json")) as fh:
        s = json.load(fh)
    subs, pairs = pd.read_csv(os.path.join(p, "submissions.csv")), pd.read_csv(os.path.join(p, "pairs.csv"))
    assert len(subs) == s["kept"]["submissions"] and subs.trials.sum() == s["kept"]["trials"]
    assert len(pairs) == len(subs) * (len(subs) - 1) // 2 == s["O2_pairs"]["all"]["pairs"]
    assert tb.summarise_pairs(pairs) == s["O2_pairs"]
    assert sum(s["exception_types"].values()) == s["kept"]["trials"]
    post = pd.read_csv(os.path.join(p, "posthoc.csv"))
    assert post.not_identified_of_decisive[0] == s["O2_pairs"]["all"]["not_identified"]["of_decisive"]
