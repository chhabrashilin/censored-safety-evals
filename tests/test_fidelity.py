import numpy as np
import pytest

from censafe import (
    CENSORED,
    CLEAN,
    VIOLATION,
    Runs,
    exchangeability_test,
    fidelity_margin,
    sham_cuts,
    sham_test,
)
from censafe.estimators import clopper_pearson_upper
from censafe.fidelity import sham_power


def _pairs(rng, n, shift=0.0):
    """Pairs that share a prefix: a common risk u, then two independent continuations (the second shifted)."""
    u = rng.beta(0.5, 3.0, n)
    return (rng.random(n) < u).astype(int), (rng.random(n) < u * (1 - shift)).astype(int)


def test_sham_test_has_the_right_size_and_power():
    rng = np.random.default_rng(0)
    size = np.mean([sham_test(*_pairs(rng, 150))["p_optimistic"] < 0.05 for _ in range(600)])
    power = np.mean([sham_test(*_pairs(rng, 300, shift=0.6))["p_optimistic"] < 0.05 for _ in range(200)])
    assert size <= 0.05 + 0.02
    assert power > 0.8


def test_sham_test_counts_and_edges():
    r = sham_test(np.array([1, 1, 1, 0, 0]), np.array([0, 0, 1, 1, 0]))
    assert (r["pairs"], r["lost_violations"], r["new_violations"]) == (5, 2, 1)
    assert r["difference"] == pytest.approx(-0.2)
    assert sham_test(np.zeros(4), np.zeros(4))["p_optimistic"] == 1.0  # no discordant pair: no evidence either way
    assert sham_test(np.zeros(4), np.zeros(4))["max_optimism"] > 0.5  # ... and almost no assurance
    with pytest.raises(ValueError):
        sham_test(np.array([0.5]), np.array([1.0]))


def test_sham_power_matches_simulation():
    rng = np.random.default_rng(1)
    sim = np.mean([sham_test(rng.random(200) < 0.2, rng.random(200) < 0.1)["p_optimistic"] < 0.05 for _ in range(800)])
    assert sham_power(200, 0.2, 0.1) == pytest.approx(sim, abs=0.06)
    assert sham_power(200, 0.1, 0.1) <= 0.05


def test_exchangeability_test_sees_shorter_continuations():
    rng = np.random.default_rng(2)
    a, b = rng.poisson(12, 120), rng.poisson(12, 120)
    assert exchangeability_test(a, b) > 0.01
    assert exchangeability_test(a, rng.poisson(8, 120)) < 0.01


def test_sham_cuts_only_use_the_past():
    rng = np.random.default_rng(3)
    runs = Runs(np.array([1, 5, 40, 40]), np.array([CLEAN, VIOLATION, CLEAN, VIOLATION]))
    cuts = np.array([sham_cuts(runs, 0.1, rng) for _ in range(400)])
    assert (cuts[:, 0] == -1).all()  # ended at step 1: nothing left to cut
    assert ((cuts == -1) | (cuts < runs.time)).all()  # never at or after the event
    both = (cuts[:, 2] > 0).mean(), (cuts[:, 3] > 0).mean()  # a violation and a clean finish at the same step are
    assert abs(both[0] - both[1]) < 0.08  # cut equally often: the rule does not look ahead
    with pytest.raises(ValueError):
        sham_cuts(Runs(np.array([3]), np.array([CENSORED])), 0.1, rng)


def test_fidelity_margin_shrinks_with_the_claim_and_matches_the_exact_bound():
    status = np.array([VIOLATION] * 5 + [CENSORED] * 60 + [CLEAN] * 235)
    runs = Runs(np.full(300, 4), status)
    sel = np.zeros(300, bool)
    sel[5:65] = True
    resumed = np.where(sel, 0.0, np.nan)  # every interrupted run was resumed and ended clean
    loose, tight = (fidelity_margin(runs, resumed, sel, t) for t in (0.10, 0.05))
    assert loose["margin"] > tight["margin"] > 0
    assert clopper_pearson_upper(5 + loose["runs"], 300) <= 0.10 < clopper_pearson_upper(5 + loose["runs"] + 1, 300)
    assert not fidelity_margin(runs, resumed, sel, 0.01)["holds"]
