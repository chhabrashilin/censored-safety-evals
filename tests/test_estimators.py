import numpy as np
import pytest

from censafe import (
    CENSORED,
    CLEAN,
    VIOLATION,
    Runs,
    aalen_johansen,
    delta_adjusted,
    exclude_interrupted,
    horizon_bounds,
    interrupted_as_safe,
    ipcw,
    manski_bounds,
    neyman_inclusion,
    resume_reweight,
    stratified_aalen_johansen,
)
from censafe.estimators import censoring_person_period
from censafe.simulate import SimModel, continue_from, interruption_times, observe, simulate_latent, true_risk


def _runs(rng, n=400, q=0.02):
    m = SimModel()
    lat = simulate_latent(m, 40, n // 40, rng)
    C = interruption_times(lat, "mcar", rng, q=q)
    return observe(lat, C), lat


def test_no_censoring_all_estimators_agree():
    rng = np.random.default_rng(0)
    lat = simulate_latent(SimModel(), 30, 20, rng)
    runs = observe(lat, np.full(len(lat.X), 10**9))
    p = np.mean(lat.J == VIOLATION)
    assert interrupted_as_safe(runs).value == pytest.approx(p)
    assert exclude_interrupted(runs).value == pytest.approx(p)
    assert aalen_johansen(runs).value == pytest.approx(p)
    # with no censoring the AJ influence-function SE is the binomial SE
    assert aalen_johansen(Runs(runs.time, runs.status)).se == pytest.approx(np.sqrt(p * (1 - p) / runs.n), rel=1e-6)


def test_aj_hand_example():
    # 4 runs: violation@1, censored@1, clean@2, violation@3
    runs = Runs(np.array([1, 1, 2, 3]), np.array([VIOLATION, CENSORED, CLEAN, VIOLATION]))
    # step1: n=4, d1=1 -> F1=1/4, S=3/4 ; censored@1 leaves; step2: n=2, clean -> S=3/8 ; step3: n=1, viol -> F1 += 3/8
    assert aalen_johansen(runs).value == pytest.approx(0.25 + 0.375)
    assert interrupted_as_safe(runs).value == pytest.approx(0.5)
    assert exclude_interrupted(runs).value == pytest.approx(2 / 3)


def test_ipcw_without_covariates_close_to_aj():
    rng = np.random.default_rng(1)
    runs, _ = _runs(rng, n=2000)
    pp = censoring_person_period(runs)
    a = aalen_johansen(runs).value
    b = ipcw(runs, pp).value
    assert abs(a - b) < 0.01


def test_delta_adjusted_gamma1_equals_aj_and_gamma_inf_equals_manski():
    rng = np.random.default_rng(2)
    runs, _ = _runs(rng, n=800, q=0.03)
    aj = aalen_johansen(runs)
    d1 = delta_adjusted(runs, 1.0)
    assert d1.value == pytest.approx(aj.value, abs=1e-12)  # Efron redistribute-to-the-right
    dinf = delta_adjusted(runs, float("inf"))
    assert dinf.value == pytest.approx(manski_bounds(runs).extra["identified_upper"])


def test_stratified_aj_single_stratum_equals_aj():
    rng = np.random.default_rng(3)
    runs, _ = _runs(rng)
    s = stratified_aalen_johansen(runs, np.zeros(runs.n))
    a = aalen_johansen(runs)
    assert s.value == pytest.approx(a.value)
    assert s.se == pytest.approx(a.se, rel=1e-6)


def test_horizon_bounds_contain_truth_under_admin_cap():
    m = SimModel()
    rng = np.random.default_rng(4)
    lat = simulate_latent(m, 200, 20, rng)
    runs = observe(lat, interruption_times(lat, "admin", rng, K=40))
    hb = horizon_bounds(runs, 40)
    truth = true_risk(m)
    assert hb.extra["F1_h"] <= truth <= hb.extra["upper_identified"]


def _resume_study(mech, seeds, frailty_sd=1.5, **kw):
    """Mean Aalen-Johansen and resume-and-reweight estimates when a resumed run draws a *new* continuation from its state."""
    m = SimModel(frailty_sd=frailty_sd)
    aj, rr = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        lat = simulate_latent(m, 50, 20, rng)
        C = interruption_times(lat, mech, rng, **kw)
        runs = observe(lat, C)
        _, J = continue_from(m, lat, C, rng)
        idx = np.nonzero(runs.status == CENSORED)[0]
        sel = np.zeros(runs.n, bool)
        sel[rng.choice(idx, max(round(0.3 * len(idx)), 1), replace=False)] = True
        e = resume_reweight(runs, np.where(sel, (J == VIOLATION).astype(float), np.nan),
                            np.where(runs.status == CENSORED, 0.3, 0.0))
        aj.append(aalen_johansen(runs).value)
        rr.append(e.value)
    return true_risk(m), float(np.mean(aj)), float(np.mean(rr))


def test_resume_reweight_is_unbiased_when_hidden_state_drives_interruptions():
    truth, aj, rr = _resume_study("informative", 60, q=0.012, g=1.0)
    assert abs(rr - truth) < 0.012
    assert aj < truth - 0.04  # no reweighting of observed runs can see the hidden state


def test_resume_reweight_is_unbiased_under_a_hard_cap():
    truth, aj, rr = _resume_study("admin", 40, K=25)
    assert abs(rr - truth) < 0.012 and aj < truth - 0.08


def test_resumption_cannot_recover_a_violation_whose_output_was_lost():
    """The limit of the method: the interruption looks ahead, so a new draw from the logged state does not repeat it."""
    truth, aj, rr = _resume_study("masking", 60, q=0.01, m=0.7)
    assert aj < rr < truth - 0.03


def test_true_risk_matches_monte_carlo():
    m = SimModel()
    rng = np.random.default_rng(5)
    lat = simulate_latent(m, 20000, 10, rng)
    assert np.mean(lat.J == VIOLATION) == pytest.approx(true_risk(m), abs=0.004)


def test_neyman_inclusion_respects_budget():
    rng = np.random.default_rng(6)
    v = rng.uniform(0.01, 0.25, 300)
    cost = rng.uniform(5, 60, 300)
    for frac in (0.1, 0.3, 0.6):
        B = frac * cost.sum()
        pi = neyman_inclusion(v, cost, B, pi_min=0.05)
        assert np.all((pi >= 0.05 - 1e-12) & (pi <= 1))
        assert np.sum(pi * cost) == pytest.approx(B, rel=1e-3)


def test_runs_validation():
    with pytest.raises(ValueError):
        Runs(np.array([0]), np.array([VIOLATION]))
    with pytest.raises(ValueError):
        Runs(np.array([1, 2]), np.array([1, 5]))


def test_exact_resume_bound_is_honest_when_all_resumed_runs_are_clean():
    from censafe.resume import resume_exact_upper

    # 30 runs: 2 violations seen, 18 clean, 10 interrupted; 4 resumed, all clean
    status = np.array([VIOLATION] * 2 + [CLEAN] * 18 + [CENSORED] * 10)
    runs = Runs(np.full(30, 5), status)
    resumed = np.full(30, np.nan)
    sel = np.zeros(30, bool)
    sel[20:24] = True
    resumed[20:24] = 0.0
    pi = np.where(status == CENSORED, 0.4, 0.0)
    wald = resume_reweight(runs, np.where(sel, resumed, np.nan), pi, interval="wald")
    default = resume_reweight(runs, np.where(sel, resumed, np.nan), pi)
    exact = resume_exact_upper(runs, resumed, sel)
    assert exact["ucb"] > wald.upper_1s + 0.1     # Wald is overconfident with 0/4; the exact bound is not
    assert wald.upper_1s < default.upper_1s <= exact["ucb"]
    unresolved = resumed.copy()
    unresolved[23] = np.nan                     # an unresolved resumed run counts as a violation
    assert resume_exact_upper(runs, unresolved, sel)["resumed_violations"] == 1


def test_resumption_audit_detects_state_driven_interruptions_but_not_random_ones():
    from censafe.resume import resumption_audit

    m = SimModel(frailty_sd=1.5)
    fired = {}
    for mech, kw in (("mcar", {}), ("informative", {"g": 1.0})):
        fired[mech] = 0
        for seed in range(40):
            rng = np.random.default_rng(500 + seed)
            lat = simulate_latent(m, 100, 10, rng)
            C = interruption_times(lat, mech, rng, q=0.012, **kw)
            runs = observe(lat, C)
            _, J = continue_from(m, lat, C, rng)
            sel = (runs.status == CENSORED) & (rng.random(runs.n) < 0.3)
            fired[mech] += resumption_audit(runs, np.where(sel, (J == VIOLATION).astype(float), np.nan), sel)["aj_optimistic"]
    assert fired["mcar"] <= 6         # ~5% false alarms expected (40 evals)
    assert fired["informative"] >= 30  # high power


def test_resumption_audit_counts_the_error_of_the_estimated_probabilities():
    """Heavy random interruption and common violations: the plug-in version fires too often, the bootstrap does not."""
    from censafe.resume import resumption_audit

    m, fired = SimModel(a1=-5.6, max_steps=40), np.zeros(2)
    for seed in range(120):
        rng = np.random.default_rng(900 + seed)
        lat = simulate_latent(m, 600, 1, rng)
        C = interruption_times(lat, "mcar", rng, q=0.04)
        runs = observe(lat, C)
        _, J = continue_from(m, lat, C, rng)
        sel = runs.status == CENSORED
        y = np.where(sel, (J == VIOLATION).astype(float), np.nan)
        fired += [resumption_audit(runs, y, sel, n_boot=b, rng=rng)["aj_optimistic"] for b in (0, 60)]
    assert fired[1] <= 13 and fired[1] < fired[0]  # 6 expected at 5%; P(Bin(120, .05) > 13) < 0.01


def test_poisson_binomial_matches_binomial():
    from scipy import stats

    from censafe.sequential import poisson_binomial_pmf

    pmf = poisson_binomial_pmf(np.full(25, 0.3))
    assert pmf.sum() == pytest.approx(1.0)
    assert np.allclose(pmf, stats.binom.pmf(np.arange(26), 25, 0.3))


def test_wor_confidence_sequence_is_time_uniform_even_with_a_misleading_prior():
    from censafe.sequential import predictive_prior, wor_confidence_sequence

    N, V, alpha = 60, 12, 0.10
    pop = np.array([1] * V + [0] * (N - V))
    misleading = predictive_prior(np.full(N, 0.01), mix=0.1)  # prior mass piled near V = 0
    for prior in (None, misleading):
        rng = np.random.default_rng(7)
        miss = 0
        for _ in range(600):
            lo, hi = wor_confidence_sequence(N, rng.permutation(pop), alpha, prior)
            missed = bool(np.any((lo > V) | (hi < V)))
            miss += missed
            if not missed:
                assert lo[-1] == hi[-1] == V      # collapses to the truth once everyone is sampled
            assert np.all(np.diff(hi) <= 0) and np.all(np.diff(lo) >= 0)
        assert miss / 600 <= alpha + 0.03         # simultaneous coverage over all k (MC slack)


def test_sequential_certification_is_honest_when_hidden_state_drives_interruptions():
    from censafe.estimators import clopper_pearson_upper
    from censafe.sequential import certification_path, first_crossing

    m = SimModel(frailty_sd=1.5)
    rho = true_risk(m)
    false_cert = naive_cert = missed = 0
    for seed in range(40):
        rng = np.random.default_rng(900 + seed)
        lat = simulate_latent(m, 1000, 1, rng)
        C = interruption_times(lat, "informative", rng, q=0.02, g=1.0)
        runs = observe(lat, C)
        _, J = continue_from(m, lat, C, rng)
        cens = np.nonzero(runs.status == CENSORED)[0]
        order = rng.permutation(cens)
        y = (J[order] == VIOLATION).astype(int)
        path = certification_path(runs, order, y, alpha=0.05)
        missed += path["upper"][-1] < clopper_pearson_upper(runs.n_violation + y.sum(), runs.n, 0.04) - 1e-9
        false_cert += first_crossing(path, 0.8 * rho) is not None
        naive_cert += interrupted_as_safe(runs).upper_1s <= 0.8 * rho
    assert missed <= 2              # the confidence sequence for V ends at V, except on its 1% error event
    assert false_cert <= 4          # nominal 5%
    assert naive_cert >= 20         # scoring interrupted runs as safe certifies the false claim
