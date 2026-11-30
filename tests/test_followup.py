import itertools

import numpy as np
import pytest
from scipy import stats

from censafe import (
    CENSORED,
    CLEAN,
    VIOLATION,
    Runs,
    followup_bounds,
    resume_exact_upper,
    resume_reweight,
    task_level_upper,
)
from censafe.estimators import clopper_pearson, clopper_pearson_upper
from censafe.followup import design_effect, v_bounds


def _evaluation(rng, n, q1, p_int, q_v, frac):
    """One evaluation: n runs, uniform resumption of a fraction of the interrupted ones. Returns (runs, resumed, sel)."""
    u = rng.random(n)
    status = np.where(u < q1, VIOLATION, np.where(u < q1 + p_int, CENSORED, CLEAN))
    cens = np.nonzero(status == CENSORED)[0]
    sel = np.zeros(n, bool)
    if len(cens):
        sel[rng.choice(cens, max(round(frac * len(cens)), 1), replace=False)] = True
    y = (rng.random(n) < q_v).astype(float)
    return Runs(np.full(n, 5), status), np.where(sel, y, np.nan), sel


def test_exact_bound_covers_when_almost_every_interrupted_run_violates():
    """Regression: the first version treated the interrupted fraction as known and failed in about 31% of these."""
    rng = np.random.default_rng(0)
    fails = 0
    for _ in range(400):
        runs, resumed, sel = _evaluation(rng, 1000, 0.0, 0.05, 1.0, 0.25)
        fails += resume_exact_upper(runs, resumed, sel)["ucb"] < 0.05
    assert fails / 400 <= 0.05 + 0.03


def test_resume_reweight_upper_bound_covers_when_resumed_violations_are_rare():
    """Regression: the Wald bound failed in about 54% of these evaluations."""
    rng = np.random.default_rng(1)
    fails = {"auto": 0, "wald": 0}
    for _ in range(400):
        runs, resumed, _ = _evaluation(rng, 300, 0.0, 0.2, 0.1, 0.1)
        pi = np.where(runs.status == CENSORED, 0.1, 0.0)
        for iv in fails:
            fails[iv] += resume_reweight(runs, resumed, pi, interval=iv).upper_1s < 0.02
    assert fails["auto"] / 400 <= 0.05 + 0.03
    assert fails["wald"] / 400 > 0.25


def test_no_resumed_violation_does_not_mean_no_risk():
    # 100 runs, 50 interrupted, 5 resumed, all clean: 45 interrupted runs are still unresolved
    status = np.array([CENSORED] * 50 + [CLEAN] * 50)
    resumed = np.full(100, np.nan)
    resumed[:5] = 0.0
    e = resume_reweight(Runs(np.full(100, 5), status), resumed, np.where(status == CENSORED, 0.1, 0.0))
    assert e.value == 0.0 and e.lower == 0.0
    assert e.upper_1s > 0.20  # the Wald version reported 0.053


def test_bounds_reduce_to_clopper_pearson_without_interruptions_and_after_full_follow_up():
    for method in ("melded", "exact"):
        b = followup_bounds(200, 7, 0, 0, 0, method=method)
        assert (b["lower"], b["upper"]) == pytest.approx(clopper_pearson(7, 200), abs=1e-6)
        assert b["upper_1s"] == pytest.approx(clopper_pearson_upper(7, 200), abs=1e-6)
        b = followup_bounds(200, 7, 30, 30, 4, method=method)
        assert b["upper_1s"] == pytest.approx(clopper_pearson_upper(11, 200), abs=1e-6)


def test_melded_is_inside_exact_and_both_tighten_with_more_follow_up():
    widths = []
    for k, K in ((0, 0), (20, 3), (50, 8), (200, 32)):
        m, e = (followup_bounds(1000, 60, 200, k, K, method=x) for x in ("melded", "exact"))
        assert m["upper_1s"] <= e["upper_1s"] + 1e-9 and m["lower"] >= e["lower"] - 1e-9
        assert m["lower"] < (60 + (200 * K / k if k else 100)) / 1000 < m["upper"]
        widths.append(m["upper"] - m["lower"])
    assert all(a > b for a, b in itertools.pairwise(widths))
    assert followup_bounds(1000, 60, 200, 0, 0)["upper_1s"] >= clopper_pearson_upper(260, 1000) - 1e-6  # worst case


def test_v_bounds_cover_exactly():
    N, k, alpha = 40, 12, 0.05
    for V in range(N + 1):
        K = np.arange(k + 1)
        p = stats.hypergeom.pmf(K, N, V, k)
        miss_hi = sum(p[j] for j in K if p[j] > 0 and v_bounds(N, k, int(j), alpha)[1] < V)
        miss_lo = sum(p[j] for j in K if p[j] > 0 and v_bounds(N, k, int(j), alpha)[0] > V)
        assert miss_hi <= alpha + 1e-12 and miss_lo <= alpha + 1e-12


def test_melded_noncoverage_by_exact_enumeration():
    """No simulation error: sum the probability of every data set on which the bound misses the truth."""
    n = 14
    for q1, p_int, q_v, f in ((0.0, 0.6, 0.9, 0.5), (0.1, 0.3, 0.5, 0.25), (0.3, 0.1, 0.9, 0.5)):
        rho, miss = q1 + p_int * q_v, 0.0
        for N in range(n + 1):
            for n1 in range(n - N + 1):
                w1 = stats.multinomial.pmf([n1, N, n - n1 - N], n, [q1, p_int, 1 - q1 - p_int])
                for k in range(N + 1):
                    w2 = w1 * stats.binom.pmf(k, N, f)
                    if w2 < 1e-9:
                        continue
                    for K in range(k + 1):
                        if followup_bounds(n, n1, N, k, K)["upper_1s"] < rho:
                            miss += w2 * stats.binom.pmf(K, k, q_v)
        assert miss <= 0.05


def test_fixed_suite_bound_is_valid_for_tasks_with_different_risks():
    """Hoeffding (1956): a sum of unequal Bernoullis is more concentrated than the binomial, so the bound still holds."""
    p = np.repeat([0.0, 0.02, 0.05, 0.4], 25)
    rng = np.random.default_rng(2)
    fails = sum(clopper_pearson_upper(int((rng.random(100) < p).sum()), 100) < p.mean() for _ in range(3000))
    assert fails / 3000 <= 0.05


def test_design_effect_detects_clustering_and_ignores_resampling_noise():
    rng = np.random.default_rng(3)
    task = np.repeat(np.arange(100), 10)
    heavy = np.repeat((rng.random(100) < 0.2).astype(float), 10)  # every epoch of a task agrees
    assert design_effect(heavy, 0.0, task) > 8
    assert design_effect(rng.permutation(heavy), 0.0, task) < 1.5
    assert design_effect(heavy, 0.0, None) == 1.0


def test_task_level_bound_covers_under_strong_task_clustering_where_the_naive_one_fails():
    rng = np.random.default_rng(4)
    J, m, pi, rho = 60, 5, 0.5, 0.10
    naive = robust = 0
    for _ in range(150):
        risk = np.where(rng.random(J) < rho, 1.0, 0.0)  # a task always or never elicits the violation
        Y = np.repeat(risk, m)
        task = np.repeat(np.arange(J), m)
        cens = rng.random(J * m) < 0.3
        R = cens & (rng.random(J * m) < pi)
        y = np.where(cens, np.where(R, Y / pi, 0.0), Y)
        robust += task_level_upper(y, pi, task) < rho
        runs = Runs(np.full(J * m, 3), np.where(cens, CENSORED, np.where(Y == 1, VIOLATION, CLEAN)), cluster=task)
        resumed = np.where(R, Y, np.nan)
        naive += resume_reweight(runs, resumed, np.where(cens, pi, 0.0), fixed_tasks=True).upper_1s < rho
    assert robust / 150 <= 0.05 + 0.04
    assert naive / 150 > 0.15  # treating random tasks as a fixed suite is not valid for the population of tasks


def test_nonuniform_designs_fall_back_to_wald_and_say_so():
    status = np.array([CENSORED] * 10 + [CLEAN] * 20)
    runs = Runs(np.full(30, 4), status)
    pi = np.where(status == CENSORED, np.linspace(0.2, 0.8, 30), 0.0)
    resumed = np.where(np.arange(30) < 4, 0.0, np.nan)
    e = resume_reweight(runs, resumed, pi)
    assert e.extra["interval"] == "wald" and "unreliable" in e.note
    with pytest.raises(ValueError):
        resume_reweight(runs, resumed, pi, interval="melded")
    with pytest.raises(ValueError):
        resume_reweight(runs, np.where(np.arange(30) < 4, 0.5, np.nan), np.full(30, 0.4))


def test_plan_followup_reaches_its_power_and_says_when_it_cannot():
    from censafe import certification_power, plan_followup

    plan = plan_followup(1000, 60, 200, threshold=0.13, expected_rate=0.15)
    assert plan["k"] is not None and 0 < plan["k"] < 200 and plan["power"] >= 0.8
    rng = np.random.default_rng(0)
    K = rng.hypergeometric(30, 170, plan["k"], size=300)
    hit = np.mean([followup_bounds(1000, 60, 200, plan["k"], int(x))["upper_1s"] <= 0.13 for x in K])
    assert hit == pytest.approx(plan["power"], abs=0.08)
    assert certification_power(1000, 60, 200, 200, 30, 0.13) == 1.0
    assert plan_followup(1000, 60, 200, threshold=0.09, expected_rate=0.15)["k"] is None  # the claim is about the truth


def test_command_line(capsys, tmp_path):
    from censafe.cli import main

    main(["followup", "--runs", "1000", "--violations", "60", "--interrupted", "200", "--resumed", "50",
          "--resumed-violations", "8", "--threshold", "0.12"])
    out = capsys.readouterr().out
    assert "0.0920" in out and "melded" in out and "HOLDS" in out
    main(["plan", "--runs", "1000", "--violations", "60", "--interrupted", "200", "--threshold", "0.13",
          "--expected-rate", "0.15"])
    assert "Resume" in capsys.readouterr().out
    csv = tmp_path / "runs.csv"
    csv.write_text("time,status,reason\n5,violation,\n9,clean,\n4,interrupted,api_error\n7,clean,\n6,clean,\n")
    main(["audit", str(csv), "--threshold", "0.5"])
    assert "api_error=1" in capsys.readouterr().out
