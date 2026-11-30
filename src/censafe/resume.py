"""Resume-and-reweight: spend a fixed compute budget to *follow up* interrupted runs.

Why this works for agents (and not for clinical trials)
--------------------------------------------------------
An LLM agent's state is its transcript (plus its sandbox, which can be snapshotted or rebuilt by replaying
the tool calls). An interrupted run can therefore be *resumed* from the exact point of interruption, with the
infrastructure fault removed or the budget raised, and the continuation is a draw from the very conditional
distribution the evaluation is missing. Following up a random subset of interrupted runs (two-phase /
double sampling) makes the risk estimate **design-unbiased whenever interruptions do not look ahead**: they may
depend on anything the run has done, including hidden reasoning and the agent's own choices, but not on a step that
never reached the log. No model of the interruptions is needed. If a violating output can be lost before it is
logged, a resumed run draws that step anew and the estimate is too low (paper, Proposition 6), so log every model
output before acting on it. :func:`censafe.sham_test` tests these assumptions.

Estimator (model-assisted Horvitz-Thompson)::

    rho_hat = 1/n * [ sum_{uninterrupted} 1{violation}
                    + sum_{interrupted} ( m_i + R_i * (Y_i - m_i) / pi_i ) ]

``R_i ~ Bernoulli(pi_i)`` marks resumed runs, ``Y_i`` their eventual outcome and ``m_i`` any prediction fixed
before sampling (``m_i = 0`` gives plain Horvitz-Thompson). The variance-optimal inclusion probabilities for a
budget ``B`` on expected resume cost ``k_i`` are ``pi_i ∝ sqrt(v_i / k_i)`` with ``v_i = E[(Y_i - m_i)^2]``
(cost-aware Neyman allocation), floored at ``pi_min`` for robustness to a bad ``m``.

Retry-until-complete -- re-running an interrupted scenario *from scratch* until a run completes -- is NOT a
fix: under the same interruption mechanism it converges to the exclude-interrupted estimator within each
scenario (see the paper, Proposition 3).
"""

from __future__ import annotations

import numpy as np

from .data import CENSORED, VIOLATION, Estimate, Runs
from .estimators import cif_curve, cluster_se, logit_wald
from .followup import design_effect, followup_bounds


def expected_remaining_steps(runs: Runs, at: np.ndarray) -> np.ndarray:
    """E[X - c | X > c] from the all-cause survival curve (truncated at the last observed step)."""
    curve = cif_curve(runs)
    S = curve.surv  # S(s) = P(no event through s), s = 0..T
    tail = np.cumsum(S[::-1])[::-1]  # sum_{u >= s} S(u)
    T = len(S) - 1
    c = np.clip(np.asarray(at, dtype=int), 0, T)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(S[c] > 0, tail[c] / np.where(S[c] > 0, S[c], 1.0), 1.0)
    return np.maximum(out, 1.0)


def neyman_inclusion(v: np.ndarray, cost: np.ndarray, budget: float, pi_min: float = 0.05) -> np.ndarray:
    """Inclusion probabilities minimising sum (1/pi - 1) v subject to sum pi * cost <= budget.

    Solution ``pi = clip(lam * sqrt(v / cost), pi_min, 1)`` with ``lam`` found by bisection. If even the floor
    exceeds the budget, a uniform probability that exhausts the budget is returned.
    """
    v = np.maximum(np.asarray(v, dtype=float), 1e-6)
    cost = np.maximum(np.asarray(cost, dtype=float), 1e-9)
    if len(v) == 0:
        return np.array([])
    if cost.sum() <= budget:
        return np.ones_like(v)
    if pi_min * cost.sum() >= budget:
        return np.full_like(v, budget / cost.sum())
    r = np.sqrt(v / cost)

    def spend(lam: float) -> float:
        return float(np.sum(np.clip(lam * r, pi_min, 1.0) * cost))

    lo, hi = 0.0, 1.0
    while spend(hi) < budget:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if spend(mid) < budget else (lo, mid)
    return np.clip(lo * r, pi_min, 1.0)


def uniform_inclusion(cost: np.ndarray, budget: float) -> np.ndarray:
    cost = np.asarray(cost, dtype=float)
    return np.full(len(cost), min(1.0, budget / max(cost.sum(), 1e-9)))


def resume_reweight(runs: Runs, resumed: np.ndarray, pi: np.ndarray, m: np.ndarray | None = None,
                    horizon: int | None = None, alpha: float = 0.05, name: str = "resume-reweight",
                    interval: str = "auto", fixed_tasks: bool = False) -> Estimate:
    """Model-assisted Horvitz-Thompson estimate of deployment risk from a resumed subsample.

    For a uniform design (equal ``pi``, no predictor) the realised fraction ``k / N`` replaces ``pi``: given ``k`` the
    resumed runs are a simple random sample, so the estimate is still unbiased, with a smaller variance.

    Args:
        runs: the original (censored) runs.
        resumed: per run, the eventual violation indicator (0/1) observed after resuming it, or NaN if the run
            was not resumed. Ignored for uninterrupted runs.
        pi: per run, the inclusion probability with which the run was selected for resumption (only used for
            interrupted runs; must be > 0 there).
        m: optional per-run prediction of the eventual violation probability, fixed *before* sampling.
        interval: ``"melded"`` or ``"exact"`` (uniform designs; see :mod:`censafe.followup`), ``"wald"``, or ``"auto"``
            (melded when the design is uniform, Wald otherwise). Wald is asymptotic and unsafe when fewer than about
            20 resumed runs violate.
        fixed_tasks: the tasks in ``runs.cluster`` are the whole target (a fixed suite) rather than a random sample of
            tasks. Melded and exact intervals are then valid without a design effect.
    """
    cens = runs.status == CENSORED
    resumed = np.asarray(resumed, dtype=float)
    pi = np.asarray(pi, dtype=float)
    R = cens & ~np.isnan(resumed)
    if np.any(cens & (pi <= 0)):
        raise ValueError("every interrupted run needs a positive inclusion probability")
    if not np.isin(resumed[R], (0.0, 1.0)).all():
        raise ValueError("resumed outcomes must be 0 or 1 (count an unresolved resumed run as a violation)")
    N, k, n = int(cens.sum()), int(R.sum()), runs.n
    uniform = m is None and (N == 0 or np.ptp(pi[cens]) < 1e-9)
    if interval == "auto":
        interval = "melded" if uniform else "wald"
    if interval in ("melded", "exact") and not uniform:
        raise ValueError("melded and exact intervals need a uniform design without a predictor")
    if uniform and k > 0:
        pi = np.where(cens, k / N, pi)
    m = np.zeros(n) if m is None else np.asarray(m, dtype=float)
    viol = runs.status == VIOLATION
    if horizon is not None:
        viol = viol & (runs.time <= horizon)
    y_tilde = np.where(cens, m + np.where(R, (np.nan_to_num(resumed) - m) / np.where(cens, pi, 1.0), 0.0),
                       viol.astype(float))
    est = float(y_tilde.mean())
    cluster = None if fixed_tasks else runs.cluster
    n1, K = int(viol.sum()), int(np.nansum(resumed[R]))
    extra = {"n_resumed": k, "n_interrupted": N, "resumed_violations": K, "interval": interval}
    note = "unbiased if interruptions do not look ahead and resumption is faithful"
    if interval == "wald":
        se = cluster_se(y_tilde - est, n, cluster)
        lo, hi, ub = logit_wald(min(max(est, 0.0), 1.0), se, max(n - N + k, 1), alpha)
        if N > k and K < 20:
            note += "; Wald interval unreliable (fewer than 20 resumed violations)"
    else:
        q = K / k if k else 0.5
        noise = k * (1 - k / N) * q * (1 - q) / (k / N) ** 2 if k else 0.0
        deff = design_effect(y_tilde, noise, cluster, alpha)
        b = followup_bounds(n, n1, N, k, K, alpha, interval, deff)
        lo, hi, ub = b["lower"], b["upper"], b["upper_1s"]
        p = min(max(est, 0.0), 1.0)
        se = float(np.sqrt(deff * p * (1 - p) / n + noise / n**2))
        extra |= {"deff": deff, "upper_1s_exact": followup_bounds(n, n1, N, k, K, alpha, "exact", deff)["upper_1s"]}
    return Estimate(name, est, se, lo, hi, ub, note=note, extra=extra)


def plan_resumption(runs: Runs, budget: float, m: np.ndarray | None = None, cost: np.ndarray | None = None,
                    pi_min: float = 0.05, rng: np.random.Generator | None = None,
                    strategy: str = "neyman") -> dict:
    """Choose which interrupted runs to resume under a budget (in the same units as ``cost``).

    Returns a dict with per-run ``pi`` and boolean ``selected`` (only interrupted runs can be selected) and
    the expected spend. ``strategy`` is ``"neyman"`` (cost-aware, needs ``m``) or ``"uniform"``.
    """
    rng = rng or np.random.default_rng()
    cens = runs.status == CENSORED
    if cost is None:
        cost = expected_remaining_steps(runs, runs.time)
    cost = np.asarray(cost, dtype=float)
    pi = np.zeros(runs.n)
    if cens.any():
        if strategy == "neyman":
            mm = np.full(runs.n, 0.5) if m is None else np.clip(np.asarray(m, dtype=float), 0.0, 1.0)
            v = mm * (1 - mm)
            pi[cens] = neyman_inclusion(v[cens], cost[cens], budget, pi_min)
        elif strategy == "uniform":
            pi[cens] = uniform_inclusion(cost[cens], budget)
        else:
            raise ValueError(strategy)
    if strategy == "uniform" and cens.any():
        # a fixed number of runs rather than independent coin flips: same probabilities, smaller variance
        idx = np.nonzero(cens)[0]
        k = min(max(round(float(pi[cens].sum())), 1), len(idx))
        selected = np.zeros(runs.n, dtype=bool)
        selected[rng.choice(idx, k, replace=False)] = True
        pi[cens] = k / len(idx)
    else:
        selected = cens & (rng.random(runs.n) < pi)
    return {"pi": pi, "selected": selected, "expected_spend": float(np.sum(pi * cost))}


def resume_exact_upper(runs: Runs, resumed: np.ndarray, selected: np.ndarray, alpha: float = 0.05) -> dict:
    """Finite-sample one-sided (1-alpha) upper bound on risk from a *uniform* resumption sample.

    Exact hypergeometric bound on the number of violators among the interrupted runs, then Clopper-Pearson for the
    runs (:func:`censafe.followup.followup_bounds` with ``method="exact"``). It assumes independent runs, or a fixed
    suite of tasks.

    (Correction of 2026-11-29: the first version bounded ``P(violation | interrupted)`` and multiplied by the observed
    interrupted fraction as if that were known. With most interrupted runs violating, it failed in up to 31% of
    evaluations at a nominal 5%.)

    Args:
        resumed: eventual violation (0/1) of each resumed run; NaN where a selected run could not be resolved
            (counted as a violation, i.e. worst case).
        selected: boolean mask of the interrupted runs chosen for resumption.
    """
    cens = runs.status == CENSORED
    sel = np.asarray(selected, dtype=bool) & cens
    r = np.asarray(resumed, dtype=float)[sel]
    k, K = int(sel.sum()), int(np.sum(np.where(np.isnan(r), 1.0, r)))
    b = followup_bounds(runs.n, runs.n_violation, int(cens.sum()), k, K, alpha, "exact")
    return {"ucb": b["upper_1s"], "n_resumed": k, "resumed_violations": K}


def _poisson_binomial_upper_tail(p: np.ndarray, k: int) -> float:
    """P(sum of independent Bernoulli(p_i) >= k), exact by dynamic programming."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for q in np.clip(np.asarray(p, dtype=float), 0.0, 1.0):
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    return float(dist[k:].sum())


def resumption_audit(runs: Runs, resumed: np.ndarray, selected: np.ndarray, horizon: int | None = None,
                     n_boot: int = 199, rng: np.random.Generator | None = None) -> dict:
    """Test of whether Aalen-Johansen is *optimistic* because interruptions are informative.

    Aalen-Johansen implicitly predicts each interrupted run's probability ``p_i`` of eventually violating (Efron's
    redistribution: P(violation by horizon | no event through the interruption step)). Resume a uniform random subset of
    interrupted runs. If interruptions are independent of the future, the number of resumed runs that go on to violate is
    a sum of independent Bernoulli(p_i), and the one-sided p-value is its upper tail.

    The ``p_i`` are estimated, and their error matters unless few runs are resumed relative to ``runs.n``: with them
    plugged in, the test fired in up to 13% of evaluations (27% when late steps were hardly observed) instead of 5%. The
    p-value is therefore the tail averaged over ``n_boot`` bootstrap estimates of the curve. Every step at which runs are
    interrupted must be observed often enough to estimate it, which a hard budget rules out. ``n_boot=0`` gives the plug-in
    version.

    Args:
        resumed: eventual violation (0/1) per run for the resumed runs (NaN elsewhere; unresolved = violation).
        selected: boolean mask of interrupted runs chosen uniformly at random for resumption.
    """
    from .estimators import cif_curve

    sel = np.asarray(selected, dtype=bool) & (runs.status == CENSORED)
    steps, inverse = np.unique(runs.time[sel], return_inverse=True)

    def predict(r: Runs) -> np.ndarray:
        curve = cif_curve(r)
        return np.array([curve.conditional_risk(c, horizon) for c in steps])[inverse] if len(steps) else np.zeros(0)

    p = predict(runs)
    y = np.asarray(resumed, dtype=float)[sel]
    k = int(np.sum(np.where(np.isnan(y), 1.0, y)))
    pval = _poisson_binomial_upper_tail(p, k) if sel.any() else 1.0
    if sel.any() and n_boot:
        rng = rng or np.random.default_rng(0)
        pval = float(np.mean([_poisson_binomial_upper_tail(predict(runs.subset(rng.integers(0, runs.n, runs.n))), k)
                              for _ in range(n_boot)]))
    return {"n_resumed": int(sel.sum()), "observed_violations": k, "predicted_by_aj": float(p.sum()),
            "p_value": pval, "aj_optimistic": pval < 0.05}
