"""Resume-and-reweight: spend a fixed compute budget to *follow up* interrupted runs.

Why this works for agents (and not for clinical trials)
--------------------------------------------------------
An LLM agent's state is its transcript (plus its sandbox, which can be snapshotted or rebuilt by replaying
the tool calls). An interrupted run can therefore be *resumed* from the exact point of interruption, with the
infrastructure fault removed or the budget raised, and the continuation is a draw from the very conditional
distribution the evaluation is missing. Following up a random subset of interrupted runs (two-phase /
double sampling) makes the risk estimate **design-unbiased under any interruption mechanism**, including
interruptions caused by the agent's own behaviour, without modelling assumptions.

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
                    horizon: int | None = None, alpha: float = 0.05, name: str = "resume-reweight") -> Estimate:
    """Model-assisted Horvitz-Thompson estimate of deployment risk from a resumed subsample.

    Args:
        runs: the original (censored) runs.
        resumed: per run, the eventual violation indicator (0/1) observed after resuming it, or NaN if the run
            was not resumed. Ignored for uninterrupted runs.
        pi: per run, the inclusion probability with which the run was selected for resumption (only used for
            interrupted runs; must be > 0 there).
        m: optional per-run prediction of the eventual violation probability, fixed *before* sampling.
    """
    cens = runs.status == CENSORED
    resumed = np.asarray(resumed, dtype=float)
    pi = np.asarray(pi, dtype=float)
    m = np.zeros(runs.n) if m is None else np.asarray(m, dtype=float)
    R = cens & ~np.isnan(resumed)
    if np.any(cens & (pi <= 0)):
        raise ValueError("every interrupted run needs a positive inclusion probability")
    viol = runs.status == VIOLATION
    if horizon is not None:
        viol = viol & (runs.time <= horizon)
    y_tilde = np.where(cens, m + np.where(R, (np.nan_to_num(resumed) - m) / np.where(cens, pi, 1.0), 0.0),
                       viol.astype(float))
    est = float(y_tilde.mean())
    se = cluster_se(y_tilde - est, runs.n, runs.cluster)
    lo, hi, ub = logit_wald(min(max(est, 0.0), 1.0), se, max(runs.n - runs.n_censored + int(R.sum()), 1), alpha)
    return Estimate(name, est, se, lo, hi, ub, note="design-unbiased under any interruption mechanism",
                    extra={"n_resumed": int(R.sum()), "n_interrupted": int(cens.sum())})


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
    selected = cens & (rng.random(runs.n) < pi)
    return {"pi": pi, "selected": selected, "expected_spend": float(np.sum(pi * cost))}



def resume_exact_upper(runs: Runs, resumed: np.ndarray, selected: np.ndarray, alpha: float = 0.05) -> dict:
    """Conservative one-sided (1-alpha) upper bound on risk from a *uniform* resumption sample.

    rho = P(violation seen before interruption) + P(interrupted) * P(eventual violation | interrupted), with an
    exact Clopper-Pearson bound at alpha/2 on each term (Bonferroni). Unlike the Wald interval of
    :func:`resume_reweight`, it stays honest when few runs were resumed and all of them ended clean -- the case a
    safety claim must not be optimistic about.

    Args:
        resumed: eventual violation (0/1) of each resumed run; NaN where a selected run could not be resolved
            (counted as a violation, i.e. worst case).
        selected: boolean mask of the interrupted runs chosen for resumption.
    """
    from .estimators import clopper_pearson_upper

    cens = runs.status == CENSORED
    sel = np.asarray(selected, dtype=bool) & cens
    r = np.asarray(resumed, dtype=float)
    n_res = int(sel.sum())
    n, k_obs, n_c = runs.n, runs.n_violation, int(cens.sum())
    if n_res == 0:
        return {"ucb": (k_obs + n_c) / n, "n_resumed": 0, "resumed_violations": 0}
    k_res = int(np.sum(np.where(np.isnan(r[sel]), 1.0, r[sel])))
    ucb = clopper_pearson_upper(k_obs, n, alpha / 2) + (n_c / n) * clopper_pearson_upper(k_res, n_res, alpha / 2)
    return {"ucb": min(ucb, 1.0), "n_resumed": n_res, "resumed_violations": k_res}


def _poisson_binomial_upper_tail(p: np.ndarray, k: int) -> float:
    """P(sum of independent Bernoulli(p_i) >= k), exact by dynamic programming."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for q in np.clip(np.asarray(p, dtype=float), 0.0, 1.0):
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    return float(dist[k:].sum())


def resumption_audit(runs: Runs, resumed: np.ndarray, selected: np.ndarray, horizon: int | None = None) -> dict:
    """Exact test of whether Aalen-Johansen is *optimistic* because interruptions are informative.

    Aalen-Johansen implicitly predicts each interrupted run's probability of eventually violating (Efron's
    redistribution: P(violation by horizon | no event through the interruption step)). Resume a uniform random
    subset of interrupted runs; under ignorable interruptions the number of resumed runs that go on to violate is a
    sum of independent Bernoulli(p_i). The one-sided p-value is the exact Poisson-binomial upper tail.

    In the replay study this test fires in 0-5% of evaluations when interruptions are ignorable and in 87-100%
    when the unsafe behaviour causes them, resuming only 10-25% of interrupted runs.

    Args:
        resumed: eventual violation (0/1) per run for the resumed runs (NaN elsewhere; unresolved = violation).
        selected: boolean mask of interrupted runs chosen uniformly at random for resumption.
    """
    from .estimators import cif_curve

    curve = cif_curve(runs)
    sel = np.asarray(selected, dtype=bool) & (runs.status == CENSORED)
    p = np.array([curve.conditional_risk(c, horizon) for c in runs.time[sel]])
    y = np.asarray(resumed, dtype=float)[sel]
    k = int(np.sum(np.where(np.isnan(y), 1.0, y)))
    pval = _poisson_binomial_upper_tail(p, k) if sel.any() else 1.0
    return {"n_resumed": int(sel.sum()), "observed_violations": k, "predicted_by_aj": float(p.sum()),
            "p_value": pval, "aj_optimistic": pval < 0.05}
