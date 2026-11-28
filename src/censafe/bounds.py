"""Assumption-light bounds and sensitivity analysis for censored safety evaluations.

* :func:`manski_bounds` -- worst/best case over every interrupted run; valid under *any* interruption
  mechanism (finite-sample exact one-sided bound via Clopper-Pearson).
* :func:`horizon_bounds` -- trust independent censoring up to a horizon ``h`` (where data exist) and be
  worst-case beyond it. This is the honest answer for deterministic budgets (step / token / time caps),
  where nothing after the cap is ever observed.
* :func:`delta_adjusted` / :func:`tipping_point` -- pattern-mixture sensitivity analysis. An interrupted run's
  odds of eventually violating are assumed to be ``gamma`` times the odds of a comparable uninterrupted run.
  ``gamma = 1`` reproduces Aalen-Johansen exactly (Efron's redistribute-to-the-right); ``gamma -> inf``
  reproduces the Manski upper bound. The tipping point is the smallest ``gamma`` at which a safety claim
  ("risk <= threshold") stops holding.
"""

from __future__ import annotations

import numpy as np

from .data import CENSORED, VIOLATION, Estimate, Runs
from .estimators import (
    _aj_influence,
    aalen_johansen,
    cif_curve,
    clopper_pearson,
    clopper_pearson_upper,
    cluster_se,
    logit_wald,
)


def manski_bounds(runs: Runs, alpha: float = 0.05) -> Estimate:
    """Bounds that hold whatever caused the interruptions.

    ``lower``/``upper`` are the identified bounds; ``upper_1s`` is an exact one-sided (1-alpha) upper
    confidence bound on the risk that is valid for any interruption mechanism.
    """
    k, c, n = runs.n_violation, runs.n_censored, runs.n
    lo = k / n
    hi = (k + c) / n
    return Estimate("manski-bounds", float("nan"), float("nan"), clopper_pearson(k, n, alpha)[0],
                    clopper_pearson(k + c, n, alpha)[1], clopper_pearson_upper(k + c, n, alpha),
                    note="valid under any interruption mechanism",
                    extra={"identified_lower": lo, "identified_upper": hi})


def horizon_bounds(runs: Runs, horizon: int, alpha: float = 0.05) -> Estimate:
    """[F1(h), F1(h) + S(h)]: independent censoring up to step h, worst case after it.

    Valid whenever interruptions before ``h`` are independent of the trajectory, regardless of what
    happens after ``h`` (e.g. a hard step cap at ``h``).
    """
    curve = cif_curve(runs)
    T = len(curve.cif) - 1
    h = min(int(horizon), T)
    f1 = curve.at(h)
    s_h = float(curve.surv[h])
    inf_f1 = _aj_influence(runs, curve, h)
    se_f1 = cluster_se(inf_f1, runs.n, runs.cluster)
    # influence of F1(h) + S(h) = 1 - F2(h): use the CIF of the competing event
    flipped = Runs(runs.time, np.where(runs.status == CENSORED, CENSORED, 3 - runs.status), runs.cluster)
    c2 = cif_curve(flipped)
    inf_f2 = _aj_influence(flipped, c2, h)
    se_up = cluster_se(inf_f2, runs.n, runs.cluster)
    n_eff = max(runs.n - runs.n_censored, 1)
    lo = logit_wald(f1, se_f1, n_eff, alpha)[0]
    up_est = 1.0 - c2.at(h)
    _, hi, ub = logit_wald(min(max(up_est, 0.0), 1.0), se_up, n_eff, alpha)
    return Estimate(f"horizon-bounds(h={h})", float("nan"), float("nan"), lo, hi, ub,
                    note="independent censoring before h, worst case after h",
                    extra={"F1_h": f1, "S_h": s_h, "upper_identified": up_est, "horizon": h})


def _tilt(p: np.ndarray, gamma: float) -> np.ndarray:
    p = np.clip(p, 0.0, 1.0)
    if np.isinf(gamma):
        return np.ones_like(p)
    return gamma * p / (1.0 - p + gamma * p)


def delta_adjusted(runs: Runs, gamma: float, cond_risk: np.ndarray | None = None, horizon: int | None = None,
                   alpha: float = 0.05) -> Estimate:
    """Risk if interrupted runs have ``gamma`` times the odds of violating of comparable uninterrupted runs.

    ``cond_risk[i]`` is P(eventual violation | no event through the interruption step, history) for each run
    (only interrupted entries are used). By default it is taken from the Aalen-Johansen curve, which makes
    ``gamma == 1`` identical to :func:`censafe.estimators.aalen_johansen`.
    """
    cens = runs.status == CENSORED
    from_aj = cond_risk is None
    if from_aj:
        curve = cif_curve(runs)
        cond_risk = np.array([curve.conditional_risk(c, horizon) if cz else 0.0
                              for c, cz in zip(runs.time, cens)])
    p_g = _tilt(np.asarray(cond_risk, dtype=float), gamma)
    viol = (runs.status == VIOLATION)
    if horizon is not None:
        viol = viol & (runs.time <= horizon)
    y = np.where(cens, p_g, viol.astype(float))
    est = float(y.mean())
    if gamma == 1.0 and from_aj:
        # gamma = 1 with AJ conditional risks *is* Aalen-Johansen: use its exact influence-function SE
        se = aalen_johansen(runs, horizon=horizon, alpha=alpha).se
    else:
        # treats the conditional risks as fixed: slightly anti-conservative, fine for a sensitivity curve
        se = cluster_se(y - est, runs.n, runs.cluster)
    lo, hi, ub = logit_wald(est, se, max(runs.n - runs.n_censored, 1), alpha)
    return Estimate(f"delta-adjusted(gamma={gamma:g})", est, se, lo, hi, ub,
                    note="pattern-mixture sensitivity analysis", extra={"gamma": gamma})


def tipping_point(runs: Runs, threshold: float, cond_risk: np.ndarray | None = None,
                  gammas: np.ndarray | None = None, alpha: float = 0.05) -> dict:
    """Smallest odds ratio ``gamma`` at which the one-sided UCB on risk exceeds ``threshold``.

    Returns ``{"gamma_star": float | None, "curve": [(gamma, estimate, ucb), ...]}``. ``gamma_star`` is
    ``1.0`` or less when the claim already fails under independent censoring, and ``None`` if it survives
    even the worst case.
    """
    if gammas is None:
        gammas = np.concatenate([[1.0], np.geomspace(1.05, 1000, 60)])
    curve = []
    gamma_star = None
    for g in gammas:
        e = delta_adjusted(runs, float(g), cond_risk=cond_risk, alpha=alpha)
        curve.append((float(g), e.value, e.upper_1s))
        if gamma_star is None and e.upper_1s > threshold:
            gamma_star = float(g)
    return {"gamma_star": gamma_star, "curve": curve,
            "worst_case_ucb": manski_bounds(runs, alpha).upper_1s}
