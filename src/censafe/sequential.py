"""Anytime-valid certification of a safety claim by sequential resumption.

An evaluator who resumes interrupted runs one at a time wants to stop as soon as the evidence settles a claim such
as "the violation rate is at most tau". Checking a fixed-sample interval after every resumption inflates its error
rate. This module combines two exact pieces instead.

1. A confidence sequence for V, the number of interrupted runs that would eventually violate. Resuming them in a
   uniformly random order is sampling without replacement from a finite population, so the prior-posterior-ratio
   martingale of Waudby-Smith and Ramdas (2020) applies: for any prior over V fixed after phase 1, the set
   ``{v : posterior_k(v) > alpha * prior(v)}`` contains V at every k simultaneously with probability >= 1 - alpha.
2. The Clopper-Pearson bound for the n runs once V is pinned down: under faithful resumption,
   ``n_1 + V ~ Binomial(n, rho)`` for independent runs. When the runs cover a fixed suite of tasks with different
   risks, ``n_1 + V`` is a sum of independent Bernoullis and, by Hoeffding (1956), the bound is still valid for the
   suite's average risk (Corollary 1 in the paper).

On the intersection of the two events, ``rho <= B(n_1 + U_k)`` for every k at once. The claim can therefore be
checked after every resumption and the procedure stopped at any data-dependent time, whenever interruptions do not
look ahead and resumption is faithful (Proposition 9 in the paper).

The prior is where a model helps. The Aalen-Johansen predictive distribution of V (a Poisson-binomial) tightens the
sequence when interruptions are ignorable, and validity never depends on it. It is mixed with a uniform prior so
that no value of V has negligible mass.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from .data import CENSORED, Runs
from .estimators import cif_curve, clopper_pearson_lower, clopper_pearson_upper


def _lchoose(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        out = gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
    return np.where((b < 0) | (b > a), -np.inf, out)


def poisson_binomial_pmf(p: np.ndarray) -> np.ndarray:
    """Exact pmf of a sum of independent Bernoulli(p_i) variables, on {0, ..., len(p)}."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for pi in p:
        pmf[1:] = pmf[1:] * (1 - pi) + pmf[:-1] * pi
        pmf[0] *= 1 - pi
    return pmf


def predictive_prior(p: np.ndarray, mix: float = 0.5) -> np.ndarray:
    """Mixture of a uniform prior and the Poisson-binomial(p) predictive distribution of V."""
    if not 0 < mix <= 1:
        raise ValueError("mix must be in (0, 1] so that every value of V keeps positive prior mass")
    n = len(p)
    return mix / (n + 1) + (1 - mix) * poisson_binomial_pmf(p)


def wor_confidence_sequence(N: int, outcomes, alpha: float = 0.01, prior=None) -> tuple[np.ndarray, np.ndarray]:
    """Confidence sequence for the number of ones V among N units sampled without replacement.

    Prior-posterior-ratio construction (Waudby-Smith & Ramdas, 2020). Returns integer arrays ``lower`` and
    ``upper`` of length ``len(outcomes) + 1``; entry k bounds V after the first k draws (entry 0 is [0, N]).
    ``P(lower_k <= V <= upper_k for all k) >= 1 - alpha`` for any fixed prior with full support. The bounds are
    running intersections, so they never widen.
    """
    v = np.arange(N + 1)
    if prior is None:
        prior = np.full(N + 1, 1.0 / (N + 1))
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (N + 1,) or np.any(prior <= 0):
        raise ValueError("prior must be a positive vector over {0, ..., N}")
    logprior = np.log(prior / prior.sum())
    k_max = len(outcomes)
    lower = np.zeros(k_max + 1, dtype=np.int64)
    upper = np.full(k_max + 1, N, dtype=np.int64)
    log_alpha = np.log(alpha)
    lf = gammaln(np.arange(N + 2) + 1.0)  # lf[k] = log k!
    s = 0
    for k in range(1, k_max + 1):
        s += int(outcomes[k - 1])
        f = k - s
        ok = (v >= s) & (N - v >= f)
        a, b = np.where(ok, v - s, 0), np.where(ok, N - v - f, 0)
        # log hypergeometric likelihood of s ones in k draws, up to a constant in v
        ll = np.where(ok, lf[np.where(ok, v, 0)] - lf[a] + lf[np.where(ok, N - v, 0)] - lf[b], -np.inf)
        inside = np.nonzero(ll - logsumexp(logprior + ll) > log_alpha)[0]
        lower[k] = max(lower[k - 1], inside.min())
        upper[k] = min(upper[k - 1], inside.max())
    return lower, upper


def certification_path(runs: Runs, order, outcomes, alpha: float = 0.05, alpha_wor: float = 0.01,
                       prior: str | np.ndarray = "predictive", mix: float = 0.5, horizon: int | None = None) -> dict:
    """Anytime-valid one-sided bounds for the violation risk after each resumption.

    Args:
        runs: phase-1 data.
        order: indices of interrupted runs in the uniformly random order in which they are resumed (a prefix of a
            random permutation of all interrupted runs is fine).
        outcomes: eventual violation (0/1) of each resumed run, aligned with ``order``. Count a run that is still
            unresolved at the horizon as a violation to stay conservative.
        alpha: total error rate; ``alpha_wor`` of it is spent on the confidence sequence for V and the rest on the
            Clopper-Pearson step.
        prior: "predictive" (Aalen-Johansen predictive distribution mixed with uniform), "uniform", or an explicit
            positive vector over {0, ..., N}.

    Returns a dict whose ``upper`` (``lower``) array holds, at entry k, a bound that is valid simultaneously for
    every k with probability >= 1 - alpha: ``P(rho <= upper_k for all k) >= 1 - alpha``.
    """
    cens = np.nonzero(runs.status == CENSORED)[0]
    N, n, n1 = len(cens), runs.n, runs.n_violation
    order = np.asarray(order, dtype=np.int64)
    if len(order) != len(outcomes):
        raise ValueError("order and outcomes must have the same length")
    if not set(order.tolist()) <= set(cens.tolist()) or len(set(order.tolist())) != len(order):
        raise ValueError("order must list distinct interrupted runs")
    if not 0 < alpha_wor < alpha:
        raise ValueError("need 0 < alpha_wor < alpha")
    if isinstance(prior, str) and prior == "predictive":
        curve = cif_curve(runs)
        p = np.array([curve.conditional_risk(c, horizon) for c in runs.time[cens]])
        pr = predictive_prior(p, mix)
    elif isinstance(prior, str) and prior == "uniform":
        pr = None
    else:
        pr = np.asarray(prior, dtype=float)
    v_lo, v_hi = wor_confidence_sequence(N, np.asarray(outcomes, dtype=int), alpha_wor, pr)
    a_cp = alpha - alpha_wor
    cache_u: dict[int, float] = {}
    cache_l: dict[int, float] = {}
    upper = np.array([cache_u.setdefault(int(h), clopper_pearson_upper(n1 + int(h), n, a_cp)) for h in v_hi])
    lower = np.array([cache_l.setdefault(int(lo), clopper_pearson_lower(n1 + int(lo), n, a_cp)) for lo in v_lo])
    return {"upper": upper, "lower": lower, "v_lower": v_lo, "v_upper": v_hi, "n": n, "n_violation": n1,
            "n_interrupted": N, "alpha": alpha, "alpha_wor": alpha_wor}


def first_crossing(path: dict, tau: float, side: str = "certify") -> int | None:
    """Number of resumptions after which the claim ``rho <= tau`` is certified (or refuted), else None."""
    hit = np.nonzero(path["upper"] <= tau)[0] if side == "certify" else np.nonzero(path["lower"] > tau)[0]
    return int(hit[0]) if hit.size else None
