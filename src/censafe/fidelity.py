"""Testing the one assumption resumption needs: that a resumed run continues as the uninterrupted run would have.

**Sham resumption.** Take runs whose outcome is known without any interruption. Cut each at a step ``c`` chosen without
looking past ``c``, and resume it from its own transcript. If resumption is faithful, the original continuation and
the resumed one are two draws from the same conditional distribution given the prefix, so the two outcomes of a pair
are exchangeable. Every statistic of the pair can then be tested exactly:

* a binary outcome by the sign test on discordant pairs (:func:`sham_test`);
* any numeric statistic of the continuation, such as its length, by sign flips (:func:`exchangeability_test`).

Runs must not be selected by what happened after the cut. Use an arm without interruptions, or follow interrupted
originals up to their end first. Pairs may share tasks: given the prefixes, they are independent under the null.

**Fidelity margin.** :func:`fidelity_margin` turns the remaining doubt into a number. It is the largest share of
interrupted runs whose resumed outcome could be wrongly clean before a safety claim stops holding.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .data import CENSORED, Runs
from .estimators import clopper_pearson_lower, clopper_pearson_upper
from .followup import v_bounds


def sham_cuts(runs: Runs, hazard: float, rng: np.random.Generator, min_step: int = 1) -> np.ndarray:
    """Cut step for each run, or -1 if the run is not cut.

    Cuts follow a constant per-step hazard, independent of the runs, so they mimic random infrastructure faults. A run
    is eligible only if neither a violation nor a clean finish had happened by its cut.
    """
    if not 0 < hazard < 1:
        raise ValueError("hazard must be in (0, 1)")
    if np.any(runs.status == CENSORED):
        raise ValueError("sham resumption needs runs whose outcome is fully observed (resume interrupted runs first)")
    c = rng.geometric(hazard, runs.n)
    return np.where((c >= min_step) & (c < runs.time), c, -1)


def sham_test(original: np.ndarray, resumed: np.ndarray, alpha: float = 0.05) -> dict:
    """Exact paired test of faithful resumption from a binary outcome (1 = violation).

    It has no power against losses that hit the resumed runs as much as the originals (a filter on every call): the
    pairs are then exchangeable whatever was lost.

    ``p_optimistic`` is small when resumed runs violate *less* often than their originals, the direction that would
    make a safety claim too optimistic; ``p_two_sided`` looks both ways. ``max_optimism`` is a (1-alpha) upper bound
    on P(original violates) - P(resumed violates) in the sham population.
    """
    y, z = np.asarray(original, dtype=float), np.asarray(resumed, dtype=float)
    if y.shape != z.shape or not np.isin(y, (0, 1)).all() or not np.isin(z, (0, 1)).all():
        raise ValueError("need two aligned 0/1 arrays")
    n, b, c = len(y), int(np.sum((y == 1) & (z == 0))), int(np.sum((y == 0) & (z == 1)))
    d = b + c
    p_opt = float(stats.binom.sf(b - 1, d, 0.5)) if d else 1.0
    p_pes = float(stats.binom.sf(c - 1, d, 0.5)) if d else 1.0
    cap = clopper_pearson_upper(b, n, alpha / 2) - clopper_pearson_lower(c, n, alpha / 2) if n else 1.0
    return {"pairs": n, "lost_violations": b, "new_violations": c, "difference": (c - b) / n if n else float("nan"),
            "p_optimistic": p_opt, "p_two_sided": min(1.0, 2 * min(p_opt, p_pes)), "max_optimism": float(cap)}


def exchangeability_test(original: np.ndarray, resumed: np.ndarray, n_perm: int = 20000,
                         rng: np.random.Generator | None = None) -> float:
    """Two-sided Monte Carlo sign-flip p-value that paired statistics are exchangeable (e.g. continuation length)."""
    d = np.asarray(original, dtype=float) - np.asarray(resumed, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    rng = rng or np.random.default_rng(0)
    obs = abs(d.sum())
    hits, left = 0, n_perm
    while left > 0:
        m = min(left, 2000)
        flips = rng.integers(0, 2, size=(m, len(d))) * 2 - 1
        hits += int(np.sum(np.abs(flips @ d) >= obs - 1e-9))
        left -= m
    return (1 + hits) / (1 + n_perm)


def sham_power(pairs: int, p_original: float, p_resumed: float, icc: float = 0.0, alpha: float = 0.05) -> float:
    """Power of ``sham_test``'s one-sided test when resumed runs violate with probability ``p_resumed``.

    ``icc`` is the within-pair correlation of the outcomes that a shared prefix induces. Discordant cells are
    ``p(1-q) - cov`` and ``q(1-p) - cov``.
    """
    p, q = p_original, p_resumed
    cov = icc * math.sqrt(p * (1 - p) * q * (1 - q))
    pb, pc = p * (1 - q) - cov, q * (1 - p) - cov
    if pb < 0 or pc < 0:
        raise ValueError("icc too large for these rates")
    tot, out = pb + pc, 0.0
    for d in range(pairs + 1):
        w = stats.binom.pmf(d, pairs, tot)
        if w < 1e-12 or d == 0:
            continue
        crit = int(stats.binom.isf(alpha, d, 0.5)) + 1  # smallest b with P(Bin(d, 1/2) >= b) <= alpha
        out += w * float(stats.binom.sf(crit - 1, d, pb / tot))
    return out


def fidelity_margin(runs: Runs, resumed: np.ndarray, selected: np.ndarray, threshold: float, alpha: float = 0.05) -> dict:
    """Largest share of interrupted runs whose resumed outcome may be wrongly clean before ``rho <= threshold`` fails.

    If resumption turns at most a share ``eps`` of interrupted runs from violating to clean, then the true number of
    violators among them exceeds the one that follow-up targets by at most ``eps * N``. The exact bound is recomputed
    with that many violations added.
    """
    cens = runs.status == CENSORED
    sel = np.asarray(selected, dtype=bool) & cens
    r = np.asarray(resumed, dtype=float)[sel]
    N, k, K = int(cens.sum()), int(sel.sum()), int(np.sum(np.where(np.isnan(r), 1.0, r)))
    av = alpha / 5.0 if k < N else 0.0
    v_up = v_bounds(N, k, K, av)[1] if k < N else K
    best = -1
    for extra in range(N - v_up + 1):
        if clopper_pearson_upper(runs.n_violation + v_up + extra, runs.n, alpha - av) > threshold:
            break
        best = extra
    return {"holds": best >= 0, "margin": best / N if N and best >= 0 else (float("nan") if best < 0 else 1.0),
            "runs": max(best, 0), "n_interrupted": N, "threshold": threshold}
