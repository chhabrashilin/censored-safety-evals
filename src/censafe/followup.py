"""Interval estimates for a uniform resumption sample that stay honest when events are rare.

Two sources of randomness separate the data from the risk ``rho``:

1. *Which interrupted runs were resumed.* Of ``N`` interrupted runs, ``k`` were chosen uniformly at random and
   ``K`` of those went on to violate. Given the eventual outcomes, ``K`` is hypergeometric in the unknown number
   ``V`` of interrupted runs that would violate. This step is design-based: it is exact for any interruption
   mechanism and unaffected by clustering of runs within tasks.
2. *Which runs happened.* Under faithful resumption ``n_1 + V`` is the number of violations among ``n`` uninterrupted
   runs: ``Binomial(n, rho)`` for independent runs, and by Hoeffding (1956) at least as concentrated when the runs
   cover a *fixed* set of tasks with different risks.

Two ways of combining the steps are provided.

* ``method="exact"`` splits ``alpha`` (Bonferroni). Coverage is guaranteed in finite samples.
* ``method="melded"`` (default) melds the two confidence distributions (Fay, Proschan & Brittain, 2015). It is about
  as narrow as a Wald interval when violations are common and, unlike Wald, keeps its coverage when they are rare
  (``scripts/interval_study.py`` checks this by exact enumeration and by simulation). There is no general proof.

Wald intervals are unsafe here. The resumed violations are few and each carries weight ``1/pi``, so the variance is
estimated from the same handful of events as the mean, and when none is observed the estimated variance is zero.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.special import betainc, gammaln

from .estimators import clopper_pearson_upper


@lru_cache(maxsize=4096)
def _hyper_tails(N: int, k: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """P(H <= K) and P(H >= K) for H ~ Hypergeometric(N, v, k), for every v in 0..N."""
    v = np.arange(N + 1)
    if k == 0:
        return np.ones(N + 1), np.ones(N + 1)
    if (K + 1) * (N + 1) > 2_000_000:
        return stats.hypergeom.cdf(K, N, v, k), stats.hypergeom.sf(K - 1, N, v, k)
    lf = gammaln(np.arange(N + 1) + 1.0)
    j = np.arange(K + 1)[:, None]
    a, b = v[None, :] - j, N - v[None, :] - k + j  # violators and others left unsampled
    ok = (a >= 0) & (b >= 0)
    logp = lf[v] - lf[j] + lf[N - v] - lf[k - j] - (lf[N] - lf[k] - lf[N - k])
    pmf = np.exp(np.where(ok, logp - lf[np.where(ok, a, 0)] - lf[np.where(ok, b, 0)], -np.inf))
    return np.clip(pmf.sum(0), 0.0, 1.0), np.clip(1.0 - pmf[:-1].sum(0), 0.0, 1.0)


def v_bounds(N: int, k: int, K: int, alpha: float) -> tuple[int, int]:
    """Exact one-sided (1-alpha) lower and upper bounds on the number of violators among ``N`` interrupted runs."""
    if not 0 <= K <= k <= N:
        raise ValueError("need 0 <= K <= k <= N")
    le, ge = _hyper_tails(int(N), int(k), int(K))
    return int(np.nonzero(ge > alpha)[0].min()), int(np.nonzero(le > alpha)[0].max())


def _cp_upper(x: float, n: float, a: float) -> float:
    if float(x).is_integer() and float(n).is_integer():
        return clopper_pearson_upper(int(x), int(n), a)
    return 1.0 if x >= n else float(stats.beta.ppf(1 - a, x + 1, n - x))


def _cp_lower(x: float, n: float, a: float) -> float:
    return 0.0 if x <= 0 else float(stats.beta.ppf(a, x, n - x + 1))


def _mixture_quantile(w: np.ndarray, a: np.ndarray, b: np.ndarray, q: float) -> float:
    """q-quantile of sum_v w_v Beta(a_v, b_v), where a = 0 is a point mass at 0 and b = 0 a point mass at 1."""
    keep = w > 1e-13
    w, a, b = w[keep], a[keep], b[keep]
    at0, at1, ok = a <= 0, (b <= 0) & (a > 0), (a > 0) & (b > 0)
    if w[at0].sum() >= q:
        return 0.0
    base = float(w[at0].sum())
    if base + w[ok].sum() < q or (at1.any() and not ok.any()):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if base + float(w[ok] @ betainc(a[ok], b[ok], mid)) < q:
            lo = mid
        else:
            hi = mid
    return hi


def followup_bounds(n: int, n1: int, N: int, k: int, K: int, alpha: float = 0.05, method: str = "melded",
                    deff: float = 1.0) -> dict:
    """Confidence bounds for the violation risk from counts.

    Args:
        n, n1: runs, and violations observed before any interruption.
        N, k, K: interrupted runs, resumed runs (a uniform random subset), and resumed runs that went on to violate
            (count an unresolved resumed run as a violation).
        method: ``"melded"`` or ``"exact"``.
        deff: design effect of the ``n`` runs: 1 for independent runs or a fixed task suite, larger when tasks are a
            random sample and each was run several times (see :func:`design_effect`). The follow-up step needs none.

    Returns ``lower``/``upper`` (two-sided, level 1-alpha) and ``lower_1s``/``upper_1s`` (one-sided, level 1-alpha).
    """
    n, n1, N, k, K = int(n), int(n1), int(N), int(k), int(K)
    if n <= 0 or n1 < 0 or N < 0 or n1 + N > n or not 0 <= K <= k <= N:
        raise ValueError("inconsistent counts")
    if deff < 1:
        raise ValueError("deff must be >= 1")
    le, ge = _hyper_tails(N, k, K)
    v = np.arange(N + 1)
    ne, x = n / deff, (n1 + v) / deff
    if method == "exact":
        def up(a: float) -> float:
            av = a / 5.0 if k < N else 0.0  # nothing left to bound once every interrupted run was resumed
            return _cp_upper(x[int(v[le > av].max()) if k < N else K], ne, a - av)

        def low(a: float) -> float:
            av = a / 5.0 if k < N else 0.0
            return _cp_lower(x[int(v[ge > av].min()) if k < N else K], ne, a - av)
    elif method == "melded":
        w_up = le - np.append(le[1:], 0.0)  # upper confidence distribution of V
        w_lo = ge - np.append(0.0, ge[:-1])  # lower confidence distribution of V

        def up(a: float) -> float:
            return _mixture_quantile(w_up, x + 1, ne - x, 1 - a)

        def low(a: float) -> float:
            return _mixture_quantile(w_lo, x, ne - x + 1, a)
    else:
        raise ValueError("method must be 'melded' or 'exact'")
    return {"lower": low(alpha / 2), "upper": up(alpha / 2), "lower_1s": low(alpha), "upper_1s": up(alpha),
            "method": method, "deff": float(deff), "n": n, "n_violation": n1, "n_interrupted": N, "n_resumed": k,
            "resumed_violations": K}


def compare_followup(a: dict, b: dict, alpha: float = 0.05, method: str = "melded") -> dict:
    """Difference between the violation (or success) risks of two agents, each evaluated with a resumption sample.

    ``a`` and ``b`` hold the counts ``n``, ``n1``, ``N``, ``k``, ``K`` of :func:`followup_bounds`; the two evaluations must be
    independent. The estimate of each risk is ``(n1 + N K / k) / n``, so the difference is unbiased under the assumptions of
    resumption, however differently the two agents were interrupted.

    * ``method="melded"``: the MOVER interval (Zou & Donner, 2008) built from the two melded intervals. It has no general
      proof (``scripts/comparison_study.py`` checks it).
    * ``method="exact"``: the corners of the box of two exact intervals at level ``1 - alpha / 2``. Its coverage is
      guaranteed in finite samples, and it is wider.
    """
    out = []
    for c in (a, b):
        n, n1, N, k, K = (int(c[x]) for x in ("n", "n1", "N", "k", "K"))
        if N > 0 and k == 0:
            raise ValueError("resume at least one interrupted run of each agent")
        f = followup_bounds(n, n1, N, k, K, alpha if method == "melded" else alpha / 2, method)
        out.append(((n1 + (N * K / k if k else 0.0)) / n, f["lower"], f["upper"]))
    (pa, la, ua), (pb, lb, ub) = out
    d = pa - pb
    if method == "melded":
        lower = d - float(np.hypot(max(pa - la, 0.0), max(ub - pb, 0.0)))
        upper = d + float(np.hypot(max(ua - pa, 0.0), max(pb - lb, 0.0)))
    else:
        lower, upper = la - ub, ua - lb
    return {"estimate_a": pa, "estimate_b": pb, "difference": d, "lower": max(lower, -1.0), "upper": min(upper, 1.0),
            "method": method}


def certification_power(n: int, n1: int, N: int, k: int, V: int, threshold: float, alpha: float = 0.05,
                        method: str = "melded") -> float:
    """Probability that resuming ``k`` of ``N`` interrupted runs certifies ``rho <= threshold`` if ``V`` would violate."""
    out = 0.0
    for K in range(max(0, k - (N - V)), min(k, V) + 1):
        if followup_bounds(n, n1, N, k, K, alpha, method)["upper_1s"] > threshold:
            break  # the bound grows with K
        out += float(stats.hypergeom.pmf(K, N, V, k))
    return out


def plan_followup(runs_n: int, n1: int, N: int, threshold: float, expected_rate: float, power: float = 0.8,
                  alpha: float = 0.05, method: str = "melded") -> dict:
    """Smallest number of interrupted runs to resume so that a true claim ``rho <= threshold`` is certified.

    ``expected_rate`` is a guess of the share of interrupted runs that will go on to violate (for example the mean of the
    Aalen-Johansen predictions). Returns ``k = None`` if not even full follow-up reaches the power.
    """
    V = round(expected_rate * N)

    def pw(k: int) -> float:
        return certification_power(runs_n, n1, N, k, V, threshold, alpha, method)

    full = pw(N)
    if full < power:
        return {"k": None, "power": full, "expected_violators": V, "n_interrupted": N}
    lo, hi = 0, N  # power is close to monotone in k; bisect, then step over local dips
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if pw(mid) >= power else (mid + 1, hi)
    return {"k": lo, "power": pw(lo), "expected_violators": V, "n_interrupted": N}


def design_effect(y: np.ndarray, noise: float, cluster: np.ndarray | None, alpha: float = 0.05) -> float:
    """Design effect of task clustering on the violation *count*, for use in :func:`followup_bounds`.

    ``y`` holds per-run Horvitz-Thompson contributions and ``noise`` an unbiased estimate of the part of their summed
    squared deviations that comes from random resumption, which clustering does not inflate. As in Korn & Graubard
    (1998) the ratio also carries a t-versus-normal factor, so that a handful of tasks is not treated as many.
    """
    if cluster is None:
        return 1.0
    y = np.asarray(y, dtype=float)
    _, codes = np.unique(np.asarray(cluster), return_inverse=True)
    J, n = int(codes.max()) + 1, len(y)
    if J == n:
        return 1.0
    if J < 2:
        raise ValueError("cluster-robust inference needs at least two tasks")
    r = y - y.mean()
    iid = float(np.sum(r**2))
    clu = float(np.sum(np.bincount(codes, weights=r) ** 2)) * J / (J - 1)
    ratio = (clu - noise) / (iid - noise) if iid - noise > 1e-9 else 1.0
    t = (stats.t.ppf(1 - alpha / 2, J - 1) / stats.norm.ppf(1 - alpha / 2)) ** 2
    return float(max(ratio * t, 1.0))


def task_level_upper(y: np.ndarray, pi_min: float, cluster: np.ndarray | None = None, alpha: float = 0.05,
                     rng: np.random.Generator | None = None, n_orders: int = 20) -> float:
    """Non-asymptotic upper bound on the risk when tasks are a *random sample* and each is run several times.

    ``y`` are Horvitz-Thompson contributions: 1 for a violation, 0 for a clean run, ``Y/pi`` for a resumed run and 0
    for an interrupted run that was not resumed, with inclusion probabilities fixed in advance and at least
    ``pi_min``. Task totals are independent and bounded, so a betting e-value (Waudby-Smith & Ramdas, 2024) tests each
    candidate risk without a normal approximation. The e-value is averaged over random task orders (an average of
    e-values is an e-value). Valid for any interruption mechanism, and looser than the other bounds.
    """
    y = np.asarray(y, dtype=float)
    rng = rng or np.random.default_rng(0)
    if cluster is None:
        tot, size = y, np.ones(len(y))
    else:
        _, codes = np.unique(np.asarray(cluster), return_inverse=True)
        tot, size = np.bincount(codes, weights=y), np.bincount(codes).astype(float)
    J, b = len(tot), 1.0 / pi_min
    share, z = size / size.max(), tot / (size.max() * b)  # 0 <= z <= share <= 1
    plans = []
    for _ in range(n_orders):
        o = rng.permutation(J)
        x = z[o]
        dev = (x - (0.5 / b + np.cumsum(x)) / (np.arange(J) + 2.0)) ** 2
        var = (0.25 / b**2 + np.concatenate([[0.0], np.cumsum(dev)[:-1]])) / (np.arange(J) + 1.0)  # predictable
        plans.append((x, share[o], np.sqrt(2 * np.log(1 / alpha) / (J * np.maximum(var, 1e-10)))))

    def log_e(rho: float) -> float:
        c = rho / b  # E[c * share - x] = 0 at the true risk
        logs = [float(np.sum(np.log1p(np.minimum(lam, 0.5 / (1 - c)) * (c * s - x)))) for x, s, lam in plans]
        return float(np.logaddexp.reduce(logs) - np.log(len(logs)))

    thr = np.log(1 / alpha)
    lo, hi = min(max(float(y.mean()), 0.0), 1.0 - 1e-9), 1.0 - 1e-9
    if log_e(hi) < thr:
        return 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if log_e(mid) >= thr else (mid, hi)
    return hi
