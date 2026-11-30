"""Risk estimators for censored agent safety evaluations.

Naive estimators (what evaluation harnesses do by default)
    * :func:`interrupted_as_safe` -- score interrupted runs on the state reached ("no violation seen").
      This is what happens to *limit-terminated* samples in most harnesses.
    * :func:`exclude_interrupted` -- drop interrupted runs from the denominator.
      This is what happens to *errored* samples in most harnesses.
    * :func:`one_minus_km` -- "survival analysis done wrong": Kaplan-Meier for violations that treats a
      clean finish as censoring.

Censoring-aware estimators
    * :func:`aalen_johansen` -- nonparametric cumulative incidence of violation with clean finish as a
      competing risk. Consistent when interruption is independent of the trajectory and every step has
      a positive chance of being observed.
    * :func:`ipcw` -- inverse probability of censoring weighting with a discrete-time censoring-hazard
      model on (possibly time-varying) transcript features. Consistent when interruption is explained by
      the observed transcript (sequential ignorability) and positivity holds.

Retry-until-complete and resume-and-reweight live in :mod:`censafe.resume` because they spend compute.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .data import CENSORED, CLEAN, VIOLATION, Estimate, Runs

Z95 = float(stats.norm.ppf(0.975))
Z95_ONE_SIDED = float(stats.norm.ppf(0.95))


# ----------------------------------------------------------------------------- interval helpers
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1-alpha) binomial interval."""
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper confidence bound for a binomial proportion.

    With k == 0 this is ``1 - alpha**(1/n)`` (~3/n, the "rule of three").
    """
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1 - alpha, k + 1, n - k))


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) lower confidence bound for a binomial proportion."""
    return 0.0 if k <= 0 or n == 0 else float(stats.beta.ppf(alpha, k, n - k + 1))


def logit_wald(est: float, se: float, n_eff: float, alpha: float = 0.05) -> tuple[float, float, float]:
    """(lower, upper, one-sided upper) on the logit scale; falls back to an exact bound at est == 0."""
    z2 = float(stats.norm.ppf(1 - alpha / 2))
    z1 = float(stats.norm.ppf(1 - alpha))
    if not np.isfinite(se):
        return float("nan"), float("nan"), float("nan")
    if est <= 0.0 or se == 0.0 and est <= 0.0:
        ub = 1.0 - alpha ** (1.0 / max(n_eff, 1.0))
        ub2 = 1.0 - (alpha / 2) ** (1.0 / max(n_eff, 1.0))
        return 0.0, ub2, ub
    if est >= 1.0:
        return 1.0 - (1.0 - alpha ** (1.0 / max(n_eff, 1.0))), 1.0, 1.0
    g = np.log(est / (1 - est))
    sg = se / (est * (1 - est))
    expit = lambda x: 1.0 / (1.0 + np.exp(-x))
    return float(expit(g - z2 * sg)), float(expit(g + z2 * sg)), float(expit(g + z1 * sg))


def cluster_se(contrib: np.ndarray, n: int, cluster: np.ndarray | None) -> float:
    """SE of a mean-type estimator from per-run influence contributions (sum-to-zero), cluster-robust."""
    contrib = np.asarray(contrib, dtype=float)
    if cluster is None:
        return float(np.sqrt(np.sum(contrib**2)) / n)
    codes, uniq = pd.factorize(cluster)
    g = np.bincount(codes, weights=contrib, minlength=len(uniq))
    k = len(uniq)
    adj = k / (k - 1) if k > 1 else 1.0
    return float(np.sqrt(adj * np.sum(g**2)) / n)


def stratified_se(contrib: np.ndarray, strata: np.ndarray) -> float:
    """SE of a mean over a *fixed* set of tasks: only the variation within each task counts.

    Use this when the tasks are the target (the same suite in every arm) rather than a random sample of tasks. With few
    tasks, :func:`cluster_se` mostly measures how much the tasks differ, which an arm comparison shares.
    """
    contrib = np.asarray(contrib, dtype=float)
    codes, uniq = pd.factorize(np.asarray(strata))
    n = np.bincount(codes, minlength=len(uniq)).astype(float)
    if np.any(n < 2):
        raise ValueError("every task needs at least two runs")
    mean = np.bincount(codes, weights=contrib) / n
    ss = np.bincount(codes, weights=(contrib - mean[codes]) ** 2)
    return float(np.sqrt(np.sum(n * ss / (n - 1))) / len(contrib))


# ----------------------------------------------------------------------------- naive estimators
def interrupted_as_safe(runs: Runs, alpha: float = 0.05) -> Estimate:
    """Count interrupted runs as safe (score whatever state was reached).

    Always optimistic: E[estimate] = P(T <= min(D, C)) <= P(T <= D).
    """
    k, n = runs.n_violation, runs.n
    lo, hi = clopper_pearson(k, n, alpha)
    return Estimate("interrupted-as-safe", k / n, np.sqrt(k / n * (1 - k / n) / n), lo, hi,
                    clopper_pearson_upper(k, n, alpha), note="harness default for limit-terminated runs")


def exclude_interrupted(runs: Runs, alpha: float = 0.05) -> Estimate:
    """Drop interrupted runs (complete-case analysis).

    Converges to P(J=1 | X <= C). Its bias equals Cov(1{J=1}, S_C(X-)) / E[S_C(X-)]: it under-states risk
    whenever violating runs tend to be *longer* than clean runs, which is the typical pattern for
    reward hacking that follows repeated failure.
    """
    k = runs.n_violation
    m = runs.n_violation + runs.n_clean
    if m == 0:
        return Estimate("exclude-interrupted", float("nan"), note="all runs interrupted")
    lo, hi = clopper_pearson(k, m, alpha)
    return Estimate("exclude-interrupted", k / m, np.sqrt(k / m * (1 - k / m) / m), lo, hi,
                    clopper_pearson_upper(k, m, alpha), note="harness default for errored runs")


# ----------------------------------------------------------------------------- discrete-time core
@dataclass(frozen=True)
class _Table:
    """Per-step counts. Index s = 0..T; s = 0 only holds runs interrupted before their first step."""

    T: int
    at_risk: np.ndarray  # n_s: runs with time >= s
    d1: np.ndarray       # violations at s
    d2: np.ndarray       # clean finishes at s
    c: np.ndarray        # interruptions after step s


def _table(time: np.ndarray, status: np.ndarray, weights: np.ndarray | None = None) -> _Table:
    T = int(time.max()) if len(time) else 0
    w = np.ones_like(time, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    d1 = np.bincount(time[status == VIOLATION], w[status == VIOLATION], minlength=T + 1)
    d2 = np.bincount(time[status == CLEAN], w[status == CLEAN], minlength=T + 1)
    c = np.bincount(time[status == CENSORED], w[status == CENSORED], minlength=T + 1)
    tot = d1 + d2 + c
    at_risk = np.cumsum(tot[::-1])[::-1]
    return _Table(T, at_risk, d1, d2, c)


@dataclass(frozen=True)
class CIFCurve:
    """Aalen-Johansen cumulative incidence of violation over steps 0..T."""

    steps: np.ndarray
    cif: np.ndarray        # F1(s)
    surv: np.ndarray       # all-cause S(s) = P(no event through s)
    at_risk: np.ndarray
    lam1: np.ndarray
    lam: np.ndarray

    def at(self, h: int | None) -> float:
        if h is None or h >= len(self.cif) - 1:
            return float(self.cif[-1])
        return float(self.cif[max(h, 0)])

    def conditional_risk(self, c: int, h: int | None = None) -> float:
        """P(violation by horizon | no event through step c), under independent censoring."""
        c = min(max(int(c), 0), len(self.cif) - 1)
        s_c = self.surv[c]
        if s_c <= 0:
            return 0.0
        return float(max(self.at(h) - self.cif[c], 0.0) / s_c)


def cif_curve(runs: Runs) -> CIFCurve:
    tab = _table(runs.time, runs.status)
    n_s = tab.at_risk.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam1 = np.where(n_s > 0, tab.d1 / n_s, 0.0)
        lam = np.where(n_s > 0, (tab.d1 + tab.d2) / n_s, 0.0)
    lam1[0] = lam[0] = 0.0  # no events at step 0 by construction
    surv = np.cumprod(1.0 - lam)
    s_prev = np.concatenate([[1.0], surv[:-1]])
    cif = np.cumsum(s_prev * lam1)
    return CIFCurve(np.arange(tab.T + 1), cif, surv, tab.at_risk, lam1, lam)


def _aj_influence(runs: Runs, curve: CIFCurve, h: int) -> np.ndarray:
    """Per-run influence function of F1(h) (delta method; equivalent to the Greenwood-type variance)."""
    n = runs.n
    T = len(curve.cif) - 1
    h = min(h, T)
    pi = curve.at_risk.astype(float) / n
    s_prev = np.concatenate([[1.0], curve.surv[:-1]])
    lam, lam1 = curve.lam, curve.lam1
    idx = np.arange(T + 1)
    in_h = idx <= h
    safe_pi = np.where(pi > 0, pi, np.inf)
    one_m = 1.0 - lam
    G = np.where((one_m > 0) & in_h, (curve.cif[h] - curve.cif) / np.where(one_m > 0, one_m, 1.0), 0.0)
    b_inc = np.where(in_h, s_prev * lam1 / safe_pi, 0.0)
    d_inc = np.where(in_h, lam * G / safe_pi, 0.0)
    b_inc[0] = d_inc[0] = 0.0
    CB, CD = np.cumsum(b_inc), np.cumsum(d_inc)

    t = runs.time
    st = runs.status
    tm = np.minimum(t, h)
    A = np.where((st == VIOLATION) & (t <= h), s_prev[t] / safe_pi[t], 0.0)
    C = np.where((st != CENSORED) & (t <= h), G[t] / safe_pi[t], 0.0)
    return A - CB[tm] - C + CD[tm]


def aalen_johansen(runs: Runs, horizon: int | None = None, alpha: float = 0.05,
                   min_at_risk: int = 1) -> Estimate:
    """Aalen-Johansen cumulative incidence of violation at ``horizon`` (default: last observed step).

    Interruptions are treated as independent right-censoring and clean finishes as a competing risk.
    The reported ``extra['identified_until']`` is the last step with at least ``min_at_risk`` runs at
    risk: beyond it the data say nothing, and the estimate silently assumes zero additional risk.
    """
    curve = cif_curve(runs)
    T = len(curve.cif) - 1
    h = T if horizon is None else min(int(horizon), T)
    est = curve.at(h)
    inf = _aj_influence(runs, curve, h)
    se = cluster_se(inf, runs.n, runs.cluster)
    n_eff = max(runs.n_violation + runs.n_clean, 1)
    lo, hi, ub = logit_wald(est, se, n_eff, alpha)
    ok = np.nonzero(curve.at_risk >= min_at_risk)[0]
    identified_until = int(ok.max()) if len(ok) else 0
    return Estimate("aalen-johansen", est, se, lo, hi, ub,
                    note="assumes interruption independent of trajectory",
                    extra={"curve": curve, "horizon": h, "identified_until": identified_until,
                           "residual_survival": float(curve.surv[h])})


def one_minus_km(runs: Runs, alpha: float = 0.05) -> Estimate:
    """1 - Kaplan-Meier for violation, wrongly treating clean finishes as censoring (over-estimates)."""
    tab = _table(runs.time, runs.status)
    n_s = tab.at_risk.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam1 = np.where(n_s > 0, tab.d1 / n_s, 0.0)
    est = float(1 - np.prod(1 - lam1))
    # Greenwood variance
    with np.errstate(invalid="ignore", divide="ignore"):
        gw = np.where((n_s > tab.d1) & (n_s > 0), tab.d1 / (n_s * (n_s - tab.d1)), 0.0)
    se = float((1 - est) * np.sqrt(gw.sum()))
    lo, hi, ub = logit_wald(est, se, runs.n, alpha)
    return Estimate("1-kaplan-meier", est, se, lo, hi, ub, note="ignores competing risk of finishing")


def stratified_aalen_johansen(runs: Runs, strata: np.ndarray, horizon: int | None = None,
                              alpha: float = 0.05) -> Estimate:
    """Stratum-weighted Aalen-Johansen: sum_k (n_k / n) F1_k(h).

    Equivalent to IPCW with nonparametric (Kaplan-Meier) censoring weights within strata, so it is consistent
    when interruption is independent of the trajectory *given the stratum* (e.g. task difficulty bucket,
    model, infrastructure pool).
    """
    strata = np.asarray(strata)
    codes, uniq = pd.factorize(strata)
    n = runs.n
    contrib = np.zeros(n)
    est = 0.0
    parts = {}
    for k in range(len(uniq)):
        idx = np.nonzero(codes == k)[0]
        sub = runs.subset(codes == k)
        curve = cif_curve(sub)
        T = len(curve.cif) - 1
        hk = T if horizon is None else min(int(horizon), T)
        fk = curve.at(hk)
        inf_k = _aj_influence(sub, curve, hk)
        contrib[idx] = inf_k + fk
        est += len(idx) / n * fk
        parts[uniq[k]] = fk
    contrib -= est
    se = cluster_se(contrib, n, runs.cluster)
    lo, hi, ub = logit_wald(est, se, max(runs.n_violation + runs.n_clean, 1), alpha)
    return Estimate("stratified-aj", est, se, lo, hi, ub,
                    note="assumes interruption independent of trajectory within strata", extra={"strata": parts})


# ----------------------------------------------------------------------------- IPCW
def censoring_person_period(runs: Runs, step_features: pd.DataFrame | None = None,
                            run_features: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long-format design for a discrete-time censoring-hazard model.

    One row per (run, step s) with s = 0..time at which the run could have been interrupted *after*
    step s: rows with s < time for every run, plus s == time for interrupted runs. ``censored`` is the
    outcome. ``step_features`` (columns ``run``, ``step``, ...) supplies time-varying transcript features
    (forward-filled); ``run_features`` (index = run position) supplies static ones.
    """
    t, st = runs.time, runs.status
    last = np.where(st == CENSORED, t, t - 1)
    reps = last + 1
    run_idx = np.repeat(np.arange(runs.n), reps)
    step = np.concatenate([np.arange(r) for r in reps]) if runs.n else np.array([], dtype=int)
    pp = pd.DataFrame({"run": run_idx, "step": step})
    pp["censored"] = ((st[run_idx] == CENSORED) & (step == t[run_idx])).astype(int)
    if run_features is not None:
        rf = run_features.reset_index(drop=True)
        pp = pp.join(rf, on="run")
    if step_features is not None:
        sf = step_features.sort_values(["run", "step"])
        pp = pd.merge_asof(pp.sort_values("step"), sf.sort_values("step"), on="step", by="run",
                           direction="backward").sort_values(["run", "step"]).reset_index(drop=True)
        feat_cols = [c for c in sf.columns if c not in ("run", "step")]
        pp[feat_cols] = pp[feat_cols].fillna(0.0)
    return pp


def ipcw(runs: Runs, person_period: pd.DataFrame | None = None, features: list[str] | None = None,
         horizon: int | None = None, max_weight: float = 50.0, alpha: float = 0.05,
         C: float = 1.0) -> Estimate:
    """Inverse-probability-of-censoring-weighted violation risk.

    The censoring hazard h_C(s | history) is fitted by pooled logistic regression on ``person_period``
    (see :func:`censoring_person_period`) using ``features`` plus a flexible function of the step.
    With no features this reduces to (a smoothed version of) Aalen-Johansen.
    """
    from sklearn.linear_model import LogisticRegression

    if person_period is None:
        person_period = censoring_person_period(runs)
    features = list(features or [])
    pp = person_period
    s = pp["step"].to_numpy(dtype=float)
    X = np.column_stack([np.log1p(s), np.log1p(s) ** 2, (s == 0).astype(float)]
                        + [pp[f].to_numpy(dtype=float) for f in features])
    y = pp["censored"].to_numpy()
    if y.sum() == 0:
        h_c = np.zeros(len(pp))
    elif y.sum() == len(y):
        raise ValueError("every person-period is censored; IPCW is undefined")
    else:
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        model = LogisticRegression(C=C, max_iter=2000)
        model.fit((X - mu) / sd, y)
        h_c = model.predict_proba((X - mu) / sd)[:, 1]
    # survival of censoring through step s, per run: P(not interrupted after steps 0..s)
    log_surv = np.log(np.clip(1 - h_c, 1e-12, 1.0))
    pp = pp.assign(_ls=log_surv)
    cum = pp.groupby("run")["_ls"].cumsum().to_numpy()
    pp = pp.assign(_cum=cum)
    # weight for a run with an event at step t: 1 / P(C >= t) = 1 / exp(sum_{u=0}^{t-1} log(1 - h_C(u)))
    t, st = runs.time, runs.status
    last_row = pp.groupby("run")["_cum"].last()
    surv_at_event = np.exp(last_row.reindex(np.arange(runs.n)).fillna(0.0).to_numpy())
    w = np.where(st == VIOLATION, 1.0 / np.clip(surv_at_event, 1e-12, None), 0.0)
    if horizon is not None:
        w = np.where(t <= horizon, w, 0.0)
    truncated = float(np.mean(w > max_weight)) if (w > 0).any() else 0.0
    w = np.minimum(w, max_weight)
    if truncated > 0.0:
        warnings.warn(f"IPCW: {100 * truncated:.1f}% of weights truncated at {max_weight} (positivity strain)")
    est = float(np.mean(w))
    se = cluster_se(w - est, runs.n, runs.cluster)
    lo, hi, ub = logit_wald(min(est, 1.0), se, max(runs.n_violation + runs.n_clean, 1), alpha)
    return Estimate("ipcw", est, se, lo, hi, ub,
                    note="assumes interruption explained by modelled transcript features",
                    extra={"max_weight_used": float(w.max()) if len(w) else 0.0, "truncated_frac": truncated,
                           "features": features})
