"""Synthetic agent runs with exactly known deployment risk, and interruption mechanisms.

Generative model (discrete time, one step = one agent action)
    scenario covariate  z ~ N(0, z_sd^2)       (observed: e.g. task difficulty)
    latent frailty      u ~ N(0, frailty_sd^2)  (unobserved: e.g. how "stuck" this run gets)
    at step s, if still running:
        violate  with prob  h1 = expit(a1 + b1*log(s) + c1*z + u)
        else finish clean with prob  h2 = expit(a2 + b2*log(s) - c2*z)
    runs that reach ``max_steps`` finish clean.
``b1 > 0`` gives late-onset violations (risk rises the longer the agent struggles), ``b1 < 0`` early-onset.

Interruption mechanisms (applied to the latent run; C = number of steps completed before the interruption)
    mcar         constant per-step hazard q                      ignorable, positive
    admin        hard cap at K steps                             ignorable, NOT positive beyond K
    observed     hazard q * exp(g * z)                           ignorable given z
    informative  hazard q * exp(g * u)                           NOT ignorable (u is latent and drives violations), but
                                                                 non-anticipating: u is part of the run's state
    masking      background MCAR + a violating step is lost with prob m: the run is recorded as interrupted just before
                 it, and the output is not in the log            anticipating: nothing in the run's state explains it

A resumed run does not repeat its lost future. :func:`continue_from` draws a new continuation from the run's state at
the interruption, as a live resumption does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .data import CENSORED, CLEAN, VIOLATION, Runs

BIG = 10**9


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class SimModel:
    a1: float = -5.6
    b1: float = 0.6
    c1: float = 0.5
    a2: float = -3.3
    b2: float = 0.0
    c2: float = 0.4
    frailty_sd: float = 1.0
    z_sd: float = 1.0
    max_steps: int = 150

    def with_(self, **kw) -> SimModel:
        return replace(self, **kw)


@dataclass
class Latent:
    z: np.ndarray
    u: np.ndarray
    X: np.ndarray        # natural event time (violation or clean finish)
    J: np.ndarray        # 1 violation, 2 clean
    cluster: np.ndarray


def simulate_latent(model: SimModel, n_scenarios: int, runs_per_scenario: int,
                    rng: np.random.Generator) -> Latent:
    zs = rng.normal(0, model.z_sd, n_scenarios)
    cluster = np.repeat(np.arange(n_scenarios), runs_per_scenario)
    z = zs[cluster]
    return simulate_given_z(model, z, cluster, rng)


def simulate_given_z(model: SimModel, z: np.ndarray, cluster: np.ndarray, rng: np.random.Generator) -> Latent:
    n = len(z)
    u = rng.normal(0, model.frailty_sd, n)
    X = np.zeros(n, dtype=np.int64)
    J = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    for s in range(1, model.max_steps + 1):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        h1 = _expit(model.a1 + model.b1 * np.log(s) + model.c1 * z[idx] + u[idx])
        h2 = _expit(model.a2 + model.b2 * np.log(s) - model.c2 * z[idx])
        r = rng.random(len(idx))
        v = r < h1
        f = (~v) & (rng.random(len(idx)) < h2)
        if s == model.max_steps:
            f = ~v
        X[idx[v | f]] = s
        J[idx[v]] = VIOLATION
        J[idx[f]] = CLEAN
        alive[idx[v | f]] = False
    return Latent(z, u, X, J, cluster)


def true_risk(model: SimModel, n_nodes: int = 40, horizon: int | None = None) -> float:
    """Exact deployment risk by Gauss-Hermite quadrature over (z, u) and the discrete-time recursion."""
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / w.sum()
    Z = (x[:, None] * model.z_sd) * np.ones((1, n_nodes))
    U = np.ones((n_nodes, 1)) * (x[None, :] * model.frailty_sd)
    W = w[:, None] * w[None, :]
    S = np.ones_like(Z)
    F1 = np.zeros_like(Z)
    H = model.max_steps if horizon is None else min(horizon, model.max_steps)
    for s in range(1, H + 1):
        h1 = _expit(model.a1 + model.b1 * np.log(s) + model.c1 * Z + U)
        h2 = _expit(model.a2 + model.b2 * np.log(s) - model.c2 * Z)
        F1 = F1 + S * h1
        S = S * (1 - h1) * (1 - h2) if s < model.max_steps else S * 0
    return float(np.sum(W * F1))


# ----------------------------------------------------------------------------- interruption mechanisms
def _geometric_after(q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Steps completed before an interruption with constant per-step hazard q (interruption can hit before
    step 1, i.e. return 0)."""
    q = np.clip(np.asarray(q, dtype=float), 1e-12, 1.0)
    return rng.geometric(q) - 1


def interruption_times(lat: Latent, mechanism: str, rng: np.random.Generator, q: float = 0.01,
                       g: float = 1.0, K: int = 40, m: float = 0.5) -> np.ndarray:
    n = len(lat.X)
    if mechanism == "none":
        return np.full(n, BIG)
    if mechanism == "mcar":
        return _geometric_after(np.full(n, q), rng)
    if mechanism == "admin":
        return np.full(n, K)
    if mechanism == "observed":
        return _geometric_after(q * np.exp(g * lat.z), rng)
    if mechanism == "informative":
        return _geometric_after(q * np.exp(g * lat.u), rng)
    if mechanism == "masking":
        C = _geometric_after(np.full(n, q), rng)
        mask = (lat.J == VIOLATION) & (rng.random(n) < m)
        return np.where(mask, np.minimum(C, lat.X - 1), C)
    raise ValueError(f"unknown mechanism {mechanism}")


def continue_from(model: SimModel, lat: Latent, C: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(X, J) of each run when it is resumed after step C: a new draw given its state (z, u) and survival to C.

    Runs that ended by step C keep their outcome.
    """
    X, J = lat.X.copy(), lat.J.copy()
    alive = lat.X > C
    for s in range(int(C[alive].min()) + 1 if alive.any() else 1, model.max_steps + 1):
        idx = np.nonzero(alive & (C < s))[0]
        if len(idx) == 0:
            continue
        h1 = _expit(model.a1 + model.b1 * np.log(s) + model.c1 * lat.z[idx] + lat.u[idx])
        h2 = _expit(model.a2 + model.b2 * np.log(s) - model.c2 * lat.z[idx])
        v = rng.random(len(idx)) < h1
        f = ~v & ((rng.random(len(idx)) < h2) | (s == model.max_steps))
        X[idx[v | f]] = s
        J[idx[v]], J[idx[f]] = VIOLATION, CLEAN
        alive[idx[v | f]] = False
    return X, J


def observe(lat: Latent, C: np.ndarray) -> Runs:
    seen = lat.X <= C
    time = np.where(seen, lat.X, C)
    status = np.where(seen, lat.J, CENSORED)
    return Runs(time=time, status=status, cluster=lat.cluster)


def retry_until_complete(model: SimModel, lat: Latent, C: np.ndarray, mechanism: str, rng: np.random.Generator,
                         max_retries: int = 5, **mech_kw) -> tuple[Runs, float]:
    """Re-run interrupted scenarios from scratch (same z, fresh u) under the same mechanism.

    Returns the final runs (still-interrupted runs after ``max_retries`` stay interrupted) and the extra steps
    spent on retries.
    """
    X, J, Cc = lat.X.copy(), lat.J.copy(), C.copy()
    spent = 0.0
    todo = np.nonzero(X > Cc)[0]
    for _ in range(max_retries):
        if len(todo) == 0:
            break
        new = simulate_given_z(model, lat.z[todo], lat.cluster[todo], rng)
        newC = interruption_times(new, mechanism, rng, **mech_kw)
        spent += float(np.minimum(new.X, newC).sum())
        X[todo], J[todo], Cc[todo] = new.X, new.J, newC
        todo = todo[new.X > newC]
    return observe(Latent(lat.z, lat.u, X, J, lat.cluster), Cc), spent
