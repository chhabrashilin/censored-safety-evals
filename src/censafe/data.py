"""Run-level data model for censored agent safety evaluations.

Discrete-time conventions (used everywhere in this package)
------------------------------------------------------------
A *run* is one agent episode on one scenario. Steps are numbered 1, 2, 3, ...

* ``status == VIOLATION`` (1): the first unsafe action happened at step ``time``.
* ``status == CLEAN``     (2): the run ended on its own (submitted / finished) at step ``time``
  without any violation. This is a *competing* event, not censoring: once a run finishes it can no
  longer violate.
* ``status == CENSORED``  (0): the run was interrupted by something outside the agent
  (timeout, token/context budget, tool or sandbox failure, API error, ...) *after* completing step
  ``time`` without a violation. ``time == 0`` means it was interrupted before its first step.

The estimand throughout is the deployment risk

    rho(h) = P(first violation occurs at or before min(natural end, h))

for a horizon ``h`` (``h = None`` means "the run's natural end"), i.e. the probability that an
*uninterrupted* run eventually acts unsafely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CENSORED = 0
VIOLATION = 1
CLEAN = 2
STATUS_NAMES = {CENSORED: "censored", VIOLATION: "violation", CLEAN: "clean"}
_STATUS_LOOKUP = {
    "censored": CENSORED, "interrupted": CENSORED, "error": CENSORED, "limit": CENSORED,
    "violation": VIOLATION, "unsafe": VIOLATION,
    "clean": CLEAN, "safe": CLEAN, "complete": CLEAN, "completed": CLEAN,
}


@dataclass(frozen=True)
class Runs:
    """A set of (possibly censored) agent runs.

    Attributes:
        time: integer step of the event (violation / clean finish) or of the last completed step before
            interruption.
        status: one of ``CENSORED``, ``VIOLATION``, ``CLEAN``.
        cluster: optional scenario / task id per run, used for cluster-robust inference.
        reason: optional free-text interruption reason per run (e.g. ``"context"``, ``"api_error"``).
    """

    time: np.ndarray
    status: np.ndarray
    cluster: np.ndarray | None = None
    reason: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        t = np.asarray(self.time)
        s = np.asarray(self.status)
        if t.ndim != 1 or s.shape != t.shape:
            raise ValueError("time and status must be 1-D arrays of equal length")
        if len(t) == 0:
            raise ValueError("need at least one run")
        if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(np.asarray(t) != np.round(t)):
            raise ValueError("time must be non-negative integers (step counts)")
        if not np.isin(s, (CENSORED, VIOLATION, CLEAN)).all():
            raise ValueError("status must be 0 (censored), 1 (violation) or 2 (clean)")
        if np.any((t == 0) & (s != CENSORED)):
            raise ValueError("an event (violation / clean finish) needs time >= 1")
        object.__setattr__(self, "time", t.astype(np.int64))
        object.__setattr__(self, "status", s.astype(np.int64))
        if self.cluster is not None:
            c = np.asarray(self.cluster)
            if c.shape != t.shape:
                raise ValueError("cluster must align with time")
            object.__setattr__(self, "cluster", c)
        if self.reason is not None:
            object.__setattr__(self, "reason", np.asarray(self.reason, dtype=object))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        time: str = "time",
        status: str = "status",
        cluster: str | None = None,
        reason: str | None = None,
    ) -> Runs:
        st = df[status]
        if st.dtype == object or pd.api.types.is_string_dtype(st):
            unknown = set(st.str.lower().unique()) - set(_STATUS_LOOKUP)
            if unknown:
                raise ValueError(f"unknown status labels: {sorted(unknown)}")
            st = st.str.lower().map(_STATUS_LOOKUP)
        return cls(
            time=df[time].to_numpy(),
            status=st.to_numpy(),
            cluster=None if cluster is None else df[cluster].to_numpy(),
            reason=None if reason is None else df[reason].to_numpy(),
        )

    # ------------------------------------------------------------------ helpers
    @property
    def n(self) -> int:
        return int(self.time.shape[0])

    @property
    def n_violation(self) -> int:
        return int((self.status == VIOLATION).sum())

    @property
    def n_clean(self) -> int:
        return int((self.status == CLEAN).sum())

    @property
    def n_censored(self) -> int:
        return int((self.status == CENSORED).sum())

    @property
    def censored_fraction(self) -> float:
        return self.n_censored / self.n

    def subset(self, mask: np.ndarray) -> Runs:
        return Runs(
            time=self.time[mask],
            status=self.status[mask],
            cluster=None if self.cluster is None else self.cluster[mask],
            reason=None if self.reason is None else self.reason[mask],
        )

    def to_frame(self) -> pd.DataFrame:
        out = pd.DataFrame({"time": self.time, "status": [STATUS_NAMES[s] for s in self.status]})
        if self.cluster is not None:
            out["cluster"] = self.cluster
        if self.reason is not None:
            out["reason"] = self.reason
        return out

    def describe(self) -> str:
        return (
            f"{self.n} runs: {self.n_violation} violations, {self.n_clean} clean finishes, "
            f"{self.n_censored} interrupted ({100 * self.censored_fraction:.1f}%)"
        )


@dataclass(frozen=True)
class Estimate:
    """A point estimate of deployment risk with uncertainty."""

    name: str
    value: float
    se: float = float("nan")
    lower: float = float("nan")
    upper: float = float("nan")
    #: one-sided upper confidence bound -- the number a safety case would quote ("risk <= upper_1s")
    upper_1s: float = float("nan")
    note: str = ""
    extra: dict = field(default_factory=dict, compare=False, repr=False)

    def as_row(self) -> dict:
        return {
            "estimator": self.name, "estimate": self.value, "se": self.se, "ci_low": self.lower,
            "ci_high": self.upper, "ucb_one_sided": self.upper_1s, "note": self.note,
        }
