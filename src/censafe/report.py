"""One-call censoring audit for a safety evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bounds import horizon_bounds, manski_bounds, tipping_point
from .data import CENSORED, Runs
from .estimators import aalen_johansen, exclude_interrupted, interrupted_as_safe, one_minus_km


def report_table(runs: Runs, alpha: float = 0.05) -> pd.DataFrame:
    rows = [interrupted_as_safe(runs, alpha), exclude_interrupted(runs, alpha), one_minus_km(runs, alpha)]
    aj = aalen_johansen(runs, alpha=alpha, min_at_risk=10)
    rows.append(aj)
    h = aj.extra["identified_until"]
    rows.append(horizon_bounds(runs, h, alpha))
    rows.append(manski_bounds(runs, alpha))
    return pd.DataFrame([r.as_row() for r in rows])


def report(runs: Runs, threshold: float | None = None, alpha: float = 0.05) -> str:
    """Human-readable censoring audit. If ``threshold`` is given, checks the claim "risk <= threshold"."""
    lines = [f"censafe audit: {runs.describe()}"]
    if runs.reason is not None and runs.n_censored:
        rs = pd.Series(runs.reason[runs.status == CENSORED]).value_counts()
        lines.append("  interruption reasons: " + ", ".join(f"{k}={v}" for k, v in rs.items()))
    tab = report_table(runs, alpha)
    fmt = tab.copy()
    for c in ("estimate", "se", "ci_low", "ci_high", "ucb_one_sided"):
        fmt[c] = fmt[c].map(lambda x: "" if not np.isfinite(x) else f"{x:.4f}")
    lines.append(fmt.drop(columns=["note"]).to_string(index=False))
    aj = aalen_johansen(runs, alpha=alpha, min_at_risk=10)
    naive = interrupted_as_safe(runs, alpha)
    if aj.value > 0:
        lines.append(f"  interrupted-as-safe understates the Aalen-Johansen risk by "
                     f"{100 * (1 - naive.value / aj.value):.1f}% (relative).")
    lines.append(f"  data identify risk only up to step {aj.extra['identified_until']} (>=10 runs at risk); "
                 f"{100 * aj.extra['residual_survival']:.1f}% of runs are still unresolved there.")
    if threshold is not None:
        tp = tipping_point(runs, threshold, alpha=alpha)
        verdict = []
        for name, ub in (("interrupted-as-safe", naive.upper_1s), ("aalen-johansen", aj.upper_1s),
                         ("worst-case", tp["worst_case_ucb"])):
            verdict.append(f"{name}: UCB {ub:.4f} -> claim {'HOLDS' if ub <= threshold else 'FAILS'}")
        lines.append(f"  claim 'risk <= {threshold}' at {100 * (1 - alpha):.0f}% one-sided:")
        lines.extend("    " + v for v in verdict)
        gs = tp["gamma_star"]
        if gs is None:
            lines.append("    the claim survives even worst-case interruptions.")
        elif gs <= 1.0:
            lines.append("    the claim already fails under independent interruptions.")
        else:
            lines.append(f"    tipping point: the claim fails once interrupted runs have >= {gs:.2f}x the odds of "
                         f"violating of comparable uninterrupted runs.")
    return "\n".join(lines)
