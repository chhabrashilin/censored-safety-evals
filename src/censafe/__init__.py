"""censafe: censoring-aware risk estimation for AI agent safety evaluations.

Interrupted runs are not safe runs. When an agent run is cut short by a timeout, a token budget, a tool or
sandbox failure, or an API error, the evaluation never sees what the agent would have done next. Evaluation
harnesses by default either score such runs on the state reached (counting them as safe) or drop them, and
both understate risk whenever unsafe behaviour tends to appear late in long trajectories.

Quick start::

    from censafe import Runs, report
    runs = Runs(time=steps, status=status)   # status: 0 interrupted, 1 violation, 2 clean finish
    print(report(runs, threshold=0.05))
"""

from .bounds import delta_adjusted, horizon_bounds, manski_bounds, tipping_point
from .data import CENSORED, CLEAN, VIOLATION, Estimate, Runs
from .estimators import (
    aalen_johansen,
    censoring_person_period,
    cif_curve,
    exclude_interrupted,
    interrupted_as_safe,
    ipcw,
    one_minus_km,
    stratified_aalen_johansen,
)
from .report import report, report_table
from .resume import neyman_inclusion, plan_resumption, resume_reweight

__all__ = [
    "CENSORED",
    "CLEAN",
    "VIOLATION",
    "Estimate",
    "Runs",
    "aalen_johansen",
    "censoring_person_period",
    "cif_curve",
    "delta_adjusted",
    "exclude_interrupted",
    "horizon_bounds",
    "interrupted_as_safe",
    "ipcw",
    "manski_bounds",
    "neyman_inclusion",
    "one_minus_km",
    "plan_resumption",
    "report",
    "report_table",
    "resume_reweight",
    "stratified_aalen_johansen",
    "tipping_point",
]
__version__ = "0.1.0"
