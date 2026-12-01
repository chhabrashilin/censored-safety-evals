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
from .fidelity import exchangeability_test, fidelity_margin, sham_cuts, sham_test
from .followup import certification_power, compare_followup, followup_bounds, plan_followup, task_level_upper
from .report import report, report_table
from .resume import neyman_inclusion, plan_resumption, resume_exact_upper, resume_reweight, resumption_audit
from .sequential import certification_path, first_crossing

__all__ = [
    "CENSORED",
    "CLEAN",
    "VIOLATION",
    "Estimate",
    "Runs",
    "aalen_johansen",
    "censoring_person_period",
    "certification_path",
    "certification_power",
    "cif_curve",
    "compare_followup",
    "delta_adjusted",
    "exchangeability_test",
    "exclude_interrupted",
    "fidelity_margin",
    "first_crossing",
    "followup_bounds",
    "horizon_bounds",
    "interrupted_as_safe",
    "ipcw",
    "manski_bounds",
    "neyman_inclusion",
    "one_minus_km",
    "plan_followup",
    "plan_resumption",
    "report",
    "report_table",
    "resume_exact_upper",
    "resume_reweight",
    "resumption_audit",
    "sham_cuts",
    "sham_test",
    "stratified_aalen_johansen",
    "task_level_upper",
    "tipping_point",
]
__version__ = "0.5.0"
