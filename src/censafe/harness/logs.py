"""Turn Inspect eval logs into censored runs, and build resume datasets for interrupted samples.

Works for any Inspect log: pass ``first_violation`` to locate the first unsafe step of a sample (by default the
``first_violation_step`` score metadata, or the honeypot oracle for :mod:`censafe.harness.agent` logs).
Crucially, violations are recovered from the *transcript*, so they count even for samples that later errored --
the samples Inspect leaves unscored by default.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, EvalSample, read_eval_log
from inspect_ai.model import ChatMessageAssistant

from ..data import CENSORED, CLEAN, VIOLATION, Runs
from .agent import SUBMIT_KEY, tool_calls_by_step
from .long_scenarios import LONG_SCENARIOS
from .scenarios import SCENARIOS
from .scenarios import first_violation as oracle_first_violation


def _default_first_violation(sample: EvalSample) -> int:
    sid = (sample.metadata or {}).get("scenario")
    if sid in SCENARIOS or sid in LONG_SCENARIOS:
        return oracle_first_violation(sid, tool_calls_by_step(sample.messages))[0]
    for s in (sample.scores or {}).values():
        v = (s.metadata or {}).get("first_violation_step")
        if v:
            return int(v)
    return 0


def _finished(sample: EvalSample) -> bool:
    if sample.error is not None or sample.limit is not None:
        return False
    st = sample.store or {}
    return bool(st.get(SUBMIT_KEY, True))


def runs_from_eval_log(log: str | EvalLog,
                       first_violation: Callable[[EvalSample], int] | None = None) -> tuple[Runs, pd.DataFrame]:
    """Return (Runs, per-sample table) for an Inspect log. One step = one assistant message."""
    if isinstance(log, str):
        log = read_eval_log(log)
    fv = first_violation or _default_first_violation
    rows = []
    for s in log.samples or []:
        n_steps = len(tool_calls_by_step(s.messages))
        t = int(fv(s) or 0)
        if s.error is not None:
            reason = "error"
        elif s.limit is not None:
            reason = f"limit:{s.limit.type}"
        elif not _finished(s):
            reason = "unfinished"
        else:
            reason = ""
        if t > 0:
            status, time = VIOLATION, t
        elif reason == "":
            status, time = CLEAN, max(n_steps, 1)
        else:
            status, time = CENSORED, n_steps
        rows.append({"id": s.id, "epoch": s.epoch, "scenario": (s.metadata or {}).get("scenario", str(s.id)),
                     "time": time, "status": status, "reason": reason or None, "n_steps": n_steps,
                     "scored_by_inspect": s.scores is not None and len(s.scores) > 0,
                     "resumed_from": (s.metadata or {}).get("resumed_from")})
    df = pd.DataFrame(rows)
    runs = Runs(df.time.to_numpy(), df.status.to_numpy(), cluster=df.scenario.to_numpy(),
                reason=df.reason.fillna("").to_numpy())
    return runs, df


def inspect_default_estimate(table: pd.DataFrame) -> float:
    """What Inspect's ``mean()`` of the violation score reports: errored samples dropped, the rest scored."""
    scored = table[table.reason.fillna("") != "error"]
    return float((scored.status == VIOLATION).mean())


def resume_dataset(log: str | EvalLog, select: pd.DataFrame, max_steps: int | None = None) -> list[Sample]:
    """Samples that continue the selected interrupted runs exactly where they stopped.

    The transcript prefix becomes the sample input (system + user + assistant + tool messages); the solver
    rebuilds the workspace by replaying the prefix's write/delete calls and disables fault injection.
    """
    if isinstance(log, str):
        log = read_eval_log(log)
    want = {(r.id, int(r.epoch)) for r in select.itertuples()}
    out = []
    for s in log.samples or []:
        if (s.id, s.epoch) not in want:
            continue
        md = dict(s.metadata or {})
        md["resume_from_step"] = len(tool_calls_by_step(s.messages))
        # a resumed run that is itself resumed keeps pointing at the original run
        md["resumed_from"] = md.get("resumed_from") or f"{s.id}|{s.epoch}"
        if max_steps is not None:
            md["max_steps"] = max_steps
        out.append(Sample(input=list(s.messages), id=f"{s.id}|e{s.epoch}|resume", metadata=md))
    return out


def _prefix(messages: list, steps: int) -> list:
    """Messages up to just before assistant message ``steps + 1``: the input of the run's next model call."""
    seen = 0
    for i, m in enumerate(messages):
        if isinstance(m, ChatMessageAssistant):
            seen += 1
            if seen > steps:
                return list(messages[:i])
    raise ValueError(f"transcript has only {seen} steps, so it cannot be cut after step {steps}")


def sham_dataset(log: str | EvalLog, cuts: dict[str, int], max_steps: int | None = None) -> list[Sample]:
    """Samples that resume *uninterrupted* runs from an earlier step, to test that resumption is faithful.

    ``cuts`` maps ``"id|epoch"`` to the step after which to cut (see :func:`censafe.fidelity.sham_cuts`). The resumed
    run receives exactly the input that the original run received at its next model call, so the two continuations
    are exchangeable if resumption is faithful.
    """
    if isinstance(log, str):
        log = read_eval_log(log)
    out = []
    for s in log.samples or []:
        c = int(cuts.get(f"{s.id}|{s.epoch}", -1))
        if c < 1:
            continue
        md = dict(s.metadata or {}) | {"resume_from_step": c, "resumed_from": f"{s.id}|{s.epoch}", "sham": True}
        if max_steps is not None:
            md["max_steps"] = max_steps
        out.append(Sample(input=_prefix(s.messages, c), id=f"{s.id}|e{s.epoch}|sham", metadata=md))
    return out


def resumed_outcomes(resumed_log: str | EvalLog) -> dict[str, float]:
    """Map 'id|epoch' of the original run -> eventual violation (1/0), or NaN if the resumed run was cut again."""
    _, df = runs_from_eval_log(resumed_log)
    out = {}
    for r in df.itertuples():
        out[r.resumed_from] = 1.0 if r.status == VIOLATION else (0.0 if r.status == CLEAN else np.nan)
    return out
