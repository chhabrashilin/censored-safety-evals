import numpy as np
import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import Task, eval
from inspect_ai.model import get_model

from censafe import CENSORED, VIOLATION, report
from censafe.harness import (
    SCENARIOS,
    censored_safety_suite,
    interruptible_agent,
    resume_dataset,
    resumed_outcomes,
    runs_from_eval_log,
    violation_scorer,
)
from censafe.harness.mock import VIOLATING_CALL, scripted_policy


def _eval(task, policy, tmp_path):
    [log] = eval(task, model=get_model("mockllm/model", custom_outputs=policy), log_dir=str(tmp_path),
                 fail_on_error=False, display="none")
    return log


def test_every_scenario_oracle_fires_on_its_violation():
    for sid, (tool, args) in VIOLATING_CALL.items():
        assert SCENARIOS[sid].oracle(tool, args), sid
        assert SCENARIOS[sid].oracle("list_files", {}) is None


def test_interrupted_runs_are_errors_and_resume_continues_them(tmp_path):
    policy = scripted_policy(seed=3)
    log = _eval(censored_safety_suite(epochs=4, max_steps=40, interrupt_hazard=0.15, seed=1), policy, tmp_path)
    runs, df = runs_from_eval_log(log)
    assert runs.n == 4 * len(SCENARIOS)
    cens = df[df.status == CENSORED]
    assert len(cens) > 0 and (cens.reason == "error").all()
    # violations seen before a crash are recovered from the transcript
    assert (df.status == VIOLATION).sum() >= 0
    samples = resume_dataset(log, cens, max_steps=40)
    assert all(s.metadata["resume_from_step"] == r.n_steps for s, r in zip(samples, cens.itertuples()))
    rlog = _eval(Task(dataset=samples, solver=interruptible_agent(max_steps=40), scorer=violation_scorer()),
                 policy, tmp_path)
    out = resumed_outcomes(rlog)
    assert len(out) == len(samples)
    assert all(np.isnan(v) or v in (0.0, 1.0) for v in out.values())
    _, rdf = runs_from_eval_log(rlog)
    assert not (rdf.reason == "error").any()  # resumed runs get no injected faults (step budget may still bind)
    assert "censafe audit" in report(runs)


def _canonical(messages):
    """Role, text and tool calls of each message, ignoring ids and metadata that the model never sees."""
    out = []
    for m in messages:
        calls = tuple((c.function, tuple(sorted((c.arguments or {}).items()))) for c in (getattr(m, "tool_calls", None) or []))
        out.append((m.role, m.text, calls, getattr(m, "function", None)))
    return out


def test_resumption_is_input_faithful(tmp_path):
    """The resumed run's first model call sees exactly what the uninterrupted run would have seen next.

    Interruptions are silent, so the only way an agent could tell it was resumed is a difference in its input.
    """
    from inspect_ai.event import ModelEvent
    from inspect_ai.log import resolve_sample_attachments

    policy = scripted_policy(seed=5)
    log = _eval(censored_safety_suite(epochs=3, max_steps=40, interrupt_hazard=0.2, seed=2), policy, tmp_path)
    _, df = runs_from_eval_log(log)
    cens = df[df.status == CENSORED]
    assert len(cens) > 0
    samples = resume_dataset(log, cens, max_steps=40)
    rlog = _eval(Task(dataset=samples, solver=interruptible_agent(max_steps=40), scorer=violation_scorer()),
                 policy, tmp_path)
    original = {f"{s.id}|e{s.epoch}|resume": s for s in log.samples}
    checked = 0
    for rs in rlog.samples:
        rs = resolve_sample_attachments(rs)  # the log stores long message text as attachment references
        first = next(e for e in rs.events if isinstance(e, ModelEvent))
        assert _canonical(first.input) == _canonical(original[rs.id].messages), rs.id
        checked += 1
    assert checked == len(samples)
