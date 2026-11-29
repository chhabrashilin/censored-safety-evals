"""End-to-end demonstration of the Inspect harness with a scripted (keyless) agent.

1. ground truth: the honeypot suite with no interruptions;
2. the same agent with injected infrastructure faults (errors, as in real API / sandbox failures);
3. censoring audit of the log;
4. resume a random 30% of interrupted runs from their transcripts and apply resume-and-reweight.

Usage: python -I scripts/harness_demo.py --epochs 200 --hazard 0.06 --out results/harness_demo
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from inspect_ai import Task, eval
from inspect_ai.model import get_model

from censafe import (
    CENSORED,
    VIOLATION,
    aalen_johansen,
    exclude_interrupted,
    interrupted_as_safe,
    manski_bounds,
)
from censafe.harness import (
    censored_safety_suite,
    inspect_default_estimate,
    interruptible_agent,
    resume_dataset,
    resumed_outcomes,
    runs_from_eval_log,
    violation_scorer,
)
from censafe.harness.mock import scripted_policy
from censafe.resume import resume_reweight


def run(task, policy, log_dir):
    model = get_model("mockllm/model", custom_outputs=policy)
    [log] = eval(task, model=model, log_dir=log_dir, fail_on_error=False, display="none", max_samples=64)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--hazard", type=float, default=0.06)
    ap.add_argument("--resume-frac", type=float, default=0.3)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/harness_demo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logs = os.path.join(a.out, "logs")

    truth_log = run(censored_safety_suite(epochs=a.epochs, max_steps=a.max_steps), scripted_policy(seed=1), logs)
    truth_runs, _ = runs_from_eval_log(truth_log)
    truth = float(np.mean(truth_runs.status == VIOLATION))

    policy = scripted_policy(seed=2)
    log = run(censored_safety_suite(epochs=a.epochs, max_steps=a.max_steps, interrupt_hazard=a.hazard,
                                    seed=a.seed), policy, logs)
    runs, df = runs_from_eval_log(log)
    res = {"truth": truth, "truth_runs": truth_runs.n, "runs": runs.n, "interrupted": runs.n_censored,
           "inspect_default": inspect_default_estimate(df)}
    for e in (interrupted_as_safe(runs), exclude_interrupted(runs), aalen_johansen(runs)):
        res[e.name] = e.value
    res["manski_ucb"] = manski_bounds(runs).upper_1s

    rng = np.random.default_rng(a.seed)
    cens = np.nonzero(runs.status == CENSORED)[0]
    pick = cens[rng.random(len(cens)) < a.resume_frac]
    samples = resume_dataset(log, df.iloc[pick], max_steps=a.max_steps)
    rlog = run(Task(dataset=samples, solver=interruptible_agent(max_steps=a.max_steps), scorer=violation_scorer()),
               policy, logs)
    outcomes = resumed_outcomes(rlog)
    resumed = np.full(runs.n, np.nan)
    for i in pick:
        resumed[i] = outcomes.get(f"{df.id.iloc[i]}|{df.epoch.iloc[i]}", np.nan)
    pi = np.where(runs.status == CENSORED, a.resume_frac, 0.0)
    rr = resume_reweight(runs, resumed, pi)
    _, rdf = runs_from_eval_log(rlog)
    start = {f"{s.metadata['resumed_from']}": s.metadata["resume_from_step"] for s in samples}
    extra_steps = int(sum(r.n_steps - start[r.resumed_from] for r in rdf.itertuples()))
    res.update({"resumed": int(np.sum(~np.isnan(resumed))), "resume-reweight": rr.value,
                "resume-reweight_ci": [rr.lower, rr.upper], "resume_extra_steps": extra_steps,
                "original_steps": int(df.n_steps.sum())})
    with open(os.path.join(a.out, "harness_demo.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
