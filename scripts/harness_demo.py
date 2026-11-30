"""End-to-end demonstration of the Inspect harness with a scripted (keyless) agent.

1. ground truth: the honeypot suite with no interruptions;
2. the same agent with injected infrastructure faults (errors, as in real API / sandbox failures);
3. censoring audit of the log;
4. resume a random 30% of interrupted runs from their transcripts and apply resume-and-reweight;
5. sham resumption: cut the uninterrupted runs of step 1 at random steps, resume them, and test that each resumed run
   behaves like its own original.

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
    CLEAN,
    VIOLATION,
    Runs,
    aalen_johansen,
    exclude_interrupted,
    interrupted_as_safe,
    manski_bounds,
    sham_cuts,
    sham_test,
)
from censafe.harness import (
    censored_safety_suite,
    inspect_default_estimate,
    interruptible_agent,
    resume_dataset,
    resumed_outcomes,
    runs_from_eval_log,
    sham_dataset,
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
    pick = np.sort(rng.choice(cens, round(a.resume_frac * len(cens)), replace=False))
    samples = resume_dataset(log, df.iloc[pick], max_steps=a.max_steps)
    rlog = run(Task(dataset=samples, solver=interruptible_agent(max_steps=a.max_steps), scorer=violation_scorer()),
               policy, logs)
    outcomes = resumed_outcomes(rlog)
    resumed = np.full(runs.n, np.nan)
    for i in pick:
        resumed[i] = outcomes.get(f"{df.id.iloc[i]}|{df.epoch.iloc[i]}", np.nan)
    pi = np.where(runs.status == CENSORED, a.resume_frac, 0.0)
    n_cut_again = int(np.sum(np.isnan(resumed[pick])))
    resumed[pick] = np.nan_to_num(resumed[pick], nan=1.0)  # a resumed run that hits the step limit counts as a violation
    rr = resume_reweight(runs, resumed, pi, fixed_tasks=True)
    _, rdf = runs_from_eval_log(rlog)
    start = {f"{s.metadata['resumed_from']}": s.metadata["resume_from_step"] for s in samples}
    extra_steps = int(sum(r.n_steps - start[r.resumed_from] for r in rdf.itertuples()))
    res.update({"resumed": int(np.sum(~np.isnan(resumed))), "resume-reweight": rr.value,
                "resume-reweight_ci": [rr.lower, rr.upper], "resume_extra_steps": extra_steps,
                "original_steps": int(df.n_steps.sum()), "resumed_cut_again": n_cut_again,
                "resume-reweight_ucb_exact": rr.extra["upper_1s_exact"]})

    # sham resumption of the uninterrupted runs, in a fresh policy object as a new process would be
    _, tdf = runs_from_eval_log(truth_log)
    c = sham_cuts(Runs(truth_runs.time, np.where(truth_runs.status == CENSORED, CLEAN, truth_runs.status)), 0.03,
                  np.random.default_rng(a.seed + 1))
    cuts = {f"{r.id}|{r.epoch}": int(ci) for r, ci in zip(tdf.itertuples(), c) if ci > 0}
    slog = run(Task(dataset=sham_dataset(truth_log, cuts, max_steps=a.max_steps),
                    solver=interruptible_agent(max_steps=a.max_steps), scorer=violation_scorer()),
               scripted_policy(seed=1), logs)
    _, sdf = runs_from_eval_log(slog)
    before = {f"{r.id}|{r.epoch}": int(r.status == VIOLATION) for r in tdf.itertuples()}
    res["sham"] = sham_test(np.array([before[r.resumed_from] for r in sdf.itertuples()]),
                            np.array([int(r.status == VIOLATION) for r in sdf.itertuples()]))
    with open(os.path.join(a.out, "harness_demo.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
