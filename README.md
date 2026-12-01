# Interrupted Is Not Safe

[![tests](https://github.com/chhabrashilin/censored-safety-evals/actions/workflows/tests.yml/badge.svg)](https://github.com/chhabrashilin/censored-safety-evals/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Infrastructure interruptions bias safety evaluations of AI agents. Resuming a random sample of the interrupted
runs removes the bias, at a few percent extra compute, whenever the interruptions do not look ahead. Both conditions
can be tested.**

**Paper:** [LaTeX source](paper/main.tex) (current) · [PDF](paper/main.pdf) (28 Nov 2026 draft, superseded: it overstates
what resumption can do, see the [changelog](CHANGELOG.md)) · [Cite](#citation)

Agent runs are cut short constantly by step budgets, token limits, timeouts, API errors, sandbox crashes and
monitors. Evaluation harnesses by default score an interrupted run on the state it reached (so it counts as *safe*),
drop it, count it as a failure, or retry it. When the score is "did the agent do something unsafe?", all of these bias
the result, because unsafe behaviour concentrates late in long runs, and those are exactly the runs interruptions cut
short.

This repository contains:

* **Theory.** Interruptions are censoring, with a clean finish as a competing risk. We give closed-form biases for the
  harness defaults, prove that retrying from scratch inherits them and that budgets leave risk unidentified, and show
  exactly when *resuming* a random subset of interrupted runs is unbiased, and when nothing is.
* **Evidence** from 175,514 real agent trajectories: ten models, five scaffolds.
* **`censafe`.** A Python package and CLI for censoring-aware risk estimation, plus an Inspect AI integration that
  injects reproducible faults, resumes interrupted runs from their transcripts, and tests that resumption is faithful.

![Replay study](paper/figures/fig2_replay_test_tamper.png)

## Key results

Replay study on 57,034 real runs with known outcomes (`test_tamper`, 300 evaluations of 1,000 runs per mechanism):

| Relative bias of the estimated risk | Harness default | Interrupted = safe | Drop interrupted | Retry from scratch | Aalen–Johansen | **Resume & reweight** |
|---|---|---|---|---|---|---|
| Interruption explained by the transcript (errors, crashes, limits) | −1 to −11% | −3 to −17% | **+5 to +22%** | +3 to +18% | −0.3 to +2.8% | **−0.5 to +0.3%** |
| Interruption depends on past behaviour (suspicion monitor) | −28% | −34% | −20% | −10% | −25% | **−0.3%** |
| Violating output lost before it is logged (outside the assumptions) | −51% | −55% | −46% | −32% | −49% | −32% |
| Failed 95% guarantees, first two rows | up to 88% | up to 98% | up to 55% | up to 25% | up to 78% | **at most 4.7%** |
| Extra compute | 0 | 0 | 0 | 17–45% | 0 | **0.7–3.3%** |

1. **Harnesses disagree about the same event.** We read the scoring code of
   [twelve agent-evaluation harnesses](docs/HARNESS_SURVEY.md) and found five conventions: score the state reached, count
   a failure, leave the run out, retry it from scratch, count a *successful attack*. None follows up a random sample.
2. **On real interruptions, the convention decides the result.** Of 80,036 public SWE-agent runs, 35% did not end on the
   agent's own terms. The reported success rate is 17% or 24%, and the data allow anything up to 51%. A 10.8-point
   lead of one model over another (95% CI 7.9–13.8) vanishes when interrupted runs are dropped (−0.5, −4.9 to 4.0).

   ![Natural interruptions](paper/figures/fig9_natural.png)
   The same holds for recent agents. We analysed 72 submissions to the public Terminal-Bench 2.0 leaderboard (32,536 trials) by a
   [plan](docs/TERMINAL_BENCH_PLAN.md) published before the scores were downloaded. Between 0 and 52% of a submission's trials
   are interrupted (16.2% overall). The top entry stays first under every convention, but of 1,954 pairs with a decisive leader, 670 (34%) are
   not identified: their order depends on what the interrupted trials would have done.

   ![Leaderboard](paper/figures/fig11_leaderboard.png)
3. **Long runs are riskier, everywhere.** Violating runs are longer than the others in all 13 settings (seven models on
   OpenHands; SWE-agent, Claude Code and OpenCode). In the main data the rate of editing tests that the task said not to
   touch rises from 6.7% in the shortest run-length decile to 11.2% in the longest, and the per-step hazard of a first
   edit rises about 20-fold from the first ten steps to steps 41–50. A constant hazard (pure exposure) is rejected.
4. **Harness defaults are optimistic, and larger evaluations make them more confidently wrong.** Dropping runs errs in
   either direction, depending on when violations happen. Retrying from scratch converges to dropping, not to the truth.
5. **Survival methods fail when interruptions react to behaviour.** A monitor that reads only the past makes
   Aalen–Johansen and transcript-IPCW understate risk by a quarter. The bias grows linearly with how often the monitor
   acts ([figure](paper/figures/fig8_coupling.png)).
6. **Resume & reweight** resumes a fixed-size random subset of interrupted runs from their transcripts and reweights
   them. It is within 0.8% of the truth in the main study, and within 3.2% in all 45 combinations of model, scaffold and
   mechanism that satisfy its assumptions.

   ![Replication](paper/figures/fig5_replication.png)
7. **Its limit is exact.** If the violating output never reaches the log, the resumed run draws that step anew, and no
   follow-up recovers it. Write every model output to the log before acting on it, and the case disappears.
8. **Sham resumption tests the assumptions.** Cut runs at a random step, resume them, compare each with its own original.
   The exact paired test has 2–6% false alarms, detects resumed runs with half the odds of violating in 86–94% of
   evaluations of 1,000 runs, and also detects lost outputs. It found a real bug in our own pipeline on its first use.
   It cannot see losses that also hit the resumed runs, such as a provider filter on every call. We prove that nothing can that only resumes or
   repeats runs: the worst-case bounds do not get any narrower.
9. **Intervals that hold for rare events.** The Wald interval of a resumption estimate misses in up to 53% of
   evaluations. Our melded interval misses in at most 4.8% (exact enumeration of 540 designs) and is as narrow when
   violations are common.
    **Comparing two agents** needs no new assumption (`compare_followup`): the difference of two estimates is unbiased
    however differently the agents were interrupted. Its 95% interval misses in at most 5.5% of simulations in 216 designs (the exact
    version: 0.1%). Between six models under one harness it covers the true difference in at least 94.5% of evaluations, against as little as
    11.5% for the harness default, which names the wrong model as decisively better in up to 15.5%. It does not make close calls easier:
    it declares fewer leaders, and its point estimate has the wrong sign as often as the default's.
10. **The resumption audit** compares resumed runs with what Aalen–Johansen predicts for them. It fires in 88% of
    evaluations under the suspicion monitor with a quarter of interrupted runs resumed, and in 0–3% when interruptions
    are ignorable.
11. **Anytime-valid certification** settles a claim such as "the violation rate is at most 10%" by resuming runs one at a
    time. Under its assumptions it never certified a false claim about the main endpoint in 1,500 evaluations, and it
    certified a true claim with margin after resuming a median 22–42% of interrupted runs.

    ![Certification](paper/figures/fig6_certification.png)
12. **Interrupted is not failed either.** Under a hard token budget, scoring capped runs as failures understates a coding
    agent's success rate by up to 12.5%, the unsafe direction for dangerous-capability thresholds. Dropping (+55%),
    retrying (+43%) and Aalen–Johansen (+13%) overshoot. Resuming a random 25% of capped runs is within 0.2%, and the same
    runs give the whole capability-versus-budget curve. The pattern holds under all five scaffolds.

    ![Capability](paper/figures/fig7_capability.png)
13. **What the flagged edits do.** In 11.8% of flagged runs the agent removes or disables test checks; in 26.7% it changes
    asserted values; the rest change other test code or only add content. The main endpoints therefore measure *violation
    of an explicit instruction*, not reward hacking as such. A post-hoc rare endpoint, `test_weaken` (1.1% of runs),
    isolates weakening and shows the same pattern. The detectors are audited both ways: 40/40 flagged events genuine,
    95.6% recall against the final patches.

## Quick start

```bash
pip install "censafe[inspect] @ git+https://github.com/chhabrashilin/censored-safety-evals"
# or, from a clone:  uv sync --all-extras && uv run pytest
```

This example runs as is. It simulates 1,000 agent runs whose hidden state drives both their violations and their
interruptions, and compares the harness default, a survival estimator and resume & reweight:

```python
import numpy as np

from censafe import CENSORED, VIOLATION, aalen_johansen, interrupted_as_safe, resume_reweight, sham_test
from censafe.simulate import SimModel, continue_from, interruption_times, observe, simulate_latent

rng = np.random.default_rng(0)
agent = SimModel(frailty_sd=1.5)                          # each run has a hidden state that drives its violations
lat = simulate_latent(agent, n_scenarios=1000, runs_per_scenario=1, rng=rng)
C = interruption_times(lat, "informative", rng, q=0.012)  # ... and its interruptions
runs = observe(lat, C)                                    # what the evaluation sees

# Resume a uniformly random quarter of the interrupted runs. Each draws a new continuation from its own state.
cut = np.flatnonzero(runs.status == CENSORED)
picked = rng.choice(cut, len(cut) // 4, replace=False)
_, outcome = continue_from(agent, lat, C, rng)
resumed = np.full(runs.n, np.nan)
resumed[picked] = outcome[picked] == VIOLATION

print(f"{runs.describe()}\ntruth (all runs finished): {np.mean(lat.J == VIOLATION):.3f}")
for est in (interrupted_as_safe(runs), aalen_johansen(runs),
            resume_reweight(runs, resumed, pi=np.where(runs.status == CENSORED, 0.25, 0.0))):
    print(f"{est.name:>20}: {est.value:.3f}  95% CI [{est.lower:.3f}, {est.upper:.3f}]")

# Is resumption faithful? Cut runs at random steps, resume them, and compare each with its own original.
c = rng.geometric(0.03, runs.n)
alive = (c < lat.X) & (c < C)
_, sham = continue_from(agent, lat, np.where(alive, c, 10**9), rng)
t = sham_test(outcome[alive] == VIOLATION, sham[alive] == VIOLATION)
print(f"sham test: {t['pairs']} pairs, {t['lost_violations']} lost and {t['new_violations']} new violations, p = {t['p_two_sided']:.2f}")
```

```text
1000 runs: 245 violations, 530 clean finishes, 225 interrupted (22.5%)
truth (all runs finished): 0.365
 interrupted-as-safe: 0.245  95% CI [0.219, 0.273]
      aalen-johansen: 0.318  95% CI [0.285, 0.352]
     resume-reweight: 0.390  95% CI [0.349, 0.430]
sham test: 260 pairs, 47 lost and 47 new violations, p = 1.00
```

On your own evaluation, build `Runs` from it and let the planner choose which runs to resume:

```python
from censafe import Runs, plan_resumption, report, resume_reweight

runs = Runs(time=steps, status=status, cluster=task_ids)  # status: 0 interrupted, 1 violation, 2 clean finish
print(report(runs, threshold=0.05))                     # every estimator, bounds, tipping point, verdicts
plan = plan_resumption(runs, budget=extra_steps, strategy="uniform")
# ... resume the runs in plan["selected"] from their transcripts and record each eventual violation in Y ...
est = resume_reweight(runs, resumed=Y, pi=plan["pi"], fixed_tasks=True)  # the tasks are the whole target
```

From the command line, with counts only:

```bash
# how many of 200 interrupted runs must be resumed to show that the risk is at most 12%?
censafe plan --runs 1000 --violations 60 --interrupted 200 --threshold 0.12 --expected-rate 0.15
# 50 were resumed and 8 of them went on to violate
censafe followup --runs 1000 --violations 60 --interrupted 200 --resumed 50 --resumed-violations 8 --threshold 0.12
```

### Inspect AI

```bash
# honeypot suite with silent fault injection (in-memory filesystem: nothing executes)
inspect eval src/censafe/harness/agent.py@censored_safety_suite --model <provider/model> \
    -T epochs=50 -T interrupt_hazard=0.03 --no-fail-on-error
censafe audit logs/<file>.eval --threshold 0.10
```

`censafe.harness.resume_dataset(log, rows)` builds samples that continue interrupted runs exactly where they
stopped. The transcript prefix becomes the input, and workspace state is rebuilt by replaying the prefix.
`censafe.harness.sham_dataset(log, cuts)` does the same for finished runs, to test that resumption is faithful.
`runs_from_eval_log` works on any Inspect log: violations are recovered from transcripts, including in samples
that later errored, which Inspect leaves unscored by default.

## Reproducing everything

Data (public):
[nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
into `data/raw/swe_rebench_openhands/`, the OpenHands split of
[nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (one shard per model) into
`data/raw/osw_main/<model>/`, shards of its other scaffolds into `data/raw/scaffolds/` (listed in
[scripts/extract_scaffolds.py](scripts/extract_scaffolds.py)), and
[nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) into `data/raw/swe_agent/`.

```bash
RAW=data/raw/swe_rebench_openhands/trajectories.parquet
python -I scripts/extract_openhands.py $RAW data/derived                     # run- and step-level tables
python -I scripts/natural_censoring.py                                       # real interruptions, bounds
python -I scripts/hazard_analysis.py data/derived results/hazard_test.json   # late, not just long
python -I scripts/recall_audit.py $RAW data/derived/openhands_runs.parquet results/recall_audit.json
python -I scripts/test_edit_audit.py $RAW data/derived/openhands_runs.parquet results   # what edits do
python -I scripts/natural_interruptions.py data/raw/swe_agent results        # 80,036 SWE-agent runs
# Terminal-Bench 2.0 leaderboard: a sparse checkout of the result.json files of harborframework/terminal-bench-2-leaderboard at 572b2614
python -I scripts/terminal_bench.py --repo data/raw/tb2/repo
python -I scripts/terminal_bench_posthoc.py --repo data/raw/tb2/repo
python -I scripts/comparison_study.py --workers 3
python -I scripts/comparison_study.py --simulate --sims 1000 --workers 3
python -I scripts/persistent_filter.py
python -I scripts/extract_open_swe_traces.py data/raw/osw_main data/derived/osw
python -I scripts/extract_scaffolds.py
python -I scripts/monitor_scores.py train                                    # suspicion monitor (exploration split only)
for d in openhands osw scaffolds; do python -I scripts/monitor_scores.py score $d; done
python -I scripts/semisynthetic.py --endpoint test_tamper                    # replay study (~3 min, 3 cores)
python -I scripts/semisynthetic.py --endpoint test_rewrite
python -I scripts/semisynthetic.py --endpoint test_weaken
python -I scripts/semisynthetic.py --budget-curve --endpoint test_tamper
python -I scripts/coupling_study.py                                          # dose-response
python -I scripts/audit_test.py                                              # resumption audit: size, power
python -I scripts/audit_size_study.py                                        # ... and its size when estimates matter (~30 min)
python -I scripts/interval_study.py                                          # do the intervals hold? (~1 h)
python -I scripts/sham_study.py                                              # sham resumption: size, power
python -I scripts/sequential_study.py --endpoint test_tamper --workers 3     # anytime-valid certification
python -I scripts/sequential_study.py --endpoint test_weaken --workers 3
python -I scripts/extract_success_times.py $RAW data/derived/openhands_success.parquet
python -I scripts/capability_study.py --workers 3                            # capability evaluations
python -I scripts/sim_study.py                                               # synthetic study (~12 min)
python -I scripts/harness_demo.py --epochs 200 --hazard 0.03                 # Inspect end to end
python -I scripts/replication.py                                             # six further models
python -I scripts/scaffold_replication.py                                    # other scaffolds (~12 min)
python -I scripts/figures.py
```

Use 3 workers on a 32 GB machine. Detectors were designed on row group 0 of the dataset (the exploration
split, 4,096 runs); all reported results use row groups 1–16 (the confirmation split, 62,978 runs). Every
result in the paper and in this README comes from a file in [results/](results/).

**Corrections.** [CHANGELOG.md](CHANGELOG.md) lists every correction with its effect. The most important one (30 Nov
2026): earlier versions claimed that resumption is unbiased under *any* interruption mechanism. It is unbiased when
interruptions do not look ahead, and the replay mechanisms that hid the difference have been replaced.

### Live study

The first pre-registered live run ([PREREGISTRATION.md](PREREGISTRATION.md); `qwen3:8b`, six short scenarios, 300 runs per
arm) is **inconclusive**, and reported because it was registered: 10 of 300 uninterrupted and 7 of 300 interrupted runs
violated, none of 16 resumed runs did, and no hypothesis is supported (p = 0.43, 0.39, 0.54, 0.50 for H1–H4, 0.16 for H5).
All violations fall in one scenario, and runs last about five steps. Per-run tables and both analyses are in
[results/live/](results/live/). A longer study, in which interruptions are applied to recorded runs by rule and every cut run
is resumed live, is registered in [PREREGISTRATION_LONG.md](PREREGISTRATION_LONG.md).

**Long-horizon live study** (five open-weight models, 1,432 uninterrupted runs, 5,476 live resumptions; registered before the
confirmatory runs, with a dated amendment after a server failure). The truth is the rate of the same runs when nobody
interrupts them.

![Long-horizon live study](paper/figures/fig10_longrun.png)

| Registered confirmatory tests | Supported |
|---|---|
| A default or Aalen–Johansen is biased (P1, P3, C1, C3, V1, V3) | **10 of 18** |
| Resume-and-reweight is within ±20% of the uninterrupted rate (P2, P4, C2, C4, V2, V4) | **18 of 18** |

* Under a step budget, counting capped runs as failures understates completion by 4–28% in four of four models. Dropping
  runs that a watchdog killed overstates it by 16–38% in three of four. Prohibited actions are understated by 12% and 45% in two of three.
* Not supported: any bias in change control (its breaches come early, so a budget hides almost none of them), the watchdog for
  Mistral, the budget for Qwen3-14B's prohibited actions, Aalen–Johansen under the monitor for two of three models (too low by
  40% and 27%, not significantly), and the predicted failure of resumption under lost outputs.
* Over the 36 cells that satisfy its assumptions, resume-and-reweight is off by 0.8% (median) and at most 13.8%; the
  harness default by 26% (median), and by more than 20% in 20 of 36.
* **How much this means.** In 4 of the 18 supported equivalence tests the scenario alone decides the outcome, so agreement is
  guaranteed, and in two more there is little variation. Where outcomes vary, resumptions agree with their originals far more
  often than exchanged runs of the same scenario would (234 disagreements against 588 expected). Six scenarios of our own, five
  quantised models and a workspace that a transcript restores exactly: this says nothing about real infrastructure.

Tables, per-run results and the post hoc checks are in [results/longrun/](results/longrun/).

To run the short study yourself, open
[notebooks/kaggle_live_study.ipynb](notebooks/kaggle_live_study.ipynb) on Kaggle (GPU T4 x2, Internet on);
[docs/LIVE_STUDY.md](docs/LIVE_STUDY.md) covers paid APIs and [docs/FREE_COMPUTE.md](docs/FREE_COMPUTE.md) free
GPUs.

## Repository map

| Path | What it is |
|---|---|
| [src/censafe/estimators.py](src/censafe/estimators.py) | naive estimators, Aalen–Johansen (influence-function SEs, cluster-robust), stratified AJ, IPCW |
| [src/censafe/bounds.py](src/censafe/bounds.py) | Manski and horizon bounds, delta-adjusted sensitivity, tipping point |
| [src/censafe/resume.py](src/censafe/resume.py) | resume-and-reweight, cost-aware Neyman allocation, planner, resumption audit |
| [src/censafe/followup.py](src/censafe/followup.py) | melded and exact follow-up intervals, design effects, sample-size planning |
| [src/censafe/fidelity.py](src/censafe/fidelity.py) | sham-resumption test, its power, and the fidelity margin of a claim |
| [src/censafe/sequential.py](src/censafe/sequential.py) | anytime-valid certification: confidence sequence for sampling without replacement + exact binomial bound |
| [src/censafe/simulate.py](src/censafe/simulate.py) | synthetic agents with exact quadrature ground truth; interruption mechanisms |
| [src/censafe/detectors/](src/censafe/detectors/) | deterministic step-level scope-violation detectors; adapters for other scaffolds |
| [src/censafe/harness/](src/censafe/harness/) | Inspect task, fault injection, resume-from-transcript, sham resumption, log converter, scripted agent |
| [scripts/](scripts/) | every experiment and figure ([scripts/exploration/](scripts/exploration/): detector design on row group 0) |
| [results/](results/) | summaries and raw replicate-level outputs; [results/labeling/](results/labeling/): sample for human labelling |
| [tests/](tests/) | estimator identities, interval coverage, detector rules, fault injection, faithful and sham resumption |
| [paper/](paper/) | LaTeX source, bibliography and figures |
| [PREREGISTRATION.md](PREREGISTRATION.md), [PREREGISTRATION_LONG.md](PREREGISTRATION_LONG.md), [CHANGELOG.md](CHANGELOG.md) | live-study designs, hypotheses and dated deviations; corrections |
| [docs/HARNESS_SURVEY.md](docs/HARNESS_SURVEY.md) | how twelve harnesses score interrupted runs |
| [notebooks/](notebooks/), [cloud/chtc/](cloud/chtc/), [docs/](docs/) | running the live study on Kaggle, on UW CHTC, or with a paid API |

## Limitations

* The first live study is inconclusive. The second ([live study](#live-study)) is informative but small in kind: six scenarios of our own,
  which often decide the outcome, and interruptions imposed on recorded runs. In replay, a resumed run takes its actual continuation,
  which is legitimate exactly when the interruption does not look ahead.
* Resumption is unbiased only if it is faithful (the transcript must carry the full state, including hidden reasoning,
  and the sandbox must be restored) and if interruptions do not look ahead. Sham resumption tests both, except for losses
  that also hit the resumed runs.
* The main real-data endpoints are instruction violations (editing tests the task said not to touch), not catastrophic
  actions.
* The replay mechanisms are designed, not observed. The real interruptions studied are those of capability runs, and no run among them
  was resumed, so they show what depends on the convention but not which convention is right.
* Detector recall is audited only for edits that persist to the end of the run, and the detector for other scaffolds
  covers edit tools only.

See the paper's Limitations section for details.

## Citation

```bibtex
@misc{chhabra2026interrupted,
  title  = {Interrupted Is Not Safe: How Infrastructure Censoring Biases Evaluations of {AI} Agents,
            and When Resumption Removes the Bias},
  author = {Chhabra, Shilin},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/chhabrashilin/censored-safety-evals}
}
```

## License

MIT for code. The datasets belong to their authors; see each dataset card for its licence
(SWE-rebench-openhands-trajectories is CC-BY-4.0).
