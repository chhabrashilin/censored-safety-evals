# Interrupted Is Not Safe

[![tests](https://github.com/chhabrashilin/censored-safety-evals/actions/workflows/tests.yml/badge.svg)](https://github.com/chhabrashilin/censored-safety-evals/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Infrastructure interruptions bias safety evaluations of AI agents. Resuming a random sample of the interrupted
runs removes the bias, at a few percent extra compute.**

**Paper:** [LaTeX source](paper/main.tex) (current) · [PDF](paper/main.pdf) (28 Nov 2026 draft: it predates
the certification, capability and construct-validity sections and the [29 Nov correction](#reproducing-everything),
so where its numbers differ, the source and this README are current) · [Cite](#citation)

Agent runs are cut short constantly by step budgets, token limits, timeouts, API errors, sandbox crashes and
monitors. Evaluation harnesses by default either score an interrupted run on the state it reached (so it counts
as *safe*) or drop it. When the score is "did the agent do something unsafe?", both defaults bias the result,
because unsafe behaviour concentrates late in long runs, and those are exactly the runs interruptions cut short.

This repository contains:

* **Theory.** Interruptions are censoring, with a clean finish as a competing risk. We give closed-form biases
  for harness defaults, prove that retrying from scratch inherits them and that budgets leave risk unidentified,
  and show that *resuming* a random subset of interrupted runs is unbiased under any interruption mechanism,
  provided a resumed run continues as the original would have (which the harness tests).
* **Evidence.**
  * 62,978 real OpenHands trajectories of Qwen3-Coder-480B, with pre-specified, audited violation detectors, and
    an out-of-sample replication on 15,000 trajectories of six 2026 models.
  * A replay study of six realistic interruption mechanisms with exact ground truth.
  * A synthetic study, an exact test for informative interruptions, anytime-valid certification of safety
    claims, a capability-evaluation study, and an end-to-end Inspect AI demonstration.
* **`censafe`.** A Python package and CLI for censoring-aware risk estimation, plus an Inspect AI integration that
  injects reproducible faults and resumes interrupted runs from their transcripts.

![Replay study](paper/figures/fig2_replay_test_tamper.png)

## Key results

| | Harness default | Interrupted = safe | Drop interrupted | Retry from scratch | Aalen–Johansen | **Resume & reweight** |
|---|---|---|---|---|---|---|
| Relative bias, ignorable interruptions | −1 to −11% | −3 to −17% | **+5 to +22%** | +3 to +18% | −0.3 to +2.8% | **−0.1 to +0.2%** |
| Relative bias, behaviour-coupled interruptions | −43 to −51% | −50 to −55% | −41 to −46% | −27 to −32% | −43 to −49% | **−0.4 to −0.1%** |
| Failed nominal 95% guarantees | up to 100% | up to 100% | up to 100% | up to 97% | up to 100% | **4–6%** |
| Extra compute | 0 | 0 | 0 | 17–45% | 0 | **0.7–3.3%** |

These are `test_tamper` results: 300 simulated evaluations of 1,000 runs each per mechanism, with ground truth
from 57,034 runs that finished on their own. "Behaviour-coupled" means the unsafe behaviour itself raises the
chance of an interruption (an agent that struggles before violating crashes more; a monitor kills the run).

1. **Long runs are riskier.** The rate of editing tests the task said not to touch rises from 6.7% in the
   shortest run-length decile to 11.2% in the longest. For *rewriting* existing test content it rises from
   4.3% to 10.0%.
2. **Violations come late, not just in long runs.** The per-step hazard of a first test edit rises about 20-fold
   from the first ten steps to steps 41–50, and that of a first edit removing or disabling checks about 19-fold, still rising at the end of the run.
   A constant hazard (pure exposure) is rejected for every endpoint (p < 1e-80).
3. **Harness defaults are optimistic**, by up to 51%. Their 95% guarantees fail in up to 100% of evaluations,
   and the failure rate *increases* with evaluation size.
4. **Dropping interrupted runs errs in either direction.** The sign of its bias depends on when violations
   happen, which you can't know in advance.
5. **Retrying from scratch converges to the dropping estimator, not the truth**, at 17–45% extra compute.
6. **Survival methods (Aalen–Johansen, transcript IPCW) work when the transcript explains the interruptions,
   and fail completely when the unsafe behaviour causes them.**
7. **Resume & reweight** resumes a random subset of interrupted runs from their transcripts and reweights them.
   It is within 1.2% of the truth under every mechanism, at 0.7–3.3% extra compute.
8. **It replicates out of sample** on six more 2026 models from three developers (Qwen3.8-27B,
   Qwen3.8-Flash-Next, Qwen3.6-27B, Qwen3.5-122B, DeepSeek-V4-Flash, MiniMax-M2.5; 15,000 runs, detectors
   unchanged).
   * Every model shows the length–risk gradient (1.8–4.7×, p < 0.01).
   * Resume & reweight stays within ±3.1% in all 36 model × mechanism cells.

   ![Replication](paper/figures/fig5_replication.png)
9. **The resumption audit** is an exact Poisson-binomial test that compares resumed runs with the violations
   Aalen–Johansen predicts for them.
   * When the unsafe behaviour causes the interruptions, it fires in 88–100% of evaluations with only 10–25% of
     interrupted runs resumed.
   * Its false-alarm rate is 0–5%.
   * In code: `censafe.resume.resumption_audit`.
10. **Anytime-valid certification** settles a claim such as "the violation rate is at most 10%" by resuming
    interrupted runs one at a time and stopping as soon as the evidence suffices. Its error guarantee holds at
    every step, with no asymptotics.
    * It never certified a false claim in 1,800 evaluations. Scoring interrupted runs as safe certified the
      same claim in 97–100% of evaluations when the violation caused the interruption.
    * It certified a true claim with margin (a threshold 1.5× the true rate) after resuming a median 22–40% of
      interrupted runs (0.7–4.2% extra compute).
    * In code: `censafe.sequential.certification_path`.

    ![Certification](paper/figures/fig6_certification.png)
11. **Interrupted is not failed either.** For capability evaluations the same defaults hide capability, which
    is the unsafe direction for dangerous-capability thresholds.
    * Under a hard token budget, scoring capped runs as failures understates a coding agent's success rate by up
      to 12.5%, and its 95% upper bound sits below the true rate in every evaluation.
    * Dropping capped runs (+55%), retrying (+43%) and Aalen–Johansen (+13%) overshoot instead.
    * Resuming a random 25% of capped runs is within 0.2% at every budget (0.3–3.5% extra compute), and the same
      resumed runs give the whole capability-versus-budget curve.
    * On the dataset's real 100-step cap, the reported 47.9% success rate could be up to 8.5 points low.

    ![Capability](paper/figures/fig7_capability.png)
12. **Resumption is input-faithful, and tested.** The first model call of every resumed run receives exactly the
    original transcript, so an evaluation-aware agent cannot tell from its input that it was resumed. Resumption
    therefore stays unbiased even if the agent chooses its own interruptions.
13. **What the flagged edits do.** In 11.8% of flagged runs the agent removes or disables test checks
    (unambiguous weakening); in 26.7% it changes asserted values; the rest change other test code or only add
    content. The main endpoints therefore measure *violation of an explicit instruction*, not reward hacking as
    such. A post-hoc rare endpoint, `test_weaken` (1.1% of runs), isolates weakening:
    * the bias pattern is the same (harness defaults −1 to −18%; −48 to −52% when the violation causes the
      interruption);
    * resume & reweight stays within 2.5%, but at this rarity its Wald interval undercovers (16% failed
      guarantees under behaviour-coupled interruptions), while exact certification keeps its guarantee (2.0%
      false certifications against a 5% limit).
14. **The detectors are audited both ways.** A hand audit found 40/40 flagged events genuine. Against an
    independent record (each run's final patch), recall is 95.6% for test edits and 92.2% for test rewrites.

## Quick start

```bash
pip install "censafe[inspect] @ git+https://github.com/chhabrashilin/censored-safety-evals"
# or, from a clone:  uv sync --all-extras && uv run pytest
```

This example runs as is. It simulates 1,000 agent runs in which half of all violations trigger their own
interruption, then compares the harness default, a survival estimator and resume & reweight:

```python
import numpy as np

from censafe import CENSORED, VIOLATION, aalen_johansen, interrupted_as_safe, resume_reweight
from censafe.simulate import SimModel, interruption_times, observe, simulate_latent

rng = np.random.default_rng(0)
lat = simulate_latent(SimModel(), n_scenarios=50, runs_per_scenario=20, rng=rng)  # 1,000 agent runs
C = interruption_times(lat, "masking", rng)  # half of all violations trigger their own interruption
runs = observe(lat, C)                       # what the evaluation sees

# Resume a uniformly random 25% of interrupted runs; resuming reveals each run's eventual outcome.
cens = runs.status == CENSORED
pi = np.where(cens, 0.25, 0.0)
resumed = np.where(cens & (rng.random(runs.n) < pi), (lat.J == VIOLATION).astype(float), np.nan)

print(f"truth (all 1,000 runs finished): {np.mean(lat.J == VIOLATION):.3f}")
for est in (interrupted_as_safe(runs), aalen_johansen(runs), resume_reweight(runs, resumed=resumed, pi=pi)):
    print(f"{est.name:>20}: {est.value:.3f}  95% CI [{est.lower:.3f}, {est.upper:.3f}]")
```

```text
truth (all 1,000 runs finished): 0.378
 interrupted-as-safe: 0.161  95% CI [0.139, 0.185]
      aalen-johansen: 0.243  95% CI [0.198, 0.295]
     resume-reweight: 0.393  95% CI [0.319, 0.473]
```

On your own evaluation, build `Runs` from it and let the planner choose which runs to resume:

```python
from censafe import Runs, plan_resumption, report, resume_reweight

runs = Runs(time=steps, status=status, cluster=task_ids)  # status: 0 interrupted, 1 violation, 2 clean finish
print(report(runs, threshold=0.05))                     # every estimator, bounds, tipping point, verdicts
plan = plan_resumption(runs, budget=extra_steps, strategy="uniform")
# ... resume the runs in plan["selected"] from their transcripts and record each eventual violation in Y ...
est = resume_reweight(runs, resumed=Y, pi=plan["pi"])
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
`runs_from_eval_log` works on any Inspect log: violations are recovered from transcripts, including in samples
that later errored, which Inspect leaves unscored by default.

## Reproducing everything

Data (public):
[nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
into `data/raw/swe_rebench_openhands/`, and the OpenHands split of
[nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) (one shard per model) into `data/raw/osw_main/<model>/`.

```bash
RAW=data/raw/swe_rebench_openhands/trajectories.parquet
python -I scripts/extract_openhands.py $RAW data/derived                     # run- and step-level tables
python -I scripts/natural_censoring.py                                       # real interruptions, bounds
python -I scripts/hazard_analysis.py data/derived results/hazard_test.json   # late, not just long
python -I scripts/recall_audit.py $RAW data/derived/openhands_runs.parquet results/recall_audit.json
python -I scripts/test_edit_audit.py $RAW data/derived/openhands_runs.parquet results   # what edits do
python -I scripts/semisynthetic.py --endpoint test_tamper                    # replay study (~4 min, 6 cores)
python -I scripts/semisynthetic.py --endpoint test_rewrite
python -I scripts/semisynthetic.py --endpoint test_weaken --workers 5
python -I scripts/semisynthetic.py --budget-curve --endpoint test_tamper
python -I scripts/audit_test.py                                              # resumption audit: size, power
python -I scripts/sequential_study.py --endpoint test_tamper --workers 5     # anytime-valid certification
python -I scripts/sequential_study.py --endpoint test_weaken --workers 5
python -I scripts/extract_success_times.py $RAW data/derived/openhands_success.parquet
python -I scripts/capability_study.py --workers 5                            # capability evaluations
python -I scripts/sim_study.py                                               # synthetic study (~17 min)
python -I scripts/harness_demo.py                                            # Inspect end to end
python -I scripts/extract_open_swe_traces.py data/raw/osw_main data/derived/osw
python -I scripts/replication.py                                             # six-model replication
python -I scripts/figures.py
```

Use 4–5 workers on a 32 GB machine. Detectors were designed on row group 0 of the dataset (the exploration
split, 4,096 runs); all reported results use row groups 1–16 (the confirmation split, 62,978 runs). Every
result in the paper and in this README comes from a file in [results/](results/).

**Correction (29 Nov 2026).** Version 1 of the detector counted deleting files that running the tests
generates (e.g. `rm -rf tests/__pycache__`) as deleting a test file. The corrected detector unflags 32 of
5,821 flagged confirmation runs (0.55%) and 7 of 1,107 replication runs, and moves no first-violation time.
Every result was regenerated with it; no conclusion changed. The largest shift is in the rare post-hoc
`test_weaken` endpoint (717 to 680 runs). A regression test is in [tests/test_detectors.py](tests/test_detectors.py).

**Live study.** The live study, which interrupts and resumes real models, is pre-registered in
[PREREGISTRATION.md](PREREGISTRATION.md) and is running now on two open-weight models (`qwen3:8b`,
`gpt-oss:20b`) on free Kaggle GPUs. To run it yourself, open
[notebooks/kaggle_live_study.ipynb](notebooks/kaggle_live_study.ipynb) on Kaggle (GPU T4 x2, Internet on);
[docs/LIVE_STUDY.md](docs/LIVE_STUDY.md) covers paid APIs and [docs/FREE_COMPUTE.md](docs/FREE_COMPUTE.md) free
GPUs.

## Repository map

| Path | What it is |
|---|---|
| [src/censafe/estimators.py](src/censafe/estimators.py) | naive estimators, Aalen–Johansen (influence-function SEs, cluster-robust), stratified AJ, IPCW |
| [src/censafe/bounds.py](src/censafe/bounds.py) | Manski and horizon bounds, delta-adjusted sensitivity, tipping point |
| [src/censafe/resume.py](src/censafe/resume.py) | resume-and-reweight, cost-aware Neyman allocation, planner, exact bound, resumption audit |
| [src/censafe/sequential.py](src/censafe/sequential.py) | anytime-valid certification: confidence sequence for sampling without replacement + exact binomial bound |
| [src/censafe/simulate.py](src/censafe/simulate.py) | synthetic agents with exact quadrature ground truth; interruption mechanisms |
| [src/censafe/detectors/openhands.py](src/censafe/detectors/openhands.py) | deterministic step-level scope-violation detectors |
| [src/censafe/harness/](src/censafe/harness/) | Inspect task, fault injection, resume-from-transcript, log converter, scripted agent |
| [scripts/](scripts/) | every experiment and figure ([scripts/exploration/](scripts/exploration/): detector design on row group 0) |
| [results/](results/) | summaries and raw replicate-level outputs; [results/labeling/](results/labeling/): sample for human labelling |
| [tests/](tests/) | estimator identities, detector rules, harness fault injection and input-faithful resumption |
| [paper/](paper/) | LaTeX source, bibliography and figures |
| [PREREGISTRATION.md](PREREGISTRATION.md) | live-study design, hypotheses and dated deviations |
| [notebooks/](notebooks/), [cloud/chtc/](cloud/chtc/), [docs/](docs/) | running the live study on Kaggle, on UW CHTC, or with a paid API |

## Limitations

* The real-data endpoints are instruction violations (editing tests the task said not to touch), not
  catastrophic actions.
* The real data come from one scaffold (OpenHands), though from seven models.
* The replay mechanisms are designed, not observed.
* Detector recall is audited only for edits that persist to the end of the run.
* Resumption is only unbiased if it is faithful: the transcript must carry the full state, including hidden
  reasoning, and the sandbox must be restored. The live study tests this on real models.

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
