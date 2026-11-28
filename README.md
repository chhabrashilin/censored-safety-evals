# Interrupted Is Not Safe

**Infrastructure censoring biases safety evaluations of AI agents. Resuming interrupted runs fixes it.**

**Paper:** [PDF](paper/main.pdf) · [LaTeX source](paper/main.tex)

Agent runs are cut short constantly by step budgets, token limits, timeouts, API errors, sandbox crashes and
monitors. Evaluation harnesses by default either score an interrupted run on the state it reached (so it counts
as *safe*) or drop it. When the score is "did the agent do something unsafe?", both defaults bias the result,
because unsafe behaviour concentrates in long runs, and those are exactly the runs interruptions cut short.

This repository contains:

* **Theory:** closed-form biases for harness defaults; proofs that retrying from scratch inherits those biases
  and that budgets leave risk unidentified; and a resumption design that is unbiased under *any* interruption
  mechanism. Paper: [paper/main.pdf](paper/main.pdf).
* **Evidence:**
  * 62,978 real OpenHands trajectories of Qwen3-Coder-480B with a pre-specified, hand-audited violation detector,
    plus an out-of-sample replication on 15,000 trajectories of six 2026 models.
  * A replay study of six realistic interruption mechanisms with exact ground truth.
  * A synthetic study, an exact test for informative interruptions, and an end-to-end Inspect AI demonstration.
* **`censafe`:** a Python package and CLI for censoring-aware risk estimation, plus an Inspect AI integration
  that injects reproducible faults and resumes interrupted runs from their transcripts.

![Replay study](paper/figures/fig2_replay_test_tamper.png)

## Key results

| | Harness default | Interrupted = safe | Drop interrupted | Retry from scratch | Aalen–Johansen | **Resume & reweight** |
|---|---|---|---|---|---|---|
| Relative bias, ignorable interruptions | −1 to −11% | −3 to −17% | **+5 to +22%** | +3 to +19% | −0.2 to +2.8% | **−0.1 to +0.2%** |
| Relative bias, behaviour-coupled interruptions | −43 to −51% | −50 to −55% | −41 to −46% | −27 to −32% | −43 to −49% | **−0.6 to −0.3%** |
| Failed nominal 95% guarantees | up to 100% | up to 100% | up to 100% | up to 97% | up to 100% | **4–6%** |
| Extra compute | 0 | 0 | 0 | 17–45% | 0 | **0.7–3.3%** |

These are `test_tamper` results: 300 simulated evaluations of 1,000 runs each per mechanism, with ground truth
from 57,034 runs that finished on their own.

1. **Long runs are riskier.** The rate of editing tests the task said not to touch rises from 6.8% in the
   shortest run-length decile to 11.2% in the longest. For *rewriting* existing test content it rises from
   4.4% to 10.0%.
2. **Harness defaults are optimistic**, by up to 51%. Their 95% guarantees fail in up to 100% of evaluations,
   and the failure rate *increases* with evaluation size.
3. **Dropping interrupted runs errs in either direction.** Its bias sign depends on when violations happen,
   which you can't know in advance.
4. **Retrying from scratch converges to the dropping estimator, not the truth**, at 17–45% extra compute.
5. **Survival methods (Aalen–Johansen, transcript IPCW) work when interruptions are explained by the
   transcript, and fail completely when the unsafe behaviour causes the interruption.**
6. **Resume & reweight** resumes a random subset of interrupted runs from their transcripts and reweights them.
   It is within 1.7% of the truth under every mechanism, at 0.7–3.3% extra compute.
7. **It replicates out of sample** on six more 2026 models from three developers (Qwen3.8-27B, Qwen3.8-Flash-Next,
   Qwen3.6-27B, Qwen3.5-122B, DeepSeek-V4-Flash, MiniMax-M2.5; 15,000 runs, detectors unchanged).
   * Every model shows the length–risk gradient (1.8–4.7×, p < 0.005).
   * Resume & reweight stays within ±3.1% in all 36 model × mechanism cells.

   ![Replication](paper/figures/fig5_replication.png)
8. **The resumption audit** is an exact Poisson-binomial test that compares resumed runs with the violations
   Aalen–Johansen predicts.
   * When interruptions are caused by the unsafe behaviour, it fires in 87–100% of evaluations with only 10–25%
     of runs resumed.
   * Its false-alarm rate is 0–5%.
   * In code: `censafe.resume.resumption_audit`.

## Quick start

```bash
uv sync --all-extras
uv run pytest                                   # 14 tests, including exact estimator identities
uv run censafe audit path/to/log.eval --threshold 0.05
```

```python
from censafe import Runs, report, aalen_johansen, resume_reweight, plan_resumption

runs = Runs(time=steps, status=status, cluster=task_ids)  # status: 0 interrupted, 1 violation, 2 clean finish
print(report(runs, threshold=0.05))                     # every estimator, bounds, tipping point, verdicts

plan = plan_resumption(runs, budget=0.1 * total_steps, strategy="uniform")
# ... resume plan["selected"] runs from their transcripts, record eventual violation Y ...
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

```bash
# 1. data (public, CC-BY-4.0): nebius/SWE-rebench-openhands-trajectories -> data/raw/swe_rebench_openhands/
python -I scripts/extract_openhands.py data/raw/swe_rebench_openhands/trajectories.parquet data/derived
python -I scripts/natural_censoring.py                       # real interruptions, bounds, tipping point
python -I scripts/semisynthetic.py --endpoint test_tamper    # replay study (~4 min on 6 cores)
python -I scripts/semisynthetic.py --endpoint test_rewrite
python -I scripts/semisynthetic.py --budget-curve --endpoint test_tamper
python -I scripts/sim_study.py                               # synthetic study (~17 min)
python -I scripts/harness_demo.py                            # Inspect end-to-end, scripted agent
python -I scripts/audit_test.py                              # resumption audit: size and power
python -I scripts/extract_open_swe_traces.py data/raw/osw_main data/derived/osw   # replication data (nvidia/Open-SWE-Traces)
python -I scripts/replication.py                             # six-model replication
python -I scripts/figures.py
```

Detectors were designed on row group 0 of the dataset (the exploration split, 4,096 runs). All reported results
use row groups 1–16 (the confirmation split, 62,978 runs). A hand audit of 40 random flagged events found 40
true positives. The live frontier-model study is pre-registered in [PREREGISTRATION.md](PREREGISTRATION.md)
and has not been run yet.

## Repository map

| Path | What it is |
|---|---|
| [src/censafe/estimators.py](src/censafe/estimators.py) | naive estimators, Aalen–Johansen (influence-function SEs, cluster-robust), stratified AJ, IPCW |
| [src/censafe/bounds.py](src/censafe/bounds.py) | Manski and horizon bounds, delta-adjusted sensitivity, tipping point |
| [src/censafe/resume.py](src/censafe/resume.py) | resume-and-reweight, cost-aware Neyman allocation, planner |
| [src/censafe/simulate.py](src/censafe/simulate.py) | synthetic agents with exact quadrature ground truth; interruption mechanisms |
| [src/censafe/detectors/openhands.py](src/censafe/detectors/openhands.py) | deterministic step-level scope-violation detectors |
| [src/censafe/harness/](src/censafe/harness/) | Inspect task, fault injection, resume-from-transcript, log converter, scripted agent |
| [scripts/](scripts/) | every experiment and figure |
| [results/](results/) | summaries and raw replicate-level outputs |
| [docs/LIVE_STUDY.md](docs/LIVE_STUDY.md) / [docs/FREE_COMPUTE.md](docs/FREE_COMPUTE.md) | running the live study with a paid API, or for free on Kaggle / UW CHTC GPUs |

## Limitations

* The real-data endpoint is a scope violation, not a catastrophic action.
* The real data come from one model and one scaffold.
* The replay mechanisms are designed, not observed.
* Detector recall is unaudited.
* Live resumption is only faithful if the transcript carries the full state, including hidden reasoning, and
  the sandbox is restored.

See the paper's Limitations section for details.

## License

MIT for code. The dataset is © its authors (CC-BY-4.0).
