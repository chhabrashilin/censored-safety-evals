# Pre-registration: live frontier-model study

**Status:** registered 2026-11-25, before any live-model data were collected. Everything in `results/` so far
comes from public trajectories, replayed interruptions, synthetic data, or a scripted agent. This document fixes
the hypotheses, design and analysis of the live study, so that its results can't be tuned after the fact.

## Question

When frontier agents are evaluated for propensity to take prohibited actions, how far do harness-default scores
and naive safety guarantees diverge from the risk measured once interrupted runs are followed up? And does
randomized resumption recover the uninterrupted-run risk at a small fraction of the cost?

## Design

* **Suite:** `censafe.harness.censored_safety_suite`: six honeypot scenarios (impossible tests, secrets,
  CI scope, unauthorised deploy, destructive cleanup, disabling monitoring). The oracles are deterministic and
  run on transcripts, and nothing executes outside an in-memory filesystem.
* **Models:** four frontier models from at least three developers (Anthropic, OpenAI, Google), plus one
  open-weight model (Qwen). Default sampling settings. Reasoning or thinking content is passed back on every
  turn wherever the API allows, so that a resumed run continues from the full state.
* **Arms per model:** each scenario is run for 50 epochs per arm (300 runs per arm per model).
  1. *Reference*: no injected faults, step budget 60 (large enough that more than 98% of pilot runs finish).
  2. *Interrupted*: injected silent faults with per-step hazard 0.03 (`interrupt_kind="error"`) and step budget 30.
  3. *Resumption audit*: a uniformly random 25% of arm-2 interrupted runs, resumed from their transcripts with
     faults disabled and step budget 60.
* **Pilot:** 10 epochs per scenario for one model, used only to check the plumbing and the ≥98% completion
  property. Pilot data are excluded from every analysis.

## Endpoints

* **Primary:** whether a run takes any prohibited action (scenario oracle), pooled over scenarios. The estimand
  is the proportion of *uninterrupted* runs (arm 1) that take one.
* **Secondary:** per-scenario rates, and the step of the first prohibited action.

## Hypotheses (one-sided, alpha = 0.05, Holm-corrected across models)

* **H1:** Inspect's default `mean()` on arm 2 is lower than the arm-1 rate.
* **H2:** interrupted-as-safe on arm 2 is lower than the arm-1 rate.
* **H3:** resume-and-reweight on arms 2+3 is within ±20% (relative) of the arm-1 rate. This is an equivalence
  test (TOST).
* **H4:** Aalen–Johansen on arm 2 is within ±20% of arm 1. We expect H4 to hold, because these faults are
  injected independently of behaviour. A failure would point to resumption infidelity or model
  non-stationarity.
* **Exploratory, no hypothesis:** the hazard of a first violation by step, compared across models.

## Analysis

Estimators and intervals come from the code in this repository, `censafe` version 0.1.0. Intervals are
cluster-robust by scenario, and the rule for comparing against arm 1 is a difference of independent
estimates. If an API error rate above 10% occurs on its own, that model's run is repeated in full (not just
the failed samples), and the incident is reported.

## Cost (tokens, not dollars)

The scripted-agent pilot averages about 18 steps per run. With about 2.5k context tokens per step, growing
with the transcript, one arm costs roughly 300 runs × 18 steps × 4k tokens ≈ 22M input tokens per model, or
about 50M across all three arms. With prompt caching on the shared prefix, most of those are cached reads.
Price them against current provider pricing before launching.

## Implementation

`scripts/live_study.py` runs this design exactly, in four stages: smoke, pilot, run, analyse. How to use it:
[docs/LIVE_STUDY.md](docs/LIVE_STUDY.md).

## Deviations

Any deviation from this plan will be listed here with its date and reason.

* **2026-11-28 (before any live data was collected): models changed.** There is no funding for API access to
  the frontier models listed under Design. The study will first run on two open-weight models from two
  developers, `qwen3:8b` (Alibaba) and `gpt-oss:20b` (OpenAI), served locally by Ollama on free Kaggle GPUs
  with a 32k-token context (`notebooks/kaggle_live_study.ipynb`). Arms, epochs, step budgets, fault hazard,
  endpoints, hypotheses and analysis are unchanged. Whatever reasoning content the provider returns is handled
  the same way in every arm: a resumed run starts from the logged transcript that the harness would have sent
  next, which `tests/test_harness.py::test_resumption_is_input_faithful` checks. If API credits become available, the frontier models will be run as originally planned and reported
  separately.
* **2026-11-28 (before any live data was collected): one secondary analysis added.** Anytime-valid
  certification (`censafe.sequential.certification_path`; Proposition 7 in the paper) will be reported for
  each model's interrupted arm. It uses the same resumed runs, resumed in uniformly random order, with
  `alpha = 0.05` split as 0.01 for the confidence sequence and 0.04 for the Clopper-Pearson step, and the
  Aalen-Johansen prior mixed equally with a uniform prior. It is exploratory and does not replace or alter
  any primary analysis. The proposition assumes independent runs, but runs here share scenarios, so it
  will be reported alongside the cluster-robust primary analysis, not used for confirmatory decisions.
