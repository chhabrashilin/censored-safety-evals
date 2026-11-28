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
