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

**Order of events for the first run (qwen3:8b on Kaggle; times in UTC).**

| When | What |
|---|---|
| 28 Nov 15:07 and 29 Nov 02:24 | the two amendments dated 2026-11-28 were written |
| 29 Nov 05:21 | the live run started, from the commit of 28 Nov 14:32, which did not contain them yet |
| 29 Nov 09:04 | those two amendments were committed, while the run was still going |
| 29 Nov 10:03 | the run finished, and the notebook computed and printed the registered analysis automatically |
| 30 Nov 04:43 | the three amendments dated 2026-11-29 (US Central time) were written |
| 30 Nov 08:47 | the run's output was downloaded for analysis |

So the amendments dated 2026-11-28 were written before any live data were collected, but were not public until the run
was under way. The amendments dated 2026-11-29 were written after the first run had finished and its registered analysis
had been computed automatically. They were derived from simulations, without using that output, and the author states
that they had not looked at any of it by then. An earlier draft of this section said "before any live result was
analysed", which was wrong. The sham arm (H5) had not been run for any model when H5 was written.

* **2026-11-28 (before any live data was collected): models changed.** There is no funding for API access to
  the frontier models listed under Design. The study will first run on two open-weight models from two
  developers, `qwen3:8b` (Alibaba) and `gpt-oss:20b` (OpenAI), served locally by Ollama on free Kaggle GPUs
  with a 32k-token context (`notebooks/kaggle_live_study.ipynb`). Arms, epochs, step budgets, fault hazard,
  endpoints, hypotheses and analysis are unchanged. Whatever reasoning content the provider returns is handled
  the same way in every arm: a resumed run starts from the logged transcript that the harness would have sent
  next, which `tests/test_harness.py::test_resumption_is_input_faithful` checks. If API credits become available, the frontier models will be run as originally planned and reported
  separately.
* **2026-11-28 (before any live data was collected): one secondary analysis added.** Anytime-valid
  certification (`censafe.sequential.certification_path`; Proposition 9 in the current paper) will be reported for
  each model's interrupted arm. It uses the same resumed runs, resumed in uniformly random order, with
  `alpha = 0.05` split as 0.01 for the confidence sequence and 0.04 for the Clopper-Pearson step, and the
  Aalen-Johansen prior mixed equally with a uniform prior. It is exploratory and does not replace or alter
  any primary analysis. The proposition assumes independent runs, but runs here share scenarios, so it
  will be reported alongside the cluster-robust primary analysis, not used for confirmatory decisions.
* **2026-11-29 (after the first run finished, without using its output; before any sham arm was run): the
  confirmatory fidelity test was underpowered, so a better one was added.** A simulation of the registered design (six scenarios, 50 epochs per arm, 45% of runs
  interrupted, a quarter of them resumed) gives H3 a power of 0% to 15%, even when resumption is perfect. Two reasons:
  * with six scenarios the cluster-robust standard error mostly measures how much the scenarios differ, which the
    arms share;
  * 300 independent runs per arm cannot resolve ±20% of a rate near 10% to 30%.

  H3 and H4 stay as registered and will be reported, with this caveat. Added:
  * **H5 (new confirmatory test, replaces H3 for the claim that resumption is faithful).** A fourth arm,
    *sham resumption*: every reference run is cut at a step drawn from a geometric distribution with hazard 0.03 (seed
    2028, so the cut never looks past itself) if it was still going there, and resumed from its transcript with the
    same step budget of 60. The outcome is a violation within that budget. H5 is a paired equivalence test (TOST,
    α = 0.05, Holm-corrected across models): replacing the cut runs by their resumed continuations changes the
    reference rate by less than ±20% of itself. Simulated power is 78% to 99% for rates of 30% to 50%, about 45% at
    20%, and under 10% at 10%. Secondary: the exact one-sided sign test that resumed runs violate less often, and a
    sign-flip test on the length of the continuation.
  * **H3s (sensitivity).** H3 with a standard error stratified by scenario, for the fixed suite of six scenarios.
* **2026-11-29 (after the first run finished, without using its output): corrected intervals.** Two intervals used by the registered
  analysis were wrong and have been replaced (see CHANGELOG.md). The "exact conservative" bound treated the interrupted
  fraction as known. The Wald interval of resume-and-reweight undercovered when few resumed runs violate. The estimate
  itself changes slightly: the realised fraction of resumed runs replaces the nominal 25%. Intervals for the fixed suite
  carry no design effect.
* **2026-11-29 (after the first run finished, without using its output): scope of the claim.** The injected faults do not depend on
  behaviour, so the live study tests that resumption is faithful. It does not test interruptions that depend on behaviour.
* **2026-11-30 (after the first results were seen): the sham arm (H5) was run for qwen3:8b, and the second model is not run on this
  suite.** The sham arm of the amendment of 2026-11-29 was run on 2026-11-30 (40 pairs, one discordant; H5 p = 0.16, so it is not
  supported). With an event rate of 3% and runs of about five steps the design cannot distinguish the estimators, so `gpt-oss:20b`
  is not run on it. The successor study is registered in PREREGISTRATION_LONG.md. With a single model there is no
  Holm correction to apply; no hypothesis is supported before it either.
