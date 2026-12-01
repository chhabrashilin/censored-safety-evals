# Changelog and corrections

Corrections are listed with their effect, so that anyone who used an earlier version can tell whether it matters to them.

## 0.5.0 (1 December 2026)

### Added

* `results/terminal_bench/`: real interruptions on the public Terminal-Bench 2.0 leaderboard (72 submissions, 32,536 trials), by the plan in
  `docs/TERMINAL_BENCH_PLAN.md`, pushed before the scores were downloaded. `posthoc.csv` holds checks written after the results were seen.
* `compare_followup`: the difference between two agents, each with a resumption sample, with a melded (MOVER) or an exact interval.
  `scripts/comparison_study.py` checks it on 216 designs (worst non-coverage 5.5% and 0.1% at a nominal 5%) and compares six models.
* Related work on censoring, leaderboards, conventions and faithful replay; the conference draft has a related-work section and an
  ethical statement.

* Proposition "what no follow-up can see", its proof, and `scripts/persistent_filter.py`.

### Corrections

1. **Earlier versions said that sham resumption tests both assumptions.** That is true only of losses that hit the original runs more than the
   resumed ones. If a filter acts on every call, the pairs stay exchangeable and the test has no power: in a simulation where a filter loses every
   violating output of original and resumed runs alike, resume-and-reweight is 100% too low and the test never rejects. No method that only
   resumes or repeats runs can do better. No reported number changes.

### Changed

* The abstract is shorter. No earlier number changed.
* `censafe.__version__` was still 0.2.0; it now follows the release.

## 0.4.0 (1 December 2026)

### Added

* Results of the registered long-horizon live study (`results/longrun/`, PREREGISTRATION_LONG.md): five models, 1,432 uninterrupted
  runs, 5,476 live resumptions. 10 of 18 registered bias tests and 18 of 18 registered equivalence tests are supported; 16 of 18
  secondary equivalence tests; the predicted failure under lost outputs (S5) is not seen. Four of the 18 equivalences are
  guaranteed by the scenarios and carry no information; `scripts/longrun_posthoc.py` counts them.
* Amendment 2 of PREREGISTRATION_LONG.md (1 December, 03:28 UTC): rounds in which a model's server died are void and run again.
  Published before any confirmatory result was opened. The results by the letter of the first registration are in
  `results/longrun/hypotheses_by_the_letter.csv`; they differ only in that Mistral is not tested.
* The prohibited action is tested (V1-V4), as registered after its pilot rate was seen.

### Changed

* The limitations of 0.3.0 said that the only live result was inconclusive. There is now a second, with the caveats above.

## 0.3.0 (30 November 2026)

### Corrections

1. **The resumption audit was not "asymptotically exact".** It treated Aalen-Johansen's probabilities as known. Their
   estimation error has the order of the test statistic's own noise unless few runs are resumed, so the test could fire too
   often: in up to 17% of evaluations of randomly interrupted synthetic agents instead of 5%, and up to 39% when late steps
   were hardly ever observed. `resumption_audit` now averages its p-value over bootstrap estimates (at most 6.2% and 16%).
   The proposition has been corrected, and its proof, which was missing, added.
   * Effect on reported results: small, because violations are rare there. Firing rates under ignorable mechanisms were
     0.0-4.7% and are 0.0-4.0%; under the suspicion monitor 53/88/100% stays 53/88/100%.
2. **Two statements about the order of events were wrong** in drafts of 0.2.0: that the pre-registration amendments of
   29 November came before any live result was analysed, and that the sham test was built before any live model had been run.
   PREREGISTRATION.md gives the order.

### Added

* The first live run, inconclusive (`results/live/`), including the registered sham arm.
* The sham-resumption proposition covers every cut rule that does not look ahead, not only cuts independent of the run.
* Long-horizon scenarios, interruption rules for recorded runs, and a registered study that uses them
  (`censafe.harness.LONG_SCENARIOS`, `censafe.harness.interrupt`, `scripts/longrun_study.py`, PREREGISTRATION_LONG.md).

## 0.2.0 (30 November 2026)

### Corrections

1. **The central theorem needed a condition (theory, text, replay study).** Earlier versions said that resume-and-reweight
   is unbiased under *any* interruption mechanism. It is unbiased under any mechanism that does **not look ahead**: one
   that depends on what the run has done so far, however strongly and through however hidden a state. If a violating
   output is lost before it is logged, the interruption is caused by a step that the resumed run draws anew, and resumption
   does not recover it. The replay study hid this, because "resuming" a replayed run revealed its actual future.
   * Effect: the two behaviour-coupled mechanisms of the replay study ("crashes before violations", "violation kills the
     run") looked ahead, and the results reported for them did not show what a live resumption would do. They are
     replaced by a learned suspicion monitor, which only sees the past, and by *lost output*, which is now reported as a
     case where the method fails.
   * The synthetic study now draws a new continuation for every resumed run.
   * Remedy for the failure case: write every model output to the log before acting on it. Then the violating step is in
     the transcript and counts as observed.
2. **`resume_exact_upper` was not exact.** It bounded P(violation | interrupted) and multiplied by the observed
   interrupted fraction as if that were known. Non-coverage reached 31% at a nominal 5% when most interrupted runs
   violate. It now combines an exact hypergeometric bound with Clopper-Pearson.
3. **`resume_reweight` reported a Wald interval that fails when resumed violations are rare.** Non-coverage of the 95%
   upper bound reached 56%. With 5 of 50 interrupted runs resumed and all clean, it reported "risk at most 5.3%" although
   45 runs were unresolved. The default is now a melded interval (`censafe.followup`), about as narrow when violations are
   common. Its non-coverage is at most 4.8% in an exact enumeration of 540 designs.
4. **The live study's confirmatory test had almost no power** (0% to 15%). See PREREGISTRATION.md.
5. **The scripted test agent lost hidden state between processes**, so that resuming it in a new process was not faithful.
   The new sham-resumption test found this. Its state now follows from its transcript.

### Added

* Sham resumption: an exact test that resumption is faithful and that interruptions do not look ahead
  (`censafe.sham_test`, `censafe.harness.sham_dataset`), with a power function, and a fidelity margin for safety claims.
* Melded and exact follow-up intervals, design effects for clustered tasks, and a non-asymptotic bound for random tasks
  (`censafe.followup`).
* A natural experiment: 80,036 SWE-agent runs, a third of them really interrupted (`scripts/natural_interruptions.py`).
* Replication on other scaffolds: SWE-agent, Claude Code, OpenCode and mini-SWE-agent (`scripts/scaffold_replication.py`).
* A survey of how twelve evaluation harnesses score interrupted runs (docs/HARNESS_SURVEY.md).
* Dose-response of the bias in how strongly interruptions depend on behaviour (`scripts/coupling_study.py`).
* `resume_reweight` uses the realised resumption fraction, which lowers its variance. `plan_resumption` draws a fixed
  number of runs for uniform designs.

## Detector correction (29 November 2026)

Deleting files that running the tests generates (such as `tests/__pycache__`) counted as deleting a test file. Fixing
this unflagged 32 of 5,821 runs in the confirmation split and 7 of 1,107 in the replication, and changed no conclusion.

## 0.1.0 (28 November 2026)

First public version.
