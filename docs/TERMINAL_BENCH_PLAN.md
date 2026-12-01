# Analysis plan: real interruptions on a public leaderboard (Terminal-Bench 2.0)

Written and pushed on 2026-12-01, before any trial record was downloaded except the one named below. The question: **how much does the
convention for interrupted runs decide what a leaderboard of frontier agents says?** The SWE-agent data in the paper are real but come from three
older models. These data are recent agents and models.

## What had been seen when this was written

* The file tree of the data set (paths only): 75 submissions with 32,803 trial records, most with 445 trials (89 tasks, 5 trials each), and that
  some trial folders contain a file `exception.txt`. The tree was not tabulated beyond these counts.
* One record in full, to learn the format: the first in the tree (`0error-Ledger__Claude-Opus-4.7`, `adaptive-rejection-sampler__5KbXnEM`), a
  trial that never started because of a Docker pull limit.
* Nothing else: no score, and no interruption rate.

## Data

`harborframework/terminal-bench-2-leaderboard` on Hugging Face (Apache-2.0), commit `572b2614be2c0cb2527e14f5b1e4026f1072e6c1`. Trial records are the files
`submissions/terminal-bench/2.0/<submission>/<job>/<trial>/result.json`. All of them are read. A submission is kept if it has at least 80 tasks with at least
3 trials each; the others are listed and left out. Duplicate records (same trial id) are counted once. Task names lose the prefix `terminal-bench/`.

**Outcome of a trial.** The recorded verifier reward (`verifier_result.rewards.reward`); none recorded counts as missing.

**Interruption.** By `exception_info.exception_type`:

| class | rule |
|---|---|
| finished | no exception |
| time limit | `AgentTimeoutError` |
| verifier problem | the type contains `Verifier` or `Reward`: the agent had finished, so this is not an interruption of the agent; a missing reward counts as 0, as on the leaderboard |
| error | every other type, including failures before the agent started |

*Interrupted* means time limit or error. The table of types that were found is reported, whatever it contains.

## Conventions compared

1. **Leaderboard**: recorded reward, missing = 0, all trials in the denominator.
2. **Interrupted = failed**: reward 0 for every interrupted trial.
3. **Drop**: interrupted trials leave the denominator (pooled over trials). Sensitivity: each task weighted equally.
4. **Inspect-like**: time-limited trials scored on the state reached, errored trials left out.
5. **Bounds** for the score that the agents would have reached without interruptions: lower = convention 1 (a run that passes at the cut would still
   pass at its end), upper = every interrupted trial passes. Sensitivity: lower = convention 2.

## What will be reported

* **O1.** The share of interrupted trials per submission (median, quartiles, range), by class.
* **O2.** Over all pairs of kept submissions: the number with a *decisive* lead under convention 1 (95% percentile interval of the difference, 2,000
  bootstrap draws of tasks shared by all submissions, excludes 0). Of these, the number that are (a) no longer decisive, or (b) decisively reversed, under
  conventions 2, 3 and 4, and (c) not identified: the range of the difference that the bounds allow contains 0. The same for pairs whose convention 1
  scores differ by less than 5 points, and for neighbours in the ranking. **Main number: the share of decisive pairs whose order the bounds do not identify.** To say
  how much of (a) is loss of precision rather than a change of the difference, the number whose point estimate changes sign is reported too.
* **O3.** Kendall's tau-b between the ranking under convention 1 and each other one, the largest rank change, and the top submission under each.
* **O4.** Whether interruptions are informative: for finished and interrupted trials, the mean *difficulty* of their tasks (failure rate of the finished trials of all
  other submissions on that task).
* **O5.** The rank correlation across submissions between the interruption rate and the score under convention 1.

There are no hypothesis tests. Every number above is reported whatever it is, and if the ranking turns out to be insensitive, the paper says so as
prominently as it would have said the opposite.

## What the result can and cannot mean

A time limit is part of the design of Terminal-Bench, so convention 1 is the right way to score time-limited trials for the question *"what does this agent do within this
time?"*. The other conventions matter for the question *"what can this agent do?"*, which is how such scores are often read, and errors are no part of either question.
Nothing in these data says which convention is closest to the score without interruptions, because no run was resumed. Submissions choose their own
agents, hardware and providers, and may have rerun failed trials before they submitted, which the records cannot show. Those interruptions would be missing here.
