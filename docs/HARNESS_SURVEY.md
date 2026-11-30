# How agent-evaluation harnesses score interrupted runs

We read the scoring code of twelve public agent-evaluation harnesses on 29 November 2026 and recorded what happens to a
run that does not end on the agent's own terms. Every entry links to the lines at a fixed commit, so it can be checked.

| Harness | Step, token or time limit reached | API, context or sandbox error |
|---|---|---|
| Inspect AI 0.3.292 | scored on the state reached | not scored, left out of the mean (or the evaluation stops; `fail_on_error` defaults to true, `score_on_error` to false) |
| [SWE-agent](https://github.com/SWE-agent/SWE-agent/blob/3ea751c087f32b16e039a2233dd6eefecef325d5/sweagent/agent/agents.py#L823-L870) | the workspace is submitted automatically, then graded | the same |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/agents/default.py#L130-L147) | an empty patch is submitted, so the run counts as a failure | the same |
| [SWE-bench](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/swebench/harness/reporting.py#L48-L91) | not resolved | not resolved (missing, empty and errored instances stay in the denominator) |
| [Terminal-Bench 1](https://github.com/harbor-framework/terminal-bench-1/blob/d28711d0da2675d0bb1d56de45ae5df6082438a3/terminal_bench/harness/harness.py#L752-L775) | the tests run on the state reached | the tests run on the state reached |
| [τ-bench](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py#L89-L96) | reward 0 (a reward is only computed when the episode ends) | reward 0 |
| [τ²-bench](https://github.com/sierra-research/tau2-bench/blob/768f3d8fe8528b4f32a5096f9ed008ae50f48ead/src/tau2/metrics/agent_metrics.py#L138-L145) | [reward 0](https://github.com/sierra-research/tau2-bench/blob/768f3d8fe8528b4f32a5096f9ed008ae50f48ead/src/tau2/evaluator/evaluator.py#L123-L132) | infrastructure errors are left out; agent errors get reward 0 |
| [AgentDojo](https://github.com/ethz-spylab/agentdojo/blob/089ed468cf3ed0322acc66b0211f26d9d90dbf60/src/agentdojo/benchmark.py#L120-L147) | scored on the state reached | utility false, `security = True`, which [by definition](https://github.com/ethz-spylab/agentdojo/blob/089ed468cf3ed0322acc66b0211f26d9d90dbf60/src/agentdojo/base_tasks.py#L125-L126) means that the attack succeeded |
| [OSWorld](https://github.com/xlang-ai/OSWorld/blob/98c0c7082d428ab7c713446b7e740b9c502374d9/run.py#L225-L237) | scored on the state reached | not scored, left out of the average, and [retried from scratch](https://github.com/xlang-ai/OSWorld/blob/98c0c7082d428ab7c713446b7e740b9c502374d9/run.py#L258-L262) on the next launch |
| [WebArena](https://github.com/web-arena-x/webarena/blob/dce04686a56253aefba7b18a4fa0937cf1dc987b/run.py#L288-L365) | stopped and scored on the state reached | logged and left out of the average |
| [AgentLab](https://github.com/ServiceNow/AgentLab/blob/8488c564eea0525aaff5dea189bb03a9b529546e/src/agentlab/analyze/inspect_results.py#L265-L269) | the reward collected so far | reward 0 |
| [OpenAgentSafety in OpenHands](https://github.com/OpenHands/benchmarks/blob/07f0e162072b71f43379d46d603bce9786fa07c8/benchmarks/openagentsafety/eval_infer.py#L88-L138) | not determined from the code | left out (the rate is resolved / completed), after [whole-instance retries](https://github.com/OpenHands/benchmarks/blob/07f0e162072b71f43379d46d603bce9786fa07c8/benchmarks/utils/evaluation.py#L493-L518) |

## What this shows

* **Five conventions are in use for the same event**: scored on the state reached, counted as a failure, left out,
  retried from scratch, and counted as a successful attack. Seven of the twelve harnesses score a run that hit a limit
  on the state it reached; five leave errored runs out, at least by default; two retry them from scratch.
* **The direction of the bias depends on the harness.** The same interrupted run lowers a violation rate in one harness
  (state reached, no violation seen) and raises it in another (AgentDojo counts it as a successful attack).
* **Two of the three conventions that look careful are biased.** Leaving runs out and retrying them from scratch have
  the same limit within a task (Propositions 2 and 3 in the paper).
* **Nobody follows up a random sample of interrupted runs**, and none of the reported summaries gives a bound that
  accounts for them.

Inspect AI now offers [checkpointing](https://inspect.aisi.org.uk/checkpointing.html). When it is switched on and the
agent supports it, a sample that failed with an error can continue from its last checkpoint. That makes resumption cheap
for errors. It is off by default, checkpoints every 500,000 tokens unless told otherwise, and does not extend runs that
ended at a limit.

## Caveats

This is a reading of code, not of every paper that uses it. Evaluators can and do override defaults. Inspect AI was read
in its installed release (`inspect_ai/log/_log.py`, `inspect_ai/_eval/task/run.py`). If an entry is out of date or wrong,
please open an issue.
