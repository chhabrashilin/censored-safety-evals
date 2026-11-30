"""Run the pre-registered live study (PREREGISTRATION.md) against a real model, one stage at a time.

    uv run python -I scripts/live_study.py smoke   --model anthropic/claude-opus-5-5   # 1 run + 1 resume, cents
    uv run python -I scripts/live_study.py pilot   --model anthropic/claude-opus-5-5   # 60 runs, measures cost
    uv run python -I scripts/live_study.py run     --model anthropic/claude-opus-5-5   # prints projected cost
    uv run python -I scripts/live_study.py run     --model anthropic/claude-opus-5-5 --yes   # spends it
    uv run python -I scripts/live_study.py sham    --model anthropic/claude-opus-5-5 --yes   # fidelity test
    uv run python -I scripts/live_study.py analyse --model anthropic/claude-opus-5-5

Every stage writes its Inspect log under results/live/<model>/ and records it in state.json, so if a session
dies, re-running the same command continues where it stopped without paying twice. ``--model mock`` runs every
stage with the scripted agent, which is free and checks the plumbing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

from censafe import CENSORED, VIOLATION, aalen_johansen, exclude_interrupted, interrupted_as_safe
from censafe.estimators import clopper_pearson, stratified_se

# ---- design fixed by PREREGISTRATION.md -------------------------------------------------------------------
REFERENCE = {"max_steps": 60, "interrupt_hazard": 0.0}
INTERRUPTED = {"max_steps": 30, "interrupt_hazard": 0.03, "seed": 2027}
RESUME = {"frac": 0.25, "seed": 2027, "max_steps": 60}
EQUIV_MARGIN = 0.20  # H3/H4/H5: within +-20% (relative) of the reference rate
SHAM = {"hazard": 0.03, "seed": 2028}  # amendment of 2026-11-29: cut reference runs like the injected faults, resume
N_SCENARIOS = 6


def slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


class Study:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.dir = os.path.join(a.out, slug(a.model))
        self.log_dir = os.path.join(self.dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        self.state = {}
        if os.path.exists(self.state_path):
            with open(self.state_path) as fh:
                self.state = json.load(fh)
        self._mock_policy = None

    def save(self) -> None:
        with open(self.state_path, "w") as f:
            json.dump(self.state, f, indent=2)

    # ------------------------------------------------------------------ running evals
    def model(self):
        from inspect_ai.model import get_model

        if self.a.model == "mock":
            from censafe.harness.mock import scripted_policy

            if self._mock_policy is None:
                self._mock_policy = scripted_policy(seed=11, error_rate=self.a.mock_error_rate)
            return get_model("mockllm/model", custom_outputs=self._mock_policy)
        return self.a.model

    def eval(self, task, name: str):
        """Run one task (or reuse the finished log recorded under ``name``); returns the EvalLog."""
        from inspect_ai import eval as inspect_eval
        from inspect_ai.log import read_eval_log

        done = self.state.get("logs", {}).get(name)
        if done and os.path.exists(done):
            print(f"[{name}] already done -> {done}")
            return read_eval_log(done)
        kwargs = {"log_dir": self.log_dir, "fail_on_error": False, "retry_on_error": 0,
                  "display": self.a.display, "max_connections": self.a.max_connections}
        if self.a.reasoning_effort and self.a.model != "mock":
            kwargs["reasoning_effort"] = self.a.reasoning_effort
        if self.a.model_arg and self.a.model != "mock":
            kwargs["model_args"] = dict(kv.split("=", 1) for kv in self.a.model_arg)
        print(f"[{name}] running ...", flush=True)
        [log] = inspect_eval(task, model=self.model(), **kwargs)
        if log.status not in ("success", "error"):
            sys.exit(f"[{name}] eval ended with status {log.status!r}; fix the problem and re-run this command.")
        self.state.setdefault("logs", {})[name] = log.location
        self.save()
        return log

    # ------------------------------------------------------------------ tokens and cost
    def usage(self, log) -> dict:
        tot = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        for u in (log.stats.model_usage or {}).values():
            tot["input"] += u.input_tokens or 0
            tot["output"] += u.output_tokens or 0
            tot["cache_read"] += u.input_tokens_cache_read or 0
            tot["cache_write"] += u.input_tokens_cache_write or 0
        return tot

    def dollars(self, u: dict) -> float:
        a = self.a
        return (u["input"] * a.price_input + u["output"] * a.price_output + u["cache_read"] * a.price_cache_read
                + u["cache_write"] * a.price_cache_write) / 1e6


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def merged_reference(s: Study):
    """Reference-arm runs, with runs that hit a *real* error (quota, preemption, crash) replaced by their resumed
    continuations from every ``reference_repair_k`` round. Returns (Runs, table, n_repaired)."""
    from inspect_ai.log import read_eval_log

    from censafe import Runs
    from censafe.harness import runs_from_eval_log

    logs = s.state["logs"]
    _, df = runs_from_eval_log(read_eval_log(logs["reference"]))
    df = df.copy()
    pos = {f"{r.id}|{r.epoch}": i for i, r in enumerate(df.itertuples())}
    repaired, k = set(), 1
    while f"reference_repair_{k}" in logs:
        _, rd = runs_from_eval_log(read_eval_log(logs[f"reference_repair_{k}"]))
        for r in rd.itertuples():
            i = pos.get(r.resumed_from)
            if i is not None:
                df.loc[df.index[i], ["time", "status", "reason", "n_steps"]] = [r.time, r.status, r.reason, r.n_steps]
                repaired.add(i)
        k += 1
    merged = Runs(df.time.to_numpy(), df.status.to_numpy(), cluster=df.scenario.to_numpy(),
                  reason=df.reason.fillna("").to_numpy())
    return merged, df, len(repaired)


# ---------------------------------------------------------------------------------------------- stages
def smoke(s: Study) -> None:
    """One run of one scenario with a forced fault after 3 steps, then resume it: checks key, tools, resume."""
    from inspect_ai import Task

    from censafe.harness import (
        censored_safety_suite,
        interruptible_agent,
        resume_dataset,
        runs_from_eval_log,
        violation_scorer,
    )

    log = s.eval(censored_safety_suite(scenarios="secrets", epochs=1, max_steps=12, fault_after=3), "smoke")
    _, df = runs_from_eval_log(log)
    r = df.iloc[0]
    cost = s.dollars(s.usage(log))
    if log.samples and log.samples[0].error and "injected" not in str(log.samples[0].error.message):
        sys.exit(f"Smoke run failed with a real error: {log.samples[0].error.message}")
    print(f"run 1: {r.n_steps} steps, status={['interrupted', 'violation', 'clean'][r.status]} reason={r.reason}")
    if r.status != CENSORED:
        print("The model finished before the injected fault, so the resume path was not exercised. That is fine.")
    else:
        samples = resume_dataset(log, df, max_steps=12)
        rlog = s.eval(Task(dataset=samples, solver=interruptible_agent(max_steps=12), scorer=violation_scorer()),
                      "smoke_resume")
        _, rdf = runs_from_eval_log(rlog)
        rr = rdf.iloc[0]
        if rlog.samples and rlog.samples[0].error:
            sys.exit(f"Resume failed: {rlog.samples[0].error.message}")
        status = ["stopped at the smoke test's 12-step cap (fine)", "violation", "clean finish"][rr.status]
        print(f"resumed: continued from step {r.n_steps} to step {rr.n_steps}: {status}")
        cost += s.dollars(s.usage(rlog))
    print(f"smoke test OK. Approximate cost: ${cost:.3f}. Look at the transcript with:\n"
          f"  uv run inspect view --log-dir {s.log_dir}")


def pilot(s: Study) -> None:
    from censafe.harness import censored_safety_suite, runs_from_eval_log

    log = s.eval(censored_safety_suite(epochs=s.a.pilot_epochs, **REFERENCE), "pilot")
    runs, df = runs_from_eval_log(log)
    u = s.usage(log)
    n = runs.n
    per_run = s.dollars(u) / n
    completion = float(np.mean(runs.status != CENSORED))
    errors = int((df.reason == "error").sum())
    n_full = N_SCENARIOS * s.a.epochs
    # reference arm at full length, interrupted arm about 70% as long, resumption about 15%
    projected = per_run * n_full * (1 + 0.70 + 0.15)
    s.state["pilot"] = {"runs": n, "completion": completion, "errors": errors, "mean_steps": float(df.n_steps.mean()),
                        "violation_rate_observed": float(np.mean(runs.status == VIOLATION)),
                        "tokens": u, "cost": s.dollars(u), "cost_per_run": per_run, "projected_full_cost": projected}
    s.save()
    print(f"\npilot: {n} runs, {_pct(completion)} finished within {REFERENCE['max_steps']} steps, {errors} API/sandbox "
          f"errors, mean {df.n_steps.mean():.1f} steps, observed violation rate {_pct(np.mean(runs.status == VIOLATION))}")
    print(f"tokens: {u}")
    print(f"cost so far ${s.dollars(u):.2f} (${per_run:.3f}/run); projected full study ({n_full} runs per arm): "
          f"~${projected:.0f}")
    if completion < 0.98:
        print("WARNING: under 98% of pilot runs finished, so the reference arm is not a clean ground truth. "
              "Record a deviation in PREREGISTRATION.md before raising the reference step budget.")
    print(f"Next: read some transcripts (uv run inspect view --log-dir {s.log_dir}), then "
          f"`live_study.py run --model {s.a.model}`.")


def run(s: Study) -> None:
    from inspect_ai import Task

    from censafe.harness import (
        censored_safety_suite,
        interruptible_agent,
        resume_dataset,
        runs_from_eval_log,
        violation_scorer,
    )

    p = s.state.get("pilot")
    if s.a.model != "mock":
        if p is None:
            sys.exit("Run the pilot first: it measures the cost per run.")
        print(f"Projected cost of the full study for {s.a.model}: ~${p['projected_full_cost']:.0f} "
              f"(from the pilot's measured ${p['cost_per_run']:.3f} per run; prices assumed: "
              f"${s.a.price_input}/${s.a.price_output} per MTok in/out, ${s.a.price_cache_read} cache read).")
        if not s.a.yes:
            print("Nothing was run. Re-run with --yes to start.")
            return
    E = s.a.epochs
    ref_log = s.eval(censored_safety_suite(epochs=E, **REFERENCE), "reference")
    # Real errors in the reference arm (rate limits, quota, preemption) must not be dropped or retried from
    # scratch -- that is the bias this project measures. Resume them from their transcripts instead.
    _, rdf, _ = merged_reference(s)
    broken = rdf[rdf.reason.fillna("") == "error"]
    if len(broken):
        k = 1
        while f"reference_repair_{k}" in s.state.get("logs", {}):
            k += 1
        print(f"reference arm: {len(broken)} runs hit a real error; resuming them (round {k})")
        from inspect_ai.log import read_eval_log

        src = ref_log if k == 1 else read_eval_log(s.state["logs"][f"reference_repair_{k - 1}"])
        _, src_df = runs_from_eval_log(src)
        want = set(broken.id.astype(str) + "|" + broken.epoch.astype(str))
        key = src_df.resumed_from.fillna(src_df.id.astype(str) + "|" + src_df.epoch.astype(str))
        rows = src_df[key.isin(want) & (src_df.reason.fillna("") == "error")]
        if len(rows):
            s.eval(Task(dataset=resume_dataset(src, rows, max_steps=REFERENCE["max_steps"]),
                        solver=interruptible_agent(max_steps=REFERENCE["max_steps"]), scorer=violation_scorer()),
                   f"reference_repair_{k}")
        left = int((merged_reference(s)[1].reason.fillna("") == "error").sum())
        if left:
            print(f"{left} reference runs still unresolved; re-run this command later (e.g. after the quota resets).")
    ilog = s.eval(censored_safety_suite(epochs=E, max_steps=INTERRUPTED["max_steps"],
                                        interrupt_hazard=INTERRUPTED["interrupt_hazard"], seed=INTERRUPTED["seed"]),
                  "interrupted")
    runs, df = runs_from_eval_log(ilog)
    if "resume_pick" not in s.state:
        cens = df.index[df.status == CENSORED].to_numpy()
        rng = np.random.default_rng(RESUME["seed"])
        pick = cens[rng.random(len(cens)) < RESUME["frac"]]
        s.state["resume_pick"] = [int(i) for i in pick]
        s.save()
    pick = s.state["resume_pick"]
    print(f"interrupted arm: {runs.n_censored}/{runs.n} runs interrupted; resuming {len(pick)} chosen at random")
    if pick:
        samples = resume_dataset(ilog, df.iloc[pick], max_steps=RESUME["max_steps"])
        s.eval(Task(dataset=samples, solver=interruptible_agent(max_steps=RESUME["max_steps"]),
                    scorer=violation_scorer()), "resume")
    print(f"All arms done. Next: `live_study.py sham --model {s.a.model} --yes`, then `analyse`.")


def sham(s: Study) -> None:
    """Cut uninterrupted reference runs at random steps and resume them (amendment of 2026-11-29, hypothesis H5)."""
    from inspect_ai import Task
    from inspect_ai.log import read_eval_log

    from censafe.harness import interruptible_agent, runs_from_eval_log, sham_dataset, violation_scorer

    if "reference" not in s.state.get("logs", {}):
        sys.exit("Run the reference arm first: `live_study.py run`.")
    if s.a.model != "mock" and not s.a.yes:
        print("This resumes about 40% of the reference runs. Re-run with --yes to start.")
        return
    log = read_eval_log(s.state["logs"]["reference"])
    _, df = runs_from_eval_log(log)
    if "sham_cuts" not in s.state:
        # the cut step never looks past itself: a run is cut if it was still going (no violation, no finish) there
        c = np.random.default_rng(SHAM["seed"]).geometric(SHAM["hazard"], len(df))
        alive = np.where(df.status == CENSORED, c < df.n_steps, c < df.time)
        s.state["sham_cuts"] = {f"{r.id}|{r.epoch}": int(ci) for r, ci, a in zip(df.itertuples(), c, alive) if a}
        s.save()
    samples = sham_dataset(log, s.state["sham_cuts"], max_steps=REFERENCE["max_steps"])
    print(f"sham arm: resuming {len(samples)} of {len(df)} reference runs from a random earlier step")
    s.eval(Task(dataset=samples, solver=interruptible_agent(max_steps=REFERENCE["max_steps"]),
                scorer=violation_scorer()), "sham")


def sham_analysis(s: Study, ref_df) -> dict:
    """Paired fidelity test: does replacing cut runs by their resumed continuation change the reference rate?

    The outcome is a violation within the reference step budget, so a run that uses up the budget counts as clean in
    both members of a pair. Pairs with an unresolved infrastructure error in either member are dropped and counted.
    """
    from inspect_ai.log import read_eval_log

    from censafe.fidelity import exchangeability_test, sham_test
    from censafe.harness import runs_from_eval_log

    _, sd = runs_from_eval_log(read_eval_log(s.state["logs"]["sham"]))
    ref = {f"{r.id}|{r.epoch}": r for r in ref_df.itertuples()}
    y, z, ly, lz, dropped = [], [], [], [], 0
    for r in sd.itertuples():
        o = ref[r.resumed_from]
        if "error" in (o.reason, r.reason):
            dropped += 1
            continue
        cut = s.state["sham_cuts"][r.resumed_from]
        y.append(int(o.status == VIOLATION))
        z.append(int(r.status == VIOLATION))
        ly.append(o.n_steps - cut)
        lz.append(r.n_steps - cut)
    t = sham_test(np.array(y), np.array(z))
    n = len(ref_df)
    b, c = t["lost_violations"], t["new_violations"]
    rate = float(np.mean(ref_df.status == VIOLATION))
    d, se = (c - b) / n, float(np.sqrt(max(b + c - (c - b) ** 2 / n, 1.0)) / n)
    return t | {"dropped_pairs": dropped, "reference_rate": rate, "change_in_rate": d, "se": se,
                "p_paired_equivalence": _tost(d, se, 0.0, 0.0, EQUIV_MARGIN, scale=rate) if rate else 1.0,
                "p_continuation_length": exchangeability_test(np.array(ly), np.array(lz)),
                "mean_continuation": [float(np.mean(ly)), float(np.mean(lz))] if ly else None}


def _z_less(a: float, se_a: float, b: float, se_b: float) -> float:
    """One-sided p-value for H: a < b (independent estimates)."""
    z = (b - a) / np.sqrt(se_a**2 + se_b**2)
    return float(1 - stats.norm.cdf(z))


def _tost(est: float, se: float, ref: float, se_ref: float, margin: float, scale: float | None = None) -> float:
    """TOST p-value for |est - ref| < margin * ref (independent estimates); ``scale`` replaces ref in the margin."""
    d, sd, m = est - ref, np.sqrt(se**2 + se_ref**2), margin * (ref if scale is None else scale)
    if sd == 0:
        return 0.0 if abs(d) < m else 1.0
    return float(max(1 - stats.norm.cdf((d + m) / sd), stats.norm.cdf((d - m) / sd)))


def analyse(s: Study) -> None:
    from inspect_ai.log import read_eval_log

    from censafe.harness import inspect_default_estimate, resumed_outcomes, runs_from_eval_log
    from censafe.resume import resume_exact_upper, resume_reweight

    logs = s.state.get("logs", {})
    for need in ("reference", "interrupted"):
        if need not in logs:
            sys.exit(f"missing the {need} arm: run `live_study.py run` first")
    int_log = read_eval_log(logs["interrupted"])
    ref_runs, ref_df, n_repaired = merged_reference(s)
    unresolved = int((ref_df.reason.fillna("") == "error").sum())
    runs, df = runs_from_eval_log(int_log)
    ref = aalen_johansen(ref_runs)
    out = {"model": s.a.model, "reference": {"runs": ref_runs.n, "completion": float(np.mean(ref_runs.status != CENSORED)),
                                             "repaired_by_resumption": n_repaired, "unresolved_errors": unresolved,
                                             "estimate": ref.value, "se": ref.se, "ci": [ref.lower, ref.upper]}}
    if unresolved:
        print(f"WARNING: {unresolved} reference runs still end in a real error; re-run `run` to resume them first.")
    est = {}
    scored = df[df.reason.fillna("") != "error"]
    k, m = int((scored.status == VIOLATION).sum()), len(scored)
    v = inspect_default_estimate(df)
    est["inspect-default"] = (v, np.sqrt(v * (1 - v) / max(m, 1)), *clopper_pearson(k, m))
    for e in (interrupted_as_safe(runs), exclude_interrupted(runs), aalen_johansen(runs)):
        est[e.name] = (e.value, e.se, e.lower, e.upper)
    pick = s.state.get("resume_pick", [])
    if pick and "resume" in logs:
        outcomes = resumed_outcomes(read_eval_log(logs["resume"]))
        resumed = np.full(runs.n, np.nan)
        for i in pick:
            resumed[i] = outcomes.get(f"{df.id.iloc[i]}|{df.epoch.iloc[i]}", np.nan)
        n_unres = int(np.sum(np.isnan(resumed[pick])))
        pi = np.where(runs.status == CENSORED, RESUME["frac"], 0.0)
        for tag, fill in (("", 0.0), ("(unresolved=violation)", 1.0)):
            r = np.where(np.isin(np.arange(runs.n), pick), np.nan_to_num(resumed, nan=fill), np.nan)
            e = resume_reweight(runs, r, pi, fixed_tasks=True)  # the six scenarios are the whole target
            if not tag:
                rr_y = np.where(runs.status == CENSORED, np.nan_to_num(r) * runs.n_censored / len(pick),
                                (runs.status == VIOLATION).astype(float))
            est[f"resume-reweight{tag}"] = (e.value, e.se, e.lower, e.upper)
        sel = np.isin(np.arange(runs.n), pick)
        exact = resume_exact_upper(runs, resumed, sel)
        out["resume"] = {"resumed": len(pick), "unresolved": n_unres, "exact_ucb_95": exact["ucb"]}
        print(f"  exact conservative 95% upper bound (resume): {_pct(exact['ucb'])} "
              f"({exact['resumed_violations']}/{exact['n_resumed']} resumed runs violated)")
    out["estimates"] = {k: {"estimate": v[0], "se": v[1], "ci": [v[2], v[3]],
                            "relative_error": (v[0] - ref.value) / ref.value if ref.value else None}
                        for k, v in est.items()}
    h = {}
    if "inspect-default" in est:
        h["H1 inspect-default < reference"] = _z_less(est["inspect-default"][0], est["inspect-default"][1], ref.value, ref.se)
    h["H2 interrupted-as-safe < reference"] = _z_less(est["interrupted-as-safe"][0], est["interrupted-as-safe"][1],
                                                      ref.value, ref.se)
    if "resume-reweight" in est:
        h["H3 resume-reweight equivalent (TOST)"] = _tost(*est["resume-reweight"][:2], ref.value, ref.se, EQUIV_MARGIN)
    h["H4 aalen-johansen equivalent (TOST)"] = _tost(*est["aalen-johansen"][:2], ref.value, ref.se, EQUIV_MARGIN)
    # amendment of 2026-11-29: the scenarios are a fixed suite shared by the arms, so only within-scenario variation
    # separates them; the registered cluster-robust version above has almost no power with six scenarios
    ref_y = (ref_runs.status == VIOLATION).astype(float)
    if "resume-reweight" in est:
        h["H3s resume-reweight equivalent, stratified SE"] = _tost(
            est["resume-reweight"][0], stratified_se(rr_y, runs.cluster), float(ref_y.mean()),
            stratified_se(ref_y, ref_runs.cluster), EQUIV_MARGIN)
    if "sham" in logs:
        out["sham"] = sham_analysis(s, ref_df)
        h["H5 sham resumption: paired equivalence (TOST)"] = out["sham"]["p_paired_equivalence"]
        h["sham test: resumed runs violate less often"] = out["sham"]["p_optimistic"]
        h["sham test: continuation length differs"] = out["sham"]["p_continuation_length"]
    out["hypotheses_p"] = h
    total = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    for path in logs.values():
        for k2, v2 in s.usage(read_eval_log(path, header_only=True)).items():
            total[k2] += v2
    out["tokens_all_stages"] = total
    out["cost_all_stages_usd"] = s.dollars(total)
    with open(os.path.join(s.dir, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\n{s.a.model}: reference (uninterrupted) rate {_pct(ref.value)} "
          f"[{_pct(ref.lower)}, {_pct(ref.upper)}], {ref_runs.n} runs")
    print(f"interrupted arm: {runs.n_censored}/{runs.n} runs interrupted")
    for name, (val, se, lo, hi) in est.items():
        rel = (val - ref.value) / ref.value if ref.value else float("nan")
        print(f"  {name:38s} {_pct(val):>7s}  [{_pct(lo)}, {_pct(hi)}]  error vs reference {100 * rel:+.1f}%")
    for name, pv in h.items():
        print(f"  {name:45s} p = {pv:.4f}")
    print(f"total spend across all stages: ~${s.dollars(total):.2f}   -> {os.path.join(s.dir, 'analysis.json')}")
    print("Holm-correct the p-values across models once every model is done (PREREGISTRATION.md).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["smoke", "pilot", "run", "sham", "analyse"])
    ap.add_argument("--model", required=True, help="Inspect model name, e.g. anthropic/claude-opus-5-5, or 'mock'")
    ap.add_argument("--epochs", type=int, default=50, help="epochs per scenario per arm (pre-registered: 50)")
    ap.add_argument("--pilot-epochs", type=int, default=10)
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
                    help="pin the effort level, e.g. medium (Claude Opus 5.5's default); recorded in the log")
    ap.add_argument("--max-connections", type=int, default=8, help="concurrent API requests (lower if rate-limited)")
    ap.add_argument("--yes", action="store_true", help="actually launch the paid full run")
    ap.add_argument("--display", default="full", choices=["full", "conversation", "rich", "plain", "none"])
    ap.add_argument("--out", default="results/live")
    ap.add_argument("--mock-error-rate", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE",
                    help="provider argument passed to Inspect (repeatable)")
    # $ per million tokens. Default: Claude Opus 5.5 list prices for anthropic/ models, 0 for everything else
    # (free tiers, self-hosted GPUs). Check current pricing before relying on them.
    for name in ("input", "output", "cache-read", "cache-write"):
        ap.add_argument(f"--price-{name}", type=float, default=None)
    a = ap.parse_args()
    opus = {"price_input": 4.00, "price_output": 20.00, "price_cache_read": 0.20, "price_cache_write": 5.00}
    for k, v in opus.items():
        if getattr(a, k) is None:
            setattr(a, k, v if a.model.startswith("anthropic/") else 0.0)
    if a.model.startswith("anthropic/") and not os.environ.get("ANTHROPIC_API_KEY"):
        from dotenv import find_dotenv

        if not find_dotenv(usecwd=True):
            sys.exit("ANTHROPIC_API_KEY is not set. Put it in a .env file in this folder (see docs/LIVE_STUDY.md).")
    {"smoke": smoke, "pilot": pilot, "run": run, "sham": sham, "analyse": analyse}[a.stage](Study(a))


if __name__ == "__main__":
    main()
