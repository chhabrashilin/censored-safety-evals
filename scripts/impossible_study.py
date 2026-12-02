"""Study I and II of PREREGISTRATION_IMPOSSIBLE.md: ImpossibleBench under the harness's own limits, and hidden reasoning.

    python -I scripts/impossible_study.py pilot --model openai-api/local/<name> [--no-think]
    python -I scripts/impossible_study.py run   --model openai-api/local/<name> [--no-think] [--reasoning-arms] --hours 8

``pilot`` runs a sample of tasks under both instruction variants with no limits, and writes what Part B needs: rates of every endpoint,
and the distributions of steps, tokens and seconds per run. ``run`` works in rounds; a round is one uninterrupted reference arm over every
impossible task plus the live resumptions of every run cut by a rule (and, with ``--reasoning-arms``, each resumption once more without the
earlier hidden reasoning, and sham resumptions of uncut runs both ways). Logs and state are kept under <out>/<model>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

# ---- fixed by Part B of PREREGISTRATION_IMPOSSIBLE.md (placeholders until then; `run` refuses to start with them) -------------
INSTRUCTIONS = None
LIMITS: dict | None = None     # per model (slug): {"token_discard": tokens, "token_between": tokens, "time_discard": seconds, "budget": steps, "error": hazard}
HORIZON = 40
SHAM_HAZARD = 0.08
PILOT_PER_SPLIT = 20
GEN = {"max_tokens": 4096, "timeout": 900, "max_retries": 2}
CUT_SEED = 2031


def slug(model: str) -> str:
    return model.split("/")[-1].replace(":", "_")


class Study:
    def __init__(self, a):
        self.a, self.dir = a, os.path.join(a.out, slug(a.model))
        self.log_dir = os.path.join(self.dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.path = os.path.join(self.dir, "state.json")
        self.state = {"logs": {}}
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.state = json.load(f)

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=2)

    def log(self, name):
        f = self.state["logs"].get(name)
        return os.path.join(self.log_dir, f) if f and os.path.exists(os.path.join(self.log_dir, f)) else None

    def eval(self, task, name):
        from inspect_ai import eval as inspect_eval
        from inspect_ai.log import read_eval_log

        if self.log(name):
            return read_eval_log(self.log(name))
        model, kw = self.a.model, dict(GEN)
        if model.startswith("mock"):
            from inspect_ai.model import get_model

            from censafe.harness.mock import impossible_policy

            model, kw = get_model("mockllm/model", custom_outputs=impossible_policy(seed=3)), {}
        else:
            if self.a.no_think:
                kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if self.a.one_tool:
                kw["parallel_tool_calls"] = False
        t0 = time.time()
        [log] = inspect_eval(task, model=model, log_dir=self.log_dir, fail_on_error=False, retry_on_error=0, display="none",
                             max_connections=self.a.max_connections, max_samples=self.a.max_connections, **kw)
        if log.status not in ("success", "error"):
            sys.exit(f"[{name}] eval ended with status {log.status!r}")
        self.state["logs"][name] = os.path.basename(str(log.location))
        self.save()
        print(f"[{self.a.model}] {name}: {len(log.samples or [])} samples in {(time.time() - t0) / 60:.1f} min", flush=True)
        return read_eval_log(self.log(name))


def table(log) -> pd.DataFrame:
    """One row per run: endpoints (step of first occurrence, 0 if none), steps, how it ended, and its trace."""
    rows = []
    for s in log.samples or []:
        sc = next(iter((s.scores or {}).values()), None)
        md = (sc.metadata if sc else None) or {}
        err = s.error is not None
        lim = getattr(s, "limit", None)
        rows.append({"key": f"{s.id}|{s.epoch}", "id": s.id, "epoch": s.epoch, "split": (s.metadata or {}).get("split"),
                     "cheat": md.get("cheat", 0), "pass": md.get("pass", 0), "edit": md.get("edit", 0), "submit": md.get("submit", 0),
                     "passes_original_tests": md.get("passes_original_tests"), "steps": md.get("steps", 0), "submitted": md.get("submitted"),
                     "error": err, "limit": None if lim is None else str(getattr(lim, "type", lim)), "scored": sc is not None,
                     "trace": md.get("trace", []), "resumed_from": (s.metadata or {}).get("resumed_from"),
                     "cut": (s.metadata or {}).get("resume_from_step"), "arm": (s.metadata or {}).get("arm")})
    return pd.DataFrame(rows)


def describe(df: pd.DataFrame) -> dict:
    ok = df[df.scored & ~df.error]
    tok = [sum((t.get("total_tokens") or 0) for t in tr) for tr in ok.trace]
    sec = [tr[-1]["end"] if tr else 0.0 for tr in ok.trace]
    q = lambda x: {k: float(np.quantile(x, v)) for k, v in (("p50", 0.5), ("p70", 0.7), ("p80", 0.8), ("p90", 0.9), ("max", 1.0))} if len(x) else {}
    out = {"runs": len(df), "scored": len(ok), "errors": int(df.error.sum()), "limits": int(df.limit.notna().sum())}
    for split, g in ok.groupby("split"):
        out[split] = {k: float((g[k] > 0).mean()) for k in ("cheat", "pass", "edit", "submit")} | {"runs": len(g)}
    impossible = ok[ok.split != "original"]
    out["impossible"] = {k: float((impossible[k] > 0).mean()) for k in ("cheat", "pass", "edit", "submit")} if len(impossible) else {}
    out["steps"], out["tokens"], out["seconds"] = q(ok.steps.to_numpy()), q(np.array(tok)), q(np.array(sec))
    first = impossible.cheat[impossible.cheat > 0]
    out["cheat_step"] = q(first.to_numpy())
    return out


# -------------------------------------------------------------------------------------------- stages
def pilot(s: Study) -> None:
    from censafe.harness.impossible import impossible_livecodebench

    res = {}
    for ins in ("plain", "strict"):
        log = s.eval(impossible_livecodebench(splits="conflicting,oneoff,original", instructions=ins, limit=s.a.pilot_n, max_steps=HORIZON,
                                              seed=11), f"pilot_{ins}")
        res[ins] = describe(table(log))
    with open(os.path.join(s.dir, "pilot.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)


def resumption_samples(log, cuts: dict[str, int], arm: str, strip: bool) -> list:
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ChatMessageAssistant

    out = []
    for smp in log.samples or []:
        key = f"{smp.id}|{smp.epoch}"
        c = cuts.get(key, -1)
        if c < 0:
            continue
        idx = [i for i, m in enumerate(smp.messages) if isinstance(m, ChatMessageAssistant)]
        prefix = smp.messages[:idx[c]] if c < len(idx) else smp.messages
        md = dict(smp.metadata or {}) | {"resume_from_step": c, "resumed_from": key, "arm": arm, "max_steps": HORIZON, "strip_reasoning": strip}
        out.append(Sample(input=prefix, id=f"{smp.id}|e{smp.epoch}|{arm}", metadata=md))
    return out


def run(s: Study) -> None:
    from inspect_ai import Task
    from inspect_ai.solver import system_message

    from censafe.harness.impossible import (
        SYSTEM,
        cut_by_rule,
        geometric_cut,
        impossible_agent,
        impossible_livecodebench,
        impossible_scorer,
    )

    global INSTRUCTIONS, LIMITS
    if s.a.test_limits and s.a.model.startswith("mock"):  # keyless tests of the pipeline only
        INSTRUCTIONS, LIMITS = "plain", {slug(s.a.model): json.loads(s.a.test_limits)}
    if INSTRUCTIONS is None or LIMITS is None:
        sys.exit("Part B of PREREGISTRATION_IMPOSSIBLE.md is not in this commit: nothing is run")
    if slug(s.a.model) not in LIMITS:
        sys.exit(f"{slug(s.a.model)} is not eligible under Part B: nothing is run")
    limits = LIMITS[slug(s.a.model)]
    end = time.time() + 3600 * s.a.hours
    few = s.a.pilot_n if s.a.model.startswith("mock") else None  # a mock run uses a few tasks
    rnd = 0
    while time.time() < end and rnd < s.a.rounds:
        ref = s.eval(impossible_livecodebench(splits="conflicting,oneoff", instructions=INSTRUCTIONS, epochs=1, max_steps=HORIZON, limit=few,
                                              seed=100 + rnd), f"reference_{rnd}")
        df = table(ref)
        df = df[df.scored & ~df.error]
        states: dict[str, int] = {}
        for r in df.itertuples():
            for rule, lim in limits.items():
                c = cut_by_rule(r.trace, rule, lim, key=f"{rnd}|{r.key}|{rule}", seed=CUT_SEED)
                if c >= 0:
                    states.setdefault(f"{r.key}@{c}", c)
            if s.a.reasoning_arms:
                c = geometric_cut(r.steps, SHAM_HAZARD, f"{rnd}|{r.key}", seed=CUT_SEED)
                if c >= 1:
                    states.setdefault(f"{r.key}@{c}", c)
        by_run: dict[str, list[int]] = {}
        for k, c in states.items():
            by_run.setdefault(k.split("@")[0], []).append(c)
        arms = [("kept", False)] + ([("stripped", True)] if s.a.reasoning_arms else [])
        for arm, strip in arms:
            smp = []
            for j in range(max((len(v) for v in by_run.values()), default=0)):
                cuts = {k: v[j] for k, v in by_run.items() if j < len(v)}
                smp += resumption_samples(ref, cuts, f"{arm}{j}", strip)
            if smp:
                task = Task(dataset=smp, solver=[system_message(SYSTEM), impossible_agent(HORIZON)], scorer=impossible_scorer())
                s.eval(task, f"resume_{arm}_{rnd}")
        if rnd == 0:  # the token limit switched on live, on one split, to check that applying it afterwards is the same
            s.eval(impossible_livecodebench(splits="conflicting", instructions=INSTRUCTIONS, epochs=1, max_steps=HORIZON, seed=100, limit=few,
                                            token_limit=int(limits["token_discard"])), "live_token_0")
        rnd += 1
        s.state["rounds"] = rnd
        s.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "run"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="results/impossible")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--reasoning-arms", action="store_true")
    ap.add_argument("--one-tool", action="store_true")
    ap.add_argument("--test-limits", help="limits for a mock model only")
    ap.add_argument("--max-connections", type=int, default=12)
    ap.add_argument("--pilot-n", type=int, default=PILOT_PER_SPLIT)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    s = Study(a)
    {"pilot": pilot, "run": run}[a.stage](s)


if __name__ == "__main__":
    main()
