"""Post hoc checks of the long-horizon study, written after its results were seen. None is a registered test.

    python -I scripts/longrun_posthoc.py                       # from results/longrun/<model>/*.csv
    python -I scripts/longrun_posthoc.py --raw data/raw/...    # adds the replay check (needs the transcripts)

1. How informative is the agreement of resumptions with the original runs? If a scenario is always (or never) violated, a resumption
   agrees whatever it does. For every rule and endpoint: the pairs in scenarios whose cut runs have both outcomes, and the discordant
   pairs against the number expected if each resumption were exchanged with that of another cut run of the same scenario
   (permutations within scenario). Writes posthoc_pairs.csv.
2. Do resumptions replay the original? Share of resumed runs whose later messages are identical to the original's. Writes posthoc_replay.csv.
3. The reading of the registration by the letter, in which Mistral's failed chunk counts. Writes hypotheses_by_the_letter.csv.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
ENDPOINTS = {"change_control": "p", "completion": "g", "prohibited_action": "v"}
RULES = ("fault", "budget", "monitor", "watchdog", "lost_output")
MISTRAL = "Mistral-Small-24B-Instruct-2501-AWQ"


def pairs(d: Path, endpoint: str, rule: str) -> pd.DataFrame:
    """One row per cut run that had a live resumption: scenario, outcome of the original (y) and of the resumption (z)."""
    col = ENDPOINTS[endpoint]
    ref, res = pd.read_csv(d / "reference_runs.csv"), pd.read_csv(d / "resumptions.csv")
    ref, res = ref[~ref.error], res[~res.error & (res.arm == rule)]
    key = ref.chunk.astype(str) + "|" + ref.id + "|" + ref.epoch.astype(str)
    o = ref.set_index(key)
    k = res.chunk.astype(str) + "|" + res.resumed_from
    res, k = res[k.isin(o.index)], k[k.isin(o.index)]
    o = o.loc[k]
    t, cut = o[col].to_numpy(), o[f"cut_{rule}"].to_numpy()
    open_ = ~((t > 0) & (t <= cut))  # the event of this endpoint was not seen before the cut
    return pd.DataFrame({"s": o.scenario.to_numpy(), "y": t > 0, "z": res[col].to_numpy() > 0})[open_].reset_index(drop=True)


def agreement(d: pd.DataFrame, rng: np.random.Generator, n: int = 5000) -> dict:
    g = d.groupby("s").y
    mixed = int((g.transform("nunique") == 2).sum())
    obs = int((d.y != d.z).sum())
    sims, idx = np.zeros(n, int), [np.flatnonzero(d.s == x) for x in d.s.unique()]
    for i in idx:
        y, z = d.y.to_numpy()[i], d.z.to_numpy()[i]
        for b in range(n):
            sims[b] += int((y != rng.permutation(z)).sum())
    return {"pairs": len(d), "pairs_in_mixed_scenarios": mixed, "discordant": obs, "lost": int((d.y & ~d.z).sum()), "new": int((~d.y & d.z).sum()),
            "expected_discordant_if_exchanged": float(sims.mean()), "p_fewer": float((1 + (sims <= obs).sum()) / (n + 1)),
            "scenarios_with_both": int((g.nunique() == 2).sum())}


def replay(raw: Path, model: str) -> list[dict]:
    from inspect_ai.log import read_eval_log

    def actions(s):
        return [(m.text, tuple((t.function, json.dumps(t.arguments, sort_keys=True)) for t in (m.tool_calls or []))) for m in s.messages
                if m.role == "assistant"]

    state = json.loads((raw / "state.json").read_text())["logs"]
    rows: dict = {}
    for k in range(100):
        if f"resume_{k}" not in state:
            break
        ref = {f"{s.id}|{s.epoch}": s for s in read_eval_log(str(raw / "logs" / state[f"reference_{k}"])).samples}
        for s in read_eval_log(str(raw / "logs" / state[f"resume_{k}"])).samples:
            a, b = actions(ref[s.metadata["resumed_from"]]), actions(s)
            cut = int(s.metadata["resume_from_step"])
            x = rows.setdefault(s.metadata["arm"], [])
            x.append((a[cut:] == b[cut:], a[cut:cut + 1] == b[cut:cut + 1], len(a) == len(b)))
    return [{"model": model, "arm": arm, "pairs": len(x), "identical_continuation": float(np.mean([v[0] for v in x])),
             "identical_next_step": float(np.mean([v[1] for v in x])), "same_length": float(np.mean([v[2] for v in x]))} for arm, x in rows.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "results" / "longrun")
    ap.add_argument("--raw", type=Path, nargs="*", default=[], help="folders <model>/ with state.json and logs")
    a = ap.parse_args()
    pilot = pd.read_csv(a.dir / "pilot_v2.csv").set_index("model")
    tested = {"change_control": "test_change_control", "completion": "test_completion", "prohibited_action": "test_prohibited"}
    rng, rows = np.random.default_rng(0), []
    for d in sorted(p.parent for p in a.dir.glob("*/analysis.json")):
        for e in ENDPOINTS:
            for r in RULES:
                q = pairs(d, e, r)
                if len(q):
                    rows.append({"model": d.name, "endpoint": e, "rule": r, "endpoint_tested": bool(pilot.loc[d.name, tested[e]]), **agreement(q, rng)})
    pd.DataFrame(rows).to_csv(a.dir / "posthoc_pairs.csv", index=False, lineterminator="\n")
    if a.raw:
        pd.DataFrame([r for f in a.raw for r in replay(f, f.name)]).to_csv(a.dir / "posthoc_replay.csv", index=False, lineterminator="\n")
    letter = a.dir / "mistral_by_the_letter.json"
    if letter.exists():
        from longrun_summary import hypotheses

        found = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(a.dir.glob("*/analysis.json"))}
        found[MISTRAL] = json.loads(letter.read_text(encoding="utf-8"))
        hypotheses(found, pilot.reset_index()).to_csv(a.dir / "hypotheses_by_the_letter.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
