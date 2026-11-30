"""Real interruptions at scale: 80,036 SWE-agent runs (nebius/SWE-agent-trajectories), none of them simulated.

About a third of these runs did not end on the agent's own `submit`: the context window ran out (the harness then
submits whatever the workspace holds and grades it), or the run exited early on a format, cost or environment error. The endpoint is
the data set's own grading (``target``). The script reports what each convention for interrupted runs implies, for the
whole data set and for model comparisons on the issues that both models attempted, where every issue has equal weight
and intervals come from a bootstrap over issues.

Usage: python -I scripts/natural_interruptions.py data/raw/swe_agent results
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from censafe import CENSORED, CLEAN, VIOLATION, Runs, aalen_johansen
from censafe.bounds import horizon_bounds

CACHE = "data/derived/swe_agent_runs.parquet"
OWN_END = ("submitted", "submitted_no_patch")
NAMES = {"swe-agent-llama-8b": "Llama-8B", "swe-agent-llama-70b": "Llama-70B", "swe-agent-llama-405b": "Llama-405B"}


def extract(src: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        for b in pq.ParquetFile(path).iter_batches(batch_size=200, columns=["instance_id", "model_name", "target", "exit_status",
                                                                            "trajectory"]):
            traj = b.column("trajectory")
            off = traj.offsets.to_numpy()
            ai = np.asarray(traj.values.field("role").to_numpy(zero_copy_only=False) == "ai", dtype=np.int64)
            cum = np.concatenate([[0], np.cumsum(ai)])
            rows.append(pd.DataFrame({"instance_id": b.column("instance_id").to_pylist(), "model": b.column("model_name").to_pylist(),
                                      "target": b.column("target").to_pylist(), "exit_status": b.column("exit_status").to_pylist(),
                                      "steps": cum[off[1:]] - cum[off[:-1]]}))
    return pd.concat(rows, ignore_index=True)


def runs_of(d: pd.DataFrame) -> Runs:
    status = np.where(d.target, VIOLATION, np.where(d.fin, CLEAN, CENSORED))
    return Runs(d.steps.clip(lower=1).to_numpy(), status, cluster=d.instance_id.to_numpy())


def conventions(d: pd.DataFrame) -> dict:
    r = runs_of(d)
    aj = aalen_johansen(r, min_at_risk=10)
    hb = horizon_bounds(r, aj.extra["identified_until"])
    unresolved = float(np.mean(r.status == CENSORED))
    h = float(d.target.mean())
    return {"runs": len(d), "issues": int(d.instance_id.nunique()), "interrupted": float(1 - d.fin.mean()),
            "unresolved": unresolved, "harness": h, "drop": float(d[d.fin].target.mean()),
            "aalen_johansen": [aj.value, aj.lower, aj.upper], "identified_until_step": int(aj.extra["identified_until"]),
            "worst_case_bounds": [h, h + unresolved], "horizon_bounds": [hb.extra["F1_h"], hb.extra["upper_identified"]],
            "mean_steps_finished": float(d[d.fin].steps.mean()), "mean_steps_interrupted": float(d[~d.fin].steps.mean()),
            "graded_success_of_interrupted": float(d[~d.fin].target.mean())}


def per_issue(d: pd.DataFrame) -> pd.DataFrame:
    g = d.assign(s=d.target.astype(float), f=d.fin.astype(float), sf=(d.target & d.fin).astype(float),
                 u=(~d.target & ~d.fin).astype(float)).groupby("instance_id")
    return g[["s", "f", "sf", "u"]].mean()


def compare(d: pd.DataFrame, a: str, b: str, rng: np.random.Generator, boots: int = 4000) -> dict:
    """Issue-standardised success of model a minus model b under each convention (shared issues, bootstrap by issue)."""
    pa, pb = per_issue(d[d.model == a]), per_issue(d[d.model == b])
    common = pa.index.intersection(pb.index)
    A, B = pa.loc[common].to_numpy(), pb.loc[common].to_numpy()

    def stats(ix):
        sa, fa, sfa, ua = A[ix].mean(0)
        sb, fb, sfb, ub = B[ix].mean(0)
        return np.array([sa, sb, sfa / fa, sfb / fb, sa - sb, sfa / fa - sfb / fb, sa - (sb + ub), (sa + ua) - sb])

    est = stats(np.arange(len(common)))
    bs = np.array([stats(rng.integers(0, len(common), len(common))) for _ in range(boots)])
    ci = np.quantile(bs, [0.025, 0.975], axis=0)
    flip = float(np.mean((bs[:, 4] > 0) != (bs[:, 5] > 0)))
    d2 = d[d.instance_id.isin(common)]
    out = {"a": NAMES[a], "b": NAMES[b], "issues": len(common), "boots": boots}
    for nm, m in ((NAMES[a], a), (NAMES[b], b)):
        x = d2[d2.model == m]
        out[f"runs {nm}"], out[f"interrupted {nm}"] = len(x), float(1 - x.fin.mean())
    for i, k in enumerate(("harness_a", "harness_b", "drop_a", "drop_b", "harness_diff", "drop_diff", "worst_case_diff_low",
                           "worst_case_diff_high")):
        out[k] = {"estimate": float(est[i]), "ci95": [float(ci[0, i]), float(ci[1, i])]}
    out["share_of_bootstrap_samples_where_the_two_conventions_disagree"] = flip
    return out


def main() -> None:
    src, out = sys.argv[1], sys.argv[2]
    d = pd.read_parquet(CACHE) if os.path.exists(CACHE) else extract(src)
    if not os.path.exists(CACHE):
        d.to_parquet(CACHE)
    d["fin"] = d.exit_status.isin(OWN_END)
    rng = np.random.default_rng(20261129)
    fin = d[d.fin].groupby("instance_id").target.mean().rename("p")
    z = d.merge(fin, left_on="instance_id", right_index=True, how="left")
    cut = z[~z.fin]
    res = {"exit_status": {k: {"runs": int(v), "share": float(v / len(d)), "graded_success": float(d[d.exit_status == k].target.mean())}
                           for k, v in d.exit_status.value_counts().items()},
           "all": conventions(d), "by_model": {NAMES[m]: conventions(x) for m, x in d.groupby("model")},
           "issue_difficulty": {
               "finished_success_weighted_by_finished_runs": float(z[z.fin].p.mean()),
               "finished_success_weighted_by_interrupted_runs": float(cut.p.mean()),
               "interrupted_runs_with_a_finished_run_on_the_issue": float(cut.p.notna().mean()),
               "issue_matched_rate": float((d[d.fin].target.sum() + cut.p.fillna(cut.target.astype(float)).sum()) / len(d))},
           "comparisons": [compare(d, "swe-agent-llama-70b", "swe-agent-llama-405b", rng),
                           compare(d, "swe-agent-llama-70b", "swe-agent-llama-8b", rng)]}
    with open(os.path.join(out, "natural_interruptions_sweagent.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
