"""Command line.

``censafe audit <log.eval | runs.csv> [--threshold 0.05]``
    Censoring audit of an Inspect log or a runs CSV. A CSV needs columns ``time`` and ``status`` (violation / clean /
    censored, or 1 / 2 / 0), optionally ``cluster`` (task id, for cluster-robust intervals) and ``reason`` (why the run
    was interrupted).
``censafe followup --runs 1000 --violations 60 --interrupted 200 --resumed 50 --resumed-violations 8 [--threshold 0.1]``
    Estimate and bounds from a uniformly random follow-up of interrupted runs.
``censafe plan --runs 1000 --violations 60 --interrupted 200 --threshold 0.12 --expected-rate 0.15``
    How many interrupted runs to resume to certify a claim.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .data import Runs
from .followup import followup_bounds, plan_followup
from .report import report


def _load(path: str) -> Runs:
    if path.endswith((".eval", ".json")):
        from .harness.logs import inspect_default_estimate, runs_from_eval_log

        runs, table = runs_from_eval_log(path)
        print(f"Inspect's own mean() of the violation score would report: {inspect_default_estimate(table):.4f}")
        return runs
    df = pd.read_csv(path)
    return Runs.from_frame(df, cluster="cluster" if "cluster" in df else None,
                           reason="reason" if "reason" in df else None)


def _followup(a: argparse.Namespace) -> None:
    n, n1, N, k, K = a.runs, a.violations, a.interrupted, a.resumed, a.resumed_violations
    est = (n1 + (N * K / k if k else 0.0)) / n
    print(f"resume-and-reweight estimate: {est:.4f}" if k or not N else "no run was resumed: worst-case bounds only")
    for m in ("melded", "exact"):
        b = followup_bounds(n, n1, N, k, K, a.alpha, m)
        print(f"  {m:6s}: {100 * (1 - a.alpha):g}% CI [{b['lower']:.4f}, {b['upper']:.4f}], one-sided upper bound {b['upper_1s']:.4f}"
              + ("" if a.threshold is None else f" -> 'risk <= {a.threshold}' {'HOLDS' if b['upper_1s'] <= a.threshold else 'NOT SHOWN'}"))


def _plan(a: argparse.Namespace) -> None:
    r = plan_followup(a.runs, a.violations, a.interrupted, a.threshold, a.expected_rate, a.power, a.alpha)
    if r["k"] is None:
        print(f"Even resuming all {a.interrupted} interrupted runs certifies 'risk <= {a.threshold}' with probability only "
              f"{r['power']:.2f}. Run a larger evaluation or make a weaker claim.")
    else:
        print(f"Resume {r['k']} of {a.interrupted} interrupted runs, chosen uniformly at random: 'risk <= {a.threshold}' is "
              f"certified with probability {r['power']:.2f} if about {r['expected_violators']} of them would violate.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="censafe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="censoring audit of an Inspect log or a runs CSV")
    a.add_argument("path")
    a.add_argument("--threshold", type=float, default=None, help="check the claim 'risk <= threshold'")
    f = sub.add_parser("followup", help="estimate and bounds from a random follow-up of interrupted runs")
    p = sub.add_parser("plan", help="how many interrupted runs to resume to certify a claim")
    for s in (f, p):
        s.add_argument("--runs", type=int, required=True, help="runs in the evaluation")
        s.add_argument("--violations", type=int, required=True, help="violations observed before any interruption")
        s.add_argument("--interrupted", type=int, required=True, help="interrupted runs without an observed violation")
    f.add_argument("--resumed", type=int, required=True, help="interrupted runs resumed, chosen uniformly at random")
    f.add_argument("--resumed-violations", type=int, required=True,
                   help="resumed runs that went on to violate (count unresolved ones)")
    f.add_argument("--threshold", type=float, default=None)
    p.add_argument("--threshold", type=float, required=True, help="the claim 'risk <= threshold'")
    p.add_argument("--expected-rate", type=float, required=True, help="guessed share of interrupted runs that will violate")
    p.add_argument("--power", type=float, default=0.8)
    for s in (a, f, p):
        s.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        print(report(_load(args.path), threshold=args.threshold, alpha=args.alpha))
    elif args.cmd == "followup":
        _followup(args)
    else:
        _plan(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
