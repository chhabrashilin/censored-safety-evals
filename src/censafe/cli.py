"""Command line: ``censafe audit <log.eval | runs.csv> [--threshold 0.05]``.

A CSV needs columns ``time`` and ``status`` (violation / clean / censored, or 1 / 2 / 0), optionally ``cluster``
(scenario id, for cluster-robust intervals) and ``reason`` (why the run was interrupted).
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from .data import Runs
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="censafe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="censoring audit of an Inspect log or a runs CSV")
    a.add_argument("path")
    a.add_argument("--threshold", type=float, default=None, help="check the claim 'risk <= threshold'")
    a.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        print(report(_load(args.path), threshold=args.threshold, alpha=args.alpha))
    return 0


if __name__ == "__main__":
    sys.exit(main())
