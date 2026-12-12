#!/usr/bin/env python3
"""Analyze existing operator receipts or paired metrics on CPU; no model/test execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from improving.kv_rsd_audit import (
    METRIC_FIELDS, audit_run_operators, load_json, metrics_pair_census,
    sample_exclusive_singletons, write_census_audit, write_operator_audit,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    operators = commands.add_parser("operators", help="Summarize selected gains, losses, KL and recorded stage costs")
    operators.add_argument("--run-dir", required=True, help="Run root, one method directory, or a round directory")
    operators.add_argument("--rounds", nargs="+", type=int, help="Explicit expected rounds; missing files get missing rows")
    operators.add_argument("--output-dir", required=True, help="New or empty local output directory")
    census = commands.add_parser("census", help="Cross-pool class census and fixed weighted code-retrieval sample")
    census.add_argument("--plain-metrics", required=True, help="Baseline full metrics JSON with task-local hash counts")
    census.add_argument("--learned-metrics", required=True, help="Comparison full metrics JSON with task-local hash counts")
    census.add_argument("--plain-label", default="Plain")
    census.add_argument("--learned-label", default="Learned")
    census.add_argument("--metrics", choices=tuple(METRIC_FIELDS), nargs="+", default=list(METRIC_FIELDS))
    census.add_argument("--bootstrap-samples", type=int, default=10000)
    census.add_argument("--seed", type=int, default=20261212)
    census.add_argument("--audit-tasks", type=int, default=40, help="0 disables retrieval sampling")
    census.add_argument("--classes-per-arm", type=int, default=2)
    census.add_argument("--output-dir", required=True, help="New or empty local output directory")
    args = parser.parse_args(argv)
    try:
        if args.command == "operators":
            report = audit_run_operators(args.run_dir, rounds=args.rounds)
            write_operator_audit(report, args.output_dir)
            result = {"command": args.command, "round_rows": len(report["rounds"]),
                      "status": report["status"], "output_dir": str(Path(args.output_dir).resolve())}
        else:
            if "AST" not in args.metrics:
                raise ValueError("Include AST when exporting the program-audit sampling manifest")
            report = metrics_pair_census(load_json(args.plain_metrics), load_json(args.learned_metrics),
                metric_names=args.metrics, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
            sample = sample_exclusive_singletons(report, task_budget=args.audit_tasks,
                classes_per_arm=args.classes_per_arm, seed=args.seed)
            write_census_audit(report, sample, plain_path=args.plain_metrics, learned_path=args.learned_metrics,
                plain_label=args.plain_label, learned_label=args.learned_label, output_dir=args.output_dir)
            result = {"command": args.command, "task_count": report["bootstrap"]["task_count"],
                      "sampled_tasks": sample["task_count"], "focal_classes": sample["focal_class_count"],
                      "output_dir": str(Path(args.output_dir).resolve())}
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
