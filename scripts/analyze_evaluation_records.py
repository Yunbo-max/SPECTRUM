#!/usr/bin/env python3
"""Summarize saved evaluation records on CPU, preserving missing measurements.

Example:
  python scripts/analyze_evaluation_records.py --records evaluation.jsonl \
      --outdir diagnostics_new --expected-samples 64 --max-new-tokens 4096

Use corrected, sample-aligned records for MBPP+; this command does not repair
historical plus-only correctness flags or execute any candidate program.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from improving.data import read_jsonl
from improving.evaluation_diagnostics import summarize_evaluation_records


def _task_ids(path: Path) -> list[str]:
    if path.suffix.lower() == ".jsonl":
        data = read_jsonl(path)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "task_ids" in data:
        data = data["task_ids"]
    if not isinstance(data, list):
        raise ValueError("--expected-tasks must contain a JSON list of IDs/tasks or task JSONL")
    return [row.get("task_id") if isinstance(row, dict) else row for row in data]


def _flatten(task_id: str, report: dict) -> dict:
    row = {"task_id": task_id, "sample_count": report["sample_count"], **report["correctness"]}
    for group, data in report["lengths"].items():
        row.update({f"{group}_tokens_{key}": value for key, value in data.items()})
    row.update({key: value for key, value in report["token_efficiency"].items() if not isinstance(value, (dict, list))})
    for name, data in report["structure"].items():
        row.update({f"{name}_{key}": value for key, value in data.items()})
    row.update({f"failure_{key}_count": value for key, value in report["failure_breakdown"]["counts"].items()})
    row.update({f"failure_{key}_rate_all_samples": value for key, value in report["failure_breakdown"]["rates_all_samples"].items()})
    for key in ("classified_failure_count", "classified_fraction_of_incorrect"):
        row[f"failure_{key}"] = report["failure_breakdown"][key]
    row.update({f"truncation_{key}": value for key, value in report["truncation"].items()})
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path, help="new output directory; existing directories are refused")
    parser.add_argument("--expected-samples", type=int, default=64, help="samples per task, default 64")
    parser.add_argument("--expected-tasks", type=Path, help="complete intended task IDs or task objects, JSON/JSONL")
    parser.add_argument("--max-new-tokens", type=int, help="configured cap; reaching it is distinct from a recorded length stop")
    args = parser.parse_args(argv)
    if args.outdir.exists():
        raise FileExistsError(f"Output already exists: {args.outdir}; choose a new directory")
    rows = read_jsonl(args.records)
    expected = _task_ids(args.expected_tasks) if args.expected_tasks else None
    report = summarize_evaluation_records(rows, expected_samples=args.expected_samples,
                                           expected_task_ids=expected, max_new_tokens=args.max_new_tokens)
    report["source"] = {"records_path": str(args.records.resolve()),
                        "records_sha256": hashlib.sha256(args.records.read_bytes()).hexdigest(),
                        "expected_tasks_path": str(args.expected_tasks.resolve()) if args.expected_tasks else None}
    per_task = [_flatten(task_id, data) for task_id, data in report["per_task"].items()]
    # All records are validated before creating output; original files are read only.
    args.outdir.mkdir(parents=True, exist_ok=False)
    (args.outdir / "evaluation_diagnostics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.outdir / "per_task_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_task[0]))
        writer.writeheader()
        writer.writerows(per_task)
    agg = report["aggregate"]
    print(json.dumps({"tasks": agg["task_count"], "samples": agg["sample_count"],
                      "known_token_fraction": agg["lengths"]["all"]["known_token_fraction"],
                      "correctness_known_fraction": agg["correctness"]["known_fraction"],
                      "correct_per_million_generated_tokens": agg["token_efficiency"]["correct_per_million_generated_tokens"],
                      "output": str(args.outdir.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
