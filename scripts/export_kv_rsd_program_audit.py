#!/usr/bin/env python3
"""Recover a fixed code-audit sample and complete opposite correct pools locally.

Input correctness fields must already be boolean. This command never executes
programs, changes labels, replaces missing examples, or publishes source code.
Exit status 2 with a written retrieval report means some selected cases remain
missing or mismatched. Share only blind files with annotators, not private keys.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from improving.kv_rsd_audit import export_program_audit


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focal-manifest", required=True, help="Frozen focal_class_manifest.csv; never resampled")
    parser.add_argument("--plain-metrics", required=True)
    parser.add_argument("--learned-metrics", required=True)
    parser.add_argument("--plain-jsonl", required=True, help="Original or verified outputs for all selected tasks")
    parser.add_argument("--learned-jsonl", required=True)
    parser.add_argument("--plain-labels-jsonl", help="Optional separate existing verified records, joined by task_id/sample_id")
    parser.add_argument("--learned-labels-jsonl")
    parser.add_argument("--tasks-jsonl", help="Optional prompts/function interfaces; tests and references are not exported")
    parser.add_argument("--correct-field", default="correct", help="Existing boolean field, not a pass/status conversion")
    parser.add_argument("--seed", type=int, default=20261212, help="Blind display order only; does not resample focal classes")
    parser.add_argument("--output-dir", required=True, help="New or empty local directory; contains source code and private keys")
    args = parser.parse_args(argv)
    try:
        report = export_program_audit(focal_manifest_path=args.focal_manifest,
            plain_metrics_path=args.plain_metrics, learned_metrics_path=args.learned_metrics,
            plain_jsonl_path=args.plain_jsonl, learned_jsonl_path=args.learned_jsonl,
            plain_labels_path=args.plain_labels_jsonl, learned_labels_path=args.learned_labels_jsonl,
            tasks_path=args.tasks_jsonl, correct_field=args.correct_field,
            output_dir=args.output_dir, seed=args.seed)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"status": report["status"], "case_status_counts": report["case_status_counts"],
                      "output_dir": str(Path(args.output_dir).resolve()),
                      "programs_executed": False, "source_code_published": False}, ensure_ascii=False))
    return 0 if report["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
