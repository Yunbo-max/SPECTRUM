#!/usr/bin/env python3
"""Repair/re-evaluate MBPP+ without regenerating any completions.

Normal --records mode runs the local CPU EvalPlus harness. Add --eval-results
for offline import of an existing official 0.3.1 result file, or instead use
--verified-records to repair historical Boolean flags (join remains unverified).
Offline modes do not import EvalPlus or execute generated programs. Every mode
requires a fresh output directory and keeps the input task/sample universe.

Defaults: 64 samples per evaluated task, correct-count budget 16 (changed from
the old script's 4 to match the 7B analysis; 4/8/16/32/64 are also reported).
Without an original --manifest, offline import assumes within-task export order
and checks every program text. Identical programs cannot prove that order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", help="original evaluation.jsonl in within-task export order")
    source.add_argument("--verified-records", help="legacy rows with strict mbppplus_base_pass and mbppplus_plus_pass booleans")
    parser.add_argument("--eval-results", help="existing official EvalPlus 0.3.1 JSON; import offline")
    parser.add_argument("--manifest", help="original evaluated-sample export manifest (excluding padding)")
    parser.add_argument("--task-ids", help="JSON task-ID list (or {task_ids: [...]}) fixing the evaluated task universe")
    parser.add_argument("--official-task-ids", help="JSON official task universe; required offline to exclude outside tasks or known empty padding")
    parser.add_argument("--expected-samples", type=int, default=64)
    parser.add_argument("--correct-budget", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--outdir", required=True, help="new directory; existing directories are never reused")
    parser.add_argument("--parallel", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.verified_records and (args.eval_results or args.manifest):
        parser.error("--verified-records cannot be combined with --eval-results or --manifest")
    if args.manifest and not args.eval_results:
        parser.error("--manifest requires --eval-results; fresh evaluation creates its own manifest")
    if args.expected_samples < 1 or args.correct_budget < 1 or args.bootstrap_samples < 1 or args.parallel < 1:
        parser.error("sample count, correct budget, bootstrap count and parallelism must be positive")

    from improving.data import read_jsonl, write_jsonl
    from improving.mbppplus_recovery import (file_identity, import_official_results, load_task_ids,
        repair_legacy_flags, select_records, summarize_recovery)
    from improving.utils import atomic_json

    outdir = Path(args.outdir)
    if outdir.exists():
        raise FileExistsError(f"output directory already exists; choose a fresh directory: {outdir}")
    records_path = Path(args.records or args.verified_records)
    records = read_jsonl(records_path)
    task_ids = load_task_ids(args.task_ids) if args.task_ids else None
    official_ids = load_task_ids(args.official_task_ids) if args.official_task_ids else None
    manifest_path = args.manifest
    results_path = args.eval_results
    fresh = not args.verified_records and not args.eval_results
    source_evaluator_version = None
    source_version_evidence = None
    if fresh:
        from evalplus.data import get_mbpp_plus
        from importlib.metadata import PackageNotFoundError, version
        official = get_mbpp_plus()
        try:
            source_evaluator_version = version("evalplus")
            source_version_evidence = "installed_package_metadata_during_fresh_evaluation"
        except PackageNotFoundError:
            pass
        if official_ids is not None and official_ids != set(official):
            raise ValueError("supplied official task universe differs from the installed EvalPlus dataset")
        official_ids = set(official)
    selected, expected, scope = select_records(records, expected_samples=args.expected_samples,
        task_ids=task_ids, official_task_ids=official_ids)
    if fresh:
        from improving.verification import export_evalplus
        outdir.mkdir(parents=True, exist_ok=False)
        tasks = [{"task_id": task, "prompt": official[task].get("prompt") or task,
                  "source": "evalplus/mbpp", "split": "test", "completion_mode": "completion",
                  "entry_point": official[task].get("entry_point", "solution")}
                 for task in expected]
        selected_samples = outdir / "mbppplus_selected_samples.jsonl"
        manifest_path = export_evalplus(tasks, selected, selected_samples, code_extraction="first_fence")
        padded_ids = sorted(official_ids - set(expected))
        padding = [{"task_id": task, "solution": ""} for task in padded_ids]
        write_jsonl(outdir / "mbppplus_padding.jsonl", [
            {**row, "sample_id": 0, "membership": "official_coverage_padding_excluded_from_metrics"}
            for row in padding])
        samples_path = outdir / "mbppplus_samples.jsonl"
        write_jsonl(samples_path, [*read_jsonl(selected_samples), *padding])
        scope["official_universe_status"] = "loaded_from_evalplus.data.get_mbpp_plus"
        # EvalPlus asserts full official membership. Empty padding is separate
        # from the selected-sample manifest and can never enter our metrics.
        from evalplus.evaluate import evaluate
        evaluate(dataset="mbpp", samples=str(samples_path), parallel=args.parallel,
                 i_just_wanna_run=True, min_time_limit=1.0)
        results_path = samples_path.with_name(samples_path.name.replace(".jsonl", "_eval_results.json"))
        if not results_path.is_file():
            results_path = outdir / "samples_eval_results.json"
        if not results_path.is_file():
            raise FileNotFoundError("EvalPlus did not produce an official result JSON")
    if args.verified_records:
        verified, identity = repair_legacy_flags(selected)
        mode = "legacy_boolean_repair"
    else:
        verified, identity = import_official_results(selected, results_path,
            manifest_path=manifest_path, official_task_ids=official_ids)
        mode = "fresh_evalplus" if fresh else "offline_official_results"
    versions = {"result_format": None if args.verified_records else "evalplus-0.3.1-compatible",
                "source_evaluator_version": source_evaluator_version,
                "source_evaluator_version_evidence": source_version_evidence}
    for row in verified:
        row["evaluation_provenance"] = {**row["evaluation_provenance"], **versions}
    plus, base, recovery = summarize_recovery(verified, expected, correct_budget=args.correct_budget,
        bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    scope.update({key: value for key, value in identity.items() if key.startswith(("raw_result_", "padded_result_"))})
    sources = {"records": file_identity(records_path)}
    for name, path in (("eval_results", results_path), ("manifest", manifest_path),
                       ("task_ids", args.task_ids), ("official_task_ids", args.official_task_ids)):
        if path:
            sources[name] = file_identity(path)
    summary = {"schema_version": 1, "mode": mode, "scope": scope, "sources": sources,
               "identity_status": identity["identity_status"], "identity_limitations": identity["identity_limitations"],
               "dataset_hash": identity["dataset_hash"], **versions,
               "result_format_note": "The importer protocol names its accepted result format, not the original evaluator release. Offline source version is unknown without an independent execution receipt.",
               **recovery}
    if not fresh:
        outdir.mkdir(parents=True, exist_ok=False)
    write_jsonl(outdir / "mbppplus_verified.jsonl", verified)
    atomic_json(outdir / "mbppplus_metrics.json", plus)
    atomic_json(outdir / "mbppbase_metrics.json", base)
    atomic_json(outdir / "recovery_summary.json", summary)
    print(json.dumps({"mode": mode, "tasks": len(expected), "samples": len(verified),
        "base_pass@1": base["aggregate"]["pass_at_k"]["1"]["mean"],
        "base_and_extra_pass@1": plus["aggregate"]["pass_at_k"]["1"]["mean"],
        "survival": recovery["survival"]["value"], "identity_status": identity["identity_status"],
        "outdir": str(outdir)}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
