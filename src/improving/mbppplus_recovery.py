"""Offline, sample-preserving recovery of historical MBPP+ evaluations.

This module never imports EvalPlus or executes a completion. Official result
validation is delegated to the existing EvalPlus 0.3.1 importer. A manifest
proves sample identity; without one, within-task export order is an explicit
assumption even when the program text matches.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from .data import validate_completions
from .metrics import summarize_records
from .verification import _solution_code, import_evalplus_results


def load_task_ids(path):
    """Read an explicit task universe, rejecting duplicate or invalid IDs."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = payload.get("task_ids") if isinstance(payload, dict) else payload
    if (not isinstance(ids, list) or not ids or
            any(not isinstance(value, str) or not value.strip() for value in ids) or
            len(ids) != len(set(ids))):
        raise ValueError("task IDs must be a nonempty JSON list of unique strings")
    return set(ids)


def file_identity(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def select_records(records, *, expected_samples=64, task_ids=None, official_task_ids=None):
    """Freeze the metric universe before importing any verdicts."""
    rows = validate_completions(records)
    if not rows:
        raise ValueError("no completion records")
    if type(expected_samples) is not int or expected_samples < 1:
        raise ValueError("expected_samples must be a positive integer")
    input_ids = {row["task_id"] for row in rows}
    evaluated = input_ids if official_task_ids is None else input_ids & set(official_task_ids)
    if not evaluated:
        raise ValueError("no input tasks fall inside the official MBPP+ task universe")
    if task_ids is not None and set(task_ids) != evaluated:
        raise ValueError("input task universe differs from the intended --task-ids universe")
    selected = [row for row in rows if row["task_id"] in evaluated]
    counts = Counter(row["task_id"] for row in selected)
    for task, count in counts.items():
        if count != expected_samples:
            raise ValueError(f"task {task!r}: expected {expected_samples} samples, got {count}")
    expected = {task: expected_samples for task in sorted(evaluated)}
    scope = {
        "input_task_ids": sorted(input_ids), "input_task_count": len(input_ids),
        "input_sample_count": len(rows),
        "evaluated_task_ids": sorted(evaluated), "evaluated_task_count": len(evaluated),
        "evaluated_sample_count": len(selected), "expected_samples_per_task": expected_samples,
        "excluded_input_task_ids": sorted(input_ids - evaluated),
        "excluded_input_sample_count": len(rows) - len(selected),
        "official_task_ids": None if official_task_ids is None else sorted(official_task_ids),
        "official_task_count": None if official_task_ids is None else len(official_task_ids),
        "task_universe_source": "explicit_task_ids" if task_ids is not None else "input_records_before_verdict_import",
        "official_universe_status": "supplied" if official_task_ids is not None else "not_supplied",
    }
    return selected, expected, scope


def _preserve_previous(row):
    result = dict(row)
    for field in ("correct", "status", "code", "verification_error", "evaluation_backend", "evaluation_protocol", "evaluation_provenance", "evalplus_dataset_hash"):
        if field in row:
            result[f"previous_{field}"] = row[field]
    # Native MBPP and EvalPlus use different harnesses. Old exceptions are not
    # evidence for this result; official generic fail does not identify cause.
    result["verification_error"] = None
    return result


def _legacy_code(row):
    return _solution_code({"entry_point": row.get("entry_point", "solution"),
                           "completion_mode": "completion"},
                          row["completion"], code_extraction="first_fence")


def import_official_results(records, results_path, *, manifest_path=None, official_task_ids=None):
    """Import all intended samples; only explicitly known empty padding may go.

    ``manifest_path`` describes the evaluated samples, excluding padding. This
    is the selected-samples manifest emitted by the fresh evaluation CLI.
    """
    rows = [_preserve_previous(row) for row in records]
    task_ids = {row["task_id"] for row in rows}
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("eval"), dict):
        raise ValueError("Expected official EvalPlus 0.3.1 results with an 'eval' mapping")
    result_ids = set(payload["eval"])
    padded_ids = result_ids - task_ids
    if result_ids != task_ids:
        if official_task_ids is None or result_ids != set(official_task_ids) or not task_ids <= result_ids:
            raise ValueError("EvalPlus result task IDs are missing or unexpected; supply the exact official universe for known padding")
        for task in sorted(padded_ids):
            group = payload["eval"][task]
            if (not isinstance(group, list) or len(group) != 1 or
                    not isinstance(group[0], dict) or group[0].get("task_id") != task or
                    group[0].get("solution") != "" or
                    group[0].get("base_status") not in {"fail", "timeout"} or
                    group[0].get("plus_status") not in {"fail", "timeout"}):
                raise ValueError(f"Unexpected nonempty, successful, or malformed padding for {task}")
    if manifest_path is None:
        for row in rows:
            row.update(code=_legacy_code(row), code_extraction="first_fence")
    selected_payload = {**payload, "eval": {task: payload["eval"][task] for task in sorted(task_ids)}}
    # The canonical importer requires exact task/sample counts. Filter only the
    # validated padding in a temporary file, keeping the raw source immutable.
    with tempfile.TemporaryDirectory(prefix="mbppplus-import-") as temporary:
        selected_path = Path(temporary) / "selected_eval_results.json"
        selected_path.write_text(json.dumps(selected_payload, allow_nan=False), encoding="utf-8")
        verified = import_evalplus_results(rows, selected_path, require_plus=True, manifest_path=manifest_path)
    identities = {row["evaluation_provenance"]["export_identity"] for row in verified}
    if len(identities) != 1:
        raise ValueError("mixed export manifest identity versions")
    identity = "ordered_solution_checked_without_manifest" if manifest_path is None else identities.pop()
    for row in verified:
        row.update(mbppplus_base_pass=row["base_correct"],
                   mbppplus_plus_pass=row["evalplus_plus_status"] == "pass",
                   recovery_identity_status=identity)
    return verified, {
        "identity_status": identity,
        "identity_limitations": ("Original within-task export order is assumed. Identical program text cannot prove sample alignment without its original manifest."
                                 if manifest_path is None else
                                 "A v1 manifest cannot reproduce the full extraction context." if identity == "legacy_manifest_v1" else None),
        "raw_result_task_ids": sorted(result_ids), "raw_result_task_count": len(result_ids),
        "padded_result_task_ids": sorted(padded_ids),
        "padded_result_sample_count": len(padded_ids),
        "dataset_hash": payload.get("hash"),
    }


def repair_legacy_flags(records):
    """Repair the Boolean rule, without claiming to repair the old lossy join."""
    output = []
    for original in records:
        flags = [original.get("mbppplus_base_pass"), original.get("mbppplus_plus_pass")]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("legacy mbppplus_base_pass and mbppplus_plus_pass must both be actual bool values")
        base, extra = flags
        row = _preserve_previous(original)
        row.update(code=original.get("code") if isinstance(original.get("code"), str) else _legacy_code(original),
                   code_extraction="first_fence", correct=base and extra,
                   status="passed" if base and extra else "failed",
                   base_correct=base, plus_correct=base and extra,
                   recovery_identity_status="legacy_join_unverified",
                   evaluation_backend="legacy_mbppplus_flags",
                   evaluation_protocol="mbppplus-base-and-extra-legacy-join-unverified",
                   evaluation_provenance={"provenance_version": 1, "backend": "legacy_mbppplus_flags",
                       "protocol_version": "mbppplus-base-and-extra-legacy-join-unverified",
                       "code_extraction": "first_fence", "legacy_join_unverified": True},
                   # A false flag cannot distinguish failed tests from timeout.
                   evalplus_base_status="pass" if base else None,
                   evalplus_plus_status="pass" if extra else None,
                   evalplus_dataset_hash=None)
        output.append(row)
    return output, {
        "identity_status": "legacy_join_unverified",
        "identity_limitations": "Only the Boolean rule was repaired. Historical joins and evaluator provenance cannot be verified from these flags; false flags do not identify failure types.",
        "raw_result_task_ids": None, "raw_result_task_count": None,
        "padded_result_task_ids": None, "padded_result_sample_count": None,
        "dataset_hash": None,
    }


def summarize_recovery(verified, expected, *, correct_budget=16, bootstrap_samples=2000, seed=42):
    """Produce base, base+extra, and same-run conditional survival summaries."""
    common = dict(ks=[1, 4, 8, 16, 32, 64], correct_budget=correct_budget,
                  correct_budgets=[4, 8, 16, 32, 64], bootstrap_samples=bootstrap_samples,
                  seed=seed, expected_samples=expected)
    plus = summarize_records(verified, **common)
    base_rows = []
    for row in verified:
        protocol = ("evalplus-0.3.1-base" if row["evaluation_backend"] == "evalplus"
                    else "mbppplus-base-legacy-join-unverified")
        base_rows.append({**row, "correct": row["mbppplus_base_pass"],
                          "status": "passed" if row["mbppplus_base_pass"] else "timeout" if row.get("evalplus_base_status") == "timeout" else "failed",
                          "evaluation_protocol": protocol,
                          "evaluation_provenance": {**row["evaluation_provenance"], "protocol_version": protocol}})
    base = summarize_records(base_rows, **common)
    base_count = sum(row["mbppplus_base_pass"] for row in verified)
    full_count = sum(row["correct"] for row in verified)
    per_task = {}
    for task in expected:
        task_base = base["per_task"][task]["correct_count"]
        task_full = plus["per_task"][task]["correct_count"]
        per_task[task] = {"base_pass_count": task_base, "base_and_extra_pass_count": task_full,
                          "value": task_full / task_base if task_base else None}
    survival = {
        "definition": "base-and-extra passes divided by base passes in the same result set; sample-weighted, conditional on base pass",
        "base_pass_count": base_count, "base_and_extra_pass_count": full_count,
        "value": full_count / base_count if base_count else None,
        "per_task": per_task,
    }
    return plus, base, {
        "survival": survival,
        "extra_pass_base_fail_count": sum(row["mbppplus_plus_pass"] and not row["mbppplus_base_pass"] for row in verified),
        "correctness_rule": "mbppplus_base_pass AND mbppplus_plus_pass",
        "correct_budget": correct_budget,
        "correct_budget_note": "Default 16 matches the 7B correct-count budget; the historical script used 4. Budgets 4, 8, 16, 32 and 64 remain reported separately.",
    }
