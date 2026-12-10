"""CPU-only diagnostic fixtures; these are not benchmark measurements."""
from __future__ import annotations

import copy
import csv
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


def diagnostics():
    # A new public capability must exist before the behavioral fixtures can run.
    assert importlib.util.find_spec("improving.evaluation_diagnostics") is not None, "CPU diagnostics module is not implemented"
    return importlib.import_module("improving.evaluation_diagnostics").summarize_evaluation_records


def records():
    code = "def f(x):\n    return x + 1\n"
    return [
        {"task_id": "Mbpp/1", "sample_id": 0, "completion": code, "code": code,
         "correct": True, "status": "passed", "generation_tokens": 10, "finish_reason": "eos"},
        {"task_id": "Mbpp/1", "sample_id": 1, "completion": "wrong", "code": "wrong",
         "correct": False, "status": "failed", "generation_tokens": 30, "finish_reason": "length",
         "verification_error": {"phase": "tests_exec", "exception_type": "AssertionError"}},
        {"task_id": "Mbpp/2", "sample_id": 0, "completion": code, "code": code,
         "correct": True, "status": "passed", "generation_tokens": 20, "finish_reason": "eos"},
        {"task_id": "Mbpp/2", "sample_id": 1, "completion": "while True: pass", "code": "while True: pass",
         "correct": False, "status": "timeout", "generation_tokens": 40, "finish_reason": "length"},
    ]


def test_exact_lengths_and_efficiency_count_duplicate_code_within_each_task():
    rows = records()
    original = copy.deepcopy(rows)
    out = diagnostics()(rows, expected_samples=2, expected_task_ids=["Mbpp/1", "Mbpp/2"], max_new_tokens=40)
    agg = out["aggregate"]
    assert agg["sample_count"] == 4
    assert agg["task_count"] == 2
    assert agg["lengths"]["all"] == {"sample_count": 4, "known_token_count": 4, "missing_token_count": 0,
        "known_token_fraction": 1.0, "total_known_tokens": 100, "mean": 25.0, "median": 25.0, "p90": 37.0, "p95": 38.5}
    assert agg["lengths"]["correct"]["mean"] == 15.0
    assert agg["lengths"]["correct"]["p90"] == 19.0
    assert agg["lengths"]["incorrect"]["median"] == 35.0
    assert agg["lengths"]["unknown"]["mean"] is None
    assert agg["token_efficiency"]["denominator_all_generated_tokens"] == 100
    assert agg["token_efficiency"]["correct_per_million_generated_tokens"] == 20000.0
    assert agg["structure"]["ast"]["within_task_unique_count_sum"] == 2
    assert agg["structure"]["exact"]["within_task_unique_count_sum"] == 2
    assert agg["token_efficiency"]["ast_structures_per_million_generated_tokens"] == 20000.0
    assert out["per_task"]["Mbpp/1"]["token_efficiency"]["correct_per_million_generated_tokens"] == 25000.0
    assert agg["truncation"]["finish_reason_length_count"] == 2
    assert agg["truncation"]["finish_reason_length_rate_all_samples"] == 0.5
    assert agg["truncation"]["at_token_cap_count"] == 1
    assert agg["truncation"]["at_token_cap_rate_all_samples"] == 0.25
    assert rows == original


def test_missing_tokens_do_not_turn_partial_token_sum_into_full_pool_efficiency():
    rows = records()
    del rows[1]["generation_tokens"]
    agg = diagnostics()(rows)["aggregate"]
    assert agg["lengths"]["all"]["known_token_count"] == 3
    assert agg["lengths"]["all"]["known_token_fraction"] == 0.75
    assert agg["lengths"]["all"]["total_known_tokens"] == 70
    assert agg["token_efficiency"]["denominator_all_generated_tokens"] is None
    assert agg["token_efficiency"]["correct_per_million_generated_tokens"] is None
    assert agg["token_efficiency"]["ast_structures_per_million_generated_tokens"] is None


def test_missing_correctness_is_unknown_even_when_status_says_passed():
    rows = records()
    del rows[0]["correct"]
    agg = diagnostics()(rows)["aggregate"]
    assert agg["correctness"] == {"correct_count": 1, "incorrect_count": 2, "unknown_count": 1, "known_fraction": 0.75}
    assert agg["lengths"]["unknown"]["total_known_tokens"] == 10
    assert agg["token_efficiency"]["correct_per_million_generated_tokens"] is None
    assert agg["structure"]["ast"]["within_task_unique_count_sum"] is None


def test_completion_ids_are_exact_fallback_and_disagreement_is_rejected():
    rows = records()[:1]
    rows[0].pop("generation_tokens")
    rows[0]["completion_ids"] = [1, 2, 3]
    out = diagnostics()(rows)
    assert out["aggregate"]["lengths"]["all"]["total_known_tokens"] == 3
    assert out["aggregate"]["token_sources"] == {"completion_ids": 1}
    rows[0]["generation_tokens"] = 4
    with pytest.raises(ValueError, match="disagree"):
        diagnostics()(rows)


@pytest.mark.parametrize("bad", [True, -1, 1.5, "10"])
def test_invalid_token_counts_are_not_coerced_into_valid_measurements(bad):
    rows = records()
    rows[0]["generation_tokens"] = bad
    with pytest.raises(ValueError, match="generation_tokens"):
        diagnostics()(rows)


def test_duplicate_sample_ids_and_incomplete_declared_universe_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        diagnostics()(records() + [records()[0]])
    with pytest.raises(ValueError, match="task"):
        diagnostics()(records(), expected_task_ids=["Mbpp/1", "Mbpp/2", "Mbpp/3"])
    with pytest.raises(ValueError, match="sample count"):
        diagnostics()(records()[:-1], expected_samples=2)


@pytest.mark.parametrize("correct,status", [(True, "failed"), (True, "timeout"), (False, "passed")])
def test_explicit_correctness_and_status_contradictions_are_rejected(correct, status):
    row = records()[0]
    row.update(correct=correct, status=status)
    with pytest.raises(ValueError, match="contradict"):
        diagnostics()([row])


def test_failure_types_use_structured_evidence_not_model_text_or_generic_failed():
    variants = [
        ("compile_error", {"exception_type": "SyntaxError"}),
        ("runtime_error", {"exception_type": "ValueError"}),
        ("failed", {"exception_type": "AssertionError"}),
        ("failed", None),
        ("timeout", None),
        ("empty", None),
        ("unknown_backend_error", None),
    ]
    rows = [{"task_id": "Mbpp/1", "sample_id": i, "completion": "AssertionError SyntaxError timeout",
             "correct": False, "status": status, "verification_error": detail, "generation_tokens": 5}
            for i, (status, detail) in enumerate(variants)]
    failures = diagnostics()(rows)["aggregate"]["failure_breakdown"]
    assert failures["counts"] == {"compile_error": 1, "runtime_error": 1, "assertion_or_test_failure": 1,
                                    "timeout": 1, "empty": 1, "unclassified_failure": 2, "unknown_correctness": 0}
    assert failures["classified_failure_count"] == 5
    assert failures["classified_fraction_of_incorrect"] == pytest.approx(5 / 7)
    assert failures["rates_all_samples"]["timeout"] == pytest.approx(1 / 7)


def test_failure_phase_can_resolve_generic_failure_but_unknown_exception_cannot():
    variants = [
        ("failed", "candidate_compile", "SyntaxError"),
        ("runtime_error", "tests_compile", "SyntaxError"),
        ("failed", "candidate_exec", "ZeroDivisionError"),
        ("failed", "tests_exec", "ValueError"),
        ("failed", "unknown", "ValueError"),
        ("failed", "tests_exec", None),
    ]
    rows = [{"task_id": "Mbpp/1", "sample_id": i, "correct": False,
             "status": status, "verification_error": {"phase": phase, "exception_type": exception}}
            for i, (status, phase, exception) in enumerate(variants)]
    failures = diagnostics()(rows)["aggregate"]["failure_breakdown"]
    assert failures["counts"]["compile_error"] == 2
    assert failures["counts"]["runtime_error"] == 2
    assert failures["counts"]["unclassified_failure"] == 2
    assert failures["classified_fraction_of_incorrect"] == pytest.approx(4 / 6)


def test_unparseable_correct_code_makes_ast_efficiency_unavailable_not_zero():
    row = records()[0]
    row["code"] = "def ("
    agg = diagnostics()([row])["aggregate"]
    assert agg["structure"]["ast"]["within_task_unique_count_sum"] is None
    assert agg["structure"]["ast"]["unlabeled_correct_count"] == 1
    assert agg["token_efficiency"]["ast_structures_per_million_generated_tokens"] is None
    assert agg["structure"]["exact"]["within_task_unique_count_sum"] == 1


def test_missing_extracted_code_does_not_hash_fenced_completion_as_exact_program():
    row = records()[0]
    row.pop("code")
    row["completion"] = "```python\ndef f(x): return x+1\n```"
    agg = diagnostics()([row])["aggregate"]
    assert agg["structure"]["exact"]["within_task_unique_count_sum"] is None
    assert agg["token_efficiency"]["exact_structures_per_million_generated_tokens"] is None


def test_zero_tokens_and_missing_finish_reasons_are_explicitly_unavailable():
    row = records()[0]
    row.update(generation_tokens=0)
    row.pop("finish_reason")
    agg = diagnostics()([row], max_new_tokens=40)["aggregate"]
    assert agg["lengths"]["all"]["mean"] == 0.0
    assert agg["token_efficiency"]["denominator_all_generated_tokens"] == 0
    assert agg["token_efficiency"]["correct_per_million_generated_tokens"] is None
    assert agg["truncation"]["finish_reason_known_count"] == 0
    assert agg["truncation"]["finish_reason_length_rate_all_samples"] is None
    assert agg["truncation"]["at_token_cap_rate_all_samples"] == 0.0


def test_cli_writes_json_and_per_task_csv_and_refuses_existing_output(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_evaluation_records.py"
    assert script.exists(), "Diagnostic CLI is not implemented"
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(json.dumps(x) for x in records()) + "\n")
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(["Mbpp/1", "Mbpp/2"]))
    outdir = tmp_path / "report"
    command = [sys.executable, str(script), "--records", str(source), "--outdir", str(outdir),
               "--expected-samples", "2", "--expected-tasks", str(tasks), "--max-new-tokens", "40"]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = outdir / "evaluation_diagnostics.json"
    first = report.read_bytes()
    assert json.loads(first)["aggregate"]["sample_count"] == 4
    with (outdir / "per_task_diagnostics.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 2
    assert csv_rows[0]["ast_within_task_unique_count_sum"] == "1"
    assert csv_rows[0]["ast_unlabeled_correct_count"] == "0"
    assert csv_rows[0]["failure_classified_fraction_of_incorrect"] == "1.0"
    repeated = subprocess.run(command, text=True, capture_output=True)
    assert repeated.returncode != 0
    assert report.read_bytes() == first
