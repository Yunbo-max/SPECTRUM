"""CPU summaries of saved, individually identified evaluation records.

No code is executed, no model is loaded, and no tokenizer is downloaded.
Missing observations remain unavailable; partial token sums never become
full-pool efficiency denominators. Structural labels use the repository's
canonical metric implementations on the exact saved ``code`` field.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import hashlib
import math
from typing import Any

from .metrics import (CONTROL_FLOW_PROXY_VERSION, EXACT_PROGRAM_VERSION,
                      PROXY_VERSION, control_flow_proxy, implementation_proxy)


FAILURE_CATEGORIES = ("compile_error", "runtime_error", "assertion_or_test_failure",
                      "timeout", "empty", "unclassified_failure", "unknown_correctness")
FAIL_STATUSES = {"compile_error", "syntax_error", "runtime_error", "assertion_error",
                "test_failed", "failed", "fail", "timeout", "empty"}
PASS_STATUSES = {"passed", "pass"}


def _integer(value: Any, field: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{field} must be a {'positive' if positive else 'nonnegative'} integer")
    return value


def _tokens(row: Mapping[str, Any]) -> tuple[int | None, str]:
    count, ids = row.get("generation_tokens"), row.get("completion_ids")
    if count is not None:
        _integer(count, "generation_tokens")
    if ids is not None:
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("completion_ids must be a list of nonnegative integer token IDs")
        if count is not None and count != len(ids):
            raise ValueError("generation_tokens and completion_ids disagree")
    if count is not None:
        return count, "generation_tokens"
    if ids is not None:
        return len(ids), "completion_ids"
    return None, "missing"


def _failure_category(row: Mapping[str, Any], correct: bool | None) -> str | None:
    if correct is None:
        return "unknown_correctness"
    if correct:
        return None
    status = row.get("status")
    error = row.get("verification_error")
    error = error if isinstance(error, Mapping) else {}
    exception = error.get("exception_type")
    phase = error.get("phase")
    if status == "timeout":
        return "timeout"
    if status == "empty":
        return "empty"
    if status in {"compile_error", "syntax_error"} or phase in {"candidate_compile", "tests_compile"}:
        return "compile_error"
    if status in {"assertion_error", "test_failed"} or exception == "AssertionError":
        return "assertion_or_test_failure"
    if status == "runtime_error" or (
        phase in {"candidate_exec", "tests_exec"} and isinstance(exception, str) and bool(exception)
    ):
        return "runtime_error"
    # Generic failed, text mentioning an exception, and missing diagnostics do
    # not establish a failure mechanism.
    return "unclassified_failure"


def _quantile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return float(ordered[low] + (position - low) * (ordered[high] - ordered[low]))


def _length_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [row["tokens"] for row in rows if row["tokens"] is not None]
    return {"sample_count": len(rows), "known_token_count": len(values),
            "missing_token_count": len(rows) - len(values),
            "known_token_fraction": len(values) / len(rows) if rows else None,
            "total_known_tokens": sum(values),
            "mean": math.fsum(values) / len(values) if values else None,
            "median": _quantile(values, 0.5), "p90": _quantile(values, 0.9), "p95": _quantile(values, 0.95)}


def _summarize(rows: list[dict[str, Any]], max_new_tokens: int | None) -> dict[str, Any]:
    n = len(rows)
    groups = {"all": rows, "correct": [r for r in rows if r["correct"] is True],
              "incorrect": [r for r in rows if r["correct"] is False],
              "unknown": [r for r in rows if r["correct"] is None]}
    lengths = {name: _length_summary(group) for name, group in groups.items()}
    known_correctness = n - len(groups["unknown"])
    token_complete = lengths["all"]["known_token_count"] == n
    correctness_complete = known_correctness == n
    total_tokens = lengths["all"]["total_known_tokens"] if token_complete else None
    efficiency_available = token_complete and correctness_complete and bool(total_tokens)
    reasons = []
    if not token_complete:
        reasons.append("incomplete_token_counts")
    if not correctness_complete:
        reasons.append("incomplete_correctness")
    if total_tokens == 0:
        reasons.append("zero_token_budget")
    token_efficiency = {
        "denominator_all_generated_tokens": total_tokens,
        "token_budget_complete": token_complete,
        "correctness_complete": correctness_complete,
        "unavailable_reasons": reasons,
        "correct_per_million_generated_tokens": len(groups["correct"]) * 1e6 / total_tokens if efficiency_available else None,
    }
    structure = {}
    task_ids = {row["task_id"] for row in rows}
    for name in ("ast", "cfg", "exact"):
        by_task: dict[str, set[str]] = {task_id: set() for task_id in task_ids}
        unlabeled = 0
        for row in groups["correct"]:
            label = row["labels"][name]
            if label is None:
                unlabeled += 1
            else:
                by_task[row["task_id"]].add(label)
        observed = sum(len(labels) for labels in by_task.values())
        complete = correctness_complete and not unlabeled
        structure[name] = {
            "within_task_unique_count_sum": observed if complete else None,
            "observed_known_correct_unique_count_sum": observed,
            "labeled_correct_count": len(groups["correct"]) - unlabeled,
            "unlabeled_correct_count": unlabeled,
            "complete": complete,
        }
        token_efficiency[f"{name}_structures_per_million_generated_tokens"] = observed * 1e6 / total_tokens if complete and efficiency_available else None

    failure_counts = {category: 0 for category in FAILURE_CATEGORIES}
    exception_types, phases = Counter(), Counter()
    for row in rows:
        if row["failure_category"] is not None:
            failure_counts[row["failure_category"]] += 1
        if row["correct"] is False:
            detail = row["record"].get("verification_error")
            if isinstance(detail, Mapping):
                for field, counter in (("exception_type", exception_types), ("phase", phases)):
                    if isinstance(detail.get(field), str) and detail[field]:
                        counter[detail[field]] += 1
    classified = sum(failure_counts[k] for k in FAILURE_CATEGORIES[:5])
    failure_breakdown = {
        "counts": failure_counts,
        "rates_all_samples": {name: count / n for name, count in failure_counts.items()},
        "classified_failure_count": classified,
        "classified_fraction_of_incorrect": classified / len(groups["incorrect"]) if groups["incorrect"] else None,
        "exception_type_counts": dict(sorted(exception_types.items())),
        "phase_counts": dict(sorted(phases.items())),
    }
    reasons_known = [r for r in rows if isinstance(r["record"].get("finish_reason"), str) and r["record"]["finish_reason"]]
    length_count = sum(r["record"].get("finish_reason") == "length" for r in rows)
    cap_count = None if max_new_tokens is None else sum(r["tokens"] == max_new_tokens for r in rows)
    above_cap = None if max_new_tokens is None else sum(r["tokens"] is not None and r["tokens"] > max_new_tokens for r in rows)
    return {
        "sample_count": n, "task_count": len(task_ids),
        "correctness": {"correct_count": len(groups["correct"]), "incorrect_count": len(groups["incorrect"]),
                        "unknown_count": len(groups["unknown"]), "known_fraction": known_correctness / n},
        "lengths": lengths,
        "token_sources": dict(sorted(Counter(r["token_source"] for r in rows).items())),
        "token_efficiency": token_efficiency, "structure": structure, "failure_breakdown": failure_breakdown,
        "truncation": {
            "finish_reason_known_count": len(reasons_known), "finish_reason_known_fraction": len(reasons_known) / n,
            "finish_reason_length_count": length_count,
            "finish_reason_length_rate_all_samples": length_count / n if len(reasons_known) == n else None,
            "finish_reason_length_rate_known_reasons": length_count / len(reasons_known) if reasons_known else None,
            "configured_max_new_tokens": max_new_tokens, "at_token_cap_count": cap_count,
            "at_token_cap_rate_all_samples": cap_count / n if cap_count is not None and token_complete else None,
            "at_token_cap_rate_known_tokens": cap_count / lengths["all"]["known_token_count"] if cap_count is not None and lengths["all"]["known_token_count"] else None,
            "above_configured_token_cap_count": above_cap,
        },
    }


def summarize_evaluation_records(records: Iterable[Mapping[str, Any]], *, expected_samples: int | None = None,
                                 expected_task_ids: Iterable[str] | None = None,
                                 max_new_tokens: int | None = None) -> dict[str, Any]:
    """Summarize saved samples without inferring unobserved correctness or cost.

    ``expected_task_ids`` checks the complete declared universe; a sample count
    alone cannot detect an entirely absent task. ``max_new_tokens`` only adds
    cap diagnostics, distinct from the recorded termination reason.
    """
    if expected_samples is not None:
        _integer(expected_samples, "expected_samples", positive=True)
    if max_new_tokens is not None:
        _integer(max_new_tokens, "max_new_tokens", positive=True)
    expected = None
    if expected_task_ids is not None:
        if isinstance(expected_task_ids, str):
            raise ValueError("expected_task_ids must be task IDs, not a string")
        supplied = list(expected_task_ids)
        if not supplied or any(not isinstance(x, str) or not x.strip() for x in supplied) or len(set(supplied)) != len(supplied):
            raise ValueError("expected_task_ids must be nonempty, distinct task IDs")
        expected = set(supplied)
    normalized, seen = [], set()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in records:
        if not isinstance(raw, Mapping):
            raise ValueError("Each evaluation record must be a mapping")
        row = dict(raw)
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        sample_id = _integer(row.get("sample_id"), "sample_id")
        key = task_id, sample_id
        if key in seen:
            raise ValueError(f"Duplicate completion key: {key}")
        seen.add(key)
        correct = row.get("correct")
        if correct is not None and type(correct) is not bool:
            raise ValueError("correct must be a bool or missing/null")
        status = row.get("status")
        if status is not None and not isinstance(status, str):
            raise ValueError("status must be a string or missing/null")
        if (correct is True and status in FAIL_STATUSES) or (correct is False and status in PASS_STATUSES):
            raise ValueError(f"correct and status contradict for {key}")
        tokens, source = _tokens(row)
        code = row.get("code")
        labels = {"ast": None, "cfg": None, "exact": None}
        if correct is True and isinstance(code, str):
            labels = {"ast": implementation_proxy(code), "cfg": control_flow_proxy(code),
                      "exact": hashlib.sha256(code.strip().encode()).hexdigest()}
        item = {"task_id": task_id, "record": row, "correct": correct, "tokens": tokens,
                "token_source": source, "labels": labels, "failure_category": _failure_category(row, correct)}
        normalized.append(item)
        groups[task_id].append(item)
    if not normalized:
        raise ValueError("No evaluation records were supplied")
    if expected is not None and set(groups) != expected:
        raise ValueError(f"Evaluation task universe mismatch: missing={sorted(expected-set(groups))}, unexpected={sorted(set(groups)-expected)}")
    if expected_samples is not None:
        for task_id, rows in groups.items():
            if len(rows) != expected_samples:
                raise ValueError(f"{task_id}: sample count {len(rows)} != expected {expected_samples}")
    return {
        "schema_version": 1,
        "definitions": {
            "lengths": "Recorded generated token counts, including the EOS convention of the generating run; completion_ids length is an exact fallback. Quantiles use linear interpolation over sorted known counts.",
            "correctness": "Only the explicit bool correct flag determines correct/incorrect; missing/null stays unknown. Status cannot fill missing correctness.",
            "token_efficiency": "Numerator divided by ALL generated tokens in the same sample pool, times one million. Requires complete exact token counts, complete correctness and a positive token denominator.",
            "structure": "Sum of distinct correct labels within each task; never globally deduplicate programs from different tasks. Exact extracted code must be saved; raw completion text is not silently substituted.",
            "failures": "Explicit status and structured phase/exception_type only; generic failed and text-only errors remain unclassified. A structured compile phase resolves a generic runtime status to compile_error. Rates use all samples; classifiable fraction separately conditions on known incorrect samples.",
            "truncation": "Recorded finish_reason=length differs from token count equalling a configured cap. Full-pool rates are null when the relevant observation is incomplete.",
        },
        "metric_versions": {"ast": PROXY_VERSION, "cfg": CONTROL_FLOW_PROXY_VERSION, "exact": EXACT_PROGRAM_VERSION},
        "validation": {"sample_ids_unique": True, "expected_samples_per_task": expected_samples,
                       "task_universe_checked": expected is not None,
                       "expected_task_ids": sorted(expected) if expected is not None else None},
        "aggregate": _summarize(normalized, max_new_tokens),
        "per_task": {task_id: _summarize(rows, max_new_tokens) for task_id, rows in sorted(groups.items())},
    }
