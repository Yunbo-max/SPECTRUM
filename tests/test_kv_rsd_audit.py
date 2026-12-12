"""Evidence-integrity checks for CPU audit, weighted sampling and blind export."""
from __future__ import annotations

from collections import Counter
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from improving import metrics
from improving.data import write_jsonl
from improving.kv_rsd_audit import (
    audit_run_operators, budget_identity_decomposition, export_program_audit, gain_statistics, metrics_pair_census,
    prepare_program_audit, sample_exclusive_singletons, summarize_learned_operator,
    summarize_resource_stage, write_census_audit,
)


def _endpoint(fit, guard, kl):
    return {"fit_nll": fit, "guard_nll": guard, "probe_kl": {"mean": kl, "tokens": 17}}


def _operator():
    return {"selected_identity": True, "fallback_reason": "folded_guard_deteriorated",
            "accepted_steps": 8, "native": _endpoint(2.0, 2.2, 0.0),
            "selected": _endpoint(2.0, 2.2, 0.0),
            "folded_candidate": _endpoint(1.4, 2.8, .02),
            "modules": {"layer.k_proj": {"dimension": 2, "selected_gains": [1., 1.],
                                          "candidate_gains": [.3, .5]}}}


def _dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _toy_pair(task_count=1, *, zero_task=True):
    # All eight possible support/frequency cells, plus one extra L-only singleton.
    frequencies = [(1, 0), (0, 1), (1, 1), (1, 2), (2, 1), (2, 0), (0, 2), (2, 2), (1, 0)]
    records = {"plain": [], "learned": []}
    for t in range(task_count):
        task = f"Example/{t}"
        for arm, index in (("learned", 0), ("plain", 1)):
            rows = []
            for i, pair in enumerate(frequencies):
                code = f"def solve(x):\n    return x + {i}\n"
                for _ in range(pair[index]):
                    rows.append({"task_id": task, "sample_id": len(rows), "code": code,
                                 "completion": code, "correct": True})
            while len(rows) < 12:
                rows.append({"task_id": task, "sample_id": len(rows), "code": "broken!",
                             "completion": "broken!", "correct": False})
            records[arm].extend(rows)
    if zero_task:
        for arm in records:
            records[arm].append({"task_id": "Example/zero", "sample_id": 0,
                                 "completion": "bad code!", "correct": False})
    expected = dict(Counter(r["task_id"] for r in records["plain"]))
    summaries = {arm: copy.deepcopy(metrics.summarize_records(rows, ks=[1], bootstrap_samples=0,
                                               expected_samples=expected)) for arm, rows in records.items()}
    return records, summaries


def test_selected_deployment_never_substitutes_candidate_or_accepted_steps():
    report = summarize_learned_operator(_operator())
    assert report["selected_gain_summary"]["mean"] == 1
    assert report["selected_gain_summary"]["identity_rms"] == 0
    assert report["selected"]["probe_kl_mean"] == 0
    assert report["selected_fit_nll_change"] == 0
    assert report["nonidentity_accepted"] is False
    assert report["modules"][0]["candidate"]["mean"] == pytest.approx(.4)
    assert report["candidate_diagnostics"]["accepted_fit_steps"] == 8
    missing = _operator()
    del missing["modules"]["layer.k_proj"]["selected_gains"]
    del missing["selected"]
    report = summarize_learned_operator(missing)
    assert report["status"] == "partial"
    assert report["selected_gain_summary"] is None
    assert report["selected"]["fit_nll"] is None
    assert report["selected_fit_nll_change"] is None


def test_anisotropy_is_within_module_not_between_scalar_means():
    audit = _operator()
    audit.update(selected_identity=False, fallback_reason=None, parameterization="per_module_scalar")
    audit["modules"] = {"k": {"dimension": 2, "selected_gains": [.4, .4]},
                        "v": {"dimension": 2, "selected_gains": [.8, .8]}}
    report = summarize_learned_operator(audit)
    assert report["selected_within_module_anisotropy_rms"] == 0
    assert report["selected_gain_summary"]["std"] == pytest.approx(.2)
    assert gain_statistics([float("nan")]) is None
    assert gain_statistics([True]) is None


def test_timing_counts_outer_total_once_and_reports_missing_rounds(tmp_path):
    directory = tmp_path / "spectral_learned" / "round_3"
    audit = _operator()
    audit["kl_matching"] = {"matched": True, "target_kl": .01}
    _dump(directory / "learned_gains.json", audit)
    for stage, elapsed in (("calibration", 1.), ("gain_probe", 2.), ("gain_learning", 3.), ("gain_kl_matching", 4.)):
        _dump(directory / f"{stage}.resources.json", {
            "stage": stage, "status": "completed", "elapsed_seconds": elapsed,
            "attempts": [{"status": "failed", "elapsed_seconds": elapsed / 4},
                         {"status": "completed", "elapsed_seconds": elapsed * 3 / 4}]})
    report = audit_run_operators(tmp_path, rounds=[2, 3])
    missing, observed = report["rounds"]
    assert missing["round"] == 2 and missing["status"] == "missing"
    assert missing["operator"] is None and missing["calibration_total_seconds"] is None
    assert observed["calibration_total_seconds"] == 10
    learning = next(r for r in observed["resources"] if r["stage"] == "gain_learning")
    assert learning["elapsed_seconds"] == 3
    assert learning["attempt_count"] == 2 and learning["failed_attempt_count"] == 1
    assert learning["fresh_fit_in_current_invocation"] is None
    inconsistent = summarize_resource_stage({"elapsed_seconds": 99, "attempts": [{"elapsed_seconds": 2}]})
    assert inconsistent["elapsed_seconds"] == 99
    assert inconsistent["timing_status"] == "inconsistent"


def test_census_all_cells_zero_tasks_and_paired_bootstrap():
    _, pair = _toy_pair()
    result = metrics_pair_census(pair["plain"], pair["learned"], metric_names=("AST",), bootstrap_samples=1000, seed=13)
    want = {"1_0": 2, "0_1": 1, "1_1": 1, "1_R": 1, "R_1": 1, "R_0": 1, "0_R": 1, "R_R": 1}
    assert result["metrics"]["AST"]["eight_cells"] == want
    assert result["metrics"]["AST"]["mean_per_task"]["total_class_gap"] == .5
    assert result["bootstrap"]["task_count"] == 2
    assert result["bootstrap"]["results"]["AST"]["total_class_gap"]["ci95"] == [0., 1.]
    assert result["task_rows"][-1]["total_class_gap"] == 0
    same = metrics_pair_census(pair["plain"], pair["learned"], metric_names=("AST",), bootstrap_samples=1000, seed=13)
    assert same["bootstrap"] == result["bootstrap"]


def test_budget_decomposition_uses_task_n_and_shared_frequency_mass():
    _, pair = _toy_pair(zero_task=False)
    for summary in pair.values():
        summary["protocol"]["ks"] = [1, 12]
    fingerprint = metrics.implementation_proxy("def solve(x):\n    return x + 4\n")
    learned_task = pair["learned"]["per_task"]["Example/0"]
    learned_task["implementation_proxy"]["counts"][fingerprint] += 1
    learned_task["correct_count"] += 1
    report = budget_identity_decomposition(pair["plain"], pair["learned"], metric_names=("AST",))
    first, full = report["summary_rows"]
    assert first["mean_exclusive_singleton_delta"] == pytest.approx(1 / 12)
    assert first["mean_shared_frequency_delta"] == pytest.approx(1 / 12)
    assert first["mean_total_coverage_delta"] == pytest.approx(2 / 12)
    assert full["mean_shared_frequency_delta"] == 0
    assert full["mean_total_coverage_delta"] == 1


def test_budget_decomposition_does_not_silently_drop_small_task_pools():
    _, pair = _toy_pair()
    for summary in pair.values():
        summary["protocol"]["ks"] = [1, 12]
    report = budget_identity_decomposition(pair["plain"], pair["learned"], metric_names=("AST",))
    full = report["summary_rows"][1]
    assert full["eligible_tasks"] == 1 and full["unavailable_tasks"] == 1
    assert full["mean_total_coverage_delta"] is None
    assert full["eligible_mean_total_coverage_delta"] == 1


@pytest.mark.parametrize("mutation,match", [
    (lambda x: x["protocol"]["metric_versions"].update(implementation_proxy="other"), "protocol mismatch"),
    (lambda x: x["per_task"].pop("Example/zero"), "task universe"),
    (lambda x: x["per_task"]["Example/0"]["implementation_proxy"].update(status="incomplete"), "Incomplete"),
])
def test_census_rejects_incompatible_or_incomplete_pools(mutation, match):
    _, pair = _toy_pair()
    mutation(pair["learned"])
    with pytest.raises(ValueError, match=match):
        metrics_pair_census(pair["plain"], pair["learned"], metric_names=("AST",), bootstrap_samples=0)


def test_sampling_probabilities_and_no_replacement_of_empty_arms():
    _, pair = _toy_pair(task_count=5)
    census = metrics_pair_census(pair["plain"], pair["learned"], metric_names=("AST",), bootstrap_samples=0)
    sample = sample_exclusive_singletons(census, task_budget=2, classes_per_arm=2, seed=25)
    assert sample["task_count"] == 2 and sample["focal_class_count"] == 6
    assert sample["eligible_tasks"] == 5
    assert sample["eligible_class_totals"] == {"plain": 5, "learned": 10}
    for row in sample["focal_manifest"]:
        assert row["task_inclusion_probability"] == .4
        assert row["conditional_class_inclusion_probability"] == 1
        assert row["survey_weight"] == 2.5
    assert sample == sample_exclusive_singletons(census, task_budget=2, classes_per_arm=2, seed=25)
    one = sample_exclusive_singletons(census, task_budget=2, classes_per_arm=1, seed=25)
    assert not one["within_task_class_variance_estimable_from_sample"]
    for row in one["focal_manifest"]:
        assert row["survey_weight"] == (5 if row["arm"] == "learned" else 2.5)


def test_empty_arm_remains_empty_in_focal_manifest():
    def rows(codes):
        return [{"task_id": "Only/1", "sample_id": i, "code": code, "correct": True}
                for i, code in enumerate(codes)]
    plain = metrics.summarize_records(rows(["x=1", "x=1"]), ks=[1], bootstrap_samples=0)
    learned = metrics.summarize_records(rows(["x=1", "x=2"]), ks=[1], bootstrap_samples=0)
    census = metrics_pair_census(plain, learned, metric_names=("AST",), bootstrap_samples=0)
    sample = sample_exclusive_singletons(census)
    assert sample["task_count"] == 1 and sample["focal_class_count"] == 1
    assert sample["focal_manifest"][0]["arm"] == "learned"
    assert sample["task_manifest"][0]["plain_exclusive_singletons"] == 0


def _sample_and_pair():
    records, pair = _toy_pair()
    census = metrics_pair_census(pair["plain"], pair["learned"], metric_names=("AST",), bootstrap_samples=0)
    sample = sample_exclusive_singletons(census, task_budget=40, seed=19)
    return records, pair, census, sample


def _prepare(records, pair, sample, **kwargs):
    return prepare_program_audit(sample["focal_manifest"], plain_metrics=pair["plain"],
        learned_metrics=pair["learned"], plain_records=records["plain"], learned_records=records["learned"], **kwargs)


def test_blind_export_contains_complete_opposite_class_catalogue_and_private_key():
    records, pair, _, sample = _sample_and_pair()
    before = copy.deepcopy(records)
    report = _prepare(records, pair, sample)
    assert report["status"] == "ready"
    assert report["manifest_cases"] == 3
    assert records == before
    catalogues = {c["catalogue_id"]: c for c in report["blind_catalogues"]}
    cases = {c["case_id"]: c for c in report["blind_cases"]}
    for key in report["private_case_key"]:
        other = "plain" if key["arm"] == "learned" else "learned"
        catalogue = catalogues[cases[key["case_id"]]["opposite_catalogue_id"]]
        assert len(catalogue["programs"]) == len(pair[other]["per_task"][key["task_id"]]["implementation_proxy"]["counts"])
    forbidden = {"arm", "ast_hash", "sample_id", "survey_weight", "own_frequency"}
    assert all(not forbidden.intersection(case) for case in cases.values())
    assert all(case["semantic_category"] == "" for case in cases.values())
    assert not report["programs_executed"] and not report["replacement_samples_selected"]


def test_missing_boolean_labels_or_source_never_inferred_or_replaced():
    records, pair, _, sample = _sample_and_pair()
    for row in records["plain"]:
        row["status"] = "passed" if row["correct"] else "failed"
        del row["correct"]
    records["learned"].pop(0)
    report = _prepare(records, pair, sample)
    assert report["status"] == "partial" and len(report["blind_cases"]) == 3
    assert all(case["source_status"] != "ready" for case in report["blind_cases"])
    assert any("nonboolean_existing_label" in item["reason"] for item in report["record_issues"])
    assert any("sample_count_mismatch" in item["reason"] for item in report["record_issues"])
    assert any(case["focal_code"] is None for case in report["blind_cases"])


def test_separate_verified_records_are_joined_without_regrading():
    records, pair, _, sample = _sample_and_pair()
    raw = {arm: [{"task_id": r["task_id"], "sample_id": r["sample_id"], "completion": r["completion"]}
                 for r in rows] for arm, rows in records.items()}
    report = _prepare(raw, pair, sample, plain_labels=records["plain"], learned_labels=records["learned"])
    assert report["status"] == "ready"
    altered = copy.deepcopy(records["plain"])
    altered[0]["completion"] = "a different original sample"
    bad = _prepare(raw, pair, sample, plain_labels=altered, learned_labels=records["learned"])
    assert bad["status"] == "partial"
    assert any("join_mismatch:completion" in i["reason"] for i in bad["record_issues"])


def test_source_is_only_parsed_and_hash_mismatch_is_reported(tmp_path):
    records, pair, _, sample = _sample_and_pair()
    marker = tmp_path / "must_not_be_created"
    records["learned"][0]["code"] = f"open({str(marker)!r}, 'w').write('executed')"
    report = _prepare(records, pair, sample)
    assert not marker.exists()
    assert report["status"] == "partial"
    assert any(item["reason"] == "ast_class_frequencies_mismatch" for item in report["record_issues"])


def test_export_files_and_overwrite_protection(tmp_path):
    records, pair, census, sample = _sample_and_pair()
    for arm in ("plain", "learned"):
        _dump(tmp_path / f"{arm}.json", pair[arm])
        write_jsonl(tmp_path / f"{arm}.jsonl", records[arm])
    audit_dir = tmp_path / "census"
    write_census_audit(census, sample, plain_path=tmp_path / "plain.json",
        learned_path=tmp_path / "learned.json", output_dir=audit_dir)
    output = tmp_path / "local_annotation"
    kwargs = dict(focal_manifest_path=audit_dir / "focal_class_manifest.csv",
        plain_metrics_path=tmp_path / "plain.json", learned_metrics_path=tmp_path / "learned.json",
        plain_jsonl_path=tmp_path / "plain.jsonl", learned_jsonl_path=tmp_path / "learned.jsonl", output_dir=output)
    report = export_program_audit(**kwargs)
    assert report["status"] == "ready"
    assert (output / ".gitignore").read_text() == "*\n"
    assert len(list(csv.DictReader((output / "annotation_form.csv").open()))) == 3
    assert "focal_code" not in (output / "retrieval_report.json").read_text()
    with pytest.raises(FileExistsError):
        export_program_audit(**kwargs)


def test_cpu_module_does_not_import_torch():
    root = Path(__file__).resolve().parents[1]
    code = "import sys; sys.path.insert(0, 'src'); import improving.kv_rsd_audit; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, capture_output=True, text=True)
