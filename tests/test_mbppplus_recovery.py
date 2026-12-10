"""Regression fixtures for MBPP+ repair; no generated program is executed."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

from improving.data import read_jsonl, write_jsonl
from improving.verification import export_evalplus

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_mbppplus_existing.py"


def load_cli():
    spec = importlib.util.spec_from_file_location("mbppplus_cli_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_records(n=64, identical=False):
    return [{"task_id": "Mbpp/1", "sample_id": i,
             "completion": "def f():\n    return 1\n" if identical else f"def f():\n    return {i}\n",
             "entry_point": "f", "generation_tokens": 10 + i}
            for i in range(n)]


def install_evalplus_fixture(monkeypatch, verdicts):
    """Replace only external EvalPlus execution with a saved-result fixture."""
    package = types.ModuleType("evalplus")
    data = types.ModuleType("evalplus.data")
    evaluate = types.ModuleType("evalplus.evaluate")
    data.get_mbpp_plus = lambda: {"Mbpp/1": {"prompt": "Implement f.", "entry_point": "f"}}

    def emit_result(dataset, samples, **kwargs):
        exported = read_jsonl(samples)
        rows = [{**row, "base_status": verdict[0], "plus_status": verdict[1]}
                for row, verdict in zip(exported, verdicts)]
        path = Path(samples).with_name(Path(samples).name.replace(".jsonl", "_eval_results.json"))
        path.write_text(json.dumps({"hash": "fixture-dataset-hash", "eval": {"Mbpp/1": rows}}))

    evaluate.evaluate = emit_result
    for name, module in [("evalplus", package), ("evalplus.data", data), ("evalplus.evaluate", evaluate)]:
        monkeypatch.setitem(sys.modules, name, module)


def test_fresh_results_require_base_and_extra_pass(tmp_path, monkeypatch):
    """Ignoring base_status must change 16/64 correct to the wrong 32/64."""
    records = tmp_path / "evaluation.jsonl"
    write_jsonl(records, fixture_records())
    verdicts = [("pass", "pass")] * 16 + [("fail", "pass")] * 16 + [("pass", "fail")] * 16 + [("fail", "fail")] * 16
    install_evalplus_fixture(monkeypatch, verdicts)
    outdir = tmp_path / "recovered"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--records", str(records), "--outdir", str(outdir)])
    assert load_cli().main() == 0
    rows = read_jsonl(outdir / "mbppplus_verified.jsonl")
    assert sum(row["correct"] for row in rows) == 16
    assert [row["correct"] for row in rows[:32]] == [True] * 16 + [False] * 16


def offline_fixture(tmp_path, *, identical=False, verdicts=None):
    records = fixture_records(4, identical=identical)
    verdicts = verdicts or [("pass", "pass"), ("fail", "pass"), ("pass", "fail"), ("fail", "fail")]
    records_path = tmp_path / "evaluation.jsonl"
    results_path = tmp_path / "raw_eval_results.json"
    write_jsonl(records_path, records)
    payload = {"hash": "fixture-dataset-hash", "eval": {"Mbpp/1": [
        {"task_id": "Mbpp/1", "solution": row["completion"], "base_status": verdict[0], "plus_status": verdict[1]}
        for row, verdict in zip(records, verdicts)]}}
    results_path.write_text(json.dumps(payload))
    return records_path, results_path, records, payload


def run_offline(monkeypatch, records, results, outdir, *extra):
    # Offline recovery must work when EvalPlus cannot even be imported.
    monkeypatch.setitem(sys.modules, "evalplus", None)
    monkeypatch.setitem(sys.modules, "evalplus.data", None)
    monkeypatch.setitem(sys.modules, "evalplus.evaluate", None)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--records", str(records),
        "--eval-results", str(results), "--outdir", str(outdir),
        "--expected-samples", "4", "--bootstrap-samples", "10", *map(str,extra)])
    return load_cli().main()


def test_offline_duplicate_programs_keep_independent_verdicts(tmp_path, monkeypatch):
    """Joining by code text would incorrectly collapse these four verdicts."""
    records, results, _, _ = offline_fixture(tmp_path, identical=True)
    outdir = tmp_path / "recovered"
    assert run_offline(monkeypatch, records, results, outdir) == 0
    rows = read_jsonl(outdir / "mbppplus_verified.jsonl")
    assert [(row["sample_id"], row["correct"]) for row in rows] == [(0,True),(1,False),(2,False),(3,False)]
    repaired = json.loads((outdir / "mbppplus_metrics.json").read_text())
    base = json.loads((outdir / "mbppbase_metrics.json").read_text())
    summary = json.loads((outdir / "recovery_summary.json").read_text())
    assert repaired["aggregate"]["pass_at_k"]["1"]["mean"] == pytest.approx(0.25)
    assert base["aggregate"]["pass_at_k"]["1"]["mean"] == pytest.approx(0.5)
    assert summary["survival"]["value"] == 0.5
    assert summary["extra_pass_base_fail_count"] == 1
    assert repaired["protocol"]["correct_budget"] == 16
    assert summary["identity_status"] == "ordered_solution_checked_without_manifest"
    assert summary["result_format"] == "evalplus-0.3.1-compatible"
    assert summary["source_evaluator_version"] is None
    assert repaired["protocol"]["evaluation"]["source_evaluator_version"] is None


def test_manifest_preserves_identical_program_ids_after_reordering(tmp_path, monkeypatch):
    records_path, results, records, _ = offline_fixture(tmp_path, identical=True)
    task = {"task_id":"Mbpp/1","prompt":"Implement f.","source":"fixture","split":"test","entry_point":"f","completion_mode":"completion"}
    manifest = export_evalplus([task], records, tmp_path / "exported.jsonl", code_extraction="first_fence")
    write_jsonl(records_path, records[::-1])
    outdir = tmp_path / "recovered"
    assert run_offline(monkeypatch, records_path, results, outdir, "--manifest", manifest) == 0
    rows = read_jsonl(outdir / "mbppplus_verified.jsonl")
    assert [(row["sample_id"], row["correct"]) for row in rows] == [(3,False),(2,False),(1,False),(0,True)]


@pytest.mark.parametrize("mutation",["missing_task","missing_sample","missing_status","unknown_status","changed_solution"])
def test_offline_rejects_incomplete_or_inconsistent_results(tmp_path, monkeypatch, mutation):
    records, results, _, payload = offline_fixture(tmp_path)
    if mutation == "missing_task":
        payload["eval"].pop("Mbpp/1")
    elif mutation == "missing_sample":
        payload["eval"]["Mbpp/1"].pop()
    elif mutation == "missing_status":
        payload["eval"]["Mbpp/1"][0].pop("base_status")
    elif mutation == "unknown_status":
        payload["eval"]["Mbpp/1"][0]["plus_status"] = "unknown"
    else:
        payload["eval"]["Mbpp/1"][0]["solution"] = "different source"
    results.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        run_offline(monkeypatch, records, results, tmp_path / "recovered")


def test_expected_task_manifest_detects_wholly_missing_task(tmp_path, monkeypatch):
    records, results, _, _ = offline_fixture(tmp_path)
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(["Mbpp/1","Mbpp/2"]))
    with pytest.raises(ValueError,match="task"):
        run_offline(monkeypatch,records,results,tmp_path / "recovered","--task-ids",tasks)


def test_manifest_source_change_is_rejected(tmp_path, monkeypatch):
    records_path, results, records, _ = offline_fixture(tmp_path)
    task = {"task_id":"Mbpp/1","prompt":"Implement f.","source":"fixture","split":"test"}
    manifest = export_evalplus([task],records,tmp_path / "exported.jsonl",code_extraction="first_fence")
    rows=read_jsonl(manifest)
    rows[0]["completion_sha256"]="0"*64
    write_jsonl(manifest,rows)
    with pytest.raises(ValueError,match="manifest"):
        run_offline(monkeypatch,records_path,results,tmp_path / "recovered","--manifest",manifest)


def test_explicit_official_universe_excludes_only_known_empty_padding(tmp_path,monkeypatch):
    records,results,_,payload=offline_fixture(tmp_path)
    payload["eval"]["Mbpp/2"]=[{"task_id":"Mbpp/2","solution":"","base_status":"fail","plus_status":"fail"}]
    results.write_text(json.dumps(payload))
    official=tmp_path / "official.json"
    official.write_text(json.dumps(["Mbpp/1","Mbpp/2"]))
    outdir=tmp_path / "recovered"
    assert run_offline(monkeypatch,records,results,outdir,"--official-task-ids",official)==0
    summary=json.loads((outdir / "recovery_summary.json").read_text())
    assert summary["scope"]["evaluated_task_count"]==1
    assert summary["scope"]["official_task_count"]==2
    assert summary["scope"]["padded_result_task_ids"]==["Mbpp/2"]
    assert len(read_jsonl(outdir / "mbppplus_verified.jsonl"))==4


def test_extra_real_results_cannot_be_silently_discarded_as_padding(tmp_path,monkeypatch):
    records,results,_,payload=offline_fixture(tmp_path)
    payload["eval"]["Mbpp/2"]=[{"task_id":"Mbpp/2","solution":"def f(): return 2","base_status":"pass","plus_status":"pass"}]
    results.write_text(json.dumps(payload))
    official=tmp_path / "official.json"
    official.write_text(json.dumps(["Mbpp/1","Mbpp/2"]))
    with pytest.raises(ValueError,match="padding"):
        run_offline(monkeypatch,records,results,tmp_path / "recovered","--official-task-ids",official)


def run_legacy(monkeypatch,path,outdir):
    monkeypatch.setitem(sys.modules,"evalplus",None)
    monkeypatch.setattr(sys,"argv",[str(SCRIPT),"--verified-records",str(path),"--outdir",str(outdir),
        "--expected-samples","4","--bootstrap-samples","10"])
    return load_cli().main()


def test_legacy_boolean_repair_is_tagged_unverified_and_keeps_flags(tmp_path,monkeypatch):
    records=fixture_records(4)
    flags=[(True,True),(False,True),(True,False),(False,False)]
    for row,(base,extra) in zip(records,flags):
        row.update(correct=extra,mbppplus_base_pass=base,mbppplus_plus_pass=extra)
    path=tmp_path / "legacy.jsonl"
    write_jsonl(path,records)
    out=tmp_path / "repaired"
    assert run_legacy(monkeypatch,path,out)==0
    rows=read_jsonl(out / "mbppplus_verified.jsonl")
    assert [row["correct"] for row in rows]==[True,False,False,False]
    assert rows[1]["previous_correct"] is True
    summary=json.loads((out / "recovery_summary.json").read_text())
    assert summary["identity_status"]=="legacy_join_unverified"
    assert summary["survival"]["value"]==0.5


@pytest.mark.parametrize("bad",["false",0,None,"missing"])
def test_legacy_flags_must_be_actual_booleans(tmp_path,monkeypatch,bad):
    records=fixture_records(4)
    for row in records:
        row.update(mbppplus_base_pass=False,mbppplus_plus_pass=True)
    if bad == "missing":
        records[0].pop("mbppplus_base_pass")
    else:
        records[0]["mbppplus_base_pass"]=bad
    path=tmp_path / "legacy.jsonl"
    write_jsonl(path,records)
    with pytest.raises(ValueError,match="bool"):
        run_legacy(monkeypatch,path,tmp_path / "repaired")


def test_no_base_pass_reports_null_survival(tmp_path,monkeypatch):
    records,results,_,_=offline_fixture(tmp_path,verdicts=[("fail","pass"),("fail","fail"),("timeout","fail"),("fail","pass")])
    out=tmp_path / "recovered"
    assert run_offline(monkeypatch,records,results,out)==0
    summary=json.loads((out / "recovery_summary.json").read_text())
    assert summary["survival"]["value"] is None
    assert summary["survival"]["base_pass_count"]==0


def test_existing_output_directory_is_never_overwritten(tmp_path,monkeypatch):
    records,results,_,_=offline_fixture(tmp_path)
    out=tmp_path / "old"
    out.mkdir()
    marker=out / "mbppplus_metrics.json"
    marker.write_text("old immutable result")
    with pytest.raises(FileExistsError):
        run_offline(monkeypatch,records,results,out)
    assert marker.read_text()=="old immutable result"


@pytest.mark.parametrize("mode", ["official", "legacy"])
def test_native_verification_error_is_not_reused_as_evalplus_failure_evidence(tmp_path, monkeypatch, mode):
    from improving.evaluation_diagnostics import summarize_evaluation_records

    records_path, results, records, _ = offline_fixture(tmp_path)
    previous_error = {"phase": "compile", "exception_type": "SyntaxError"}
    records[1]["verification_error"] = previous_error
    if mode == "legacy":
        for row, (base, extra) in zip(records, [(True, True), (False, True), (True, False), (False, False)]):
            row.update(mbppplus_base_pass=base, mbppplus_plus_pass=extra)
    write_jsonl(records_path, records)
    outdir = tmp_path / "recovered"
    if mode == "legacy":
        run_legacy(monkeypatch, records_path, outdir)
    else:
        run_offline(monkeypatch, records_path, results, outdir)
    verified = read_jsonl(outdir / "mbppplus_verified.jsonl")
    assert verified[1]["previous_verification_error"] == previous_error
    assert verified[1].get("verification_error") is None
    diagnostic = summarize_evaluation_records(verified, expected_samples=4)
    assert diagnostic["aggregate"]["failure_breakdown"]["counts"]["unclassified_failure"] == 3
    assert diagnostic["aggregate"]["failure_breakdown"]["counts"]["compile_error"] == 0
