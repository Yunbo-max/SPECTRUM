"""CPU receipt/protocol tests.  No models, CUDA, generated-program execution or SFT."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from improving import kv_rsd_fork as fork
from improving.utils import atomic_json, stable_hash


@pytest.fixture
def inputs(tmp_path):
    parent = tmp_path / "native_r9"
    parent.mkdir()
    atomic_json(parent / "config.json", {"model_type": "qwen2", "hidden_size": 3584,
                                         "num_hidden_layers": 28})
    (parent / "model.safetensors").write_bytes(b"software-test-placeholder-not-real-weights")
    atomic_json(parent / "tokenizer.json", {"fixture": True})
    data = tmp_path / "data"
    data.mkdir()
    for split, count in fork.COUNTS.items():
        (data / f"{split}.jsonl").write_text("".join(json.dumps({
            "task_id": f"{split}/{i}", "prompt": f"{split} question {i}",
            "reference": "def f(): return 1"}) + "\n" for i in range(count)))
    return parent, data, tmp_path / "fork"


def _plan(inputs):
    parent, data, root = inputs
    return fork.prepare_plan(parent, root, data_root=data)


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _fake_arm(plan, arm, *, kl=.004, probe_token=17, seed_offset=0, complete=True,
              selected_identity=False, matching=None):
    """Synthetic receipts exercise binding only; no scientific result is produced."""
    spec = plan["arms"][arm]
    root = Path(spec["config"]["output_dir"])
    atomic_json(root / "manifest.json", {
        "config": spec["config"], "local_base_fingerprint": plan["parent"]["fingerprint"],
        "implementation_hashes": {Path(k).name: v for k, v in plan["source_files"].items()
                                  if k.startswith("src/improving/")},
        "selected_task_ids": {k: v["task_ids"] for k, v in plan["data"].items()},
    })
    _write_rows(root / "base/evaluation.jsonl", [{"fake_base": True}])
    atomic_json(root / "base/complete.json", {"model_identity": "same-native-parent",
        "files": {"evaluation.jsonl": fork._sha(root / "base/evaluation.jsonl")}})
    directory = root / spec["method"] / "round_1"
    directory.mkdir(parents=True, exist_ok=True)
    if arm != "native":
        _write_rows(directory / "gain_probe.jsonl", [{"completion_ids": [probe_token]}])
        atomic_json(directory / "gain_inputs.json", {"fit": [1], "guard": [2], "probe": [probe_token]})
        audit = {"selected_identity": selected_identity, "selected": {"probe_kl": {"mean": kl}},
                 "kl_matching": matching}
        atomic_json(directory / "learned_gains.json", audit)
        (directory / "learned_operators.pt").write_bytes(b"fixture-operator")
        atomic_json(directory / "gain_provenance.json", {
            "model_identity": "same-native-parent", "seed": plan["randomization"]["seed"],
            "round": 1, "native_probe_sha256": fork._sha(directory / "gain_probe.jsonl"),
            "encoded_inputs_sha256": stable_hash(fork._load(directory / "gain_inputs.json")),
            "fit_task_ids": plan["data"]["calibration"]["task_ids"][:40],
            "guard_task_ids": plan["data"]["calibration"]["task_ids"][40:],
            "probe_task_ids": plan["data"]["train"]["task_ids"][:8],
            "operators_file": "learned_operators.pt",
            "operators_file_sha256": fork._sha(directory / "learned_operators.pt"),
            "operator_sha256": {"fixture.k_proj": stable_hash("fixture-operator")},
            "selected_identity": selected_identity,
            "core_settings": {"parameterization": spec["config"]["calibration"]["gain_learning"]["parameterization"]},
        })
    if not complete:
        return
    for split, name, count in (("train", "train", 16), ("eval", "evaluation", 64)):
        _write_rows(directory / f"{name}.jsonl", [
            {"task_id": task, "sample_id": sample, "seed": plan["randomization"]["seed"],
             "round": 1, "batch_seed": 100 + seed_offset,
             "prompt_sha256": stable_hash(task)}
            for task in plan["data"][split]["task_ids"] for sample in range(count)])
    atomic_json(directory / "training_stats.json", {"fixture": True})
    atomic_json(directory / "evaluation.metrics.json", {"fixture": True})
    _write_rows(directory / "evaluation.verified.jsonl", [{"fixture": True}])
    files = {str(p.relative_to(directory)): fork._sha(p) for p in directory.rglob("*")
             if p.is_file() and p.name != "complete.json"}
    atomic_json(directory / "complete.json", {"status": "completed",
                                               "model_identity": f"{arm}-child", "files": files})


def test_plan_keeps_one_parent_three_new_roots_and_direct_scalar(inputs):
    plan = _plan(inputs)
    assert plan["parent"]["round"] == 9 and plan["parent"]["child_round"] == 10
    configs = [spec["config"] for spec in plan["arms"].values()]
    assert len({c["model"]["name"] for c in configs}) == 1
    assert len({c["output_dir"] for c in configs}) == 3
    assert all(c["rounds"] == 1 and c["seed"] == 43 for c in configs)
    assert all(not Path(c["output_dir"]).exists() for c in configs)
    assert "gain_learning" not in configs[0]["calibration"]
    assert configs[1]["calibration"]["gain_learning"]["parameterization"] == "spectral"
    assert configs[2]["calibration"]["gain_learning"]["parameterization"] == "per_module_scalar"
    assert fork.study_status(inputs[2])["scientific_result"] == "pending"


def test_plan_requires_actual_parent_and_rejects_missing_shards(inputs):
    parent, data, root = inputs
    with pytest.raises(ValueError, match="actual local"):
        fork.prepare_plan(parent / "missing", root, data_root=data)
    atomic_json(parent / "model.safetensors.index.json", {"weight_map": {"w": "absent.safetensors"}})
    with pytest.raises(ValueError, match="missing weight shard"):
        fork.prepare_plan(parent, root, data_root=data)


def test_pins_parent_and_does_not_import_historical_output(inputs):
    parent, data, root = inputs
    root.mkdir()
    (root / "old_plain_r10.json").write_text("{}")
    with pytest.raises(ValueError, match="historical outputs"):
        _plan(inputs)
    (root / "old_plain_r10.json").unlink()
    _plan(inputs)
    (parent / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="parent checkpoint changed"):
        fork.study_status(root)


def test_plan_reuse_exact_only_and_bound_yaml_tampering(inputs):
    first = _plan(inputs)
    parent, data, root = inputs
    with pytest.raises(FileExistsError):
        _plan(inputs)
    assert fork.prepare_plan(parent, root, data_root=data, reuse=True) == first
    path = root / "configs/scalar.yaml"
    config = yaml.safe_load(path.read_text())
    config["rounds"] = 10
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="configuration changed"):
        fork.study_status(root)


def test_no_implicit_gpu_execution_and_finite_serial_delegation(inputs):
    plan = _plan(inputs)
    root = inputs[2]
    called = []

    def runner(config, **kwargs):
        arm = Path(config["output_dir"]).name
        called.append((arm, kwargs))
        _fake_arm(plan, arm, kl=.008 if arm == "vector" else .004)

    with pytest.raises(ValueError, match="--execute"):
        fork.execute_arms(root, all_arms=True, pipeline_runner=runner)
    assert not called
    status = fork.execute_arms(root, all_arms=True, execute=True, pipeline_runner=runner)
    assert status["all_completed"]
    assert [arm for arm, _ in called] == list(fork.ARMS)
    assert called[0][1]["base_source"] is None
    assert called[1][1]["base_source"] == plan["arms"]["native"]["config"]["output_dir"]
    assert called[2][1]["base_source"] == called[1][1]["base_source"]
    fork.execute_arms(root, all_arms=True, execute=True, resume=True, pipeline_runner=runner)
    assert len(called) == 3


def test_serial_stops_at_first_failure(inputs):
    plan = _plan(inputs)
    called = []

    def runner(config, **kwargs):
        arm = Path(config["output_dir"]).name
        called.append(arm)
        if arm == "vector":
            raise RuntimeError("fixture failure")
        _fake_arm(plan, arm)

    with pytest.raises(RuntimeError, match="fixture failure"):
        fork.execute_arms(inputs[2], all_arms=True, execute=True, pipeline_runner=runner)
    assert called == ["native", "vector"]


def test_actual_rng_receipts_must_agree(inputs):
    plan = _plan(inputs)
    _fake_arm(plan, "native")
    _fake_arm(plan, "vector", seed_offset=1)
    with pytest.raises(ValueError, match="training_rng_sha256"):
        fork.study_status(inputs[2])


def test_probe_prefixes_and_encoded_inputs_must_agree(inputs):
    plan = _plan(inputs)
    _fake_arm(plan, "vector", complete=False)
    _fake_arm(plan, "scalar", probe_token=99, complete=False)
    with pytest.raises(ValueError, match="prefixes disagree"):
        fork.study_status(inputs[2])


def test_matched_plan_uses_selected_actual_kl_and_stays_unexecuted(inputs):
    plan = _plan(inputs)
    _fake_arm(plan, "vector", kl=.008, complete=False)
    _fake_arm(plan, "scalar", kl=.004, complete=False)
    matched = fork.prepare_matched_plan(inputs[2])
    assert matched["larger_kl_arm"] == "vector" and matched["unchanged_arm"] == "scalar"
    assert matched["target_kl"] == .004
    assert matched["arm"]["config"]["calibration"]["kl_matching"]["target_kl"] == .004
    assert matched["arm"]["config"]["calibration"]["kl_matching"]["expected_source_selected_kl"] == .008
    assert matched["arm"]["config"]["calibration"]["kl_matching"]["expected_source_operator_sha256"] == {"fixture.k_proj": stable_hash("fixture-operator")}
    assert not Path(matched["arm"]["config"]["output_dir"]).exists()
    assert fork.study_status(inputs[2])["matched"]["status"] == "planned"
    # These are direct-scalar and vector fits, not interchangeable calibration artifacts.
    assert plan["arms"]["scalar"]["config"]["calibration"]["gain_learning"]["parameterization"] == "per_module_scalar"


@pytest.mark.parametrize("identity,kl,message", [
    (True, .004, "Identity fallback"), (False, 0., "numerical precision"),
    (False, None, "missing"), (False, .008, "already agree")])
def test_matching_rejects_inadmissible_or_unnecessary_control(inputs, identity, kl, message):
    plan = _plan(inputs)
    _fake_arm(plan, "vector", kl=.008, complete=False)
    _fake_arm(plan, "scalar", kl=kl, selected_identity=identity, complete=False)
    with pytest.raises(ValueError, match=message):
        fork.prepare_matched_plan(inputs[2])
    assert not (inputs[2] / "matched_plan.json").exists()


def test_matching_requires_both_raw_calibration_receipts(inputs):
    _plan(inputs)
    with pytest.raises(ValueError, match="Both vector"):
        fork.prepare_matched_plan(inputs[2])


def test_matched_plan_rejects_changed_source_operator_receipt(inputs):
    plan = _plan(inputs)
    _fake_arm(plan, "vector", kl=.008, complete=False)
    _fake_arm(plan, "scalar", kl=.004, complete=False)
    fork.prepare_matched_plan(inputs[2])
    directory = Path(plan["arms"]["vector"]["config"]["output_dir"]) / "spectral_learned/round_1"
    audit = fork._load(directory / "learned_gains.json")
    audit["selected"]["probe_kl"]["mean"] = .007
    atomic_json(directory / "learned_gains.json", audit)
    with pytest.raises(ValueError, match="source calibration changed"):
        fork.study_status(inputs[2])


def test_completed_output_hash_tampering_is_rejected(inputs):
    plan = _plan(inputs)
    _fake_arm(plan, "native")
    directory = Path(plan["arms"]["native"]["config"]["output_dir"]) / "plain/round_1"
    atomic_json(directory / "evaluation.metrics.json", {"changed": True})
    with pytest.raises(ValueError, match="Sealed output changed"):
        fork.study_status(inputs[2])


def test_os_lock_blocks_concurrent_writers(inputs):
    _plan(inputs)
    with fork._run_lock(inputs[2]):
        with pytest.raises(RuntimeError, match="active foreground"):
            with fork._run_lock(inputs[2]):
                raise AssertionError("should not acquire a second writer lock")


def test_no_torch_or_pipeline_import_for_planning_module():
    code = "import sys; import improving.kv_rsd_fork; assert 'torch' not in sys.modules; assert 'improving.pipeline' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], cwd=fork.REPO,
                            env={**__import__("os").environ, "PYTHONPATH": str(fork.REPO / "src")},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cli_requires_explicit_actual_parent_round(capsys):
    with pytest.raises(SystemExit) as error:
        fork.main(["plan", "--parent-checkpoint", "/fixture/model", "--output-root", "/fixture/fork"])
    assert error.value.code == 2
    assert "--parent-round" in capsys.readouterr().err
