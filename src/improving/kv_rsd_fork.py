"""Bounded, common-parent KV-RSD comparison; planning needs no ML dependencies.

The pipeline performs every model operation.  This wrapper pins three new
one-round experiments to one native checkpoint and checks their actual shared
randomization and calibration inputs.  Historical trajectories are never arms.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import yaml

from .utils import atomic_json, stable_hash


ARMS = ("native", "vector", "scalar")
MECHANISM = ("native", "scalar", "key", "value", "vector", "random", "temperature")
COUNTS = {"train": 291, "calibration": 50, "validation": 30, "eval": 500}
PROTOCOL = "kv-rsd-common-parent-one-round-v1"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = REPO / "configs/kv_rsd_fork/common_parent_7b.yaml"


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _path(value, relative_to=REPO):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else relative_to / path).resolve()


def _checkpoint(path):
    """Match pipeline.checkpoint_fingerprint without importing torch."""
    path = Path(path)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("An actual local native checkpoint directory is required")
    assets = [p for p in path.iterdir() if p.is_file()
              and p.suffix in {".safetensors", ".bin", ".json", ".txt", ".model", ".jinja"}
              and p.name != "training_stats.json"]
    if not any(p.suffix in {".safetensors", ".bin"} for p in assets):
        raise ValueError("Parent checkpoint has no model weights")
    files = {p.name: _sha(p) for p in sorted(assets)}
    for index in path.glob("*.index.json"):
        index_data = _load(index)
        for shard in set(index_data.get("weight_map", {}).values()):
            if shard not in files:
                raise ValueError(f"Parent checkpoint has a missing weight shard: {shard}")
    return {"path": str(path), "fingerprint": stable_hash(files), "files": files}


def _source_files():
    paths = list((REPO / "src/improving").glob("*.py"))
    paths += [REPO / "scripts" / file for file in ("run_kv_rsd_fork.py", "kv_mechanism.py", "kv_fixed_probes.py", "kv_transition_audit.py")]
    return {str(p.relative_to(REPO)): _sha(p) for p in sorted(paths)}


def _validate_protocol(config):
    allowed = {"seed", "data_seed", "model", "data", "generation", "calibration",
               "train", "evaluation", "diagnostics", "data_limits"}
    if set(config) - allowed or type(config.get("seed")) is not int or type(config.get("data_seed")) is not int:
        raise ValueError("Use the declared common-parent protocol and integer seeds")
    expected = {
        "generation": {"train_samples": 16, "eval_samples": 64,
                       "max_new_tokens": 4096, "max_prompt_tokens": 2048,
                       "temperature": 0.8, "top_p": 0.95, "top_k": 0,
                       "batch_size": 16, "task_batch_size": 16,
                       "sequence_batch_size": 128},
        "calibration": {"max_examples": 50, "max_length": 1536,
                        "span_mode": "completion", "layers": None,
                        "reestimate_each_round": True},
        "train": {"epochs": 1, "batch_size": 1,
                  "gradient_accumulation_steps": 16, "max_length": 6144,
                  "require_full_completion_targets": True, "learning_rate": 1e-5,
                  "weight_decay": 0.01, "warmup_ratio": 0.03, "max_grad_norm": 1.,
                  "lora_rank": 8, "lora_alpha": 8, "lora_dropout": 0.05,
                  "gradient_checkpointing": True, "loss_scope": "all"},
    }
    for section, fields in expected.items():
        for key, value in fields.items():
            if config.get(section, {}).get(key) != value:
                raise ValueError(f"Main protocol requires {section}.{key}={value!r}")
    gains = config["calibration"].get("gain_learning", {})
    expected_gains = {"guard_examples": 10, "probe_examples": 8,
                      "probe_max_new_tokens": 128, "max_steps": 8,
                      "learning_rate": .1, "min_gain": .1, "kl_budget": .02,
                      "max_backtracks": 8, "backtrack_factor": .5,
                      "min_improvement": 1e-6, "guard_tolerance": 0.0,
                      "degeneracy_rtol": 1e-7, "degeneracy_atol": 1e-12,
                      "kl_chunk_tokens": 32}
    if gains != expected_gains:
        raise ValueError("Use the fixed fit/guard/probe and learned-gain solver protocol")
    if config.get("data_limits") or config["train"].get("target_token_budget"):
        raise ValueError("This comparison uses all main-protocol tasks and one SFT epoch")
    if set(config["train"]) != set(expected["train"]):
        raise ValueError("Additional training interventions are not part of this fork")
    if set(config["generation"]) != set(expected["generation"]):
        raise ValueError("Additional generation interventions are not part of this fork")
    if set(config["calibration"]) != set(expected["calibration"]) | {"gain_learning"}:
        raise ValueError("Additional calibration interventions are not part of this fork")
    if config.get("diagnostics", {}) != {"evaluate_generation_policy": False}:
        raise ValueError("The fork evaluates native students with no extra diagnostics")
    evaluation = config.get("evaluation", {})
    if (evaluation.get("backend") not in {"local", "docker", "bwrap"}
            or evaluation.get("code_extraction") != "first_fence"
            or evaluation.get("ks") != [1, 4, 8, 16, 32, 64]
            or evaluation.get("correct_budgets") != [4, 8, 16, 32, 64]
            or evaluation.get("correct_budget") != 16):
        raise ValueError("Use the main native MBPP500 evaluation protocol")


def _data_files(config, data_root):
    files, ids = {}, set()
    if set(config.get("data", {})) != set(COUNTS):
        raise ValueError("Use exactly the four prepared MBPP data splits")
    for split, count in COUNTS.items():
        path = (_path(data_root) / f"{split}.jsonl" if data_root else
                _path(config["data"][split]))
        rows = _rows(path)
        task_ids = [row["task_id"] for row in rows]
        if len(rows) != count or len(set(task_ids)) != count or ids.intersection(task_ids):
            raise ValueError(f"Expected disjoint {split} split with {count} tasks")
        ids.update(task_ids)
        files[split] = {"path": str(path), "sha256": _sha(path),
                        "count": count, "task_ids": task_ids}
    return files


def prepare_plan(parent_checkpoint, output_root, *, parent_round=9,
                 protocol_path=DEFAULT_PROTOCOL, data_root=None, reuse=False, mechanism_seed=None):
    """Write only configs/receipts.  Experiment roots remain empty."""
    if type(parent_round) is not int or parent_round < 0:
        raise ValueError("parent_round must be a nonnegative integer")
    parent_path, root, protocol_path = map(_path, (parent_checkpoint, output_root, protocol_path))
    if parent_path == root or parent_path in root.parents or root in parent_path.parents:
        raise ValueError("The new study root and parent checkpoint must be separate")
    config = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    _validate_protocol(config)
    small = mechanism_seed is not None
    if small:
        if parent_round != 0 or mechanism_seed not in (43, 44, 45) or config["data_seed"] != 42:
            raise ValueError("Mechanism study requires fresh R0, split 42 and seed 43/44/45")
        config["seed"] = mechanism_seed
        config["generation"].update(eval_samples=32, max_new_tokens=512,
                                    max_prompt_tokens=1024, sequence_batch_size=64)
        config["train"]["max_length"] = 1536
        config["evaluation"].update(ks=[1,4,8,16,32], correct_budgets=[4,8,16,32],
                                    backend="bwrap", allow_unsafe_local=False)
    parent = _checkpoint(parent_path)
    model_config = _load(parent_path / "config.json")
    if any(model_config.get(k) != v for k, v in {
            "model_type": "qwen2", "hidden_size": (1536 if small else 3584), "num_hidden_layers": 28}.items()):
        raise ValueError("This protocol requires the selected Qwen2.5-Coder architecture (1.5B mechanism or original 7B)")
    if small and any(model_config.get(k) != v for k,v in
                     {"num_attention_heads":12, "num_key_value_heads":2}.items()):
        raise ValueError("Unexpected 1.5B attention layout")
    parent.update({"round": parent_round, "child_round": parent_round + 1,
                   "role": "user_supplied_native_checkpoint"})
    data = _data_files(config, data_root)
    config.update({"rounds": 1, "checkpoint_retention": "all", "data_limits": {},
                   "data": {key: row["path"] for key, row in data.items()}})
    config["model"].update({"name": str(parent_path), "revision": None})
    arms = {}
    for arm in (MECHANISM if small else ARMS):
        arm_config = copy.deepcopy(config)
        method = "plain" if arm in ("native", "temperature") else "spectral_learned"
        arm_config.update({"methods": [method], "output_dir": str(root / "arms" / arm)})
        if arm == "temperature":
            arm_config["generation"]["training_decoder_overrides"] = dict(temperature=1., top_p=.95, top_k=0)
        if arm in ("native", "temperature"):
            del arm_config["calibration"]["gain_learning"]
        else:
            arm_config["calibration"]["gain_learning"]["parameterization"] = (
                "spectral" if arm in ("vector", "random") else "per_module_scalar")
            if arm == "random":
                arm_config["calibration"]["gain_learning"].update(basis_mode="random", basis_seed=mechanism_seed)
            if arm in ("key", "value"):
                arm_config["calibration"]["scalar_projection"] = {"key":"k_proj","value":"v_proj"}[arm]
        arms[arm] = {"method": method, "config": arm_config,
                     "config_sha256": stable_hash(arm_config)}
    payload = {
        "protocol": PROTOCOL, "root": str(root), "parent": parent,
        "protocol_file": {"path": str(protocol_path), "sha256": _sha(protocol_path)},
        "source_files": _source_files(), "data": data, "arms": arms,
        "randomization": {"seed": int(config["seed"]), "data_seed": int(config["data_seed"]),
                          "pipeline_round": 1, "sft_seed": int(config["seed"]) + 1,
                          "generation": config["generation"],
                          "scheme": "existing_generation_per_batch_seed_no_method_component"},
        "scope": "One native-parent transition; no historical Plain arm or long-run scalar result",
        "cost_policy": "Reuse a verified completed common-base evaluation when available; each arm has its own SFT and native evaluation",
        "matched_kl": "Separate explicit matched-plan; the basic three arms share only the KL ceiling",
    }
    if small:
        payload["study"] = "qwen25-coder-1.5b-instruct-fresh-r0-c32-v1"
        payload["matched_kl"] = "Optional vector vs joint scalar only. Temperature is a fixed control."
    plan = {**payload, "plan_id": stable_hash(payload)}
    path = root / "fork_plan.json"
    if path.exists():
        if not reuse:
            raise FileExistsError("Fork plan exists; use --reuse-plan for the identical plan")
        if _load(path) != plan:
            raise ValueError("Fork identity changed; create a fresh study root")
        _validate_plan(root)
        return plan
    if root.exists() and any(root.iterdir()):
        raise ValueError("A fresh empty study root is required; historical outputs cannot be imported")
    root.mkdir(parents=True, exist_ok=True)
    for arm, spec in arms.items():
        _write_arm_files(root, plan, arm, spec)
    atomic_json(path, plan)
    return plan


def _binding(plan, arm, spec):
    return {"plan_id": plan["plan_id"], "arm": arm,
            "parent_fingerprint": plan["parent"]["fingerprint"],
            "config_sha256": spec["config_sha256"],
            "output_dir": spec["config"]["output_dir"]}


def _write_arm_files(root, plan, arm, spec):
    directory = root / "configs"
    directory.mkdir(exist_ok=True)
    (directory / f"{arm}.yaml").write_text(yaml.safe_dump(spec["config"], sort_keys=False), encoding="utf-8")
    atomic_json(root / "bindings" / f"{arm}.json", _binding(plan, arm, spec))


def _validate_arm_files(root, plan, arm, spec):
    saved = yaml.safe_load((root / "configs" / f"{arm}.yaml").read_text(encoding="utf-8"))
    if saved != spec["config"] or stable_hash(saved) != spec["config_sha256"]:
        raise ValueError(f"Bound configuration changed: {arm}")
    if _load(root / "bindings" / f"{arm}.json") != _binding(plan, arm, spec):
        raise ValueError(f"Fork binding changed: {arm}")


def _validate_plan(root):
    root = _path(root)
    plan = _load(root / "fork_plan.json")
    if (plan.get("protocol") != PROTOCOL or plan.get("root") != str(root)
            or plan.get("plan_id") != stable_hash({k: v for k, v in plan.items() if k != "plan_id"})):
        raise ValueError("Invalid common-parent fork plan")
    if _source_files() != plan["source_files"]:
        raise ValueError("Source changed; use the original checkout or a fresh fork plan")
    parent = _checkpoint(Path(plan["parent"]["path"]))
    if parent["fingerprint"] != plan["parent"]["fingerprint"]:
        raise ValueError("Native parent checkpoint changed")
    if _sha(plan["protocol_file"]["path"]) != plan["protocol_file"]["sha256"]:
        raise ValueError("Protocol file changed")
    for split, item in plan["data"].items():
        if _sha(item["path"]) != item["sha256"]:
            raise ValueError(f"Prepared data changed: {split}")
    for arm, spec in plan["arms"].items():
        _validate_arm_files(root, plan, arm, spec)
    return plan


def _sealed_files(directory, marker):
    data = _load(marker)
    if not isinstance(data.get("files"), dict) or not data["files"]:
        raise ValueError(f"Missing sealed output hashes: {marker}")
    for name, digest in data["files"].items():
        path = (directory / name).resolve()
        if directory.resolve() not in path.parents or not path.is_file() or _sha(path) != digest:
            raise ValueError(f"Sealed output changed: {marker}: {name}")
    return data


def _check_manifest(plan, spec):
    root = Path(spec["config"]["output_dir"])
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Unbound experiment directory: {root}")
        return None
    manifest = _load(manifest_path)
    expected_source = {Path(k).name: v for k, v in plan["source_files"].items()
                       if k.startswith("src/improving/")}
    if (manifest.get("config") != spec["config"]
            or manifest.get("local_base_fingerprint") != plan["parent"]["fingerprint"]
            or manifest.get("implementation_hashes") != expected_source
            or manifest.get("selected_task_ids") != {k: v["task_ids"] for k, v in plan["data"].items()}):
        raise ValueError(f"Pipeline manifest does not match this parent/arm: {root}")
    return manifest


def _seed_signature(path, plan, *, split, samples):
    rows = _rows(path)
    expected = {(task, sample) for task in plan["data"][split]["task_ids"] for sample in range(samples)}
    keys = [(r.get("task_id"), r.get("sample_id")) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"Incomplete common-parent sample population: {path}")
    if any(r.get("seed") != plan["randomization"]["seed"] or r.get("round") != 1
           or type(r.get("batch_seed")) is not int or not r.get("prompt_sha256") for r in rows):
        raise ValueError(f"Missing or inconsistent actual generation seeds: {path}")
    return stable_hash(sorted([r["task_id"], r["sample_id"], r["seed"], r["round"],
                               r["batch_seed"], r["prompt_sha256"]] for r in rows))


def _calibration_record(plan, spec):
    directory = Path(spec["config"]["output_dir"]) / spec["method"] / "round_1"
    names = ("gain_probe.jsonl", "gain_inputs.json", "learned_gains.json", "gain_provenance.json")
    if not all((directory / name).is_file() for name in names):
        return None
    audit, provenance = (_load(directory / name) for name in names[2:])
    probe_sha = _sha(directory / "gain_probe.jsonl")
    inputs_sha = stable_hash(_load(directory / "gain_inputs.json"))
    base = _load(Path(spec["config"]["output_dir"]) / "base/complete.json")
    if (provenance.get("model_identity") != base["model_identity"]
            or provenance.get("seed") != plan["randomization"]["seed"]
            or provenance.get("round") != 1
            or provenance.get("native_probe_sha256") != probe_sha
            or provenance.get("encoded_inputs_sha256") != inputs_sha
            or provenance.get("fit_task_ids") != plan["data"]["calibration"]["task_ids"][:40]
            or provenance.get("guard_task_ids") != plan["data"]["calibration"]["task_ids"][40:50]
            or provenance.get("probe_task_ids") != plan["data"]["train"]["task_ids"][:8]):
        raise ValueError("Learned calibration inputs do not match their native parent and fixed split")
    for key, digest in (("operators_file", provenance.get("operators_file_sha256")),):
        filename = provenance.get(key)
        if (not filename or Path(filename).name != filename or not digest
                or _sha(directory / filename) != digest):
            raise ValueError("Learned operator artifact hash mismatch")
    if provenance.get("selected_identity") != audit.get("selected_identity"):
        raise ValueError("Learned selected-identity receipts disagree")
    wanted = spec["config"]["calibration"]["gain_learning"]["parameterization"]
    if provenance.get("core_settings", {}).get("parameterization", "spectral") != wanted:
        raise ValueError("Learned parameterization does not match its bound arm")
    fingerprints = provenance.get("operator_sha256")
    if plan.get("study"):
        cal = spec["config"]["calibration"]
        projections = [cal["scalar_projection"]] if "scalar_projection" in cal else ["k_proj","v_proj"]
        targets = {f"model.layers.{i}.self_attn.{p}" for i in (14,27) for p in projections}
        if set(fingerprints or {}) != targets:
            raise ValueError("Unexpected deployed K/V targets")
        for key in ("basis_mode","basis_seed"):
            if key in cal["gain_learning"] and provenance["core_settings"].get(key) != cal["gain_learning"][key]:
                raise ValueError("Unexpected gain basis")
    if (not isinstance(fingerprints, dict) or not fingerprints
            or any(not isinstance(value, str) or len(value) != 64 for value in fingerprints.values())):
        raise ValueError("Learned operator value fingerprints are missing")
    return {"model_identity": base["model_identity"], "probe_sha256": probe_sha,
            "inputs_sha256": inputs_sha, "audit_sha256": _sha(directory / "learned_gains.json"),
            "provenance_sha256": _sha(directory / "gain_provenance.json"),
            "operator_sha256": fingerprints,
            "selected_identity": audit.get("selected_identity"), "selected": audit.get("selected"),
            "kl_matching": audit.get("kl_matching")}


def _arm_status(plan, arm, spec):
    manifest = _check_manifest(plan, spec)
    result = {"arm": arm, "status": "planned", "parent_round": plan["parent"]["round"],
              "child_round": plan["parent"]["child_round"], "pipeline_round": 1,
              "output_dir": spec["config"]["output_dir"]}
    if manifest is None:
        return result
    root = Path(spec["config"]["output_dir"])
    result["status"] = "started"
    if (root / "base/complete.json").exists():
        base = _sealed_files(root / "base", root / "base/complete.json")
        result["base_model_identity"] = base["model_identity"]
    directory = root / spec["method"] / "round_1"
    if (directory / "train.jsonl").is_file():
        result["training_rng_sha256"] = _seed_signature(directory / "train.jsonl", plan, split="train", samples=16)
    if (directory / "evaluation.jsonl").is_file():
        result["evaluation_rng_sha256"] = _seed_signature(directory / "evaluation.jsonl", plan, split="eval", samples=spec["config"]["generation"]["eval_samples"])
    if spec["method"] != "plain":
        result["calibration"] = _calibration_record(plan, spec)
        if result["calibration"]:
            result["status"] = "calibrated"
    marker = directory / "complete.json"
    if marker.exists():
        complete = _sealed_files(directory, marker)
        required = {"train.jsonl", "training_stats.json", "evaluation.jsonl",
                    "evaluation.metrics.json", "evaluation.verified.jsonl"}
        if not required.issubset(complete["files"]) or complete.get("status") != "completed":
            raise ValueError(f"Incomplete round receipt: {marker}")
        if "base_model_identity" not in result or (spec["method"] != "plain" and not result.get("calibration")):
            raise ValueError(f"Completed round lacks its parent/calibration receipts: {marker}")
        if arm == "matched" and not (result["calibration"].get("kl_matching") or {}).get("matched"):
            raise ValueError("A matched-KL round must have a successful actual matching receipt")
        result.update({"status": "completed", "complete_sha256": _sha(marker),
                       "native_student_identity": complete["model_identity"]})
    return result


def study_status(output_root):
    """Read and verify actual receipts; no model import, loading or scoring."""
    root = _path(output_root)
    plan = _validate_plan(root)
    arms = {name: _arm_status(plan, name, spec) for name, spec in plan["arms"].items()}
    matched_status = None
    if (root / "matched_plan.json").exists():
        matched = _validate_matched_plan(root, plan)
        matched_status = _arm_status(plan, "matched", matched["arm"])
    comparable = list(arms.values()) + ([matched_status] if matched_status else [])
    for key in ("base_model_identity", "training_rng_sha256", "evaluation_rng_sha256"):
        values = {row[key] for row in comparable if key in row}
        if len(values) > 1:
            raise ValueError(f"Common-parent arms disagree on {key}")
    calibrated = [row["calibration"] for row in comparable if row.get("calibration")]
    for key in ("model_identity", "probe_sha256", "inputs_sha256"):
        if len({row[key] for row in calibrated}) > 1:
            raise ValueError(f"Vector/scalar calibration prefixes disagree on {key}")
    result = {"protocol": PROTOCOL, "plan_id": plan["plan_id"], "arms": arms,
              "all_completed": all(row["status"] == "completed" for row in arms.values()),
              "scientific_result": "available" if all(row["status"] == "completed" for row in arms.values()) else "pending"}
    if matched_status:
        result["matched"] = matched_status
    return result


@contextmanager
def _run_lock(root):
    """One foreground writer; process exit releases the OS lock, including crashes."""
    import fcntl
    path = root / "execution.lock"
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This fork already has an active foreground execution") from exc
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(str(os.getpid()))
            stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def execute_arms(output_root, *, arm=None, all_arms=False, execute=False,
                 resume=False, pipeline_runner=None):
    """Run exactly one selected arm, or the explicit finite native/vector/scalar list."""
    if not execute:
        raise ValueError("Model execution requires the explicit --execute flag")
    if (arm is None) == (not all_arms) or (arm is not None and arm not in MECHANISM + ("matched",)):
        raise ValueError("Select exactly one --arm or --all (all planned arms)")
    root = _path(output_root)
    plan = _validate_plan(root)
    chosen = ((MECHANISM if plan.get("study") else ARMS) if all_arms else (arm,))
    if any(x != "matched" and x not in plan["arms"] for x in chosen):
        raise ValueError("Arm is not included in this study")
    with _run_lock(root):
        for name in chosen:
            before = study_status(root)
            spec = (plan["arms"][name] if name != "matched" else
                    _validate_matched_plan(root, plan)["arm"])
            existing = (before["arms"][name] if name != "matched" else before["matched"])
            if existing["status"] == "completed":
                if not resume:
                    raise FileExistsError(f"{name} already completed; use --resume to verify and reuse")
                continue
            arm_root = Path(spec["config"]["output_dir"])
            if (arm_root / "manifest.json").exists() and not resume:
                raise FileExistsError(f"{name} has a partial run; use --resume at its pinned source")
            donors = [row["output_dir"] for other, row in before["arms"].items()
                      if other != name and "base_model_identity" in row]
            if pipeline_runner is None:
                from .pipeline import run_experiment
                runner = run_experiment
            else:
                runner = pipeline_runner
            runner(copy.deepcopy(spec["config"]), resume=resume,
                   base_source=donors[0] if donors else None)
            after = study_status(root)
            current = after["arms"][name] if name != "matched" else after["matched"]
            if current["status"] != "completed":
                raise RuntimeError(f"Pipeline returned without a sealed completed {name} round")
            atomic_json(root / "fork_status.json", after)
    return study_status(root)


def prepare_matched_plan(output_root, *, min_target_kl=1e-4):
    """Create an unexecuted fourth arm after both real calibrations are available."""
    if not math.isfinite(min_target_kl) or min_target_kl <= 0:
        raise ValueError("A positive numerical-precision threshold is required")
    root = _path(output_root)
    plan = _validate_plan(root)
    status = study_status(root)
    records = {arm: status["arms"][arm].get("calibration") for arm in ("vector", "scalar")}
    if any(not record for record in records.values()):
        raise ValueError("Both vector and direct-scalar calibration receipts are required")
    if any(record["selected_identity"] is not False for record in records.values()):
        raise ValueError("Identity fallback cannot define a nontrivial matched-KL comparison")
    # The native solver records full KL diagnostics; the target is its token mean.
    kls = {}
    for arm, record in records.items():
        kl_record = (record.get("selected") or {}).get("probe_kl")
        kls[arm] = kl_record.get("mean") if isinstance(kl_record, dict) else None
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= min_target_kl
           for value in kls.values()):
        raise ValueError("Actual selected KL is missing or too close to numerical precision")
    high, low = max(kls, key=kls.get), min(kls, key=kls.get)
    if high == low or math.isclose(kls[high], kls[low], rel_tol=0.02, abs_tol=1e-5):
        raise ValueError("Observed KLs already agree within tolerance; no fourth arm is needed")
    spec = copy.deepcopy(plan["arms"][high])
    spec["config"]["output_dir"] = str(root / "arms" / "matched")
    spec["config"]["calibration"]["kl_matching"] = {
        "target_kl": kls[low], "absolute_tolerance": 1e-5, "relative_tolerance": .02,
        "grid_points": 9, "max_refinements": 12,
        "expected_source_operator_sha256": records[high]["operator_sha256"],
        "expected_source_selected_kl": kls[high]}
    spec["config_sha256"] = stable_hash(spec["config"])
    payload = {"parent_plan_id": plan["plan_id"], "larger_kl_arm": high, "unchanged_arm": low,
               "target_kl": kls[low], "source_calibrations": records,
               "matching_policy": "interpolate_high_KL_operator_toward_identity_then_recheck_fit_guard_folded_KL",
               "arm": spec, "status": "generated_unexecuted"}
    matched = {**payload, "matched_plan_id": stable_hash(payload)}
    destination = root / "matched_plan.json"
    if destination.exists():
        if _load(destination) != matched:
            raise ValueError("Matched comparison already bound to different calibrations")
        _validate_matched_plan(root, plan)
        return matched
    if Path(spec["config"]["output_dir"]).exists():
        raise ValueError("Matched arm requires a new output root")
    _write_arm_files(root, plan, "matched", spec)
    atomic_json(destination, matched)
    return matched


def _validate_matched_plan(root, plan):
    matched = _load(root / "matched_plan.json")
    if (matched.get("parent_plan_id") != plan["plan_id"] or matched.get("matched_plan_id") !=
            stable_hash({k: v for k, v in matched.items() if k != "matched_plan_id"})):
        raise ValueError("Matched plan identity changed")
    for arm, saved in matched["source_calibrations"].items():
        if _calibration_record(plan, plan["arms"][arm]) != saved:
            raise ValueError("A source calibration changed after the matched plan was bound")
    _validate_arm_files(root, plan, "matched", matched["arm"])
    return matched


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan", help="CPU-only: pin inputs and write one-round configs")
    prepare.add_argument("--parent-checkpoint", required=True)
    prepare.add_argument("--parent-round", type=int, required=True,
                         help="Actual saved native parent round; e.g. 10 for a new R10-to-R11 fork")
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    prepare.add_argument("--data-root")
    prepare.add_argument("--mechanism-seed", type=int, choices=(43,44,45),
                         help="Fresh 1.5B R0, seven arms, C32. Omit for original 7B protocol.")
    prepare.add_argument("--reuse-plan", action="store_true")
    status = commands.add_parser("status", help="CPU-only: check saved receipts, RNG and calibration inputs")
    status.add_argument("--output-root", required=True)
    matched = commands.add_parser("matched-plan", help="CPU-only: prepare a separate measured-KL control")
    matched.add_argument("--output-root", required=True)
    run = commands.add_parser("run", help="Explicit model execution through the existing pipeline")
    run.add_argument("--output-root", required=True)
    select = run.add_mutually_exclusive_group(required=True)
    select.add_argument("--arm", choices=MECHANISM + ("matched",))
    select.add_argument("--all", dest="all_arms", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "plan":
        result = prepare_plan(args.parent_checkpoint, args.output_root, parent_round=args.parent_round,
                              protocol_path=args.protocol, data_root=args.data_root, reuse=args.reuse_plan, mechanism_seed=args.mechanism_seed)
    elif args.command == "status":
        result = study_status(args.output_root)
    elif args.command == "matched-plan":
        result = prepare_matched_plan(args.output_root)
    else:
        result = execute_arms(args.output_root, arm=args.arm, all_arms=args.all_arms,
                              execute=args.execute, resume=args.resume)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, allow_nan=False)
    print()
    return 0
