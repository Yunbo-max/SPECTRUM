"""CPU-only diagnostics and program-audit preparation from existing KV-RSD logs.

This module reads recorded measurements. It never loads a model, executes a
generated program, changes correctness labels, or assigns semantic categories.
The two roles ``plain`` and ``learned`` identify input slots; display labels may
name any compatible baseline and comparison methods.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from . import metrics
from .data import read_jsonl, write_jsonl


METRIC_FIELDS = {
    "AST": "implementation_proxy",
    "CFG": "control_flow_proxy",
    "Exact": "exact_program",
}
CELLS = ("1_0", "0_1", "1_1", "1_R", "R_1", "R_0", "0_R", "R_R")
COMPONENTS = ("total_class_gap", "exclusive_singleton_gap", "exclusive_repeated_gap",
              "shared_singleton_repeated_imbalance", "all_singleton_count_gap")
CALIBRATION_STAGES = ("calibration", "gain_probe", "gain_learning")
_ROUND = re.compile(r"round_(\d+)$")


def _reject_constant(value: str):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def source_receipt(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path: Path, rows: Sequence[Mapping[str, Any]], *, fields: Sequence[str] = ()) -> None:
    columns = list(fields) or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(value, ensure_ascii=False, allow_nan=False)
                                   if isinstance(value, (dict, list, tuple)) else value)
                             for key, value in row.items()})


def fresh_output_directory(path: str | Path) -> Path:
    """Accept an empty destination, never overwrite an earlier audit snapshot."""
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _nonnegative_integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def gain_statistics(values: Any) -> dict[str, Any] | None:
    """Dimension-weighted spectrum statistics, without substituting candidates."""
    if not isinstance(values, list) or not values or any(_number(x) is None for x in values):
        return None
    gains = np.asarray(values, dtype=float)
    q = np.quantile(gains, [0.05, 0.25, 0.5, 0.75, 0.95])
    delta = gains - 1
    return {"dimensions": len(gains), "mean": float(gains.mean()), "min": float(gains.min()),
            "max": float(gains.max()), "q05": float(q[0]), "q25": float(q[1]),
            "median": float(q[2]), "q75": float(q[3]), "q95": float(q[4]),
            "std": float(gains.std()), "identity_mean_abs": float(np.abs(delta).mean()),
            "identity_rms": float(np.sqrt(np.mean(delta ** 2))),
            "identity_max_abs": float(np.max(np.abs(delta))),
            "identity_frobenius": float(np.linalg.norm(delta)),
            "exact_identity_dimensions": int(np.count_nonzero(gains == 1))}


def _endpoint(value: Any) -> dict[str, Any]:
    value = value if isinstance(value, Mapping) else {}
    kl = value.get("probe_kl")
    kl = kl if isinstance(kl, Mapping) else {}
    return {"fit_nll": _number(value.get("fit_nll")),
            "guard_nll": _number(value.get("guard_nll")),
            "probe_kl_mean": _number(kl.get("mean")),
            "probe_kl_tokens": kl.get("tokens") if type(kl.get("tokens")) is int else None}


def _difference(after: float | None, before: float | None) -> float | None:
    return after - before if after is not None and before is not None else None


def summarize_learned_operator(audit: Mapping[str, Any]) -> dict[str, Any]:
    """Keep deployed, wrapper and folded-candidate quantities in distinct fields."""
    identity = audit.get("selected_identity")
    identity = identity if type(identity) is bool else None
    native, selected = _endpoint(audit.get("native")), _endpoint(audit.get("selected"))
    modules = audit.get("modules")
    modules = modules if isinstance(modules, Mapping) else {}
    module_rows, selected_vectors, missing_selected = [], [], []
    within_ss = 0.0
    for name, info in sorted(modules.items()):
        info = info if isinstance(info, Mapping) else {}
        selected_stats = gain_statistics(info.get("selected_gains"))
        candidate_stats = gain_statistics(info.get("candidate_gains"))
        if selected_stats is None or (info.get("dimension") is not None
                                      and info["dimension"] != selected_stats["dimensions"]):
            missing_selected.append(name)
            selected_stats = None
        else:
            vector = np.asarray(info["selected_gains"], dtype=float)
            selected_vectors.extend(vector.tolist())
            within_ss += float(np.sum((vector - vector.mean()) ** 2))
        module_rows.append({"module": name, "selected": selected_stats, "candidate": candidate_stats,
                            "selected_scalar": _number(info.get("selected_scalar")),
                            "candidate_scalar": _number(info.get("candidate_scalar")),
                            "dimension": info.get("dimension"), "gain_parameters": info.get("gain_parameters")})
    complete = bool(modules) and not missing_selected
    gains = gain_statistics(selected_vectors) if complete else None
    history = audit.get("history")
    history = history if isinstance(history, list) else None
    unmatched = audit.get("unmatched")
    unmatched = unmatched if isinstance(unmatched, Mapping) else {}
    issues = []
    if identity is None:
        issues.append("missing_or_invalid_selected_identity")
    if not complete:
        issues.append("missing_or_invalid_selected_gains")
    if any(selected[key] is None for key in ("fit_nll", "guard_nll", "probe_kl_mean")):
        issues.append("missing_selected_endpoint_measurements")
    if identity is True and gains is not None and gains["identity_max_abs"] != 0:
        issues.append("selected_identity_disagrees_with_selected_gains")
    return {"status": "complete" if not issues else "partial", "issues": issues,
            "selected_identity": identity,
            "nonidentity_accepted": None if identity is None else not identity,
            "fallback_reason": audit.get("fallback_reason"), "stop_reason": audit.get("stop_reason"),
            "parameterization": audit.get("parameterization"), "geometry_kind": audit.get("geometry_kind"),
            "kl_matching": audit.get("kl_matching"),
            "settings": audit.get("settings"), "native": native, "selected": selected,
            "selected_fit_nll_change": _difference(selected["fit_nll"], native["fit_nll"]),
            "selected_guard_nll_change": _difference(selected["guard_nll"], native["guard_nll"]),
            "selected_gain_summary": gains,
            "selected_within_module_anisotropy_rms": math.sqrt(within_ss / len(selected_vectors)) if complete else None,
            "missing_selected_modules": missing_selected, "modules": module_rows,
            "candidate_diagnostics": {"wrapper": _endpoint(audit.get("wrapper")),
                                      "folded_candidate": _endpoint(audit.get("folded_candidate")),
                                      "unmatched_selected": _endpoint(unmatched.get("selected")),
                                      "accepted_fit_steps": audit.get("accepted_steps"),
                                      "backtracking_history_entries": None if history is None else len(history)},
            "definitions": {"selected": "Only recorded selected fields describe deployment.",
                            "anisotropy": "RMS gain deviation from each module's own mean, pooled by dimension.",
                            "identity_frobenius": "Euclidean norm of gains minus one; operator Frobenius distance for an orthonormal basis.",
                            "selected_gain_std": "Pooled gain std also includes differences between module means."}}


def summarize_resource_stage(value: Mapping[str, Any]) -> dict[str, Any]:
    """Outer elapsed_seconds already includes attempts in pipeline.record_stage."""
    elapsed = _number(value.get("elapsed_seconds"))
    elapsed = elapsed if elapsed is not None and elapsed >= 0 else None
    attempts = value.get("attempts")
    attempts = attempts if isinstance(attempts, list) else None
    durations = [(_number(a.get("elapsed_seconds")) if isinstance(a, Mapping) else None)
                 for a in attempts] if attempts is not None else []
    valid = attempts is not None and all(d is not None and d >= 0 for d in durations)
    total = sum(durations) if valid else None
    consistent = None if elapsed is None or total is None else math.isclose(elapsed, total, rel_tol=1e-7, abs_tol=1e-6)
    return {"stage": value.get("stage"), "status": value.get("status"),
            "elapsed_seconds": elapsed, "attempt_count": None if attempts is None else len(attempts),
            "attempt_elapsed_sum": total, "outer_matches_attempt_sum": consistent,
            "last_attempt_seconds": durations[-1] if durations else None,
            "failed_attempt_count": None if attempts is None else sum(
                isinstance(a, Mapping) and a.get("status") == "failed" for a in attempts),
            "timing_status": "missing" if elapsed is None else "inconsistent" if consistent is False else "recorded",
            "timing_source": "outer_elapsed_seconds_only_includes_recorded_attempts",
            "fresh_fit_in_current_invocation": None}


def audit_run_operators(run_dir: str | Path, *, rounds: Sequence[int] | None = None) -> dict[str, Any]:
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if rounds is not None:
        rounds = sorted({_nonnegative_integer(r, "round") for r in rounds})
        if not rounds:
            raise ValueError("rounds must not be empty")
    found = ([root] if _ROUND.fullmatch(root.name) else []) + [
        p for p in root.rglob("round_*") if p.is_dir() and not p.is_symlink()
        and _ROUND.fullmatch(p.name) and "model" not in p.relative_to(root).parts]
    parents: dict[Path, set[int]] = defaultdict(set)
    for path in found:
        parents[path.parent].add(int(_ROUND.fullmatch(path.name).group(1)))
    if not parents and rounds is not None:
        parents[root] = set()
    rows = []
    for parent, seen in sorted(parents.items()):
        requested = rounds if rounds is not None else range(min(seen), max(seen) + 1)
        for index in requested:
            directory = parent / f"round_{index}"
            path = directory / "learned_gains.json"
            row = {"lineage": str(parent), "round": index, "directory": str(directory),
                   "learned_gains_path": str(path), "status": "missing", "source": None,
                   "operator": None, "resources": []}
            if path.is_file():
                row["source"] = source_receipt(path)
                try:
                    row["operator"] = summarize_learned_operator(load_json(path))
                    row["status"] = row["operator"]["status"]
                except (ValueError, TypeError, KeyError) as error:
                    row.update(status="invalid", error=str(error))
            resource_paths = {p.stem.removesuffix(".resources"): p for p in directory.glob("*.resources.json")}
            calibration_stages = list(CALIBRATION_STAGES)
            if "gain_kl_matching" in resource_paths or (row.get("operator") or {}).get("kl_matching") is not None:
                calibration_stages.append("gain_kl_matching")
            for stage in sorted(set(resource_paths) | set(calibration_stages)):
                receipt = resource_paths.get(stage)
                item = {"stage": stage, "status": "missing", "elapsed_seconds": None, "source": None}
                if receipt is not None:
                    item["source"] = source_receipt(receipt)
                    try:
                        item.update(summarize_resource_stage(load_json(receipt)))
                        if item["stage"] != stage:
                            item.update(status="invalid", timing_status="stage_filename_mismatch")
                    except (ValueError, TypeError) as error:
                        item.update(status="invalid", error=str(error))
                row["resources"].append(item)
            by_stage = {r["stage"]: r for r in row["resources"]}
            calibration = [by_stage.get(s, {}) for s in calibration_stages]
            row["calibration_stages"] = calibration_stages
            row["calibration_total_seconds"] = (sum(r["elapsed_seconds"] for r in calibration)
                if all(r.get("elapsed_seconds") is not None and r.get("timing_status") == "recorded" for r in calibration) else None)
            rows.append(row)
    acceptance = {}
    for lineage in sorted({r["lineage"] for r in rows}):
        lineage_rows = [r for r in rows if r["lineage"] == lineage]
        flags = [(r.get("operator") or {}).get("selected_identity") for r in lineage_rows]
        known = [flag for flag in flags if flag is not None]
        acceptance[lineage] = {"round_rows": len(flags), "recorded_selection_flags": len(known),
            "nonidentity_selected": known.count(False), "identity_selected": known.count(True),
            "selection_unavailable": len(flags) - len(known),
            "nonidentity_fraction_among_recorded_flags": known.count(False) / len(known) if known else None}
    return {"schema_version": 1, "run_dir": str(root), "requested_rounds": rounds,
            "status": "observed" if rows else "no_round_directories_found", "rounds": rows,
            "acceptance_by_lineage": acceptance,
            "scope": "Existing receipts; no fresh run, fit, model load or scientific reevaluation.",
            "missing_policy": "Missing measurements remain null; candidate and native fields never substitute for selected fields.",
            "timing_policy": "Each stage uses its outer elapsed once. Attempts are consistency diagnostics. Cached receipt reads are not timed as fresh fits."}


def write_operator_audit(report: Mapping[str, Any], output_dir: str | Path) -> None:
    output = fresh_output_directory(output_dir)
    _json(output / "operator_audit.json", report)
    rows, module_rows, resource_rows = [], [], []
    for item in report["rounds"]:
        op = item.get("operator") or {}
        row = {k: item.get(k) for k in ("lineage", "round", "status", "learned_gains_path", "calibration_total_seconds")}
        row.update({k: op.get(k) for k in ("selected_identity", "nonidentity_accepted", "fallback_reason",
                                          "selected_fit_nll_change", "selected_guard_nll_change",
                                          "selected_within_module_anisotropy_rms", "issues")})
        for prefix in ("native", "selected"):
            row.update({f"{prefix}_{k}": v for k, v in (op.get(prefix) or {}).items()})
        row.update({f"selected_gain_{k}": v for k, v in (op.get("selected_gain_summary") or {}).items()})
        rows.append(row)
        for module in op.get("modules", []):
            flat = {"lineage": item["lineage"], "round": item["round"], "module": module["module"]}
            for state in ("selected", "candidate"):
                flat.update({f"{state}_{k}": v for k, v in (module[state] or {}).items()})
            module_rows.append(flat)
        for resource in item["resources"]:
            resource_rows.append({"lineage": item["lineage"], "round": item["round"], **resource})
    _csv(output / "operator_rounds.csv", rows)
    _csv(output / "operator_modules.csv", module_rows)
    _csv(output / "operator_resources.csv", resource_rows)


def validate_metric_pair(plain: Mapping[str, Any], learned: Mapping[str, Any],
                         metric_names: Sequence[str] = ("AST", "CFG", "Exact")) -> list[str]:
    """Require matching task pools, fingerprints and declared evaluation identity."""
    if not metric_names or any(name not in METRIC_FIELDS for name in metric_names):
        raise ValueError(f"metric_names must be nonempty members of {tuple(METRIC_FIELDS)}")
    pp, lp = plain.get("protocol"), learned.get("protocol")
    if not isinstance(pp, Mapping) or not isinstance(lp, Mapping):
        raise ValueError("Both metrics require a protocol object")
    for field in ("proxy_version", "metric_versions", "sampling", "expected_samples", "evaluation",
                  "evaluation_provenance_status", "evaluation_task_harnesses"):
        if pp.get(field) != lp.get(field):
            raise ValueError(f"Metric protocol mismatch: {field}")
    versions = pp.get("metric_versions", {})
    if not isinstance(versions, Mapping):
        raise ValueError("protocol.metric_versions must be a mapping")
    for name in metric_names:
        if not isinstance(versions.get(METRIC_FIELDS[name]), str):
            raise ValueError(f"Missing fingerprint version for {name}")
    pt, lt = plain.get("per_task"), learned.get("per_task")
    if not isinstance(pt, Mapping) or not isinstance(lt, Mapping) or not pt or set(pt) != set(lt):
        raise ValueError("Metric files must contain the same nonempty task universe")
    tasks = sorted(pt)
    for task in tasks:
        if not isinstance(task, str) or not task:
            raise ValueError("Task IDs must be nonempty strings")
        if pt[task].get("sample_count") != lt[task].get("sample_count"):
            raise ValueError(f"Candidate sample-count mismatch for {task}")
        for side in (pt[task], lt[task]):
            n = _nonnegative_integer(side.get("sample_count"), "sample_count")
            c = _nonnegative_integer(side.get("correct_count"), "correct_count")
            if c > n:
                raise ValueError(f"Correct count exceeds sample count: {task}")
            expected = pp.get("expected_samples")
            if isinstance(expected, Mapping) and (set(expected) != set(tasks) or expected.get(task) != n):
                raise ValueError("Expected-samples mapping disagrees with task pools")
            if type(expected) is int and expected != n:
                raise ValueError("Expected sample count disagrees with task pools")
            for name in metric_names:
                node = side.get(METRIC_FIELDS[name])
                if not isinstance(node, Mapping) or node.get("status") not in {"complete", "no_correct"}:
                    raise ValueError(f"Incomplete {name} class labels for {task}")
                counts = node.get("counts")
                if not isinstance(counts, Mapping) or any(
                    not isinstance(h, str) or re.fullmatch(r"[0-9a-f]{64}", h) is None
                    or type(v) is not int or v <= 0 or v > n for h, v in counts.items()
                ) or sum(counts.values()) != c:
                    raise ValueError(f"Invalid or incomplete {name} counts for {task}")
    return tasks


def _bin(frequency: int) -> str:
    return "0" if frequency == 0 else "1" if frequency == 1 else "R"


def budget_identity_decomposition(plain: Mapping[str, Any], learned: Mapping[str, Any], *,
                                  metric_names: Sequence[str] = ("AST", "CFG", "Exact")) -> dict[str, Any]:
    """Exact finite-pool decomposition at budgets recorded by both inputs.

    The support partition is fixed by the full observed pools. At smaller k,
    shared classes can contribute through frequency differences. At k=n their
    contribution is zero. Wrong outputs remain in each task's sample budget.
    """
    tasks = validate_metric_pair(plain, learned, metric_names)
    budgets = []
    for source in (plain, learned):
        values = source["protocol"].get("ks", [])
        if not isinstance(values, list) or any(type(k) is not int or k < 0 for k in values):
            raise ValueError("protocol.ks must contain nonnegative integer budgets")
        budgets.append(set(values))
    ks = sorted(budgets[0] & budgets[1])
    rows, summaries = [], []
    fields = ("exclusive_singleton_delta", "exclusive_repeated_delta", "shared_frequency_delta", "total_coverage_delta")
    for name in metric_names:
        field = METRIC_FIELDS[name]
        for k in ks:
            available = []
            for task in tasks:
                pt, lt = plain["per_task"][task], learned["per_task"][task]
                n = pt["sample_count"]
                row = {"metric": name, "k": k, "task_id": task, "sample_count": n,
                       "status": "available" if k <= n else "budget_exceeds_task_pool"}
                if k > n:
                    row.update({key: None for key in fields})
                else:
                    pc, lc = pt[field]["counts"], lt[field]["counts"]
                    singleton, repeated, shared = [], [], []
                    for fingerprint in sorted(set(pc) | set(lc)):
                        fp, fl = pc.get(fingerprint, 0), lc.get(fingerprint, 0)
                        probability_delta = metrics.pass_at_k(n, fl, k) - metrics.pass_at_k(n, fp, k)
                        if fp and fl:
                            shared.append(probability_delta)
                        elif max(fp, fl) == 1:
                            singleton.append(probability_delta)
                        else:
                            repeated.append(probability_delta)
                    pieces = [math.fsum(singleton), math.fsum(repeated), math.fsum(shared)]
                    direct = metrics.coverage_at_k(lc, n, k) - metrics.coverage_at_k(pc, n, k)
                    if not math.isclose(math.fsum(pieces), direct, rel_tol=1e-10, abs_tol=1e-10):
                        raise AssertionError("Finite-budget support decomposition failed")
                    row.update(dict(zip(fields, [*pieces, direct])))
                    available.append(row)
                rows.append(row)
            summaries.append({"metric": name, "k": k, "task_count": len(tasks),
                "eligible_tasks": len(available), "unavailable_tasks": len(tasks) - len(available),
                **{f"mean_{key}": (math.fsum(r[key] for r in available) / len(tasks)
                                   if len(available) == len(tasks) else None) for key in fields},
                **{f"eligible_mean_{key}": (math.fsum(r[key] for r in available) / len(available)
                                            if available else None) for key in fields}})
    return {"ks": ks, "status": "available" if ks else "no_shared_recorded_budgets", "summary_rows": summaries,
            "task_rows": rows, "partition": "Full observed support: exclusive singleton, exclusive repeated, shared classes",
            "sampling": "Without replacement from all outputs; each task's recorded sample_count is its denominator",
            "missing_policy": "An all-task mean is null if any task lacks the requested budget; eligible means are labeled separately."}


def metrics_pair_census(plain: Mapping[str, Any], learned: Mapping[str, Any], *,
                        metric_names: Sequence[str] = ("AST", "CFG", "Exact"),
                        bootstrap_samples: int = 10000, seed: int = 20261212) -> dict[str, Any]:
    tasks = validate_metric_pair(plain, learned, metric_names)
    _nonnegative_integer(bootstrap_samples, "bootstrap_samples")
    _nonnegative_integer(seed, "seed")
    task_rows, cell_rows, class_rows, summaries, arrays = [], [], [], {}, {}
    for metric in metric_names:
        total, matrix = Counter({cell: 0 for cell in CELLS}), []
        for task in tasks:
            pt, lt = plain["per_task"][task], learned["per_task"][task]
            pc, lc = pt[METRIC_FIELDS[metric]]["counts"], lt[METRIC_FIELDS[metric]]["counts"]
            cells = Counter({cell: 0 for cell in CELLS})
            for fingerprint in sorted(pc.keys() | lc.keys()):
                fp, fl = pc.get(fingerprint, 0), lc.get(fingerprint, 0)
                cell = f"{_bin(fl)}_{_bin(fp)}"
                cells[cell] += 1
                class_rows.append({"metric": metric, "task_id": task, "class_hash": fingerprint,
                                   "plain_frequency": fp, "learned_frequency": fl, "cell": cell})
            exclusive_singleton = cells["1_0"] - cells["0_1"]
            exclusive_repeated = cells["R_0"] - cells["0_R"]
            imbalance = cells["1_R"] - cells["R_1"]
            values = [len(lc) - len(pc), exclusive_singleton, exclusive_repeated,
                      imbalance, exclusive_singleton + imbalance]
            if values[0] != exclusive_singleton + exclusive_repeated:
                raise AssertionError("Class-set decomposition failed")
            total.update(cells)
            matrix.append(values)
            task_rows.append({"metric": metric, "task_id": task, "sample_count": pt["sample_count"],
                              "plain_correct": pt["correct_count"], "learned_correct": lt["correct_count"],
                              "plain_classes": len(pc), "learned_classes": len(lc),
                              **dict(zip(COMPONENTS, values)), **dict(cells)})
        for cell in CELLS:
            fl, fp = cell.split("_")
            cell_rows.append({"metric": metric, "learned_frequency_bin": fl, "plain_frequency_bin": fp,
                              "class_count": total[cell], "classes_per_task": total[cell] / len(tasks)})
        array = np.asarray(matrix, dtype=float)
        arrays[metric] = array
        summaries[metric] = {"eight_cells": dict(total), "task_count": len(tasks),
                             "totals": dict(zip(COMPONENTS, array.sum(axis=0).astype(int).tolist())),
                             "mean_per_task": dict(zip(COMPONENTS, array.mean(axis=0).tolist()))}
    bootstrap = {"unit": "paired tasks including zero contributions", "task_count": len(tasks),
                 "samples": bootstrap_samples, "seed": seed, "interval": "pointwise percentile 95%",
                 "conditioning": "Existing candidate pools and recorded correctness/structure labels",
                 "includes_training_seed_or_semantic_uncertainty": False, "results": {}}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[np.ndarray]] = {name: [] for name in metric_names}
    for start in range(0, bootstrap_samples, 250):
        indices = rng.integers(0, len(tasks), size=(min(250, bootstrap_samples - start), len(tasks)))
        for name, array in arrays.items():
            draws[name].append(array[indices].mean(axis=1))
    for name in metric_names:
        quantiles = np.quantile(np.concatenate(draws[name]), [.025, .975], axis=0) if bootstrap_samples else None
        bootstrap["results"][name] = {component: {"mean_per_task": float(arrays[name][:, j].mean()),
            "ci95": None if quantiles is None else quantiles[:, j].tolist()} for j, component in enumerate(COMPONENTS)}
    budget_decomposition = budget_identity_decomposition(plain, learned, metric_names=metric_names)
    return {"schema_version": 1, "metrics": summaries, "bootstrap": bootstrap,
            "budget_decomposition": {key: value for key, value in budget_decomposition.items() if key != "task_rows"},
            "budget_task_rows": budget_decomposition["task_rows"],
            "protocol": plain["protocol"], "complete_protocol_objects_identical": plain["protocol"] == learned["protocol"],
            "task_rows": task_rows, "cell_rows": cell_rows, "class_rows": class_rows,
            "interpretation": "Pool-exclusive means absent from the opposite observed pool, not model support. Fingerprint differences are not semantic or algorithm labels."}


def _rng_for(seed: int, scope: str) -> np.random.Generator:
    derived = int.from_bytes(hashlib.sha256(f"{seed}:{scope}".encode()).digest()[:8], "big")
    return np.random.Generator(np.random.PCG64(derived))


def _allocate_strata(sizes: Mapping[str, int], requested: int) -> dict[str, int]:
    total = min(requested, sum(sizes.values()))
    allocated = {h: min(2, n) for h, n in sizes.items()}
    if total < sum(allocated.values()):
        raise ValueError("Task budget is too small for two per stratum; choose 0 to disable sampling or a larger budget")
    remaining = total - sum(allocated.values())
    capacities = {h: sizes[h] - allocated[h] for h in sizes}
    if remaining:
        quotas = {h: remaining * capacities[h] / sum(capacities.values()) for h in sizes}
        floors = {h: math.floor(q) for h, q in quotas.items()}
        for h in sizes:
            allocated[h] += floors[h]
        left = total - sum(allocated.values())
        for h in sorted(sizes, key=lambda h: (-(quotas[h] - floors[h]), h)):
            if left and allocated[h] < sizes[h]:
                allocated[h] += 1
                left -= 1
        if left:
            raise AssertionError("Stratified allocation failed")
    return allocated


def sample_exclusive_singletons(census: Mapping[str, Any], *, task_budget: int = 40,
                                classes_per_arm: int = 2, seed: int = 20261212) -> dict[str, Any]:
    _nonnegative_integer(task_budget, "task_budget")
    _nonnegative_integer(classes_per_arm, "classes_per_arm")
    _nonnegative_integer(seed, "seed")
    if classes_per_arm < 1:
        raise ValueError("classes_per_arm must be positive")
    if "AST" not in census["metrics"]:
        raise ValueError("AST census is required for the program audit sample")
    info = {row["task_id"]: row for row in census["task_rows"] if row["metric"] == "AST"}
    pools: dict[str, dict[str, list[str]]] = {task: {"plain": [], "learned": []} for task in info}
    for row in census["class_rows"]:
        if row["metric"] == "AST" and row["cell"] in {"1_0", "0_1"}:
            pools[row["task_id"]]["learned" if row["cell"] == "1_0" else "plain"].append(row["class_hash"])
    strata, excluded = defaultdict(list), Counter({"plain": 0, "learned": 0})
    for task in sorted(info):
        row, pool = info[task], pools[task]
        if not row["plain_correct"] or not row["learned_correct"]:
            for arm in pool:
                excluded[arm] += len(pool[arm])
            continue
        if not any(pool.values()):
            continue
        available = "both" if all(pool.values()) else "learned_only" if pool["learned"] else "plain_only"
        sign = "positive_gap" if row["total_class_gap"] > 0 else "nonpositive_gap"
        strata[f"{available}__{sign}"].append(task)
    sizes = {h: len(strata[h]) for h in sorted(strata)}
    allocation = _allocate_strata(sizes, task_budget) if task_budget else {h: 0 for h in sizes}
    task_manifest, focal = [], []
    for h in sorted(strata):
        choices = sorted(strata[h])
        selected = sorted(choices[int(i)] for i in _rng_for(seed, "tasks:" + h).choice(
            len(choices), size=allocation[h], replace=False))
        for task in selected:
            row, pool = info[task], pools[task]
            probability = allocation[h] / sizes[h]
            task_manifest.append({"task_id": task, "stratum": h, "stratum_tasks": sizes[h],
                                  "sampled_stratum_tasks": allocation[h], "task_inclusion_probability": probability,
                                  "plain_correct": row["plain_correct"], "learned_correct": row["learned_correct"],
                                  "class_gap": row["total_class_gap"],
                                  "plain_exclusive_singletons": len(pool["plain"]),
                                  "learned_exclusive_singletons": len(pool["learned"])})
            for arm in ("plain", "learned"):
                classes = sorted(pool[arm])
                count = min(classes_per_arm, len(classes))
                if not count:
                    continue
                selected_ids = _rng_for(seed, f"classes:{task}:{arm}").choice(len(classes), size=count, replace=False)
                for index in sorted(int(i) for i in selected_ids):
                    fingerprint = classes[index]
                    joint = probability * count / len(classes)
                    focal.append({"task_id": task, "arm": arm, "ast_hash": fingerprint, "stratum": h,
                                  "own_frequency": 1, "other_frequency": 0,
                                  "available_classes_in_task_arm": len(classes), "sampled_classes_in_task_arm": count,
                                  "task_inclusion_probability": probability,
                                  "conditional_class_inclusion_probability": count / len(classes),
                                  "joint_inclusion_probability": joint, "survey_weight": 1 / joint,
                                  "source_field": f"per_task[{task!r}].implementation_proxy.counts[{fingerprint!r}]",
                                  "program_source_status": "awaiting_original_jsonl", "semantic_category": ""})
    denominators = {arm: sum(len(pools[t][arm]) for tasks in strata.values() for t in tasks) for arm in ("plain", "learned")}
    variance_estimable = all(r["sampled_classes_in_task_arm"] > 1
                            or r["available_classes_in_task_arm"] == r["sampled_classes_in_task_arm"] for r in focal)
    return {"seed": seed, "numpy_version": np.__version__, "random_generator": "PCG64 with SHA-256-derived scope seeds",
            "requested_task_count": task_budget, "task_count": len(task_manifest), "focal_class_count": len(focal),
            "classes_per_arm_cap": classes_per_arm, "focal_classes_by_arm": dict(Counter(r["arm"] for r in focal)),
            "eligible_tasks": sum(sizes.values()), "stratum_sizes": sizes, "stratum_allocation": allocation,
            "eligible_class_totals": denominators, "exclusive_singletons_without_correct_opposite_comparator": dict(excluded),
            "task_manifest": task_manifest, "focal_manifest": focal,
            "sampling": "Stratified task SRS, then class SRS without replacement within each method/task. Empty arms are not replaced.",
            "uncertainty": "Labels require two-stage task-cluster sampling variance; classes are not independent Bernoulli draws.",
            "within_task_class_variance_estimable_from_sample": variance_estimable,
            "semantic_annotation_status": "not_started"}


def write_census_audit(census: Mapping[str, Any], sample: Mapping[str, Any], *,
                       plain_path: str | Path, learned_path: str | Path, output_dir: str | Path,
                       plain_label: str = "Plain", learned_label: str = "Learned") -> None:
    output = fresh_output_directory(output_dir)
    report = {key: value for key, value in census.items() if key not in {"task_rows", "cell_rows", "class_rows", "budget_task_rows"}}
    report["sample"] = {key: value for key, value in sample.items() if key not in {"task_manifest", "focal_manifest"}}
    report["sources"] = {"plain": source_receipt(plain_path), "learned": source_receipt(learned_path)}
    report["method_labels"] = {"plain": plain_label, "learned": learned_label}
    report["source_code_exported"] = False
    _json(output / "audit_summary.json", report)
    _csv(output / "eight_cell_census.csv", census["cell_rows"])
    _csv(output / "task_census.csv", census["task_rows"])
    _csv(output / "class_frame.csv", census["class_rows"])
    _csv(output / "budget_identity_decomposition.csv", census["budget_decomposition"]["summary_rows"])
    _csv(output / "task_budget_identity_decomposition.csv", census["budget_task_rows"])
    _csv(output / "task_manifest.csv", sample["task_manifest"], fields=(
        "task_id", "stratum", "stratum_tasks", "sampled_stratum_tasks", "task_inclusion_probability",
        "plain_correct", "learned_correct", "class_gap", "plain_exclusive_singletons", "learned_exclusive_singletons"))
    _csv(output / "focal_class_manifest.csv", sample["focal_manifest"], fields=(
        "task_id", "arm", "ast_hash", "stratum", "own_frequency", "other_frequency",
        "available_classes_in_task_arm", "sampled_classes_in_task_arm", "task_inclusion_probability",
        "conditional_class_inclusion_probability", "joint_inclusion_probability", "survey_weight",
        "source_field", "program_source_status", "semantic_category"))


def _program_pools(records: Sequence[Mapping[str, Any]], metric: Mapping[str, Any],
                   wanted_tasks: set[str], *, arm: str, correct_field: str,
                   label_records: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Join original records and existing labels, then reconcile full task counts."""
    issues, labels, grouped = [], {}, defaultdict(list)

    def issue(task: str | None, reason: str, sample: Any = None, *, severity: str = "error") -> None:
        issues.append({"arm": arm, "task_id": task, "sample_id": sample,
                       "reason": reason, "severity": severity})

    for row in label_records or []:
        task, sample = row.get("task_id"), row.get("sample_id")
        if task not in wanted_tasks:
            continue
        if type(sample) is not int or sample < 0:
            issue(task, "invalid_label_sample_id", sample)
            continue
        if (task, sample) in labels:
            issue(task, "duplicate_label_key", sample)
        else:
            labels[task, sample] = row
    seen = set()
    for raw in records:
        task, sample = raw.get("task_id"), raw.get("sample_id")
        if task not in wanted_tasks:
            continue
        if type(sample) is not int or sample < 0:
            issue(task, "missing_or_invalid_sample_id", sample)
            continue
        key = (task, sample)
        if key in seen:
            issue(task, "duplicate_original_record_key", sample)
            continue
        seen.add(key)
        row = dict(raw)
        if label_records is not None:
            label = labels.get(key)
            if label is None:
                issue(task, "missing_existing_label_record", sample)
            else:
                for field in ("completion", "code", correct_field, "evaluation_provenance", "code_extraction"):
                    if field in label:
                        if field in row and row[field] != label[field]:
                            issue(task, f"original_label_join_mismatch:{field}", sample)
                        elif field not in row:
                            row[field] = label[field]
        grouped[task].append(row)
    for key in labels:
        if key not in seen:
            issue(key[0], "label_without_original_record", key[1])
    result = {}
    for task in sorted(wanted_tasks):
        expected = metric["per_task"][task]
        rows = grouped[task]
        counts, by_hash = Counter(), defaultdict(list)
        correct_count, provenance_missing = 0, False
        for row in rows:
            sample = row["sample_id"]
            correct = row.get(correct_field)
            if type(correct) is not bool:
                issue(task, f"missing_or_nonboolean_existing_label:{correct_field}", sample)
                continue
            provenance = row.get("evaluation_provenance")
            protocol = metric["protocol"]
            if isinstance(provenance, Mapping):
                common = dict(provenance)
                harness = common.pop("task_harness_sha256", None)
                expected_harness = protocol.get("evaluation_task_harnesses", {}).get(task)
                if protocol.get("evaluation") is not None and common != protocol["evaluation"]:
                    issue(task, "evaluation_provenance_mismatch", sample)
                if expected_harness is not None and harness != expected_harness:
                    issue(task, "task_harness_hash_mismatch", sample)
            elif protocol.get("evaluation") is not None:
                provenance_missing = True
            if not correct:
                continue
            correct_count += 1
            # Match metrics.summarize_records exactly: verified code takes
            # precedence; a missing code key falls back to completion. Do not
            # invent a new extraction or correctness rule for raw generations.
            code = row.get("code", row.get("completion"))
            if not isinstance(code, str):
                issue(task, "missing_source_code_for_correct_record", sample)
                continue
            fingerprint = metrics.implementation_proxy(code)
            if fingerprint is None:
                issue(task, "source_not_parseable_by_recorded_ast_canonicalizer", sample)
                continue
            counts[fingerprint] += 1
            by_hash[fingerprint].append({"sample_id": sample, "code": code,
                                         "source_field": "code" if "code" in row else "completion"})
        if len(rows) != expected["sample_count"]:
            issue(task, f"sample_count_mismatch:expected={expected['sample_count']},observed={len(rows)}")
        if correct_count != expected["correct_count"]:
            issue(task, f"correct_count_mismatch:expected={expected['correct_count']},observed={correct_count}")
        expected_counts = expected["implementation_proxy"]["counts"]
        mismatched = {h: {"expected": expected_counts.get(h, 0), "observed": counts.get(h, 0)}
                      for h in sorted(set(expected_counts) | set(counts)) if expected_counts.get(h, 0) != counts.get(h, 0)}
        if mismatched:
            issue(task, "ast_class_frequencies_mismatch")
        if provenance_missing:
            issue(task, "raw_evaluation_provenance_missing", severity="warning")
        errors = [x for x in issues if x["task_id"] == task and x["severity"] == "error"]
        result[task] = {"status": "matched" if not errors else "mismatch", "class_frequency_mismatches": mismatched,
                        "expected_samples": expected["sample_count"], "observed_samples": len(rows),
                        "expected_correct": expected["correct_count"], "observed_correct": correct_count,
                        "provenance_status": "missing_in_raw_records" if provenance_missing else "recorded_or_not_declared",
                        "programs": {h: sorted(items, key=lambda x: x["sample_id"]) for h, items in by_hash.items()}}
    return {"tasks": result, "issues": issues}


def prepare_program_audit(focal_manifest: Sequence[Mapping[str, Any]], *,
                          plain_metrics: Mapping[str, Any], learned_metrics: Mapping[str, Any],
                          plain_records: Sequence[Mapping[str, Any]], learned_records: Sequence[Mapping[str, Any]],
                          plain_labels: Sequence[Mapping[str, Any]] | None = None,
                          learned_labels: Sequence[Mapping[str, Any]] | None = None,
                          task_records: Sequence[Mapping[str, Any]] = (),
                          correct_field: str = "correct", seed: int = 20261212) -> dict[str, Any]:
    """Create blind local annotation material without executing source programs.

    Missing focal examples remain in the output. No replacement selection or
    inference of correctness from pass/status strings is performed. Complete
    opposite-method correct pools are reconciled against the existing metrics.
    """
    tasks = set(validate_metric_pair(plain_metrics, learned_metrics, ("AST",)))
    version = plain_metrics["protocol"].get("metric_versions", {}).get("implementation_proxy")
    if version != metrics.PROXY_VERSION or plain_metrics["protocol"].get("proxy_version") != metrics.PROXY_VERSION:
        raise ValueError("Recorded AST canonicalizer version differs from this project's implementation")
    if not isinstance(correct_field, str) or not correct_field:
        raise ValueError("correct_field must name an existing boolean label")
    _nonnegative_integer(seed, "seed")
    if not focal_manifest:
        raise ValueError("Focal manifest is empty")
    wanted, keys = set(), set()
    pair = {"plain": plain_metrics, "learned": learned_metrics}
    for row in focal_manifest:
        task, arm, fingerprint = row.get("task_id"), row.get("arm"), row.get("ast_hash")
        if task not in tasks or arm not in pair or not isinstance(fingerprint, str):
            raise ValueError("Manifest contains an unknown task, arm, or AST hash")
        key = (task, arm, fingerprint)
        if key in keys:
            raise ValueError(f"Duplicate focal manifest key: {key}")
        keys.add(key)
        wanted.add(task)
    pools = {
        "plain": _program_pools(plain_records, plain_metrics, wanted, arm="plain",
                                  correct_field=correct_field, label_records=plain_labels),
        "learned": _program_pools(learned_records, learned_metrics, wanted, arm="learned",
                                    correct_field=correct_field, label_records=learned_labels),
    }
    task_info = {}
    for row in task_records:
        task = row.get("task_id")
        if task in wanted:
            if task in task_info:
                raise ValueError(f"Duplicate task metadata: {task}")
            task_info[task] = {k: row[k] for k in ("prompt", "entry_point", "completion_mode", "code_prefix") if k in row}
    rng = _rng_for(seed, "blind-program-audit")

    def opaque(prefix: str) -> str:
        return prefix + "_" + rng.bytes(12).hex()

    catalogues, catalogue_ids, private_programs = [], {}, []
    for task in sorted(wanted):
        for arm in ("plain", "learned"):
            pool = pools[arm]["tasks"][task]
            catalogue_id = opaque("catalogue")
            catalogue_ids[task, arm] = catalogue_id
            programs = []
            for fingerprint, variants in sorted(pool["programs"].items()):
                representative = variants[0]
                program_id = opaque("program")
                programs.append({"program_id": program_id, "code": representative["code"],
                                 "other_source_variants": sorted({v["code"] for v in variants} - {representative["code"]})})
                private_programs.append({"catalogue_id": catalogue_id, "program_id": program_id,
                                         "task_id": task, "arm": arm, "ast_hash": fingerprint,
                                         "representative_sample_id": representative["sample_id"],
                                         "sample_ids": [v["sample_id"] for v in variants]})
            rng.shuffle(programs)
            catalogues.append({"catalogue_id": catalogue_id, "task_id": task,
                               "source_status": pool["status"], "programs": programs})
    blind_cases, private_cases, case_issues = [], [], []
    for row in sorted(focal_manifest, key=lambda r: (r["task_id"], r["arm"], r["ast_hash"])):
        task, arm, fingerprint = row["task_id"], row["arm"], row["ast_hash"]
        opposite = "learned" if arm == "plain" else "plain"
        own_pool, other_pool = pools[arm]["tasks"][task], pools[opposite]["tasks"][task]
        variants = own_pool["programs"].get(fingerprint, [])
        expected_own = pair[arm]["per_task"][task]["implementation_proxy"]["counts"].get(fingerprint, 0)
        expected_other = pair[opposite]["per_task"][task]["implementation_proxy"]["counts"].get(fingerprint, 0)
        reasons = []
        if expected_own != 1 or expected_other != 0:
            reasons.append("manifest_class_is_not_an_exclusive_singleton_in_these_metrics")
        if len(variants) != 1:
            reasons.append("selected_focal_source_missing_or_not_unique")
        if own_pool["status"] != "matched":
            reasons.append("own_task_pool_does_not_match_metrics")
        if other_pool["status"] != "matched":
            reasons.append("opposite_task_pool_incomplete_or_mismatched")
        case_id = opaque("case")
        blind_cases.append({"case_id": case_id, "task_id": task, "task": task_info.get(task, {}),
                            "source_status": "ready" if not reasons else "unavailable_or_mismatched",
                            "focal_code": variants[0]["code"] if len(variants) == 1 and expected_own == 1 else None,
                            "opposite_catalogue_id": catalogue_ids[task, opposite],
                            "semantic_category": "", "rationale": ""})
        private_cases.append({**dict(row), "case_id": case_id,
                              "focal_sample_id": variants[0]["sample_id"] if len(variants) == 1 else None,
                              "own_catalogue_id": catalogue_ids[task, arm],
                              "opposite_catalogue_id": catalogue_ids[task, opposite], "retrieval_issues": reasons})
        if reasons:
            case_issues.append({"case_id": case_id, "task_id": task, "arm": arm, "reasons": reasons})
    rng.shuffle(blind_cases)
    rng.shuffle(catalogues)
    counts = Counter(case["source_status"] for case in blind_cases)
    pool_status = {arm: {task: {k: v for k, v in pool.items() if k != "programs"}
                         for task, pool in pools[arm]["tasks"].items()} for arm in pools}
    return {"schema_version": 1, "status": "ready" if not case_issues else "partial",
            "manifest_cases": len(focal_manifest), "case_status_counts": dict(counts),
            "correct_field": correct_field, "seed": seed, "canonicalizer_version": metrics.PROXY_VERSION,
            "canonicalizer_source": source_receipt(Path(metrics.__file__)),
            "programs_executed": False, "labels_changed": False, "replacement_samples_selected": False,
            "pool_status": pool_status, "record_issues": pools["plain"]["issues"] + pools["learned"]["issues"],
            "case_issues": case_issues, "blind_cases": blind_cases, "blind_catalogues": catalogues,
            "private_case_key": private_cases, "private_program_key": private_programs,
            "annotation_scope": "A/B/C/D categories remain blank. Audit against the full observed opposite correct pool, not only a nearest program."}


def export_program_audit(*, focal_manifest_path: str | Path, plain_metrics_path: str | Path,
                          learned_metrics_path: str | Path, plain_jsonl_path: str | Path,
                          learned_jsonl_path: str | Path, output_dir: str | Path,
                          plain_labels_path: str | Path | None = None,
                          learned_labels_path: str | Path | None = None,
                          tasks_path: str | Path | None = None, correct_field: str = "correct",
                          seed: int = 20261212) -> dict[str, Any]:
    """Export only to a local directory; no Git operation or remote publication."""
    with Path(focal_manifest_path).open(encoding="utf-8", newline="") as handle:
        focal = list(csv.DictReader(handle))
    paths = {"focal_manifest": focal_manifest_path, "plain_metrics": plain_metrics_path,
             "learned_metrics": learned_metrics_path, "plain_original_jsonl": plain_jsonl_path,
             "learned_original_jsonl": learned_jsonl_path}
    for label, path in (("plain_labels", plain_labels_path), ("learned_labels", learned_labels_path),
                        ("tasks", tasks_path)):
        if path is not None:
            paths[label] = path
    receipts = {label: source_receipt(path) for label, path in paths.items()}
    report = prepare_program_audit(focal, plain_metrics=load_json(plain_metrics_path),
        learned_metrics=load_json(learned_metrics_path), plain_records=read_jsonl(plain_jsonl_path),
        learned_records=read_jsonl(learned_jsonl_path),
        plain_labels=read_jsonl(plain_labels_path) if plain_labels_path is not None else None,
        learned_labels=read_jsonl(learned_labels_path) if learned_labels_path is not None else None,
        task_records=read_jsonl(tasks_path) if tasks_path is not None else (), correct_field=correct_field, seed=seed)
    # Recheck source receipts after reading, so a concurrent file change is not
    # silently assigned the digest of a different snapshot.
    if any(source_receipt(path) != receipts[label] for label, path in paths.items()):
        raise ValueError("An input changed during program-audit export")
    output = fresh_output_directory(output_dir)
    for field in ("blind_cases", "blind_catalogues", "private_case_key", "private_program_key"):
        write_jsonl(output / f"{field}.jsonl", report[field])
    forms = [{"case_id": row["case_id"], "category_A_B_C_D": "", "rationale": "",
              "comparator_program_ids": "", "quality_flags": "", "annotator": ""} for row in report["blind_cases"]]
    _csv(output / "annotation_form.csv", forms)
    summary = {k: v for k, v in report.items() if k not in {
        "blind_cases", "blind_catalogues", "private_case_key", "private_program_key"}}
    summary["sources"] = receipts
    summary["source_code_publication"] = "Local export only; not automatically published or committed. Keep private keys from annotators."
    _json(output / "retrieval_report.json", summary)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    (output / "LOCAL_SOURCE_CODE.txt").write_text(
        "This folder contains original generated source code and private method mappings.\n"
        "No publication is performed. Review explicitly before sharing; give annotators only blind files and blank forms.\n"
        "Keep selected cases with missing data; do not replace them. No program has been executed.\n", encoding="utf-8")
    return summary
