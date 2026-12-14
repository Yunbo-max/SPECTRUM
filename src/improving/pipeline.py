"""Stage-separated self-distillation with immutable configuration and provenance."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time

import torch
import yaml

from .data import assert_disjoint_splits, read_jsonl, write_jsonl
from .generation import atomic_json, generate_to_file, stable_hash
from .modeling import collate_examples, encode_example, load_model, render_prompt
from .training import train_on_records, validate_full_completion_targets

METHODS = {'plain', 'ssd', 'spd_hard', 'spd_upstream', 'spectral_soft', 'residual_blend', 'random_hard',
           'random_soft', 'isotropic_soft', 'matched_blend', 'spectral_learned'}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_fingerprint(path):
    """Hash actual weights, all shards, tokenizer and config, not just an index."""
    path = Path(path)
    assets = [p for p in path.iterdir() if p.is_file() and p.suffix in
              {'.safetensors', '.bin', '.json', '.txt', '.model', '.jinja'}
              and p.name != 'training_stats.json']
    if not assets or not (path / 'config.json').exists():
        raise ValueError(f'Not a complete model directory: {path}')
    return stable_hash({p.name: file_sha(p) for p in sorted(assets)})


def _interpreter_identity():
    executable = Path(sys.executable).resolve()
    return {'python_version': sys.version,
            'python_implementation': platform.python_implementation(),
            'python_executable': str(executable),
            'python_executable_sha256': file_sha(executable)}


def training_runtime_identity():
    """Bind actual installed training dependencies, including CPU-only runs."""
    return {**_interpreter_identity(), 'schema_version': 1,
            'torch_version': str(torch.__version__),
            'torch_cuda_version': torch.version.cuda,
            'torch_hip_version': torch.version.hip,
            'cuda_available': torch.cuda.is_available(),
            'cudnn_version': torch.backends.cudnn.version(),
            'dependencies': {name: importlib.metadata.version(name) for name in
                             ('torch', 'transformers', 'peft', 'accelerate', 'datasets',
                              'numpy', 'safetensors', 'tokenizers', 'huggingface-hub', 'PyYAML')}}


def execution_runtime_identity(evaluation):
    """Local interpreter identity; Docker content is resolved by run preflight."""
    backend = evaluation.get('backend', 'docker')
    if backend == 'bwrap':
        from .native_sandbox import runtime_identity
        return {'backend': backend, **_interpreter_identity(), 'native_sandbox': runtime_identity()}
    return {'backend': backend, **(_interpreter_identity() if backend == 'local' else {})}


@contextmanager
def record_stage(directory, stage):
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    for device in devices:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        for device in devices:
            torch.cuda.synchronize(device)
        device_resources = [{
            'device': device, 'name': torch.cuda.get_device_name(device),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
        } for device in devices]
        record = {'stage': stage, 'elapsed_seconds': time.monotonic() - started,
                  'status': 'completed' if succeeded else 'failed',
                  'cuda_devices': device_resources,
                  'cuda_peak_allocated_bytes': max((d['peak_allocated_bytes'] for d in device_resources), default=None),
                  'cuda_peak_reserved_bytes': max((d['peak_reserved_bytes'] for d in device_resources), default=None),
                  'cuda_sum_of_device_peak_allocated_bytes': sum(d['peak_allocated_bytes'] for d in device_resources) if devices else None,
                  'memory_definition': 'peak fields are maximum per-device peaks; sum of device peaks is an upper bound, not a simultaneous peak'}
        path = Path(directory) / f'{stage}.resources.json'
        previous = json.loads(path.read_text()) if path.exists() else None
        attempts = previous.get('attempts', [previous]) if previous else []
        attempts.append(record)
        combined = {**record, 'attempts': attempts,
                    'elapsed_seconds': sum(item['elapsed_seconds'] for item in attempts)}
        for key in ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes'):
            peaks = [item[key] for item in attempts if item.get(key) is not None]
            combined[key] = max(peaks) if peaks else None
        atomic_json(path, combined)


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a mapping')
    methods = config.get('methods', [])
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError(f'methods must be unique members of {sorted(METHODS)}')
    for key in ('model', 'data', 'output_dir'):
        if key not in config:
            raise ValueError(f'Missing configuration field: {key}')
    if not config['model'].get('name'):
        raise ValueError('model.name is required')
    for key in ('train', 'calibration', 'validation', 'eval'):
        if key not in config['data']:
            raise ValueError(f'Missing data.{key} path')
    if type(config.get('rounds', 1)) is not int or config.get('rounds', 1) < 1:
        raise ValueError('rounds must be a positive integer')
    checkpoint_retention = config.get('checkpoint_retention', 'all')
    if not isinstance(checkpoint_retention, str) or checkpoint_retention not in {'all', 'latest'}:
        raise ValueError('checkpoint_retention must be all or latest')
    gen = config.get('generation', {})
    n = gen.get('eval_samples', 64)
    if (type(n) is not int or n < 1 or type(gen.get('train_samples', 1)) is not int
            or gen.get('train_samples', 1) < 1):
        raise ValueError('Generation sample counts must be positive integers')
    # Optional isolated rebuttal control: alter SYNTHESIS decoding only.
    # Native evaluation remains at the common 0.8/.95/0 distribution.
    synthesis = gen.get('training_decoder_overrides')
    if synthesis is not None:
        if not isinstance(synthesis, dict) or set(synthesis) != {'temperature', 'top_p', 'top_k'}:
            raise ValueError('generation.training_decoder_overrides needs exact temperature/top_p/top_k')
        if 'ssd' in methods:
            raise ValueError('Do not override the declared SSD recipe')
        temperature, top_p, top_k = (synthesis[x] for x in ('temperature', 'top_p', 'top_k'))
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature <= 0
                or isinstance(top_p, bool) or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p) or not 0 < top_p <= 1
                or type(top_k) is not int or top_k < 0):
            raise ValueError('Invalid generation.training_decoder_overrides sampling values')
    diagnostics = config.get('diagnostics', {})
    if not isinstance(diagnostics, dict):
        raise ValueError('diagnostics must be a mapping')
    if type(diagnostics.get('evaluate_generation_policy', True)) is not bool:
        raise ValueError('diagnostics.evaluate_generation_policy must be boolean')
    for key in ('eval_task_limit', 'eval_samples'):
        value = diagnostics.get(key)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'diagnostics.{key} must be a positive integer or null')
    calibration = config.get('calibration', {})
    if 'spd_upstream' in methods or calibration.get('upstream_spd'):
        if methods != ['spd_upstream'] or calibration.get('upstream_spd') is not True:
            raise ValueError('spd_upstream requires a separate study and upstream_spd=true')
        if (calibration.get('rank') is not None or calibration.get('rank_fraction', .5) != .5
                or not calibration.get('reestimate_each_round', True)
                or calibration.get('tau_decay') is not None or calibration.get('tau_mode') is not None):
            raise ValueError('spd_upstream requires half-rank and fresh geometry every round')
    if type(calibration.get('reestimate_each_round', True)) is not bool:
        raise ValueError('calibration.reestimate_each_round must be boolean')
    if calibration.get('rank') is not None and (type(calibration['rank']) is not int
                                               or calibration['rank'] < 0):
        raise ValueError('calibration.rank must be a nonnegative integer or null')
    for key, default, lower, upper in [('tau', 1.0, 0, math.inf), ('rho', .5, 0, 1),
                                        ('rank_fraction', .5, 0, 1)]:
        value = calibration.get(key, default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not lower <= value <= upper
                or (key == 'rank_fraction' and value == 0)):
                raise ValueError(f'Invalid calibration.{key}')
    if calibration.get('tau_decay') is not None:
        decay = calibration['tau_decay']
        if (isinstance(decay, bool) or not isinstance(decay, (int, float))
                or not math.isfinite(decay) or not 0 < decay <= 1):
            raise ValueError('calibration.tau_decay must be in (0, 1] or null')
    tau_mode = calibration.get('tau_mode')
    if tau_mode is not None and tau_mode != 'adaptive':
        raise ValueError("calibration.tau_mode must be 'adaptive' or null")
    if tau_mode == 'adaptive':
        if calibration.get('tau_decay') is not None:
            raise ValueError('calibration.tau_mode=adaptive is mutually exclusive with tau_decay')
        gamma = calibration.get('tau_gamma', 5.0)
        if (isinstance(gamma, bool) or not isinstance(gamma, (int, float))
                or not math.isfinite(gamma) or gamma <= 0):
            raise ValueError('calibration.tau_gamma must be positive')
    if 'scalar_projection' in calibration and (
            calibration['scalar_projection'] not in ('k_proj','v_proj')
            or methods != ['spectral_learned']
            or calibration.get('gain_learning', {}).get('parameterization') != 'per_module_scalar'):
        raise ValueError('scalar_projection requires a direct scalar K or V arm')
    if 'spectral_learned' in methods:
        from .gain_pipeline import split_gain_settings
        _, integration = split_gain_settings(calibration)
        matched_fit = calibration.get('matched_reference_fit_examples')
        if matched_fit is not None:
            if (type(matched_fit) is not int or
                    matched_fit != calibration['max_examples'] - integration['guard_examples']):
                raise ValueError('matched_reference_fit_examples must equal learned fit count')
    elif 'matched_reference_fit_examples' in calibration:
        raise ValueError('Matched fit references require spectral_learned in the same study')
    elif 'gain_learning' in calibration:
        raise ValueError('calibration.gain_learning requires the spectral_learned method')
    elif 'kl_matching' in calibration:
        raise ValueError('calibration.kl_matching requires the spectral_learned method')
    train = config.get('train', {})
    validate_full_completion_targets(train, gen)
    target_budget = train.get('target_token_budget')
    if target_budget is not None and (type(target_budget) is not int or target_budget < 1):
        raise ValueError('train.target_token_budget must be a positive integer or null')
    if type(train.get('fixed_anchor_replay', False)) is not bool:
        raise ValueError('train.fixed_anchor_replay must be boolean')
    if train.get('fixed_anchor_replay', False) and methods != ['plain']:
        raise ValueError('fixed_anchor_replay is a separate supervised replay control; '
                         'use methods: [plain] in its own configuration')
    evaluation = config.get('evaluation', {})
    if any(type(k) is not int or not 1 <= k <= n for k in evaluation.get('ks', [1, 8, 32, 64])):
        raise ValueError('All evaluation ks must fit the declared per-task sample budget')
    if 'correct_budgets' in evaluation and (not evaluation['correct_budgets'] or any(
            type(k) is not int or not 1 <= k <= n for k in evaluation['correct_budgets'])):
        raise ValueError('All evaluation.correct_budgets must fit the declared per-task sample budget')
    if evaluation.get('backend', 'docker') not in {'docker', 'local', 'bwrap', 'none'}:
        raise ValueError('evaluation.backend must be docker, bwrap, local or none')
    if evaluation.get('backend') == 'local' and not evaluation.get('allow_unsafe_local', False):
        raise ValueError('Local generated-code execution requires explicit allow_unsafe_local')
    if evaluation.get('code_extraction', 'strict') not in {'strict', 'first_fence'}:
        raise ValueError('evaluation.code_extraction must be strict or first_fence')
    from .transfer_diagnostics import transfer_settings
    transfer_settings(config)
    from .operator_probe import probe_settings
    probe_settings(config)
    return config


def _prune_completed_checkpoint(directory):
    """Prune a superseded model while keeping its auditable non-model outputs."""
    directory = Path(directory)
    marker = directory / 'complete.json'
    checkpoint = directory / 'model'
    state = json.loads(marker.read_text())
    checkpoint_files = {name: digest for name, digest in state['files'].items()
                        if name.startswith('model/')}
    if not checkpoint_files:
        return
    state['files'] = {name: digest for name, digest in state['files'].items()
                      if not name.startswith('model/')}
    state['checkpoint_status'] = 'pruned'
    state['pruned_checkpoint_files'] = checkpoint_files
    # Publish the pruned marker first. A crash after this write can leave an
    # extra checkpoint, but can never leave a marker that requires deleted files.
    atomic_json(marker, state)
    if checkpoint.exists():
        shutil.rmtree(checkpoint)


def load_config(path):
    """Relative data/output paths are relative to the current working directory."""
    path = Path(path)
    with path.open() as stream:
        if path.suffix.lower() == '.json':
            return validate_config(json.load(stream))
        return validate_config(yaml.safe_load(stream))


def evaluate_file(tasks, records, path, settings, *, expected_samples, seed=42):
    if settings.get('backend', 'docker') == 'none':
        return {'status': 'pending_verification', 'samples': len(records)}
    from .verification import verify_completions
    from .metrics import summarize_records
    verified = verify_completions(
        tasks, records, backend=settings.get('backend', 'docker'),
        timeout=float(settings.get('timeout', 5)),
        memory_mb=int(settings.get('memory_mb', 512)),
        pids_limit=int(settings.get('pids_limit', 64)),
        allow_unsafe_local=bool(settings.get('allow_unsafe_local', False)),
        docker_image=settings.get('docker_image', 'python:3.11-slim'),
        workers=int(settings.get('workers', 4)), expected_samples=expected_samples,
        code_extraction=settings.get('code_extraction', 'strict')
    )
    path = Path(path)
    write_jsonl(path.with_suffix('.verified.jsonl'), verified)
    summary = summarize_records(verified, ks=settings.get('ks', [1, 8, 32, 64]),
                                correct_budget=settings.get('correct_budget', 8),
                                correct_budgets=settings.get('correct_budgets'),
                                bootstrap_samples=settings.get('bootstrap_samples', 1000),
                                seed=seed, expected_samples={task['task_id']: expected_samples for task in tasks})
    atomic_json(path.with_suffix('.metrics.json'), summary)
    return summary


def _calibrate(model, tokenizer, tasks, settings, path, model_identity):
    if settings.get('upstream_spd'):
        from .spd_upstream import calibrate
        return calibrate(model, tokenizer, tasks, settings, path, model_identity)
    from .calibration import collect_covariances, save_calibration, load_calibration
    from .spectral import target_modules
    count = int(settings.get('max_examples', 50))
    if count < 1 or not tasks:
        raise ValueError('Calibration requires at least one reference example')
    selected = tasks[:count]
    span_mode = settings.get('span_mode', 'completion')
    if span_mode not in {'completion', 'explicit'}:
        raise ValueError('calibration.span_mode must be completion or explicit')
    names = target_modules(model, layers=settings.get('layers'))
    metadata = {
        'model_identity': model_identity,
        'task_ids': [task['task_id'] for task in selected], 'span_mode': span_mode,
        'reference_sha256': stable_hash([
            {key: task.get(key) for key in ('task_id', 'prompt', 'reference', 'calibration_spans', 'chat_template_kwargs')}
            for task in selected]),
        'rendered_prompts_sha256': stable_hash([render_prompt(tokenizer, task) for task in selected]),
        'location': 'native_linear_output_pre_rope_pre_normalization',
        'loss_definition': 'per_example_mean_selected_completion_next_token_nll',
        'moment_definition': 'uncentered_gradient_second_moment_all_nonpadding_positions',
        'reference_policy': 'same_fixed_training_reference_subset_every_round',
        'max_length': settings.get('max_length', 1536),
    }
    if path.exists():
        saved = load_calibration(path)
        if saved['metadata'] != metadata:
            raise ValueError('Calibration checkpoint identity or fixed-reference protocol mismatch')
        if set(saved['modules']) != set(names) or any(
                saved['modules'][name]['covariance'].shape !=
                (model.get_submodule(name).out_features,) * 2 for name in names):
            raise ValueError('Calibration target projection topology mismatch')
        return saved['modules']
    batches = []
    for task in selected:
        if not task.get('reference'):
            raise ValueError(f'Missing training-split calibration reference: {task["task_id"]}')
        spans = task.get('calibration_spans') if span_mode == 'explicit' else None
        if span_mode == 'explicit' and not spans:
            raise ValueError('Explicit span protocol requires supplied calibration_spans on every record')
        example = encode_example(tokenizer, render_prompt(tokenizer, task), task['reference'],
                                 max_length=settings.get('max_length', 1536), spans=spans)
        if example['truncated_tokens']:
            raise ValueError('Calibration reference truncated; increase calibration.max_length')
        batches.append(collate_examples([example], tokenizer.pad_token_id))
    modules = collect_covariances(model, batches, names)
    save_calibration(path, modules, metadata=metadata)
    return modules


def _spectral_entropy(covariances):
    """Normalized spectral entropy of the gradient second moments, averaged over modules.

    The per-round calibration geometry ``C = mean(g g^T)`` becomes narrower as
    the shrinkage compounds: its eigenvalues concentrate on fewer directions, so
    the normalized entropy (in [0,1], 1 = fully spread spectrum) falls. That
    fall is a state signal the gated tau uses to back off the intervention
    before correctness collapses, without a preset decay schedule.
    """
    from .spectral import _covariance_eigh
    entropies = []
    for record in covariances.values():
        _, eigenvalues, _ = _covariance_eigh(record['covariance'])
        positive = eigenvalues[eigenvalues > 0]
        if len(positive) < 2:
            continue
        p = positive / positive.sum()
        p = p[p > 0]
        h = -float((p * p.log()).sum())
        entropies.append(h / math.log(len(positive)))
    if not entropies:
        return None
    return sum(entropies) / len(entropies)


def _tau_for_round(settings, round_index, *, entropy_ratio=None):
    """Per-round intervention strength.

    Modes (mutually exclusive):
      - constant (default): ``tau`` every round.
      - ``tau_decay``: ``tau * tau_decay**(t-1)``, a fixed schedule.
      - ``tau_mode: adaptive``: ``tau * (H_t / H_ref)**tau_gamma``, where
        ``H_t`` is the current round's normalized calibration spectral entropy
        and ``H_ref`` the round-1 reference. When the geometry narrows (entropy
        falls) the gate lowers tau; when it is still spread the gate keeps the
        intervention near ``tau``. This is state-dependent, not a preset curve.
    """
    tau = float(settings.get('tau', 1))
    if settings.get('tau_mode') == 'adaptive':
        if entropy_ratio is None:
            raise ValueError('adaptive tau requires the current/reference spectral entropy ratio')
        gamma = float(settings.get('tau_gamma', 5.0))
        return tau * (entropy_ratio ** gamma)
    decay = settings.get('tau_decay')
    if decay is None:
        return tau
    return tau * (float(decay) ** (round_index - 1))


def _operators(covariances, method, settings, seed, *, round_index=1, entropy_ratio=None):
    from .spectral import make_operator
    if method == 'spd_upstream':
        return {name: record['spd_operator'] for name, record in covariances.items()}
    kinds = {'spd_hard': 'hard', 'spectral_soft': 'spectral_soft',
             'residual_blend': 'blend', 'random_hard': 'random',
             'random_soft': 'random_soft', 'isotropic_soft': 'isotropic_soft',
             'matched_blend': 'matched_blend'}
    tau = _tau_for_round(settings, round_index, entropy_ratio=entropy_ratio)
    output = {}
    for name, record in covariances.items():
        dimension = record['covariance'].shape[0]
        rank = settings.get('rank')
        if rank is None:
            rank = max(1, int(dimension * float(settings.get('rank_fraction', .5))))
        output[name] = make_operator(record['covariance'], kind=kinds[method], rank=rank,
                                     tau=tau, rho=float(settings.get('rho', .5)),
                                     seed=int(stable_hash([seed, name])[:8], 16),
                                     fixed_spectrum=(settings.get('calibration_mode') == 'none'))
    return output


def _anchor_replay_records(tasks, calibration_settings, *, round_index):
    """One copy of each fixed calibration reference, with no generated-label scoring."""
    count = int(calibration_settings.get('max_examples', 50))
    if count < 1 or not tasks:
        raise ValueError('Fixed anchor replay requires a nonempty calibration reference subset')
    selected = list(tasks[:count])
    if any(not isinstance(task.get('reference'), str) or not task['reference'].strip()
           for task in selected):
        raise ValueError('Every fixed anchor replay task must have a reference completion')
    records = [{'task_id': task['task_id'], 'sample_id': 0,
                'completion': task['reference'], 'round': round_index,
                'record_origin': 'fixed_anchor_reference'} for task in selected]
    return selected, records


def _operator_fingerprints(operators):
    """Hash exact portable float64 operator values, independent of torch archives."""
    return {name: hashlib.sha256(operator.detach().to(device='cpu', dtype=torch.float64)
                                 .contiguous().numpy().tobytes()).hexdigest()
            for name, operator in operators.items()}


def _fixed_operators(covariances, method, settings, seed, path, calibration_path,
                     *, require_existing=False):
    """Reuse the actual round-one matrices; never refit a missing later-round cache."""
    path = Path(path)
    protocol = {'method': method, 'seed': seed,
                'calibration_sha256': file_sha(calibration_path),
                'settings': {key: settings.get(key, default) for key, default in
                             [('rank', None), ('rank_fraction', .5), ('tau', 1.), ('rho', .5)]}}
    if path.exists():
        artifact = torch.load(path, map_location='cpu', weights_only=True)
        if (not isinstance(artifact, dict) or artifact.get('format_version') != 1
                or artifact.get('protocol') != protocol
                or not isinstance(artifact.get('operators'), dict)):
            raise ValueError('Fixed round-1 operator protocol mismatch')
        operators = artifact['operators']
        if set(operators) != set(covariances) or any(
                not isinstance(operator, torch.Tensor) or operator.dtype != torch.float64
                or operator.shape != covariances[name]['covariance'].shape
                or not torch.isfinite(operator).all()
                for name, operator in operators.items()):
            raise ValueError('Fixed round-1 operator tensor mismatch')
        if artifact.get('operator_sha256') != _operator_fingerprints(operators):
            raise ValueError('Fixed round-1 operator integrity failure')
        return operators
    if require_existing:
        raise ValueError('Fixed geometry requires saved round-1 operators; '
                         'do not regenerate them on a later round')
    operators = _operators(covariances, method, settings, seed)
    artifact = {'format_version': 1, 'protocol': protocol, 'operators': operators,
                'operator_sha256': _operator_fingerprints(operators)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(artifact, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return operators


def _operator_diagnostics(model, operators, covariances, method, settings, *, round_index=1,
                          entropy_ratio=None, folding_applied=True):
    """Record actual parameter effects as well as the operator matching contract."""
    from .spectral import make_operator
    matched = method in {'random_soft', 'isotropic_soft', 'matched_blend'}
    diagnostics = {}
    for name, op in operators.items():
        dimension = op.shape[0]
        rank = settings.get('rank')
        if rank is None:
            rank = max(1, int(dimension * float(settings.get('rank_fraction', .5))))
        reference_tau = (None if method == 'spectral_learned' else
                         _tau_for_round(settings, round_index, entropy_ratio=entropy_ratio))
        reference = (None if method == 'spectral_learned' else
                     make_operator(covariances[name]['covariance'], tau=reference_tau))
        identity = torch.eye(dimension, dtype=op.dtype)
        distance = float(torch.linalg.vector_norm(op - identity))
        target = float(torch.linalg.vector_norm(reference - identity)) if reference is not None else None
        module = model.get_submodule(name)
        # Mirror folded_operators' actual float32 multiply and original-dtype cast.
        weight = module.weight.detach()
        transform = op.to(device=weight.device, dtype=torch.float32)
        folded = (transform.T @ weight.float()).to(weight.dtype) if folding_applied else weight
        weight64 = weight.to(device='cpu', dtype=torch.float64)
        delta = folded.to(device='cpu', dtype=torch.float64) - weight64
        weight_norm = float(torch.linalg.vector_norm(weight64))
        spectrum = torch.linalg.eigvalsh(op)
        scalar_gain = float(spectrum.mean())
        operator_norm = float(torch.linalg.vector_norm(op))
        nonscalar_norm = float(torch.linalg.vector_norm(op - scalar_gain * identity))
        diagnostics[name] = {
            'method': method, 'dimension': dimension, 'configured_hard_rank': rank,
            'reference_tau': reference_tau,
            'eigenvalue_min': float(spectrum.min()), 'eigenvalue_max': float(spectrum.max()),
            'operator_eigenvalues': spectrum.tolist(),
            'mean_eigenvalue': scalar_gain,
            'nonscalar_frobenius_norm': nonscalar_norm,
            'nonscalar_fraction_of_operator_norm': nonscalar_norm / operator_norm
                if operator_norm > 0 else None,
            'operator_frobenius_norm': operator_norm,
            'frobenius_distance_from_identity': distance,
            'spectral_soft_distance_from_identity': target,
            'matching_contract': 'operator_distance_from_identity_frobenius' if matched else 'none',
            'matching_absolute_error': abs(distance - target) if matched else None,
            'matches_soft_eigenvalues': method == 'random_soft',
            'activation_rms_matched': False, 'output_kl_matched': False,
            'folded_weight_delta_frobenius': float(torch.linalg.vector_norm(delta)),
            'folded_weight_relative_delta': float(torch.linalg.vector_norm(delta)) / weight_norm
                if weight_norm > 0 else None,
            'folding_arithmetic': 'float32_product_then_original_parameter_dtype',
            'folding_applied': folding_applied,
            'projection_output_dimension': module.out_features,
            'projection_has_bias': module.bias is not None,
            'head_mixing': 'full_native_kv_projection_output_space',
        }
        if method == 'matched_blend':
            diagnostics[name]['matched_rho'] = 1 - target / math.sqrt(dimension - rank) if rank < dimension else 1.0
        if method == 'isotropic_soft':
            diagnostics[name]['isotropic_gain'] = float(op[0, 0])
        if module.bias is not None:
            bias = module.bias.detach()
            folded_bias = (transform.T @ bias.float()).to(bias.dtype) if folding_applied else bias
            diagnostics[name]['folded_bias_delta_frobenius'] = float(torch.linalg.vector_norm(
                folded_bias.to(device='cpu', dtype=torch.float64) - bias.to(device='cpu', dtype=torch.float64)))
    return diagnostics


def _diagnostic_protocol(config, tasks):
    """Fixed held-out diagnostic subset; never used for model or operator fitting."""
    settings = config.get('diagnostics', {})
    selected = list(tasks)
    limit = settings.get('eval_task_limit')
    if limit is not None:
        selected = sorted(selected, key=lambda row: row['task_id'])
        random.Random(config.get('data_seed', 42)).shuffle(selected)
        selected = selected[:limit]
    samples = settings.get('eval_samples') or config.get('generation', {}).get('eval_samples', 64)
    evaluation = dict(config.get('evaluation', {}))
    evaluation['ks'] = [k for k in evaluation.get('ks', [1, 8, 32, 64]) if k <= samples]
    if not evaluation['ks']:
        evaluation['ks'] = [1]
    evaluation['correct_budget'] = min(evaluation.get('correct_budget', 8), samples)
    if 'correct_budgets' in evaluation:
        evaluation['correct_budgets'] = [k for k in evaluation['correct_budgets'] if k <= samples]
        if not evaluation['correct_budgets']:
            evaluation['correct_budgets'] = [evaluation['correct_budget']]
    return selected, samples, evaluation


def _base_output_hashes(path, evaluation):
    outputs = [path]
    budget_path = path.with_suffix(path.suffix + '.budget.json')
    if budget_path.exists():
        outputs.append(budget_path)
    if evaluation.get('backend', 'docker') != 'none':
        outputs.extend([path.with_suffix('.verified.jsonl'), path.with_suffix('.metrics.json')])
    return {item.name: file_sha(item) for item in outputs}


def _validate_base_outputs(done, path, tasks, evaluation, expected_samples, seed):
    """Upgrade legacy markers by reverification instead of trusting unhashed outputs."""
    state = json.loads(done.read_text())
    if not path.exists() or state['evaluation_sha'] != file_sha(path):
        raise ValueError('Base samples changed since completion')
    if 'files' in state:
        expected_names = {path.name}
        if evaluation.get('backend', 'docker') != 'none':
            expected_names.update([path.with_suffix('.verified.jsonl').name, path.with_suffix('.metrics.json').name])
        allowed_names = expected_names | {path.with_suffix(path.suffix + '.budget.json').name}
        if not expected_names <= set(state['files']) <= allowed_names or any(
                not (path.parent / name).exists() or file_sha(path.parent / name) != digest
                for name, digest in state['files'].items()):
            raise ValueError('Base verification or metrics integrity failure')
        return
    # Old schema protected raw generation only. Recompute from that immutable
    # source once, explicitly documenting the migration, rather than blessing
    # possibly edited historical verified records or metrics.
    with record_stage(path.parent, 'legacy_reverification'):
        evaluate_file(tasks, read_jsonl(path), path, evaluation,
                      expected_samples=expected_samples, seed=seed)
    state.update({'files': _base_output_hashes(path, evaluation), 'integrity_schema': 2,
                  'integrity_migration': 'legacy_raw_marker_reverified_before_hashing'})
    atomic_json(done, state)


def _preflight_verification(settings):
    if settings.get('backend') == 'bwrap':
        from .native_sandbox import qualify_sandbox
        return {'native_sandbox': qualify_sandbox()['identity']}
    if settings.get('backend', 'docker') != 'docker':
        return {}
    if not shutil.which('docker'):
        raise RuntimeError('Docker is required for verification; install it or set backend: none and verify externally')
    image = settings.get('docker_image', 'python:3.11-slim')
    result = subprocess.run(['docker', 'image', 'inspect', '--format', '{{.Id}}', image],
                            capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f'Docker image unavailable: {image}; prepare it before the experiment')
    image_id = result.stdout.strip()
    if (not image_id.startswith('sha256:') or len(image_id) != 71 or
            any(c not in '0123456789abcdef' for c in image_id[7:])):
        raise RuntimeError('Docker inspection did not return an immutable image content ID')
    return {'docker_image': image, 'docker_image_id': image_id}


def require_predecessor(root, method, round_index, previous_checkpoint, *, trained):
    """Every resumed arm starts from its immediate native predecessor."""
    if round_index <= 1 or trained:
        return
    expected = Path(root) / method / f'round_{round_index - 1}' / 'model'
    if previous_checkpoint is None or Path(previous_checkpoint) != expected or not expected.is_dir():
        raise ValueError('Round requires its immediate native predecessor checkpoint; '
                         'restore the original checkpoint/receipt rather than restarting from base')


def _reuse_base_evaluation(source_root, root, config, manifest, tasks, evaluation,
                          generation_settings, seed):
    """Copy a sealed identical-parent evaluation without executing samples again.

    Used by the opt-in common-parent fork. The source is another experiment root,
    not a historical endpoint selected by score. Resource files are deliberately
    not copied: their GPU time was spent by the original branch only.
    """
    source_root, root = Path(source_root).resolve(), Path(root).resolve()
    if source_root == root:
        raise ValueError('The base evaluation source must be another experiment root')
    source_manifest = json.loads((source_root / 'manifest.json').read_text())
    source_config = source_manifest['config']
    if not manifest.get('local_base_fingerprint'):
        raise ValueError('Base reuse requires a fingerprinted local native checkpoint')
    for key in ('local_base_fingerprint', 'implementation_hashes',
                'evaluation_runtime', 'training_runtime'):
        if source_manifest.get(key) != manifest.get(key):
            raise ValueError(f'Base reuse identity mismatch: {key}')
    if source_config.get('model') != config.get('model'):
        raise ValueError('Base reuse model settings differ')
    if source_config.get('evaluation', {}) != config.get('evaluation', {}):
        raise ValueError('Base reuse evaluation settings differ')
    source_gen = source_config.get('generation', {})
    source_eval_gen = {key: value for key, value in source_gen.items()
                       if key not in {'train_samples', 'eval_samples', 'training_decoder_overrides'}}
    source_eval_gen['samples'] = source_gen.get('eval_samples', 64)
    if source_eval_gen != generation_settings or int(source_config.get('seed', 42)) != seed:
        raise ValueError('Base reuse decoder, sample count or seed differs')
    source_tasks = read_jsonl(source_root / 'tasks' / 'eval.jsonl')
    if stable_hash(source_tasks) != stable_hash(tasks):
        raise ValueError('Base reuse evaluation tasks or ordering differ')
    source_base = source_root / 'base'
    source_done = source_base / 'complete.json'
    source_path = source_base / 'evaluation.jsonl'
    state = json.loads(source_done.read_text())
    if state.get('integrity_schema') != 2 or not isinstance(state.get('files'), dict):
        raise ValueError('Base reuse needs a sealed schema-2 result; no automatic reverification')
    expected_identity = stable_hash([
        config['model'], state.get('resolved_revision'), manifest['local_base_fingerprint']])
    if state.get('model_identity') != expected_identity:
        raise ValueError('Base reuse receipt is not from this native parent')
    # The schema check prevents the legacy reevaluation branch in this helper.
    _validate_base_outputs(source_done, source_path, tasks, evaluation,
                           generation_settings['samples'], seed)
    budget_name = 'evaluation.jsonl.budget.json'
    if budget_name not in state['files']:
        raise ValueError('Base reuse requires the sealed generation budget and protocol')
    budget = json.loads((source_base / budget_name).read_text())
    protocol = budget.get('protocol', {})
    if (protocol.get('model_identity') != expected_identity
            or protocol.get('settings') != generation_settings
            or protocol.get('seed') != seed or protocol.get('method') != 'base'
            or protocol.get('round') != 0 or protocol.get('stage') != 'evaluation'
            or budget.get('tasks') != len(tasks)
            or budget.get('samples') != len(tasks) * generation_settings['samples']):
        raise ValueError('Base reuse generation protocol is inconsistent with the common parent')
    destination = root / 'base'
    if destination.exists():
        raise ValueError('Cannot replace a partial or existing base evaluation; resume its own work')
    staged = Path(tempfile.mkdtemp(prefix='.base-reuse-', dir=root))
    try:
        for name, digest in state['files'].items():
            shutil.copyfile(source_base / name, staged / name)
            if file_sha(staged / name) != digest:
                raise ValueError('Base source changed while copying its sealed outputs')
        atomic_json(staged / 'complete.json', state)
        atomic_json(staged / 'reuse.json', {
            'schema_version': 1, 'source_root': str(source_root),
            'source_manifest_sha256': file_sha(source_root / 'manifest.json'),
            'source_complete_sha256': file_sha(source_done),
            'model_identity': expected_identity,
            'files': state['files'], 'generation_repeated': False,
            'verification_repeated': False, 'source_resource_times_copied': False,
        })
        os.replace(staged, destination)
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def run_experiment(config, *, resume=False, method=None, base_only=False, base_source=None):
    if base_only and method is not None:
        raise ValueError('base_only cannot select a training method')
    validate_config(config)
    if method is not None and method not in config['methods']:
        raise ValueError('Selected method is absent from the frozen study')
    selected_methods = [] if base_only else ([method] if method is not None else config['methods'])
    selection_requested = method is not None
    splits = {name: read_jsonl(path) for name, path in config['data'].items()}
    if set(splits) != {'train', 'calibration', 'validation', 'eval'}:
        raise ValueError('Use exactly train, calibration, validation and eval data paths')
    assert_disjoint_splits(splits)
    if any(not rows for rows in splits.values()):
        raise ValueError('Every declared split must be nonempty')
    for name, count in config.get('data_limits', {}).items():
        if name not in splits or type(count) is not int or not 1 <= count <= len(splits[name]):
            raise ValueError(f'Invalid data_limits.{name}')
        ordered = sorted(splits[name], key=lambda row: row['task_id'])
        random.Random(config.get('data_seed', 42)).shuffle(ordered)
        splits[name] = ordered[:count]
    from .transfer_diagnostics import (
        transfer_settings, should_evaluate, validate_development_tasks,
        evaluate_state, pre_stages_sealed, post_reference_nll,
        collect_round_report,
    )
    transfer_diag = transfer_settings(config)
    if transfer_diag is not None:
        validate_development_tasks(
            splits['validation'], splits['train'], splits['calibration'], splits['eval'],
            expected=transfer_diag['validation_task_count'])
    diagnostic_tasks, diagnostic_samples, diagnostic_evaluation = _diagnostic_protocol(config, splits['eval'])
    evaluation = dict(config.get('evaluation', {}))
    runtime_identity = {**execution_runtime_identity(evaluation),
                        **_preflight_verification(evaluation)}
    training_runtime = training_runtime_identity()
    if runtime_identity.get('docker_image_id'):
        # Execute the inspected content, even if its mutable tag moves mid-run.
        evaluation['docker_image'] = runtime_identity['docker_image_id']
        diagnostic_evaluation['docker_image'] = runtime_identity['docker_image_id']
    root = Path(config['output_dir'])
    source_hashes = {p.name: file_sha(p) for p in Path(__file__).parent.glob('*.py')}
    fingerprint = stable_hash({'config': config,
                               'data': {k: file_sha(p) for k, p in config['data'].items()},
                               'implementation': source_hashes,
                               'evaluation_runtime': runtime_identity,
                               'training_runtime': training_runtime})
    manifest_path = root / 'manifest.json'
    local_base = Path(config['model']['name'])
    local_base_fingerprint = checkpoint_fingerprint(local_base) if local_base.is_dir() else None
    fingerprint = stable_hash([fingerprint, local_base_fingerprint])
    if manifest_path.exists():
        if not resume:
            raise FileExistsError('Experiment exists; use --resume or a new output_dir')
        if json.loads(manifest_path.read_text())['fingerprint'] != fingerprint:
            raise ValueError('Configuration, dataset, implementation or runtime changed; use a new output_dir')
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError('Existing experiment directory has no manifest')
        atomic_json(manifest_path, {'fingerprint': fingerprint, 'config': config,
                    'implementation_hashes': source_hashes, 'python': platform.python_version(),
                    'torch': training_runtime['torch_version'], 'status': 'initialized',
                    'evaluation_runtime': runtime_identity,
                    'training_runtime': training_runtime,
                    'dependencies': training_runtime['dependencies'],
                    'selected_task_ids': {k: [t['task_id'] for t in rows] for k, rows in splits.items()},
                    'generation_diagnostic_task_ids': [t['task_id'] for t in diagnostic_tasks],
                    'generation_diagnostic_samples': diagnostic_samples,
                    'local_base_fingerprint': local_base_fingerprint})
    seed = int(config.get('seed', 42))
    for name, rows in {**splits, 'generation_diagnostic': diagnostic_tasks}.items():
        snapshot = root / 'tasks' / f'{name}.jsonl'
        if snapshot.exists() and stable_hash(read_jsonl(snapshot)) != stable_hash(rows):
            raise ValueError(f'Selected task snapshot changed: {snapshot}')
        if not snapshot.exists():
            write_jsonl(snapshot, rows)
    gen = config.get('generation', {})
    eval_gen = {k: v for k, v in gen.items() if k not in {'train_samples', 'eval_samples', 'training_decoder_overrides'}}
    eval_gen['samples'] = gen.get('eval_samples', 64)
    train_gen = {**eval_gen, 'samples': gen.get('train_samples', 1)}
    cal = config.get('calibration', {})
    # Opt-in matched-reference comparison: classical soft spectrum sees the
    # same fitted references as learned gains, never its separate guard answers.
    fixed_cal = ({**cal, 'max_examples': cal['matched_reference_fit_examples']}
                 if 'spectral_learned' in config['methods']
                 and cal.get('matched_reference_fit_examples') is not None else cal)
    started = time.monotonic()
    base_path = root / 'base' / 'evaluation.jsonl'
    # Base evaluated once; the same completions form the reference for every arm.
    base_done = root / 'base' / 'complete.json'
    if base_source is not None and not base_done.exists() and not base_path.parent.exists():
        _reuse_base_evaluation(
            base_source, root, config, json.loads(manifest_path.read_text()),
            splits['eval'], evaluation, eval_gen, seed)
    if not base_done.exists():
        with record_stage(base_path.parent, 'model_loading'):
            model, tokenizer = load_model(config['model'])
        revision = getattr(model.config, '_commit_hash', None)
        identity = stable_hash([config['model'], revision, local_base_fingerprint])
        with record_stage(base_path.parent, 'evaluation'):
            base_records = generate_to_file(model, tokenizer, splits['eval'], base_path, eval_gen,
                                            seed=seed, model_identity=identity, resume=resume)
            evaluate_file(splits['eval'], base_records, base_path, evaluation,
                          expected_samples=eval_gen['samples'], seed=seed)
        atomic_json(base_done, {'evaluation_sha': file_sha(base_path), 'model_identity': identity,
                                'resolved_revision': revision, 'integrity_schema': 2,
                                'files': _base_output_hashes(base_path, evaluation)})
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        _validate_base_outputs(base_done, base_path, splits['eval'], evaluation, eval_gen['samples'], seed)
    base_state = json.loads(base_done.read_text())
    base_identity = base_state['model_identity']
    model_settings = dict(config['model'])
    if base_state.get('resolved_revision'):
        model_settings['revision'] = base_state['resolved_revision']
    for method in selected_methods:
        previous_checkpoint = None
        previous_directory = None
        identity = base_identity
        for round_index in range(1, config.get('rounds', 1) + 1):
            directory = root / method / f'round_{round_index}'
            marker = directory / 'complete.json'
            checkpoint = directory / 'model'
            trained = (checkpoint / 'training_stats.json').exists()
            if method == 'spectral_learned' and (marker.exists() or trained):
                from .gain_pipeline import validate_saved_learned_round
                validate_saved_learned_round(
                    directory, identity, cal, splits['calibration'], splits['train'],
                    seed=seed, round_index=round_index)
            if marker.exists():
                state = json.loads(marker.read_text())
                if any(not (directory / name).exists() or file_sha(directory / name) != digest
                       for name, digest in state['files'].items()):
                    raise ValueError(f'Completed round integrity failure: {directory}')
                if checkpoint.is_dir():
                    previous_checkpoint = checkpoint
                    previous_directory = directory
                identity = state['model_identity']
                continue
            directory.mkdir(parents=True, exist_ok=True)
            print(f'[{method}] round {round_index}: {"resume" if resume else "start"}', flush=True)
            require_predecessor(root, method, round_index, previous_checkpoint, trained=trained)
            if local_base_fingerprint and checkpoint_fingerprint(local_base) != local_base_fingerprint:
                raise ValueError('Base model/tokenizer changed during this experiment')
            with record_stage(directory, 'model_loading'):
                model, tokenizer = load_model(model_settings, checkpoint if trained else previous_checkpoint)
            if trained and not (directory / 'training_stats.json').exists():
                atomic_json(directory / 'training_stats.json', json.loads(
                    (checkpoint / 'training_stats.json').read_text()))
            if trained and config.get('diagnostics', {}).get('operator_probe'):
                from .operator_probe import validate_probe_receipt
                validate_probe_receipt(directory, identity)
            if trained and transfer_diag is not None and should_evaluate(config, round_index):
                # The saved student cannot recreate its pre-SFT policy states.
                pre_stages_sealed(
                    directory / 'transfer_gap', config=config,
                    tasks=splits['validation'], evaluation=evaluation,
                    identity=identity, round_index=round_index, seed=seed)
            if not trained:
                operators = None
                selected_identity = False
                if method == 'spectral_learned':
                    from .gain_pipeline import calibrate_learned_round
                    operators, covariances, gain_audit, gain_provenance = calibrate_learned_round(
                        model, tokenizer, splits['calibration'], splits['train'], cal, gen,
                        directory, identity, seed=seed, round_index=round_index, resume=resume)
                    selected_identity = gain_audit['selected_identity']
                    direct_scalar = cal.get('gain_learning', {}).get('parameterization') == 'per_module_scalar'
                    calibration_file = gain_provenance.get('calibration_file', 'calibration.pt')
                    atomic_json(directory / 'calibration_provenance.json', {
                        'mode': ('direct_per_module_scalar_reference_fit' if direct_scalar else
                                 'reestimated_fit_reference_learned_gains'),
                        'calibration_round': round_index, 'calibration_model_identity': identity,
                        'student_model_identity': identity, 'method': method, 'seed': seed,
                        'calibration_path': str((directory / calibration_file).relative_to(root)),
                        'calibration_sha256': gain_provenance['calibration_sha256'],
                        'target_metadata_sha256': gain_provenance.get('target_metadata_sha256'),
                        'geometry_kind': gain_provenance.get('geometry_kind', 'reference_covariance'),
                        'gain_parameterization': ('per_module_scalar' if direct_scalar else 'spectral'),
                        'covariance_computed': not direct_scalar,
                        'calibration_task_ids': gain_provenance['fit_task_ids'],
                        'guard_task_ids': gain_provenance['guard_task_ids'],
                        'reference_policy': gain_provenance['reference_policy'],
                        'tau': None, 'tau_mode': None, 'tau_decay': None,
                        'operator_source': ('current_round_direct_scalar_gain_fit' if direct_scalar else
                                            'current_round_full_spectrum_gain_fit'),
                        'operator_sha256': gain_provenance['operator_sha256'],
                        'selected_identity': selected_identity,
                        'gain_provenance_file': 'gain_provenance.json',
                        'intervention_lifetime': gain_provenance['intervention_lifetime'],
                    })
                    operator_diagnostics = _operator_diagnostics(
                        model, operators, covariances, method, cal, round_index=round_index,
                        folding_applied=not selected_identity)
                    for diagnostics in operator_diagnostics.values():
                        diagnostics['gain_parameterization'] = ('per_module_scalar' if direct_scalar else 'spectral')
                        diagnostics['geometry_kind'] = gain_provenance.get('geometry_kind', 'reference_covariance')
                        if 'kl_matching' in gain_audit:
                            diagnostics['output_kl_matched'] = gain_audit['kl_matching'].get('matched') is True
                            diagnostics['output_kl_target'] = gain_audit['kl_matching'].get('target_kl')
                    atomic_json(directory / 'operator_diagnostics.json', operator_diagnostics)
                    if cal.get('kl_matching') is not None and gain_audit.get('kl_matching', {}).get('matched') is not True:
                        raise ValueError('Actual probe-KL matching failed; receipts retained and this matched branch '
                                         'stops before generation or SFT')
                elif method not in {'plain', 'ssd'}:
                    reestimate = cal.get('reestimate_each_round', True)
                    calibration_path = (directory if reestimate else root / method / 'round_1') / 'calibration.pt'
                    calibration_identity = identity if reestimate else base_identity
                    if not reestimate and round_index > 1 and not calibration_path.exists():
                        raise ValueError('Fixed geometry requires the saved round-1 calibration; do not fit it on a later checkpoint')
                    no_calibration = (fixed_cal.get('calibration_mode') == 'none'
                                      and method in {'random_soft', 'isotropic_soft'})
                    if no_calibration:
                        from .spectral import target_modules
                        covariances = {name: {'covariance': torch.eye(
                            model.get_submodule(name).out_features, dtype=torch.float64)}
                            for name in target_modules(model, layers=fixed_cal.get('layers'))}
                    else:
                        with record_stage(directory, 'calibration'):
                            covariances = _calibrate(model, tokenizer, splits['calibration'], fixed_cal,
                                                     calibration_path, calibration_identity)
                    entropy_ratio = None
                    if reestimate and cal.get('tau_mode') == 'adaptive':
                        entropy_ref_path = root / method / 'spectral_entropy_ref.json'
                        entropy_t = _spectral_entropy(covariances)
                        if entropy_t is None:
                            raise ValueError('adaptive tau requires a nonempty calibration spectrum')
                        if round_index == 1:
                            atomic_json(entropy_ref_path, {'spectral_entropy': entropy_t})
                            entropy_ratio = 1.0
                        else:
                            if not entropy_ref_path.exists():
                                raise ValueError('adaptive tau requires the saved round-1 spectral entropy reference')
                            entropy_ref = json.loads(entropy_ref_path.read_text())['spectral_entropy']
                            entropy_ratio = entropy_t / entropy_ref
                    fixed_operator_path = root / method / 'round_1' / 'fixed_operators.pt'
                    operators = (_operators(covariances, method, fixed_cal, seed,
                                            round_index=round_index, entropy_ratio=entropy_ratio) if reestimate else
                                 _fixed_operators(covariances, method, fixed_cal, seed, fixed_operator_path,
                                                   calibration_path, require_existing=round_index > 1))
                    atomic_json(directory / 'calibration_provenance.json', {
                        'mode': 'none' if no_calibration else ('reestimated' if reestimate else 'fixed_round_1'),
                        'calibration_round': None if no_calibration else (round_index if reestimate else 1),
                        'calibration_model_identity': None if no_calibration else calibration_identity,
                        'student_model_identity': identity,
                        'calibration_path': None if no_calibration else str(calibration_path.relative_to(root)),
                        'calibration_sha256': None if no_calibration else file_sha(calibration_path),
                        'tau': _tau_for_round(cal, round_index, entropy_ratio=entropy_ratio) if reestimate else float(cal.get('tau', 1)),
                        'tau_decay': cal.get('tau_decay'),
                        'tau_mode': cal.get('tau_mode'),
                        'spectral_entropy_ratio': entropy_ratio,
                        'method': method, 'seed': seed,
                        'calibration_task_ids': [] if no_calibration else [
                            task['task_id'] for task in splits['calibration'][:int(fixed_cal.get('max_examples', 50))]],
                        'reference_policy': 'none_identity_covariance' if no_calibration else
                                            'same_fixed_training_reference_subset_every_round',
                        'operator_sha256': _operator_fingerprints(operators),
                        'operator_source': 'identity_covariance_no_calibration' if no_calibration else
                                           ('current_round_geometry' if reestimate else 'saved_round_1_matrices'),
                        'fixed_operator_path': None if reestimate else str(fixed_operator_path.relative_to(root)),
                        'intervention_lifetime': 'generation_only_restored_before_sft_and_native_evaluation',
                    })
                    atomic_json(directory / 'operator_diagnostics.json', _operator_diagnostics(
                        model, operators, covariances, method, cal,
                        round_index=round_index if reestimate else 1,
                        entropy_ratio=entropy_ratio))
                from .spectral import folded_operators
                if config.get('diagnostics', {}).get('operator_probe'):
                    from .operator_probe import observe_operator_response
                    observe_operator_response(
                        model, tokenizer, splits['train'], operators, directory,
                        config=config, identity=identity, method=method,
                        round_index=round_index, seed=seed,
                        selected_identity=selected_identity, resume=resume)
                if transfer_diag is not None and should_evaluate(config, round_index):
                    development = directory / 'transfer_gap'
                    evaluate_state(
                        model, tokenizer, splits['validation'], development / 'pre_native',
                        config=config, evaluation=evaluation, identity=identity,
                        role='pre_native', round_index=round_index, seed=seed, resume=resume)
                    with (folded_operators(model, operators)
                          if operators is not None and not selected_identity else nullcontext()):
                        evaluate_state(
                            model, tokenizer, splits['validation'], development / 'pre_spectral',
                            config=config, evaluation=evaluation, identity=identity,
                            role='pre_spectral', round_index=round_index, seed=seed, resume=resume)
                training_settings = dict(train_gen)
                if method == 'ssd':
                    training_settings.update({'temperature': 1.5, 'top_p': .8, 'top_k': 20})
                elif gen.get('training_decoder_overrides') is not None:
                    training_settings.update(gen['training_decoder_overrides'])
                # Do not leak this control into held-out evaluation generation.
                training_settings.pop('training_decoder_overrides', None)
                with (folded_operators(model, operators)
                      if operators is not None and not selected_identity else nullcontext()):
                    with record_stage(directory, 'training_generation'):
                        records = generate_to_file(model, tokenizer, splits['train'], directory / 'train.jsonl',
                                                    training_settings, seed=seed, model_identity=identity,
                                                    method=method, round_index=round_index, stage='training', resume=resume)
                    if config.get('diagnostics', {}).get('evaluate_generation_policy', True):
                        diagnostic_path = directory / 'generation_policy.jsonl'
                        diagnostic_settings = {**training_settings, 'samples': diagnostic_samples}
                        with record_stage(directory, 'generation_policy'):
                            diagnostics = generate_to_file(model, tokenizer, diagnostic_tasks, diagnostic_path,
                                                            diagnostic_settings, seed=seed, model_identity=identity,
                                                            method=method, round_index=round_index,
                                                            stage='evaluation', resume=resume)
                            evaluate_file(diagnostic_tasks, diagnostics, diagnostic_path, diagnostic_evaluation,
                                          expected_samples=diagnostic_samples, seed=seed)
                # Weight folding has been restored before this function is called.
                sft_tasks, sft_records = splits['train'], records
                if config.get('train', {}).get('fixed_anchor_replay', False):
                    anchor_tasks, anchor_records = _anchor_replay_records(
                        splits['calibration'], cal, round_index=round_index)
                    sft_tasks = list(splits['train']) + anchor_tasks
                    sft_records = list(records) + anchor_records
                    write_jsonl(directory / 'anchor_replay.jsonl', anchor_records)
                    atomic_json(directory / 'anchor_replay_provenance.json', {
                        'control': 'plain_self_training_plus_fixed_supervised_anchor_replay',
                        'anchor_task_ids': [task['task_id'] for task in anchor_tasks],
                        'anchor_reference_sha256': stable_hash([
                            [task['task_id'], task['prompt'], task['reference']] for task in anchor_tasks]),
                        'anchor_records_added': len(anchor_records),
                        'synthetic_records_retained': len(records),
                        'all_synthetic_records_retained': True, 'quality_filtering': False,
                        'anchor_copies_in_corpus': 1,
                        'anchor_reference_policy': 'full_reference_completion',
                        'anchor_loss_scope': config.get('train', {}).get('loss_scope', 'all'),
                        'calibration_span_mode': cal.get('span_mode', 'completion'),
                        'exposure_policy': 'same_sft_epoch_or_token_budget_protocol_as_full_combined_corpus',
                        'information_access_control': 'same_reference_tasks; label_scope_can_differ',
                        'compute_matched_by_default': False,
                    })
                with record_stage(directory, 'sft'):
                    model, stats = train_on_records(model, tokenizer, sft_tasks, sft_records,
                                                    config.get('train', {}), checkpoint, seed=seed + round_index)
                atomic_json(directory / 'training_stats.json', stats)
            if transfer_diag is not None:
                reference_gap = {'available': False, 'reason': 'not_a_learned_gain_arm'}
                if method == 'spectral_learned':
                    gain_audit = json.loads((directory / 'learned_gains.json').read_text())
                    nll_path = directory / 'reference_transfer_nll.json'
                    if nll_path.is_file():
                        reference_gap = json.loads(nll_path.read_text())
                    else:
                        with record_stage(directory, 'post_reference_nll'):
                            reference_gap = post_reference_nll(
                                model, tokenizer, splits['calibration'], cal, gain_audit)
                        atomic_json(nll_path, reference_gap)
                if should_evaluate(config, round_index):
                    dev_root = directory / 'transfer_gap'
                    pre_stages_sealed(
                        dev_root, config=config, tasks=splits['validation'],
                        evaluation=evaluation, identity=identity,
                        round_index=round_index, seed=seed)
                    post_identity = stable_hash(
                        [identity, method, round_index, checkpoint_fingerprint(checkpoint)])
                    evaluate_state(
                        model, tokenizer, splits['validation'], dev_root / 'post_native',
                        config=config, evaluation=evaluation, identity=post_identity,
                        role='post_native', round_index=round_index, seed=seed, resume=resume)
                    collect_round_report(
                        dev_root, reference_gap, seed=seed,
                        bootstrap_samples=int(evaluation.get('bootstrap_samples', 2000)))
            eval_path = directory / 'evaluation.jsonl'
            model_identity = stable_hash([identity, method, round_index, checkpoint_fingerprint(checkpoint)])
            with record_stage(directory, 'post_training_evaluation'):
                records = generate_to_file(model, tokenizer, splits['eval'], eval_path, eval_gen,
                                            seed=seed, model_identity=model_identity, method=method,
                                            round_index=round_index, stage='evaluation', resume=resume)
                evaluate_file(splits['eval'], records, eval_path, evaluation,
                              expected_samples=eval_gen['samples'], seed=seed)
            files = {str(p.relative_to(directory)): file_sha(p)
                     for p in directory.rglob('*') if p.is_file() and '.parts' not in str(p)
                     and p.name != 'complete.json'}
            atomic_json(marker, {'status': 'completed', 'model_identity': model_identity, 'files': files})
            if config.get('checkpoint_retention', 'all') == 'latest' and previous_directory is not None:
                _prune_completed_checkpoint(previous_directory)
            previous_checkpoint, identity = checkpoint, model_identity
            previous_directory = directory
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result = {'status': 'completed', 'output_dir': str(root), 'methods': selected_methods,
              'rounds': 0 if base_only else config.get('rounds', 1), 'elapsed_this_invocation_seconds': time.monotonic() - started,
              'verification': 'pending' if evaluation.get('backend') == 'none' else 'completed'}
    status_name = 'run_status.base.json' if base_only else (
        f'run_status.{selected_methods[0]}.json' if selection_requested else 'run_status.json')
    atomic_json(root / status_name, result)
    return result
