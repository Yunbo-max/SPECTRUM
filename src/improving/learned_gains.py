"""Finite, reference-calibrated full-spectrum gains for native text models.

This is a bounded numerical solver, not a global optimizer or a guarantee about
unseen tasks. The frozen model and current spectral basis are never trained here.
Only gains are fitted; the held-out reference guard is used once, at the end.
The final operator is rechecked through the actual weight-folding implementation.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .spectral import _covariance_eigh, _native_linear, folded_operators


CORE_DEFAULTS = {
    'max_steps': 8,
    'learning_rate': 0.1,
    'min_gain': 0.1,
    'kl_budget': 0.02,
    'max_backtracks': 8,
    'backtrack_factor': 0.5,
    'min_improvement': 1e-6,
    'guard_tolerance': 0.0,
    'degeneracy_rtol': 1e-7,
    'degeneracy_atol': 1e-12,
    'kl_chunk_tokens': 32,
    # Gain-basis controls for the reviewer-direction 2x2 design:
    # reference = eigh(reference-gradient covariance) basis (default, historical)
    # random    = seeded Haar basis, same learned gain fitting
    # isotropic = learn per-direction gains, deploy their mean as a uniform
    #             scalar (documented approximation of a learned scalar)
    'basis_mode': 'reference',
    'basis_seed': 43,
    # Direct scalar fitting is a separate optimization parameterization. It
    # does not construct reference geometry or average a fitted gain vector.
    'parameterization': 'spectral',
}
NUMERICAL_TOLERANCE = 1e-6
KL_MATCH_DEFAULTS = {
    'absolute_tolerance': 1e-5,
    'relative_tolerance': 0.02,
    'grid_points': 9,
    'max_refinements': 12,
}
KL_MATCH_BINDING_DEFAULTS = {
    'expected_source_operator_sha256': None,
    'expected_source_selected_kl': None,
}


def validate_kl_matching_settings(settings):
    """Validate an optional, explicitly targeted finite measured-KL search."""
    if settings is None:
        return None
    if not isinstance(settings, Mapping) or 'target_kl' not in settings:
        raise ValueError('calibration.kl_matching requires a target_kl mapping')
    unknown = set(settings) - (set(KL_MATCH_DEFAULTS) | set(KL_MATCH_BINDING_DEFAULTS) | {'target_kl'})
    if unknown:
        raise ValueError(f'Unknown kl_matching settings: {sorted(unknown)}')
    result = {**KL_MATCH_DEFAULTS, **KL_MATCH_BINDING_DEFAULTS, **settings}
    for name in ('target_kl', 'absolute_tolerance', 'relative_tolerance'):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'kl_matching.{name} must be finite and nonnegative')
        result[name] = float(value)
    if result['relative_tolerance'] >= 1:
        raise ValueError('kl_matching.relative_tolerance must be below one')
    for name, minimum in (('grid_points', 2), ('max_refinements', 0)):
        if type(result[name]) is not int or result[name] < minimum:
            raise ValueError(f'kl_matching.{name} must be an integer >= {minimum}')
    hashes = result['expected_source_operator_sha256']
    if hashes is not None:
        if (not isinstance(hashes, Mapping) or not hashes
                or any(not isinstance(name, str) or not name
                       or not isinstance(digest, str) or len(digest) != 64
                       or any(character not in '0123456789abcdef' for character in digest)
                       for name, digest in hashes.items())):
            raise ValueError('kl_matching.expected_source_operator_sha256 requires per-module SHA256 values')
        result['expected_source_operator_sha256'] = dict(hashes)
    expected_kl = result['expected_source_selected_kl']
    if expected_kl is not None:
        if (isinstance(expected_kl, bool) or not isinstance(expected_kl, (int, float))
                or not math.isfinite(expected_kl) or expected_kl < 0):
            raise ValueError('kl_matching.expected_source_selected_kl must be finite and nonnegative')
        result['expected_source_selected_kl'] = float(expected_kl)
    return result


def validate_gain_settings(settings: Mapping[str, Any] | None = None) -> dict:
    """Validate solver settings only; probe generation belongs to the pipeline."""
    if settings is None:
        settings = {}
    if not isinstance(settings, Mapping):
        raise ValueError('gain_learning solver settings must be a mapping')
    unknown = set(settings) - set(CORE_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown gain_learning solver settings: {sorted(unknown)}')
    result = {**CORE_DEFAULTS, **settings}
    for name, minimum in (('max_steps', 1), ('max_backtracks', 0), ('kl_chunk_tokens', 1)):
        if type(result[name]) is not int or result[name] < minimum:
            raise ValueError(f'gain_learning.{name} must be an integer >= {minimum}')
    for name in set(CORE_DEFAULTS) - {'max_steps', 'max_backtracks', 'kl_chunk_tokens',
                                     'basis_mode', 'basis_seed', 'parameterization'}:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'gain_learning.{name} must be finite and numeric')
        result[name] = float(value)
    if result['learning_rate'] <= 0:
        raise ValueError('gain_learning.learning_rate must be positive')
    if not 0 < result['min_gain'] <= 1:
        raise ValueError('gain_learning.min_gain must be in (0, 1]')
    if not 0 < result['backtrack_factor'] < 1:
        raise ValueError('gain_learning.backtrack_factor must be in (0, 1)')
    for name in ('kl_budget', 'min_improvement', 'guard_tolerance'):
        if result[name] < 0:
            raise ValueError(f'gain_learning.{name} must be nonnegative')
    for name in ('degeneracy_rtol', 'degeneracy_atol'):
        if not 0 <= result[name] < 1:
            raise ValueError(f'gain_learning.{name} must be in [0, 1)')
    # Unknown basis modes fall back to the reference default: other callers
    # (e.g. continual-gain studies) may reuse the gain_learning namespace.
    if result['basis_mode'] not in ('reference', 'random', 'isotropic'):
        result['basis_mode'] = 'reference'
    if isinstance(result['basis_seed'], bool) or not isinstance(result['basis_seed'], int):
        result['basis_seed'] = 43
    if result['parameterization'] not in ('spectral', 'per_module_scalar'):
        raise ValueError('gain_learning.parameterization must be spectral or per_module_scalar')
    if result['parameterization'] == 'per_module_scalar' and result['basis_mode'] != 'reference':
        raise ValueError('per_module_scalar has no direction basis; do not combine it with basis_mode controls')
    return result


def spectral_groups(eigenvalues: Tensor, rtol: float = 1e-7, atol: float = 1e-12) -> Tensor:
    """Tie only numerically equal eigenvalues, not manually chosen spectral bands.

    Tolerances apply to eigenvalues divided by their maximum. Each group is
    compared to its FIRST value, so a chain of small gaps cannot merge a wide
    interval. Exact repeated eigenvalues, including the nullspace, always tie.
    """
    if (not isinstance(eigenvalues, Tensor) or eigenvalues.ndim != 1
            or not eigenvalues.numel() or eigenvalues.is_complex()):
        raise ValueError('eigenvalues must be a nonempty real vector')
    for value in (rtol, atol):
        if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError('spectral equality tolerances must be finite and in [0, 1)')
    values = eigenvalues.detach().to(device='cpu', dtype=torch.float64)
    if (not torch.isfinite(values).all() or bool((values < 0).any())
            or float(values[-1]) <= 0 or bool((values[1:] < values[:-1]).any())):
        raise ValueError('eigenvalues must be finite, sorted, nonnegative, with positive maximum')
    values = (values / values[-1]).tolist()
    groups = [0]
    anchor = values[0]
    group = 0
    for value in values[1:]:
        if abs(value - anchor) > atol + rtol * max(abs(value), abs(anchor)):
            group += 1
            anchor = value
        groups.append(group)
    return torch.tensor(groups, dtype=torch.long)


class SpectralGainLinear(nn.Module):
    """Differentiable row-activation intervention with an exact identity start.

    The residual form h + (h U diag(a-1)) U.T avoids a numerical U U.T
    roundtrip at identity. Native parameters are not modified. Gain coordinates
    are shared only for the supplied eigenvalue-equality groups.
    """

    def __init__(self, linear: nn.Linear, basis: Tensor, group_ids: Tensor):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise TypeError('SpectralGainLinear requires a native torch.nn.Linear')
        d = linear.out_features
        if (not isinstance(basis, Tensor) or basis.is_complex()
                or basis.shape != (d, d) or not torch.isfinite(basis).all()):
            raise ValueError('basis must be a finite square output-dimension matrix')
        if (group_ids.shape != (d,) or group_ids.dtype != torch.long
                or bool((group_ids < 0).any())):
            raise ValueError('group_ids must be nonnegative long indices per direction')
        unique = group_ids.detach().cpu().unique(sorted=True)
        if not torch.equal(unique, torch.arange(len(unique))):
            raise ValueError('group_ids must be contiguous and start at zero')
        self.linear = linear
        dtype = torch.float64 if linear.weight.dtype == torch.float64 else torch.float32
        self.register_buffer('basis', basis.detach().to(device=linear.weight.device, dtype=dtype))
        self.register_buffer('group_ids', group_ids.detach().to(device=linear.weight.device))
        self.gains = nn.Parameter(torch.ones(len(unique), dtype=dtype, device=linear.weight.device))
        self.enabled = True
        self.calls = 0

    def forward(self, inputs: Tensor) -> Tensor:
        self.calls += 1
        native = self.linear(inputs)
        if not self.enabled:
            return native
        displacement = ((native.to(self.basis.dtype) @ self.basis)
                        * (self.gains[self.group_ids] - 1)) @ self.basis.T
        return native + displacement.to(native.dtype)


class ScalarGainLinear(nn.Module):
    """One directly differentiated alpha multiplying a native K/V output.

    There is no covariance, eigendecomposition, direction vector or averaging
    step. The same scalar is applied at every token and output coordinate of
    this module, including its native bias. Alpha starts at exact identity.
    """

    def __init__(self, linear: nn.Linear):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise TypeError('ScalarGainLinear requires a native torch.nn.Linear')
        self.linear = linear
        dtype = torch.float64 if linear.weight.dtype == torch.float64 else torch.float32
        self.gains = nn.Parameter(torch.ones(1, dtype=dtype, device=linear.weight.device))
        self.enabled = True
        self.calls = 0

    def forward(self, inputs: Tensor) -> Tensor:
        self.calls += 1
        native = self.linear(inputs)
        if not self.enabled:
            return native
        return (native.to(self.gains.dtype) * self.gains[0]).to(native.dtype)


def forward_kl_sum(native_logits: Tensor, candidate_logits: Tensor, target_mask: Tensor,
                   chunk_tokens: int = 32) -> tuple[float, int, float, int]:
    """Full-vocabulary KL(native || candidate) on exactly the selected positions.

    Native logits may reside on CPU. At most one token chunk is converted to
    working precision on the candidate device. Returns sum, count, minimum raw
    token KL, and number of tiny negative roundoff values clamped to zero.
    """
    if (not isinstance(native_logits, Tensor) or not isinstance(candidate_logits, Tensor)
            or not isinstance(target_mask, Tensor)
            or native_logits.ndim < 2 or native_logits.shape != candidate_logits.shape
            or not native_logits.is_floating_point() or not candidate_logits.is_floating_point()
            or native_logits.shape[-1] < 1
            or target_mask.shape != native_logits.shape[:-1] or target_mask.dtype != torch.bool):
        raise ValueError('KL logits must match and target_mask must match their leading dimensions')
    if type(chunk_tokens) is not int or chunk_tokens < 1:
        raise ValueError('chunk_tokens must be a positive integer')
    positions = target_mask.detach().reshape(-1).nonzero(as_tuple=False).flatten().cpu()
    if not positions.numel():
        raise ValueError('KL probe has no selected next-token positions')
    vocab = native_logits.shape[-1]
    native = native_logits.detach().reshape(-1, vocab)
    candidate = candidate_logits.detach().reshape(-1, vocab)
    dtype = torch.float64 if candidate.dtype == torch.float64 else torch.float32
    total, minimum, clamped = 0.0, math.inf, 0
    for start in range(0, positions.numel(), chunk_tokens):
        ids = positions[start:start + chunk_tokens]
        left = native.index_select(0, ids.to(native.device)).to(device=candidate.device, dtype=dtype)
        right = candidate.index_select(0, ids.to(candidate.device)).to(dtype=dtype)
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise FloatingPointError('nonfinite native or intervened probe logits')
        lp, lq = F.log_softmax(left, dim=-1), F.log_softmax(right, dim=-1)
        token_kl = (lp.exp() * (lp - lq)).sum(dim=-1)
        if not torch.isfinite(token_kl).all():
            raise FloatingPointError('nonfinite full-vocabulary probe KL')
        minimum = min(minimum, float(token_kl.min()))
        if float(token_kl.min()) < -NUMERICAL_TOLERANCE:
            raise ValueError('negative probe KL exceeds the numerical tolerance')
        clamped += int((token_kl < 0).sum())
        total += float(token_kl.clamp_min(0).sum())
    return total, positions.numel(), minimum, clamped


def _examples(batches: Iterable[Mapping[str, Tensor]], role: str) -> list[dict]:
    result = []
    for batch in batches:
        if not isinstance(batch, Mapping) or not all(k in batch for k in ('input_ids', 'attention_mask', 'labels')):
            raise ValueError(f'{role} batches require input_ids, attention_mask, labels')
        ids, mask, labels = (batch[k] for k in ('input_ids', 'attention_mask', 'labels'))
        if (not all(isinstance(t, Tensor) and t.ndim == 2 for t in (ids, mask, labels))
                or ids.shape != mask.shape or ids.shape != labels.shape or ids.shape[1] < 2
                or ids.dtype not in (torch.int32, torch.int64)
                or labels.dtype not in (torch.int32, torch.int64)):
            raise ValueError(f'{role} tensors must have matching [batch, sequence>=2] shapes and integer IDs/labels')
        if (not bool(((mask == 0) | (mask == 1)).all()) or bool((ids < 0).any())
                or bool(((labels < 0) & (labels != -100)).any())):
            raise ValueError(f'{role} contains invalid masks or token IDs')
        for index in range(ids.shape[0]):
            one = {k: batch[k][index:index + 1].detach().to(device='cpu', dtype=torch.long).clone()
                   for k in ('input_ids', 'attention_mask', 'labels')}
            valid = one['attention_mask'].bool()
            target_mask = valid[:, :-1] & valid[:, 1:] & (one['labels'][:, 1:] != -100)
            count = int(target_mask.sum())
            if not count:
                raise ValueError(f'each {role} example must have a selected nonpadding next-token target')
            one['target_mask'] = target_mask
            one['target_count'] = count
            result.append(one)
    if not result:
        raise ValueError(f'{role} must contain at least one example')
    return result


@contextmanager
def _frozen_native(model):
    if getattr(model, 'is_gradient_checkpointing', False):
        raise ValueError('Disable gradient checkpointing before learned-gain calibration; it is a separate frozen-model stage')
    parameters = [(p, p.requires_grad) for p in model.parameters()]
    states = [(m, m.training) for m in model.modules()]
    configs = []
    config = getattr(model, 'config', None)
    for item in (config, getattr(config, 'text_config', None)):
        if item is not None and hasattr(item, 'use_cache') and not any(item is c for c, _ in configs):
            configs.append((item, item.use_cache))
    try:
        model.eval()
        for p, _ in parameters:
            p.requires_grad_(False)
        for item, _ in configs:
            item.use_cache = False
        yield
    finally:
        for p, requires_grad in parameters:
            p.requires_grad_(requires_grad)
        for module, training in states:
            module.training = training
        for item, use_cache in configs:
            item.use_cache = use_cache


@contextmanager
def _installed(model, wrappers):
    replaced = []
    try:
        for name, wrapper in wrappers.items():
            parent_name, _, leaf = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            original = getattr(parent, leaf)
            replaced.append((parent, leaf, original))
            setattr(parent, leaf, wrapper)
        yield
    finally:
        for parent, leaf, original in reversed(replaced):
            setattr(parent, leaf, original)


@contextmanager
def _enabled(wrappers, value):
    previous = [(wrapper, wrapper.enabled) for wrapper in wrappers.values()]
    try:
        for wrapper, _ in previous:
            wrapper.enabled = value
        yield
    finally:
        for wrapper, enabled in previous:
            wrapper.enabled = enabled


def _logits(model, example, wrappers=None):
    device = model.get_input_embeddings().weight.device
    if wrappers is not None:
        for wrapper in wrappers.values():
            wrapper.calls = 0
    output = model(input_ids=example['input_ids'].to(device),
                   attention_mask=example['attention_mask'].to(device), use_cache=False)
    logits = output.logits if hasattr(output, 'logits') else output['logits']
    if logits.ndim != 3 or logits.shape[:2] != example['input_ids'].shape:
        raise ValueError('model logits must preserve [batch, sequence] dimensions')
    if wrappers is not None and any(wrapper.calls != 1 for wrapper in wrappers.values()):
        raise ValueError('each learned-gain target must execute exactly once per example')
    return logits


def _nll(logits, example):
    mask = example['target_mask'].to(logits.device)
    selected = logits[:, :-1][mask]
    labels = example['labels'][:, 1:].to(logits.device)[mask]
    if not torch.isfinite(selected).all():
        raise FloatingPointError('nonfinite selected reference logits')
    dtype = torch.float64 if selected.dtype == torch.float64 else torch.float32
    loss = F.cross_entropy(selected.to(dtype), labels, reduction='mean')
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite reference NLL')
    return loss


def _mean_nll(model, examples, wrappers=None):
    with torch.no_grad():
        return sum(float(_nll(_logits(model, example, wrappers), example))
                   for example in examples) / len(examples)


def _fit_gradient(model, examples, wrappers):
    parameters = [wrapper.gains for wrapper in wrappers.values()]
    total = [torch.zeros_like(p) for p in parameters]
    with torch.enable_grad():
        for example in examples:
            loss = _nll(_logits(model, example, wrappers), example) / len(examples)
            if not loss.requires_grad:
                # Every selected gain may be disconnected from this example's
                # target. Its derivative is then exactly zero, not an error.
                continue
            grads = torch.autograd.grad(loss, parameters, allow_unused=True)
            for accumulator, gradient in zip(total, grads):
                if gradient is not None:
                    if not torch.isfinite(gradient).all():
                        raise FloatingPointError('nonfinite gain gradient')
                    accumulator.add_(gradient.detach())
    return total


def _probe_kl(model, examples, chunk_tokens, *, wrappers=None, operators=None):
    total, count, minimum, clamped = 0.0, 0, math.inf, 0
    with torch.no_grad():
        for example in examples:
            if wrappers is not None:
                with _enabled(wrappers, False):
                    native = _logits(model, example, wrappers)[:, :-1].detach().to('cpu')
                with _enabled(wrappers, True):
                    candidate = _logits(model, example, wrappers)[:, :-1]
            else:
                native = _logits(model, example)[:, :-1].detach().to('cpu')
                with folded_operators(model, operators):
                    candidate = _logits(model, example)[:, :-1]
            value, n, low, negative = forward_kl_sum(native, candidate, example['target_mask'], chunk_tokens)
            total += value
            count += n
            minimum = min(minimum, low)
            clamped += negative
            del native, candidate
    return {'mean': total / count, 'sum': total, 'tokens': count,
            'minimum_raw_token_kl': minimum, 'clamped_negative_tokens': clamped}


def _set_gains(wrappers, values):
    with torch.no_grad():
        for wrapper, value in zip(wrappers.values(), values):
            wrapper.gains.copy_(value)


def fit_learned_operators(model, fit_batches, guard_batches, probe_batches,
                          covariances, settings=None):
    """Fit spectral gains or direct scalars, with deployed-policy checks.

    In ``per_module_scalar`` mode, the historical ``covariances`` argument is
    instead an explicit module-metadata mapping containing ``output_dimension``
    and ``geometry_kind='none_direct_scalar'``. Reference covariance records are
    rejected in that mode; reference examples still supply the fitting loss.

    ``fit`` and ``guard`` require disjoint reference examples (the pipeline binds
    IDs). Probe ``labels`` select rollout target positions only; their values
    are never used as supervised CE targets. All losses average token CE inside
    each example, then average examples. Probe KL averages all selected tokens.

    Gain fitting uses projected, globally max-absolute-gradient-normalized
    descent and finite backtracking. Guard data never chooses an iterate; the
    last accepted fit/probe iterate is checked on the guard, then through the
    actual folded policy. Failure of its fit/guard/KL checks returns identity. Runtime errors
    and invalid native data propagate after state restoration.
    """
    cfg = validate_gain_settings(settings)
    fit = _examples(fit_batches, 'fit')
    guard = _examples(guard_batches, 'guard')
    probe = _examples(probe_batches, 'probe')
    if not isinstance(covariances, Mapping) or not covariances:
        raise ValueError('learned-gain calibration requires nonempty module records')
    scalar = cfg['parameterization'] == 'per_module_scalar'
    bases, eigs, ids, originals = {}, {}, {}, {}
    for name, record in covariances.items():
        originals[name] = _native_linear(model, name)
        if scalar:
            if (not isinstance(record, Mapping) or 'covariance' in record
                    or record.get('geometry_kind') != 'none_direct_scalar'
                    or type(record.get('output_dimension')) is not int
                    or record['output_dimension'] != originals[name].out_features):
                raise ValueError(f'direct scalar requires actual target dimensions without covariance: {name}')
            continue
        _, eigs[name], bases[name] = _covariance_eigh(record['covariance'])
        if bases[name].shape[0] != originals[name].out_features:
            raise ValueError(f'covariance dimension disagrees with target {name}')
        if cfg['basis_mode'] == 'random':
            dim = bases[name].shape[0]
            generator = torch.Generator(device='cpu').manual_seed(cfg['basis_seed'])
            rand_basis, triangular = torch.linalg.qr(torch.randn(
                dim, dim, generator=generator, dtype=torch.float64))
            signs = torch.where(triangular.diagonal() < 0, -1.0, 1.0)
            bases[name] = (rand_basis * signs.unsqueeze(0)).to(bases[name].device)
        ids[name] = spectral_groups(eigs[name], cfg['degeneracy_rtol'], cfg['degeneracy_atol'])
    if len({id(m) for m in originals.values()}) != len(originals):
        raise ValueError('multiple learned-gain names refer to the same module')
    wrappers = {name: (ScalarGainLinear(originals[name]) if scalar else
                       SpectralGainLinear(originals[name], bases[name], ids[name]))
                for name in originals}
    identities = {name: torch.eye(module.out_features, dtype=torch.float64)
                  for name, module in originals.items()}
    zero_kl = {'mean': 0.0, 'sum': 0.0,
               'tokens': sum(x['target_count'] for x in probe),
               'minimum_raw_token_kl': 0.0, 'clamped_negative_tokens': 0}
    audit = {'format_version': 1, 'solver': 'projected_gradient_finite_backtracking',
             'settings': cfg, 'numerical_tolerance': NUMERICAL_TOLERANCE,
             'parameterization': cfg['parameterization'],
             'reference_geometry_used': not scalar,
             'scope': 'generation_only_uniform_sft_unchanged',
             'kl_direction': 'native_to_intervened_full_vocabulary',
             'kl_position_policy': 'selected_causally_shifted_nonpadding_probe_targets',
             'nll_reduction': 'mean_of_per_example_mean_selected_token_nll',
             'guard_policy': 'final_candidate_then_folded_veto_only',
             'examples': {'fit': len(fit), 'guard': len(guard), 'probe': len(probe)},
             'target_tokens': {name: sum(x['target_count'] for x in examples)
                               for name, examples in [('fit', fit), ('guard', guard), ('probe', probe)]},
             'history': [], 'modules': {}, 'selected_identity': True,
             'fallback_reason': None, 'global_optimum_claimed': False}
    with _frozen_native(model):
        native_fit = _mean_nll(model, fit)
        native_guard = _mean_nll(model, guard)
        # Probe native logits must be valid even when fitting returns identity.
        native_probe = _probe_kl(model, probe, cfg['kl_chunk_tokens'], operators={})
        audit['native'] = {'fit_nll': native_fit, 'guard_nll': native_guard, 'probe_kl': native_probe}
        current_fit, current_kl = native_fit, dict(zero_kl)
        accepted_steps, stop_reason = 0, 'maximum_steps_reached'
        with _installed(model, wrappers):
            for step in range(cfg['max_steps']):
                previous = [wrapper.gains.detach().clone() for wrapper in wrappers.values()]
                gradients = _fit_gradient(model, fit, wrappers)
                magnitude = max(float(g.abs().max()) for g in gradients)
                if step == 0:
                    for name, gradient in zip(wrappers, gradients):
                        audit['modules'][name] = {'initial_group_gradient': gradient.cpu().double().tolist()}
                if magnitude == 0:
                    stop_reason = 'zero_gain_gradient'
                    break
                accepted = False
                for backtrack in range(cfg['max_backtracks'] + 1):
                    rate = cfg['learning_rate'] * cfg['backtrack_factor'] ** backtrack
                    candidate = [(old - rate * grad / magnitude).clamp(cfg['min_gain'], 1)
                                 for old, grad in zip(previous, gradients)]
                    item = {'step': step + 1, 'backtrack': backtrack, 'step_size': rate,
                            'gradient_max_abs': magnitude, 'accepted': False}
                    if all(torch.equal(old, new) for old, new in zip(previous, candidate)):
                        item['reason'] = 'projected_step_is_zero'
                        audit['history'].append(item)
                        break
                    _set_gains(wrappers, candidate)
                    try:
                        candidate_fit = _mean_nll(model, fit, wrappers)
                        item['fit_nll'] = candidate_fit
                        if candidate_fit >= current_fit - cfg['min_improvement']:
                            item['reason'] = 'insufficient_fit_improvement'
                        else:
                            kl = _probe_kl(model, probe, cfg['kl_chunk_tokens'], wrappers=wrappers)
                            item['probe_kl'] = kl
                            if kl['mean'] > cfg['kl_budget'] + NUMERICAL_TOLERANCE:
                                item['reason'] = 'probe_kl_budget_exceeded'
                            else:
                                accepted = True
                                accepted_steps += 1
                                current_fit, current_kl = candidate_fit, kl
                                item.update(accepted=True, reason='fit_improved_and_probe_feasible')
                    except FloatingPointError as error:
                        item['reason'] = 'nonfinite_candidate'
                        item['error'] = str(error)
                    audit['history'].append(item)
                    if accepted:
                        break
                if not accepted:
                    _set_gains(wrappers, previous)
                    stop_reason = 'no_accepted_backtracking_step'
                    break
            audit['accepted_steps'] = accepted_steps
            audit['stop_reason'] = stop_reason
            wrapper_guard_error = None
            try:
                wrapper_guard = _mean_nll(model, guard, wrappers)
            except FloatingPointError as error:
                wrapper_guard = None
                wrapper_guard_error = str(error)
            audit['wrapper'] = {'fit_nll': current_fit, 'guard_nll': wrapper_guard,
                                'guard_error': wrapper_guard_error, 'probe_kl': current_kl}
            operators = {}
            for name, wrapper in wrappers.items():
                group_gains = wrapper.gains.detach().cpu().double()
                if scalar:
                    gains = group_gains.expand(originals[name].out_features).clone()
                    operators[name] = identities[name] * group_gains[0]
                    geometry = {'geometry_kind': 'none_direct_scalar',
                                'candidate_scalar': float(group_gains[0])}
                else:
                    gains = group_gains[ids[name]]
                    basis = bases[name]
                    if cfg['basis_mode'] == 'isotropic':
                        gains = torch.full_like(gains, gains.mean())
                    operators[name] = identities[name] + (basis * (gains - 1).unsqueeze(0)) @ basis.T
                    positive = eigs[name][eigs[name] > 0]
                    probabilities = positive / positive.sum()
                    entropy = (float(-(probabilities * probabilities.log()).sum()) / math.log(len(positive))
                               if len(positive) > 1 else 0.0)
                    geometry = {'geometry_kind': 'reference_gradient_second_moment',
                                'eigenvalues': eigs[name].tolist(), 'group_ids': ids[name].tolist(),
                                'covariance_trace': float(eigs[name].sum()),
                                'covariance_lambda_max': float(eigs[name][-1]),
                                'normalized_positive_spectrum_entropy': entropy}
                audit['modules'].setdefault(name, {}).update({
                    'dimension': len(gains), 'gain_parameters': len(group_gains),
                    'parameterization': cfg['parameterization'], **geometry,
                    'candidate_group_gains': group_gains.tolist(), 'candidate_gains': gains.tolist(),
                    'candidate_gain_min': float(gains.min()), 'candidate_gain_max': float(gains.max()),
                    'candidate_gain_mean': float(gains.mean()),
                })
        if wrapper_guard_error is not None:
            audit['fallback_reason'] = 'nonfinite_wrapper_guard'
            audit['folded_candidate'] = None
        elif wrapper_guard > native_guard + cfg['guard_tolerance'] + NUMERICAL_TOLERANCE:
            audit['fallback_reason'] = 'wrapper_guard_deteriorated'
            audit['folded_candidate'] = None
        elif not accepted_steps:
            audit['fallback_reason'] = 'no_feasible_improving_update'
            audit['folded_candidate'] = None
        else:
            try:
                with folded_operators(model, operators):
                    actual_fit = _mean_nll(model, fit)
                    actual_guard = _mean_nll(model, guard)
                actual_kl = _probe_kl(model, probe, cfg['kl_chunk_tokens'], operators=operators)
                audit['folded_candidate'] = {'fit_nll': actual_fit, 'guard_nll': actual_guard,
                                             'probe_kl': actual_kl}
                failed = []
                if actual_fit >= native_fit - cfg['min_improvement']:
                    failed.append('folded_fit_not_improved')
                if actual_guard > native_guard + cfg['guard_tolerance'] + NUMERICAL_TOLERANCE:
                    failed.append('folded_guard_deteriorated')
                if actual_kl['mean'] > cfg['kl_budget'] + NUMERICAL_TOLERANCE:
                    failed.append('folded_probe_kl_budget_exceeded')
                audit['selected_identity'] = bool(failed)
                audit['fallback_reason'] = ','.join(failed) if failed else None
            except FloatingPointError as error:
                audit['folded_candidate'] = {'error': str(error)}
                audit['fallback_reason'] = 'nonfinite_folded_candidate'
        if audit['selected_identity']:
            operators = identities
            audit['selected'] = dict(audit['native'])
        else:
            audit['selected'] = dict(audit['folded_candidate'])
        for info in audit['modules'].values():
            info['selected_gains'] = ([1.0] * info['dimension'] if audit['selected_identity']
                                      else info['candidate_gains'])
            if scalar:
                info['selected_scalar'] = 1.0 if audit['selected_identity'] else info['candidate_scalar']
    return operators, audit


def match_operator_kl(model, fit_batches, guard_batches, probe_batches, operators,
                      *, target_kl, settings=None, search_settings=None):
    """Match measured native-to-folded KL on a shared identity path.

    Every module uses ``T(s) = I + s * (T - I)``, with one shared s in [0, 1].
    A finite grid is evaluated before refining locally bracketed intervals;
    global KL monotonicity is neither assumed nor claimed. The closest measured
    candidate is selected using KL only. Its actual folded fit/guard/KL is then
    rechecked once, with no guard-based search for an alternative. Failure
    returns exact identity and ``matched=False``; callers must not label that
    fallback as a successfully matched experimental arm.
    """
    cfg = validate_gain_settings(settings)
    search = dict(search_settings or {})
    if 'target_kl' in search and search['target_kl'] != target_kl:
        raise ValueError('Conflicting KL targets')
    search = validate_kl_matching_settings({**search, 'target_kl': target_kl})
    if any(search[name] is not None for name in KL_MATCH_BINDING_DEFAULTS):
        raise ValueError('Source-bound KL matching must validate receipts through calibrate_learned_round')
    search = {name: value for name, value in search.items() if name not in KL_MATCH_BINDING_DEFAULTS}
    fit = _examples(fit_batches, 'fit')
    guard = _examples(guard_batches, 'guard')
    probe = _examples(probe_batches, 'probe')
    if not isinstance(operators, Mapping) or not operators:
        raise ValueError('KL matching requires nonempty source operators')
    source, identities = {}, {}
    native_modules = []
    for name, operator in operators.items():
        module = _native_linear(model, name)
        native_modules.append(module)
        if (not isinstance(operator, Tensor) or operator.is_complex()
                or operator.shape != (module.out_features,) * 2
                or not torch.isfinite(operator).all()):
            raise ValueError(f'Invalid KL-matching source operator: {name}')
        op = operator.detach().to(device='cpu', dtype=torch.float64).clone()
        if not torch.allclose(op, op.T, atol=1e-9, rtol=1e-7):
            raise ValueError('KL matching requires symmetric contraction operators')
        values = torch.linalg.eigvalsh(op)
        if float(values.min()) < cfg['min_gain'] - NUMERICAL_TOLERANCE or float(values.max()) > 1 + NUMERICAL_TOLERANCE:
            raise ValueError('KL-matching source operator violates the declared gain bounds')
        source[name] = op
        identities[name] = torch.eye(module.out_features, dtype=torch.float64)
    if len({id(module) for module in native_modules}) != len(native_modules):
        raise ValueError('multiple KL-matching names refer to the same module')

    tolerance = max(search['absolute_tolerance'], search['relative_tolerance'] * search['target_kl'])
    audit = {'format_version': 1, 'settings': search, 'solver_settings': cfg,
             'target_kl': search['target_kl'],
             'path': 'identity_plus_shared_scale_times_source_minus_identity',
             'scale_interval': [0.0, 1.0], 'shared_scale_across_modules': True,
             'kl_direction': 'native_to_intervened_full_vocabulary',
             'kl_position_policy': 'selected_causally_shifted_nonpadding_probe_targets',
             'comparison_tolerance': tolerance, 'global_monotonicity_assumed': False,
             'selection_rule': 'minimum_measured_absolute_kl_error_then_smaller_scale',
             'guard_policy': 'selected_scale_final_folded_veto_only',
             'history': [], 'matched': False, 'selected_identity': True,
             'selected_scale': 0.0, 'candidate_scale': None, 'fallback_reason': None,
             'folded_candidate': None, 'finite_search_exhaustive_claimed': False}

    def path(scale):
        return {name: identities[name] + scale * (op - identities[name])
                for name, op in source.items()}

    with _frozen_native(model):
        native_fit = _mean_nll(model, fit)
        native_guard = _mean_nll(model, guard)
        native_kl = _probe_kl(model, probe, cfg['kl_chunk_tokens'], operators={})
        audit['native'] = {'fit_nll': native_fit, 'guard_nll': native_guard, 'probe_kl': native_kl}
        audit['selected'] = dict(audit['native'])
        if search['target_kl'] <= max(search['absolute_tolerance'], NUMERICAL_TOLERANCE):
            audit['fallback_reason'] = 'target_kl_too_small_for_nonidentity_matching'
        elif search['target_kl'] > cfg['kl_budget'] + tolerance + NUMERICAL_TOLERANCE:
            audit['fallback_reason'] = 'target_kl_exceeds_solver_budget'
        elif all(torch.equal(op, identities[name]) for name, op in source.items()):
            audit['fallback_reason'] = 'source_operator_is_identity'
        else:
            points = {}

            def measure(scale, phase):
                scale = float(scale)
                if scale in points:
                    return points[scale]
                record = {'scale': scale, 'phase': phase, 'within_tolerance': False}
                try:
                    kl = (native_kl if scale == 0 else
                          _probe_kl(model, probe, cfg['kl_chunk_tokens'], operators=path(scale)))
                    error = abs(kl['mean'] - search['target_kl'])
                    record.update(probe_kl=kl, absolute_error=error,
                                  within_tolerance=(scale > 0 and error <= tolerance
                                                    and kl['mean'] <= cfg['kl_budget'] + NUMERICAL_TOLERANCE))
                except FloatingPointError as error:
                    record.update(reason='nonfinite_path_candidate', error=str(error))
                points[scale] = record
                audit['history'].append(record)
                return record

            for index in range(search['grid_points']):
                measure(index / (search['grid_points'] - 1), 'grid')
            for _ in range(search['max_refinements']):
                valid = sorted((s, item) for s, item in points.items() if 'probe_kl' in item)
                if any(item['within_tolerance'] for _, item in valid):
                    break
                intervals = []
                for (left, lrec), (right, rrec) in zip(valid, valid[1:]):
                    midpoint = (left + right) / 2
                    if midpoint in points or not left < midpoint < right:
                        continue
                    lsign = lrec['probe_kl']['mean'] - search['target_kl']
                    rsign = rrec['probe_kl']['mean'] - search['target_kl']
                    crosses = lsign * rsign <= 0
                    intervals.append((not crosses,
                                      min(lrec['absolute_error'], rrec['absolute_error']),
                                      -(right - left), left, midpoint))
                if not intervals:
                    break
                measure(min(intervals)[-1], 'refinement')
            valid = [item for item in points.values() if 'probe_kl' in item]
            audit['observed_kl_range'] = [min(x['probe_kl']['mean'] for x in valid),
                                           max(x['probe_kl']['mean'] for x in valid)]
            candidates = [item for item in valid if item['within_tolerance']]
            if not candidates:
                audit['fallback_reason'] = 'no_kl_match_in_finite_search'
                audit['closest_measured'] = min(valid, key=lambda item: (item['absolute_error'], item['scale']))
            else:
                chosen = min(candidates, key=lambda item: (item['absolute_error'], item['scale']))
                scale = chosen['scale']
                selected = path(scale)
                audit['candidate_scale'] = scale
                try:
                    with folded_operators(model, selected):
                        actual_fit = _mean_nll(model, fit)
                        actual_guard = _mean_nll(model, guard)
                    actual_kl = _probe_kl(model, probe, cfg['kl_chunk_tokens'], operators=selected)
                    audit['folded_candidate'] = {'fit_nll': actual_fit, 'guard_nll': actual_guard,
                                                 'probe_kl': actual_kl}
                    failed = []
                    if actual_fit >= native_fit - cfg['min_improvement']:
                        failed.append('matched_folded_fit_not_improved')
                    if actual_guard > native_guard + cfg['guard_tolerance'] + NUMERICAL_TOLERANCE:
                        failed.append('matched_folded_guard_deteriorated')
                    if actual_kl['mean'] > cfg['kl_budget'] + NUMERICAL_TOLERANCE:
                        failed.append('matched_folded_probe_kl_budget_exceeded')
                    if abs(actual_kl['mean'] - search['target_kl']) > tolerance:
                        failed.append('matched_folded_kl_target_missed')
                    if all(torch.equal(op, identities[name]) for name, op in selected.items()):
                        failed.append('matched_operator_is_identity')
                    if failed:
                        audit['fallback_reason'] = ','.join(failed)
                    else:
                        audit.update(matched=True, selected_identity=False, selected_scale=scale,
                                     selected=dict(audit['folded_candidate']))
                except FloatingPointError as error:
                    audit['folded_candidate'] = {'error': str(error)}
                    audit['fallback_reason'] = 'nonfinite_matched_folded_candidate'
        audit['measured_path_evaluations'] = len(audit['history'])
        audit['selected_kl'] = audit['selected']['probe_kl']['mean']
        audit['selected_absolute_error'] = abs(audit['selected_kl'] - search['target_kl'])
        audit['modules'] = {
            name: {'dimension': op.shape[0],
                   'source_operator_eigenvalues': torch.linalg.eigvalsh(op).tolist(),
                   'selected_operator_eigenvalues': torch.linalg.eigvalsh(
                       path(audit['selected_scale'])[name]).tolist()}
            for name, op in source.items()}
    return (path(audit['selected_scale']) if audit['matched'] else identities), audit
