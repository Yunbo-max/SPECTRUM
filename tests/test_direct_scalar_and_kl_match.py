"""CPU synthetic checks for direct scalar calculus and measured-KL matching."""
from copy import deepcopy
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from improving import learned_gains as gains
from improving.spectral import folded_operators
from tests.test_learned_gains import ControlledCausalLM, assert_restored, case, covariance, snapshot


def scalar_targets(dimension=2):
    return {'k_proj': {'geometry_kind': 'none_direct_scalar', 'output_dimension': dimension}}


def scalar_fit(model, *, guard_target=0, **settings):
    cfg = {'parameterization': 'per_module_scalar', 'max_steps': 2,
           'learning_rate': .2, 'max_backtracks': 4, 'kl_budget': 1., **settings}
    return gains.fit_learned_operators(
        model, [case()], [case(guard_target)], [case()], scalar_targets(), cfg)


def measured_kl(model, operators):
    example = case()
    with torch.no_grad():
        native = model(input_ids=example['input_ids'], attention_mask=example['attention_mask']).logits
        with folded_operators(model, operators):
            candidate = model(input_ids=example['input_ids'], attention_mask=example['attention_mask']).logits
    lp, lq = native[0, :2].double().log_softmax(-1), candidate[0, :2].double().log_softmax(-1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def match(model, source, target, *, guard_target=0, search=None):
    return gains.match_operator_kl(
        model, [case()], [case(guard_target)], [case()], source,
        target_kl=target, settings={'kl_budget': 1.}, search_settings=search)


def test_direct_scalar_derivative_sums_all_coordinates_and_tokens():
    linear = nn.Linear(2, 3, bias=True).double().requires_grad_(False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1., .2], [-.3, .8], [.5, -.2]]))
        linear.bias.copy_(torch.tensor([.1, -.2, .4]))
    wrapper = gains.ScalarGainLinear(linear)
    inputs = torch.tensor([[1., -2.], [.5, 3.]], dtype=torch.float64)
    upstream = torch.tensor([[2., -.5, 1.], [-1., 1., 2.]], dtype=torch.float64)
    assert wrapper.gains.numel() == 1
    assert torch.equal(wrapper(inputs), linear(inputs))
    derivative, = torch.autograd.grad((wrapper(inputs) * upstream).sum(), wrapper.gains)
    expected = (linear(inputs) * upstream).sum()
    assert derivative.item() == pytest.approx(expected.item(), rel=1e-12)
    with torch.no_grad():
        wrapper.gains.fill_(.7 + 1e-5)
        plus = float((wrapper(inputs) * upstream).sum())
        wrapper.gains.fill_(.7 - 1e-5)
        minus = float((wrapper(inputs) * upstream).sum())
    assert (plus - minus) / 2e-5 == pytest.approx(expected.item(), rel=1e-9)


def test_direct_scalar_fits_without_covariance_or_spectral_basis(monkeypatch):
    model = ControlledCausalLM()
    before = snapshot(model)

    def forbidden_geometry(*args, **kwargs):
        pytest.fail('Direct scalar must not construct a covariance/eigenbasis')

    monkeypatch.setattr(gains, '_covariance_eigh', forbidden_geometry)
    operators, audit = scalar_fit(model)
    alpha = audit['modules']['k_proj']['selected_scalar']
    assert not audit['selected_identity']
    assert audit['reference_geometry_used'] is False
    assert audit['parameterization'] == 'per_module_scalar'
    assert audit['modules']['k_proj']['gain_parameters'] == 1
    assert 'eigenvalues' not in audit['modules']['k_proj']
    assert .1 <= alpha < 1
    assert torch.equal(operators['k_proj'], torch.eye(2, dtype=torch.float64) * alpha)
    assert audit['selected']['fit_nll'] < audit['native']['fit_nll']
    assert audit['selected']['probe_kl']['mean'] == pytest.approx(measured_kl(model, operators), abs=2e-6)
    assert_restored(model, before)


def test_direct_scalar_is_distinct_from_vector_fit_then_mean():
    scalar_ops, scalar_audit = scalar_fit(ControlledCausalLM(), max_steps=1)
    mean_ops, mean_audit = gains.fit_learned_operators(
        ControlledCausalLM(), [case()], [case()], [case()], covariance(),
        {'basis_mode': 'isotropic', 'max_steps': 1, 'learning_rate': .2, 'kl_budget': 1.})
    assert scalar_ops['k_proj'][0, 0] == pytest.approx(.8, abs=1e-6)
    assert mean_ops['k_proj'][0, 0] == pytest.approx(.9, abs=1e-6)
    assert scalar_audit['modules']['k_proj']['gain_parameters'] == 1
    assert mean_audit['modules']['k_proj']['gain_parameters'] == 2


@pytest.mark.parametrize('mode', ['adverse_guard', 'no_signal', 'exception'])
def test_scalar_rejection_and_exception_restore_original_model(mode):
    model = ControlledCausalLM(zero_signal=mode == 'no_signal')
    model.k_proj.weight.grad = torch.ones_like(model.k_proj.weight) * .3
    before = snapshot(model)
    if mode == 'exception':
        model.fail = True
        with pytest.raises(RuntimeError, match='controlled forward'):
            scalar_fit(model)
    else:
        operators, audit = scalar_fit(model, guard_target=1 if mode == 'adverse_guard' else 0)
        assert audit['selected_identity']
        assert audit['modules']['k_proj']['selected_scalar'] == 1.
        assert torch.equal(operators['k_proj'], torch.eye(2, dtype=torch.float64))
    assert_restored(model, before)


@pytest.mark.parametrize('records', [covariance(), scalar_targets(3), {'k_proj': {'output_dimension': 2}}])
def test_scalar_rejects_fake_geometry_or_wrong_target_dimensions(records):
    with pytest.raises(ValueError, match='actual target dimensions'):
        gains.fit_learned_operators(ControlledCausalLM(), [case()], [case()], [case()],
                                    records, {'parameterization': 'per_module_scalar'})


def test_shared_identity_path_matches_actual_kl_and_preserves_model():
    model = ControlledCausalLM()
    before = snapshot(model)
    source = {'k_proj': torch.eye(2, dtype=torch.float64) * .4}
    original_source = deepcopy(source)
    target = measured_kl(model, {'k_proj': torch.eye(2, dtype=torch.float64) * .7})
    operators, audit = match(model, source, target)
    assert audit['matched'] and not audit['selected_identity']
    assert audit['target_kl'] == target
    assert audit['selected_scale'] == pytest.approx(.5)
    assert audit['selected']['fit_nll'] < audit['native']['fit_nll']
    assert abs(measured_kl(model, operators) - target) <= max(1e-5, .02 * target)
    assert torch.equal(source['k_proj'], original_source['k_proj'])
    assert_restored(model, before)


def test_matching_uses_one_shared_scale_for_distinct_k_and_v_operators():
    class TwoProjectionLM(ControlledCausalLM):
        def __init__(self):
            super().__init__()
            self.v_proj = nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.v_proj.weight.copy_(torch.eye(2))

        def forward(self, *, input_ids, attention_mask, use_cache=False):
            hidden = self.embedding(input_ids)
            mixed = (self.k_proj(hidden) + self.v_proj(hidden)) / 2
            return SimpleNamespace(logits=self.head((mixed * attention_mask.unsqueeze(-1)).cumsum(1)))

    model = TwoProjectionLM()
    source = {'k_proj': torch.eye(2, dtype=torch.float64) * .4,
              'v_proj': torch.eye(2, dtype=torch.float64) * .8}
    desired = {'k_proj': torch.eye(2, dtype=torch.float64) * .7,
               'v_proj': torch.eye(2, dtype=torch.float64) * .9}
    target = measured_kl(model, desired)
    operators, audit = match(model, source, target)
    assert audit['matched'] and audit['selected_scale'] == .5
    for name in source:
        torch.testing.assert_close(operators[name], torch.eye(2) + .5 * (source[name] - torch.eye(2)))


def test_kl_search_does_not_assume_monotone_endpoint_kl(monkeypatch):
    # This fixture has zero KL at both endpoints and a peak in the interior.
    # A monotone endpoint/bisection test would incorrectly call it unreachable.
    def nonmonotone_probe(model, examples, chunk_tokens, *, operators=None, wrappers=None):
        scale = 0. if not operators else 2 * (1 - float(operators['k_proj'][0, 0]))
        value = .3 * math.sin(math.pi * scale) ** 2
        return {'mean': value, 'sum': 2 * value, 'tokens': 2,
                'minimum_raw_token_kl': value, 'clamped_negative_tokens': 0}

    monkeypatch.setattr(gains, '_probe_kl', nonmonotone_probe)
    operators, audit = match(ControlledCausalLM(), {'k_proj': torch.eye(2) * .5}, .1,
                             search={'grid_points': 5, 'max_refinements': 20})
    assert audit['matched']
    assert audit['global_monotonicity_assumed'] is False
    assert 0 < audit['selected_scale'] < 1
    assert audit['history'][0]['probe_kl']['mean'] == pytest.approx(0.)
    assert next(row for row in audit['history'] if row['scale'] == 1)['probe_kl']['mean'] < 1e-10
    assert audit['measured_path_evaluations'] <= 25


def test_matching_guard_is_final_veto_and_failure_is_not_reported_as_match():
    model = ControlledCausalLM()
    before = snapshot(model)
    source = {'k_proj': torch.eye(2, dtype=torch.float64) * .4}
    target = measured_kl(model, {'k_proj': torch.eye(2, dtype=torch.float64) * .7})
    operators, audit = match(model, source, target, guard_target=1)
    assert not audit['matched'] and audit['selected_identity']
    assert audit['candidate_scale'] == .5 and audit['selected_scale'] == 0
    assert 'guard_deteriorated' in audit['fallback_reason']
    assert audit['selected'] == audit['native']
    assert torch.equal(operators['k_proj'], torch.eye(2, dtype=torch.float64))
    assert_restored(model, before)


def test_final_actual_kl_is_rechecked_after_selecting_a_search_point(monkeypatch):
    calls_at_scale = {}

    def changed_final_probe(model, examples, chunk_tokens, *, operators=None, wrappers=None):
        scale = 0. if not operators else (1 - float(operators['k_proj'][0, 0])) / .6
        key = round(scale, 8)
        calls_at_scale[key] = calls_at_scale.get(key, 0) + 1
        value = .4 * scale
        if key == .5 and calls_at_scale[key] > 1:
            value += .02
        return {'mean': value, 'sum': 2 * value, 'tokens': 2,
                'minimum_raw_token_kl': value, 'clamped_negative_tokens': 0}

    monkeypatch.setattr(gains, '_probe_kl', changed_final_probe)
    operators, audit = match(ControlledCausalLM(), {'k_proj': torch.eye(2, dtype=torch.float64) * .4}, .2)
    assert not audit['matched']
    assert 'matched_folded_kl_target_missed' in audit['fallback_reason']
    assert calls_at_scale[.5] == 2
    assert torch.equal(operators['k_proj'], torch.eye(2, dtype=torch.float64))


@pytest.mark.parametrize('target,source_gain,reason', [
    (0., .5, 'target_kl_too_small'), (1e-8, .5, 'target_kl_too_small'),
    (.1, 1., 'source_operator_is_identity'), (.9, .95, 'no_kl_match_in_finite_search'),
    (1.1, .5, 'target_kl_exceeds_solver_budget'),
])
def test_unmatched_cases_remain_explicit_failures(target, source_gain, reason):
    operators, audit = match(ControlledCausalLM(), {'k_proj': torch.eye(2) * source_gain}, target,
                             search={'grid_points': 3, 'max_refinements': 2})
    assert not audit['matched'] and audit['selected_identity']
    assert reason in audit['fallback_reason']
    assert audit['measured_path_evaluations'] <= 5
    assert torch.equal(operators['k_proj'], torch.eye(2, dtype=torch.float64))


@pytest.mark.parametrize('settings', [
    {'target_kl': -1}, {'target_kl': True}, {'target_kl': .1, 'grid_points': 1},
    {'target_kl': .1, 'relative_tolerance': 1}, {'target_kl': .1, 'max_refinements': -1},
    {'target_kl': .1, 'unknown': 3},
])
def test_invalid_matching_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        gains.validate_kl_matching_settings(settings)
