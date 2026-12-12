"""The common-parent cache must never substitute a different evaluation policy."""
import copy
import json
from types import SimpleNamespace

import pytest

from improving.data import write_jsonl
from improving.pipeline import _reuse_base_evaluation, checkpoint_fingerprint, file_sha, run_experiment
from improving.utils import atomic_json, stable_hash


def _sealed_base(tmp_path):
    parent = tmp_path / 'native_parent'
    parent.mkdir()
    (parent / 'config.json').write_text('{}')
    (parent / 'model.safetensors').write_bytes(b'fixture native weights, never loaded')
    source, destination = tmp_path / 'native', tmp_path / 'scalar'
    source.mkdir()
    destination.mkdir()
    tasks = [{'task_id': 'Fixture/1', 'prompt': 'A fixture task',
              'source': 'fixture', 'split': 'eval'}]
    config = {
        'model': {'name': str(parent)}, 'seed': 71, 'methods': ['plain'],
        'generation': {'eval_samples': 1, 'train_samples': 1, 'max_new_tokens': 8},
        'evaluation': {'backend': 'none'},
    }
    manifest = {
        'config': config, 'local_base_fingerprint': checkpoint_fingerprint(parent),
        'implementation_hashes': {'pipeline.py': 'fixture-source'},
        'training_runtime': {'torch': 'fixture-cpu'},
        'evaluation_runtime': {'backend': 'none'},
    }
    atomic_json(source / 'manifest.json', manifest)
    write_jsonl(source / 'tasks/eval.jsonl', tasks)
    path = source / 'base/evaluation.jsonl'
    write_jsonl(path, [{'task_id': 'Fixture/1', 'sample_id': 0, 'completion': 'fixture'}])
    identity = stable_hash([config['model'], None, manifest['local_base_fingerprint']])
    generation = {'max_new_tokens': 8, 'samples': 1}
    budget_path = source / 'base/evaluation.jsonl.budget.json'
    atomic_json(budget_path, {
        'tasks': 1, 'samples': 1, 'generation_tokens': 1,
        'protocol': {'model_identity': identity, 'settings': generation,
                     'seed': 71, 'method': 'base', 'round': 0, 'stage': 'evaluation'},
    })
    atomic_json(source / 'base/complete.json', {
        'evaluation_sha': file_sha(path), 'model_identity': identity,
        'resolved_revision': None, 'integrity_schema': 2,
        'files': {p.name: file_sha(p) for p in (path, budget_path)},
    })
    atomic_json(source / 'base/evaluation.resources.json', {'elapsed_seconds': 123.0})
    child_config = copy.deepcopy(config)
    child_config['methods'] = ['spectral_learned']
    child_manifest = {**manifest, 'config': child_config}
    return source, destination, child_config, child_manifest, tasks, generation


def _reuse(fixture):
    source, destination, config, manifest, tasks, generation = fixture
    _reuse_base_evaluation(source, destination, config, manifest, tasks,
                          config['evaluation'], generation, config['seed'])


def test_reuse_identical_parent_without_repeating_generation_or_cost(tmp_path, monkeypatch):
    fixture = _sealed_base(tmp_path)
    source, destination, *_ = fixture
    def forbidden(*args, **kwargs):
        raise AssertionError('A sealed evaluation must not trigger model or test execution')
    monkeypatch.setattr('improving.pipeline.evaluate_file', forbidden)
    monkeypatch.setattr('improving.pipeline.generate_to_file', forbidden)
    _reuse(fixture)
    assert (destination / 'base/evaluation.jsonl').read_bytes() == (source / 'base/evaluation.jsonl').read_bytes()
    receipt = json.loads((destination / 'base/reuse.json').read_text())
    assert receipt['source_root'] == str(source.resolve())
    assert receipt['generation_repeated'] is False
    assert receipt['verification_repeated'] is False
    assert not (destination / 'base/evaluation.resources.json').exists()


@pytest.mark.parametrize('changed', ['parent', 'runtime', 'decoder', 'seed', 'tasks'])
def test_reuse_rejects_mismatched_parent_or_evaluation(tmp_path, changed):
    fixture = list(_sealed_base(tmp_path))
    if changed == 'parent':
        fixture[3] = {**fixture[3], 'local_base_fingerprint': 'different-parent'}
    elif changed == 'runtime':
        fixture[3] = {**fixture[3], 'training_runtime': {'torch': 'different-runtime'}}
    elif changed == 'decoder':
        fixture[5] = {**fixture[5], 'max_new_tokens': 9}
    elif changed == 'seed':
        fixture[2]['seed'] = 72
    else:
        fixture[4] = [{**fixture[4][0], 'prompt': 'Different prompt'}]
    with pytest.raises(ValueError, match='Base reuse'):
        _reuse(fixture)
    assert not (fixture[1] / 'base').exists()


def test_reuse_rejects_changed_outputs(tmp_path):
    fixture = _sealed_base(tmp_path)
    (fixture[0] / 'base/evaluation.jsonl').write_text('changed after sealing\n')
    with pytest.raises(ValueError, match='samples changed'):
        _reuse(fixture)
    assert not (fixture[1] / 'base').exists()


def test_reuse_never_migrates_legacy_marker_by_retesting(tmp_path, monkeypatch):
    fixture = _sealed_base(tmp_path)
    marker = fixture[0] / 'base/complete.json'
    state = json.loads(marker.read_text())
    state.pop('files')
    state.pop('integrity_schema')
    atomic_json(marker, state)
    def forbidden(*args, **kwargs):
        raise AssertionError('No implicit re-evaluation is allowed during cache reuse')
    monkeypatch.setattr('improving.pipeline.evaluate_file', forbidden)
    with pytest.raises(ValueError, match='no automatic reverification'):
        _reuse(fixture)


def test_reuse_preserves_partial_destination(tmp_path):
    fixture = _sealed_base(tmp_path)
    partial = fixture[1] / 'base/evaluation.jsonl'
    partial.parent.mkdir()
    partial.write_text('existing partial work')
    with pytest.raises(ValueError, match='partial or existing'):
        _reuse(fixture)
    assert partial.read_text() == 'existing partial work'


def test_resume_own_partial_base_even_when_another_arm_now_has_a_donor(tmp_path, monkeypatch):
    source, destination, config, _, _, _ = _sealed_base(tmp_path)
    config['methods'] = ['plain']
    config['output_dir'] = str(destination)
    config['data'] = {}
    config['evaluation'] = {'backend': 'none', 'ks': [1]}
    for split in ('train', 'calibration', 'validation', 'eval'):
        path = tmp_path / f'{split}.jsonl'
        write_jsonl(path, [{'task_id': f'{split}/1', 'prompt': f'Unique {split} prompt',
                            'source': 'fixture', 'split': split}])
        config['data'][split] = str(path)
    monkeypatch.setattr('improving.pipeline.load_model',
                        lambda _: (SimpleNamespace(config=SimpleNamespace(_commit_hash=None)), None))
    calls = []

    def generate(model, tokenizer, tasks, path, settings, **kwargs):
        calls.append(kwargs['resume'])
        if len(calls) == 1:
            raise RuntimeError('fixture interruption during the original base evaluation')
        records = [{'task_id': tasks[0]['task_id'], 'sample_id': 0, 'completion': 'fixture'}]
        write_jsonl(path, records)
        return records

    monkeypatch.setattr('improving.pipeline.generate_to_file', generate)
    with pytest.raises(RuntimeError, match='fixture interruption'):
        run_experiment(config, base_only=True)
    assert (destination / 'base').is_dir()
    assert not (destination / 'base/complete.json').exists()

    def cannot_replace_partial(*args, **kwargs):
        raise AssertionError('An existing partial base must resume, not be replaced by a donor')

    monkeypatch.setattr('improving.pipeline._reuse_base_evaluation', cannot_replace_partial)
    result = run_experiment(config, base_only=True, resume=True, base_source=source)
    assert result['status'] == 'completed'
    assert calls == [False, True]
    assert (destination / 'base/complete.json').is_file()
    assert not (destination / 'base/reuse.json').exists()
