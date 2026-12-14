from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch
from tests.test_kv_rsd_fork import inputs
from improving import kv_rsd_fork as fork
from improving.gain_pipeline import _scalar_targets
from improving.pipeline import validate_config
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import kv_fixed_probes as probes
from kv_transition_audit import transition, paired
import kv_mechanism as study


def plan(inputs):
    parent,data,root = inputs
    fork.atomic_json(parent/'config.json',dict(model_type='qwen2',num_hidden_layers=28,hidden_size=1536,num_attention_heads=12,num_key_value_heads=2))
    return fork.prepare_plan(parent,root,data_root=data,parent_round=0,mechanism_seed=43)


def test_fresh_plan(inputs):
    p = plan(inputs)
    assert set(p['arms']) == set(study.CORE) | {'temperature'}
    for arm,spec in p['arms'].items():
        c = validate_config(spec['config'])
        assert c['generation']['eval_samples']==32 and c['train']['max_length']==1536
        assert c['evaluation']['backend']=='bwrap' and c['rounds']==1
        assert ('training_decoder_overrides' in c['generation']) == (arm=='temperature')
        assert c['calibration'].get('scalar_projection')=={'key':'k_proj','value':'v_proj'}.get(arm)
    assert study.inspect(inputs[2])[1]['scientific_result']=='pending'
    with pytest.raises(ValueError,match='fresh R0'):
        fork.prepare_plan(inputs[0],inputs[2],parent_round=10,data_root=inputs[1],mechanism_seed=43)


def test_one_sided_targets():
    m = torch.nn.Module()
    m.config = SimpleNamespace(num_hidden_layers=4)
    m.model = torch.nn.Module()
    m.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(4)])
    for layer in m.model.layers:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.k_proj = torch.nn.Linear(4,2)
        layer.self_attn.v_proj = torch.nn.Linear(4,2)
    for proj in ['k_proj','v_proj']:
        modules = _scalar_targets(m,{'scalar_projection':proj},'r0')['modules']
        assert set(modules)=={f'model.layers.{i}.self_attn.{proj}' for i in [2,3]}


def test_panel_and_likelihood():
    records=[dict(task_id='a',correct=True,code=code,completion_ids=[i],sample_id=i,prompt_sha256='h')
             for i,code in enumerate(['x=1','x=1','x=2'])]
    assert [r['frequency'] for r in probes.panel(records,43)]==[1,2]
    def model(input_ids,use_cache):
        assert input_ids.tolist()==[[1,2,3]]
        return SimpleNamespace(logits=torch.zeros(1,3,5))
    model.device='cpu'
    assert probes.score(model,[1,2],[3,4])==pytest.approx(-1.6094379)


def test_observed_overlap():
    assert transition({'a':2,'b':1},{'b':3,'c':1,'d':1})==[1,2,1,1,.5]
    assert paired([2.,2.])==[2.,2.,2.]


def test_rotation_and_attention():
    op=torch.diag(torch.tensor([.3,.6,.9],dtype=torch.float64))
    other=probes.rotated({'k':op},1)['k']
    assert not torch.allclose(other,op)
    assert torch.allclose(torch.linalg.eigvalsh(other),op.diagonal())
    assert list(map(float,probes.attention_stats(torch.tensor([[0.,1.]]))))==[0,1,0]


def test_fixed_grid_real_tiny_qwen(inputs,monkeypatch):
    transformers=pytest.importorskip('transformers')
    config=transformers.Qwen2Config(hidden_size=16,intermediate_size=32,num_attention_heads=2,
             num_key_value_heads=1,num_hidden_layers=28,vocab_size=32,attn_implementation='eager')
    model=transformers.Qwen2ForCausalLM(config)
    tok=SimpleNamespace(encode=lambda *a,**kw: torch.tensor([[1,2,3]]))
    monkeypatch.setattr(probes,'load_model',lambda cfg:(model,tok))
    monkeypatch.setattr(probes,'render_prompt',lambda *a:'x')
    p=plan(inputs)
    status=fork.study_status(inputs[2])
    monkeypatch.setattr(fork,'_rows',lambda path:[{'task_id':str(i)} for i in range(9)])
    data=probes.probe(p,status)
    assert len(data)==25 and abs(data['native'][0]['raw_kl'])<1e-6
    assert data['K1.0_V0.8'][0]['14']['output_norm']==pytest.approx(
        .8*data['native'][0]['14']['output_norm'],rel=1e-4)


def test_summary_paired_and_reject_duplicate_seed(inputs,monkeypatch):
    p = plan(inputs)
    status = fork.study_status(inputs[2])
    for a in study.CORE:
        status['arms'][a]['status']='completed'
    monkeypatch.setattr(study,'inspect',lambda root:(p,status))
    def fake(path,n):
        counts = {'a':4} if 'native' in path.parts else {'a':3,'b':1}
        return {t:dict(correct_count=4,implementation_proxy=dict(counts=counts),
                       control_flow_proxy=dict(counts=counts)) for t in p['data']['eval']['task_ids']}
    monkeypatch.setattr(study,'corpus',lambda path:{})
    monkeypatch.setattr(study,'read',fake)
    report=study.summarize([inputs[2]])
    assert report['contrasts']['scalar-native']['AST_C32']['family_ci']==[1,1,1]
    assert report['contrasts']['key-value']['AST_M4']['tasks']==500
    with pytest.raises(ValueError,match='duplicate'):
        study.summarize([inputs[2],inputs[2]])


def test_corpus_no_correctness_claim(tmp_path):
    import json
    rows=[dict(task_id='t',completion=x,generation_tokens=2) for x in ['x=1','x=1','def (','']]
    (tmp_path/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    fork.atomic_json(tmp_path/'training_stats.json',dict(actual_supervised_target_tokens=20))
    assert study.corpus(tmp_path)==dict(parseable=2, unique_task_local_ast=1, duplicate_ast=1,
                                        generated_tokens=8, supervised_tokens=20)
