"""No SFT. Attention on fixed training-side prefixes, or held-out log probabilities."""
import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path

import torch
from kv_mechanism import inspect, fork
from improving.metrics import implementation_proxy
from improving.modeling import load_model, render_prompt
from improving.spectral import target_modules, folded_operators
from improving.utils import stable_hash


def rotated(ops, seed):
    rng = torch.Generator().manual_seed(seed)
    result = {}
    for name, op in sorted(ops.items()):
        q, r = torch.linalg.qr(torch.randn(op.shape, generator=rng, dtype=torch.float64))
        q *= torch.sign(r.diagonal())
        result[name] = q @ op.double() @ q.T
    return result


def directory(plan, arm):
    spec = plan['arms'][arm]
    return Path(spec['config']['output_dir'])/spec['method']/'round_1'


def variants(plan, status, model):
    names = target_modules(model)
    yield 'native', {}
    scales = [.8,.9,1.,1.1,1.2]
    for k in scales:
        for v in scales:
            if k==v==1:
                continue
            yield f'K{k}_V{v}', {n:torch.eye(model.get_submodule(n).out_features,dtype=torch.float64)
                                 * (k if n.endswith('k_proj') else v) for n in names}
    for arm,info in status['arms'].items():
        if info['status'] != 'completed' or not info.get('calibration'):
            continue
        path = directory(plan,arm)
        meta = fork._load(path/'gain_provenance.json')
        op = torch.load(path/meta['operators_file'], map_location='cpu', weights_only=True)['operators']
        yield arm,op
        if arm=='vector':
            for seed in range(5):
                yield f'rotation_{seed}',rotated(op,seed)


def attention_stats(weights):
    w = weights.float()
    distance = torch.arange(w.size(-1), device=w.device).flip(0)
    return [-(w*w.clamp_min(1e-30).log()).sum(-1).mean(), w.max(-1).values.mean(),
            (w*distance).sum(-1).mean()]


@torch.inference_mode()
def probe(plan,status):
    # Single last-token position per training prompt. Independent of gain calibration prompts.
    cfg = dict(plan['arms']['native']['config']['model'],attn_implementation='eager')
    model,tok = load_model(cfg)
    model.eval()
    tasks = fork._rows(plan['data']['train']['path'])[8:40]
    prefixes = [tok.encode(render_prompt(tok,t),add_special_tokens=False,return_tensors='pt').to(model.device)
                for t in tasks]
    baseline, results = [], {}
    for name,ops in variants(plan,status,model):
        rows = []
        with folded_operators(model,ops):
            for i,x in enumerate(prefixes):
                norms = {}
                def hook(layer):
                    def capture(module, inputs, output):
                        norms[layer] = output[0][0,-1].float().norm()
                    return capture
                handles = [model.model.layers[j].self_attn.register_forward_hook(hook(j)) for j in (14,27)]
                try:
                    out = model(input_ids=x,output_attentions=True,output_hidden_states=True,use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                logp = out.logits[0,-1].float().log_softmax(-1)
                if name=='native':
                    baseline.append(logp)
                ref = baseline[i]
                row = {'task_id':tasks[i]['task_id'], 'raw_kl':float((ref.exp()*(ref-logp)).sum()),
                       'raw_entropy':float(-(logp.exp()*logp).sum())}
                for j in (14,27):
                    stats = attention_stats(out.attentions[j][0,:,-1,:])
                    row[str(j)] = dict(zip(['entropy','peak','distance','output_norm','update_ratio'],
                                    map(float,stats+[norms[j],norms[j]/out.hidden_states[j][0,-1].float().norm()])))
                rows.append(row)
                del out
        results[name] = rows
    return results


def panel(records, seed):
    groups = defaultdict(list)
    for r in records:
        if r['correct']:
            h = implementation_proxy(r['code'])
            if h:
                groups[r['task_id']].append((h,r))
    selected = []
    for task in sorted(groups,key=lambda t:stable_hash([seed,t])):
        group = groups[task]
        counts = Counter(h for h,r in group)
        if min(counts.values())>1 or max(counts.values())<2:
            continue
        for rare in [True,False]:
            h = min((k for k,v in counts.items() if (v==1)==rare),key=lambda k:stable_hash([seed,task,k]))
            item = min((r for k,r in group if k==h),key=lambda r:r['sample_id'])
            selected.append(dict(task_id=task,ast=h,frequency=counts[h],sample_id=item['sample_id'],
                                 ids=item['completion_ids'],prompt_hash=item['prompt_sha256']))
        if len(selected)==128:
            break
    if not selected:
        raise ValueError('No eligible R0 task pairs')
    return selected


@torch.inference_mode()
def score(model, prefix, ids):
    if not prefix or not ids:
        raise ValueError('Empty input')
    tokens = torch.tensor([prefix+ids],device=model.device)
    logits = model(input_ids=tokens[:,:-1],use_cache=False).logits[0,len(prefix)-1:]
    return -float(torch.nn.functional.cross_entropy(logits.float(),tokens[0,len(prefix):]))


def track(plan,status):
    base = Path(plan['arms']['native']['config']['output_dir'])/'base'
    if status['arms']['native']['status']!='completed':
        raise ValueError('Run the native arm first')
    with (base/'evaluation.verified.jsonl').open() as stream:
        samples = panel((json.loads(line) for line in stream),plan['randomization']['seed'])
    tasks = {t['task_id']:t for t in fork._rows(plan['data']['eval']['path'])}
    cfg = plan['arms']['native']['config']['model']
    results = {}
    for arm in ['parent']+[a for a,v in status['arms'].items() if v['status']=='completed']:
        model,tok = load_model(cfg,None if arm=='parent' else directory(plan,arm)/'model')
        model.eval()
        values = []
        for item in samples:
            prompt = render_prompt(tok,tasks[item['task_id']])
            if stable_hash(prompt)!=item['prompt_hash']:
                raise ValueError('Template mismatch')
            values.append(score(model,tok.encode(prompt,add_special_tokens=False),item['ids']))
        results[arm] = values
        del model,tok
        gc.collect()
    gaps = {}
    for arm,v in results.items():
        delta = [x-y for x,y in zip(v,results['parent'])]
        gaps[arm] = sum(delta[::2])/len(delta[::2])-sum(delta[1::2])/len(delta[1::2])
    return dict(panel=[{k:v for k,v in r.items() if k!='ids'} for r in samples],
                mean_logp_per_response_token=results, delta_singleton_minus_repeated=gaps)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['attention','track'])
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    plan,status = inspect(args.root)
    path = args.output.resolve()
    if path.exists() or any(p in path.parents for p in (Path(plan['parent']['path']),args.root.resolve()/'arms')):
        raise ValueError('Choose a fresh file outside the sealed arms and parent')
    data = (probe if args.mode=='attention' else track)(plan,status)
    fork.atomic_json(path,dict(plan_id=plan['plan_id'],mode=args.mode,
                     completed=[a for a,v in status['arms'].items() if v['status']=='completed'],data=data))
