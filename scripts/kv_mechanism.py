"""Cost-bounded R0 fork execution and paired child analysis."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from improving import kv_rsd_fork as fork
from improving.metrics import coverage_at_k
from kv_transition_audit import read, paired

CORE = ('native','scalar','key','value','vector','random')
FAMILY = [('scalar','native'), ('key','value'), ('vector','scalar'), ('vector','random')]


def inspect(root):
    plan = fork._validate_plan(root)
    if plan.get('study') != 'qwen25-coder-1.5b-instruct-fresh-r0-c32-v1':
        raise ValueError('Only the 1.5B R0 study is supported')
    return plan, fork.study_status(root)


def corpus(folder):
    """Raw training structure only. No execution or filtering."""
    from improving.metrics import implementation_proxy
    from improving.verification import extract_python_code
    tasks, valid, generated = {}, 0, 0
    for row in fork._rows(folder/'train.jsonl'):
        labels = tasks.setdefault(row['task_id'],set())
        code = extract_python_code(row['completion'], 'first_fence')
        label = implementation_proxy(code) if code.strip() else None
        if label:
            labels.add(label)
            valid += 1
        generated += row['generation_tokens']
    unique = sum(map(len,tasks.values()))
    return dict(parseable=valid, unique_task_local_ast=unique, duplicate_ast=valid-unique,
                generated_tokens=generated, supervised_tokens=fork._load(
                    folder/'training_stats.json')['actual_supervised_target_tokens'])


def costs(plan, status):
    times, base = {}, {}
    for arm, spec in plan['arms'].items():
        if status['arms'][arm]['status'] == 'completed':
            root = Path(spec['config']['output_dir'])
            path = root/spec['method']/'round_1'
            for f in (root/'base').glob('*.resources.json'):
                base[f.stem.split('.')[0]] = fork._load(f)['elapsed_seconds']
            times[arm] = {f.stem.split('.')[0]: fork._load(f)['elapsed_seconds']
                          for f in path.glob('*.resources.json')}
    pending = [a for a in CORE if a not in times]
    estimate = None
    if 'native' in times and 'scalar' in times:
        estimate = sum(max(sum(row.values()) for row in times.values()) for _ in pending)/3600
    return dict(base_stage_seconds=base, child_stage_seconds=times, remaining_core=pending,
                rough_remaining_core_hours_at_slowest_observed_child=estimate)


def launch(args):
    root = args.roots[0]
    plan, status = inspect(root)
    arms = CORE[:2] if args.mode == 'pilot' else CORE
    begin = time.monotonic()
    for arm in arms:
        if status['arms'][arm]['status'] == 'completed':
            continue
        if (time.monotonic() - begin) >= args.hours*3600:
            break
        if not args.execute:
            raise ValueError('Pass --execute to run')
        status = fork.execute_arms(root, arm=arm, execute=True, resume=True)
    return costs(plan, status)


def summarize(roots):
    rows, seeds, pin, receipts = [], [], None, []
    for root in roots:
        plan,status = inspect(root)
        seed = plan['randomization']['seed']
        identity = [plan['parent']['fingerprint'],plan['source_files'],
                    {k:v['sha256'] for k,v in plan['data'].items()}]
        if seed in seeds or (pin is not None and pin != identity):
            raise ValueError('Different source, parent, split or duplicate seed')
        pin = identity
        seeds.append(seed)
        data, corpora = {}, {}
        for arm in CORE + ('temperature',):
            state = status['arms'][arm]
            if state['status'] != 'completed':
                if arm == 'temperature':
                    continue
                raise ValueError(f'Incomplete core arm {arm}')
            path = Path(state['output_dir'])/plan['arms'][arm]['method']/'round_1'
            corpora[arm] = corpus(path)
            d = read(path/'evaluation.metrics.json',32)
            if sorted(d) != sorted(plan['data']['eval']['task_ids']):
                raise ValueError('Evaluation task mismatch')
            data[arm] = [d[t] for t in sorted(d)]
        rows.append(data)
        receipts.append(dict(seed=seed, training_corpus=corpora, plan_id=plan['plan_id'], costs=costs(plan,status),
                             calibration={k:v.get('calibration') for k,v in status['arms'].items()}))
    arms = [a for a in rows[0] if all(a in row for row in rows)]
    mask = np.array([all(row[a][i]['correct_count'] >= 4 for row in rows for a in CORE)
                     for i in range(500)])
    def measures(d):
        n = d['correct_count']
        ast = d['implementation_proxy']['counts']
        return [n/32, int(n>0), len(ast), len(d['control_flow_proxy']['counts']),
                coverage_at_k(ast,n,4) if n>=4 else np.nan]
    x = {a:np.array([[measures(d) for d in row[a]] for row in rows]) for a in arms}
    results = {}
    for a,b in FAMILY + ([('temperature','native')] if 'temperature' in arms else []):
        diff = x[a]-x[b]
        out = {}
        for j,key in enumerate(['pass1','pass32','AST_C32','CFG_C32','AST_M4']):
            # Temperature, if present, must also meet the eligibility rule.
            take = mask & np.isfinite(diff[:,:,j]).all(0) if j==4 else np.ones(500,dtype=bool)
            v = diff[:,take,j]
            if take.any():
                out[key] = dict(tasks=int(take.sum()), by_seed=v.mean(1).tolist(),
                                estimate_ci95=paired(v.mean(0)))
                if j==2 and (a,b) in FAMILY:
                    out[key]['family_ci'] = paired(v.mean(0), tail=.025/len(FAMILY))
        results[f'{a}-{b}'] = out
    return dict(seeds=seeds, all_three_seeds=set(seeds)=={43,44,45}, receipts=receipts,
                pointwise_task_intervals=True, contrasts=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['pilot','core','cost','report'])
    parser.add_argument('roots',nargs='+',type=Path)
    parser.add_argument('--hours',type=float,default=24,help='Soft wall budget, checked between arms')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if (args.mode!='report' and len(args.roots)!=1) or not 0 < args.hours < float('inf'):
        parser.error('Use one root per run and positive finite hours')
    if args.mode=='report':
        result = summarize(args.roots)
    elif args.mode=='cost':
        result = costs(*inspect(args.roots[0]))
    else:
        result = launch(args)
    print(json.dumps(result,indent=2,allow_nan=False))
