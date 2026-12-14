"""Observed correct-class transitions only. No generation or re-execution."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = dict(AST='implementation_proxy', CFG='control_flow_proxy', Exact='exact_program')


def read(path, n=64):
    data = json.loads(path.read_text())['per_task']
    if len(data) != 500:
        raise ValueError(path)
    for task in data.values():
        for metric in METRICS.values():
            d = task[metric]
            if (task['sample_count'] != n or d['status'] != ('complete' if task['correct_count'] else 'no_correct')
                    or sum(d['counts'].values()) != task['correct_count']
                    or any(type(x) != int or x < 1 for x in d['counts'].values())):
                raise ValueError(path)
    return data


def transition(a, b):
    common = a.keys() & b.keys()
    return [len(common), len(b)-len(common), len(a)-len(common),
            len(b)-len(a), len(common)/len(a) if a else np.nan]


def collision(counts):
    n = sum(counts.values())
    return sum(c*(c-1) for c in counts.values())/(n*(n-1)) if n >= 2 else np.nan


def paired(diff, tail=.025):
    # Keep task identity across arms, seeds and all transitions.
    v = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(20261214)
    samples = np.concatenate([v[rng.integers(len(v), size=(100, len(v)))].mean(axis=1)
                              for _ in range(100)])
    return [round(float(x), 7) for x in (v.mean(), *np.quantile(samples, [tail,1-tail]))]


def history():
    base = ROOT/'rounds/20261115-complete-results'
    paths = ['sevenb_fresh/c37_plain_round_{}.metrics.json',
             'learned_artifacts/learned_7b_round_{}.metrics.json']
    prev = None
    collisions = {m: [] for m in METRICS}
    rows, trajectories = [], {m: [] for m in METRICS}
    for r in range(1,11):
        curr = [read(base/p.format(r)) for p in paths]
        for label,key in METRICS.items():
            c = np.array([[collision(d[t][key]['counts']) for t in sorted(d)] for d in curr])
            collisions[label].append(c[1]-c[0])
        if prev is not None:
            tasks = sorted(curr[0])
            if any(sorted(d) != tasks for d in prev+curr):
                raise ValueError('task mismatch')
            for label,key in METRICS.items():
                arr = np.array([[transition(a[t][key]['counts'], b[t][key]['counts'])
                                 for t in tasks] for a,b in zip(prev,curr)])
                # Conditional retention uses identical nonempty source tasks in both arms.
                ok = np.isfinite(arr[:,:,4]).all(axis=0)
                arr[:,~ok,4] = np.nan
                rows.append(dict(round_to=r, metric=label, retention_tasks=int(ok.sum()),
                                 plain=np.nanmean(arr[0],0).round(7).tolist(),
                                 learned=np.nanmean(arr[1],0).round(7).tolist()))
                trajectories[label].append(arr[1]-arr[0])
        prev = curr
    summary = {}
    for label, series in trajectories.items():
        a = np.stack(series).mean(0)
        summary[label] = {name: paired(col[np.isfinite(col)]) for name,col in
                          zip(['shared','newly_observed','not_reobserved','net','retention'],a.T)}
        summary[label]['retention_complete_tasks'] = int(np.isfinite(a[:,4]).sum())
        by_round = np.stack(collisions[label])
        fixed = np.isfinite(by_round).all(0)
        summary[label]['collision_fixed_tasks'] = int(fixed.sum())
        summary[label]['collision_R1_R10'] = paired(by_round[:,fixed].mean(0))
        summary[label]['collision_R10'] = paired(by_round[-1,fixed])
    return dict(collision_definition='P(same class in two correct draws without replacement), fixed tasks with at least two successes in both arms in every round. R1_R10 averages rounds.',
                description='Per task, adjacent rounds. Columns shared, newly_observed, not_reobserved, net, retention. '
                'Summary = Learned minus Plain, mean over nine transitions, pointwise paired task CI95. '
                'Retention summary restricted to nonempty source pools across all nine paired transitions.',
                summary=summary, transitions=rows)


if __name__ == '__main__':
    print(json.dumps(history(), indent=2, allow_nan=False))
