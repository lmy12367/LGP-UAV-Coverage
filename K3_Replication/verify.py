"""Validate the released subset and summarize existing measurements. No training or solver call."""
import csv
import math
from pathlib import Path
import statistics as stats
import sys
import ast
import json
from collections import defaultdict

from run_k3 import ROOT, CODE, METHODS, TEST, TRAIN


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(left, right, name):
    check(math.isclose(float(left), float(right), abs_tol=1e-7, rel_tol=1e-7), name)


def main():
    ref = ROOT / 'reference'
    inventory = read(ref / 'instances.csv')
    ids = {r['instance'] for r in inventory}
    training = {r['instance'] for r in inventory if r['training'] == '1'}
    check(len(ids) == len(inventory) == 26 and len(training) == 9, 'bad inventory')
    check({p.stem for p in TRAIN.glob('*.json')} == training, 'training set')
    check({p.relative_to(TEST).as_posix() for p in TEST.rglob('*.json')} ==
          {'building/' + i + '.json' for i in ids}, 'evaluation set')
    for f in CODE.rglob('*.py'):
        ast.parse(f.read_text(encoding='utf-8'), filename=str(f))
    for r in inventory:
        name = r['instance'] + '.json'
        obj = json.loads((TEST / 'building' / name).read_text(encoding='utf-8-sig'))
        check(len(obj['view_points']) == int(r['viewpoints']) and
              len(obj['sample_points']) == int(r['samples']), name)
        if r['instance'] in training:
            check(json.loads((TRAIN/name).read_text(encoding='utf-8-sig')) == obj,
                  'Training/evaluation map mismatch for '+name)
    data = read(ref / 'online_runs.csv')
    runs = defaultdict(dict)
    keys = {(i, j) for i in ids for j in (42, 43, 44)}
    for r in data:
        m, k = r['method'], (r['map'], int(r['eval_seed']))
        check(r['k']=='3' and k not in runs[m] and k in keys, (m, k))
        check(r['success'] in ('True', 'False') and 0 <= int(r['photo_count']) <= int(r['steps']) <= 600, (m,k))
        same(r['J'],sum(float(r[q]) for q in ('photo_ratio','precision_gap','energy_ratio')), (m,k))
        runs[m][k]=r
    check(set(runs) == set(METHODS) - {'copt'}, 'method list')
    print('K=3 | 26 building instances, including nine training instances')
    print('Method             completed     mean J (including failed missions)')
    for m, table in runs.items():
        check(set(table)==keys, m)
        n = sum(x['success']=='True' for x in table.values())
        print(f"{m:18} {n:3}/78        {stats.mean(float(x['J']) for x in table.values()):.6f}")
    paired = read(CODE / 'copt_uav/full_lgp.csv')
    check(len(paired)==len(keys) and {(x['map'],int(x['seed'])) for x in paired} == keys, 'reference pairs')
    for x in paired:
        check(x['split']=='building' and x['k']=='3', 'reference scope')
        same(x['J'],runs['full'][x['map'],int(x['seed'])]['J'],x['map'])
    copt = read(ref / 'copt_runs.csv')
    check(len(copt)==26 and {x['map'] for x in copt}==ids,'COPT coverage')
    gaps = []
    for row in copt:
        i = row['map']
        check(row['k']=='3' and int(row['time_limit_sec'])==1500, i)
        mean = stats.mean(float(runs['full'][i,seed]['J']) for seed in (42,43,44))
        same(mean,row['full_mean_J'],i)
        if row['proven_optimal']=='True':
            check(row['status']=='OPTIMAL', i)
            val=float(row['J'])
            gap=100*(mean-val)/val
            same(gap,row['full_opt_gap_pct'],i)
            gaps.append(gap)
        else:
            check(not row['full_opt_gap_pct'], i)
    print('Online records',len(data),'| COPT instances',len(copt))
    print(f'Proven optima {len(gaps)} | mean Full LGP gap on this subset {stats.mean(gaps):.2f}%')
    if '--geometry' in sys.argv:
        sys.path.insert(0, str(CODE/'copt_uav'))
        from problem import Scene
        for row in paired:
            if row['seed']!='42':
                continue
            i=row['map']
            scene=Scene.read(TEST / 'building' / (i+'.json'), row['energy_ref'])
            check((len(scene.ids),len(scene.samples),len(scene.pairs))==
                  tuple(int(row[k]) for k in ('n_views','n_samples','n_pairs')),i)
            same(scene.weight,row['weight'],i)
        print('All 26 COPT inputs match the archived geometry summaries.')


if __name__=='__main__':
    main()
