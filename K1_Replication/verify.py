"""Validate package contents and preview commands without running experiments."""
import csv
import math
from pathlib import Path
import sys
import ast
import json

from run_k1 import ROOT, CODE, METHODS, TEST, TRAIN, plan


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
    sys.path.insert(0, str(CODE))
    from coverage_target import K
    check(K == 1, 'wrong coverage target')
    check(len(set(METHODS)) == len(METHODS) == 13, 'method list')
    stages = 0
    commands = 0
    for method in METHODS:
        for stage in ('train', 'evaluate'):
            if stage == 'train' and method in ('greedy', 'ive', 'copt'):
                continue
            stages += 1
            for args in plan(method, stage, preview=True):
                commands += 1
                relative = args[1].replace('.', '/') + '.py' if args[0] == '-m' else args[0]
                check((CODE / relative).is_file(), relative)
                for flag in ('--coverage', '--k'):
                    if flag in args:
                        check(args[args.index(flag) + 1] == K, (method, flag))
                if '--time-limit' in args:
                    check(args[args.index('--time-limit') + 1] == 310, 'time limit')
                for flag in ('--num-runs', '--num_runs'):
                    if flag in args:
                        check(args[args.index(flag) + 1] == 3, 'evaluation repetitions')
    check(stages == 23 and commands == 24, 'incomplete launcher')
    paired = read(CODE / 'copt_uav/full_lgp.csv')
    keys = {(i, seed) for i in ids for seed in (42, 43, 44)}
    check(len(paired) == len(keys) and {(x['map'], int(x['seed'])) for x in paired} == keys,
          'reference pairs')
    for row in paired:
        check(row['split'] == 'building' and int(row['k']) == K, 'reference scope')
        check(math.isclose(float(row['J']), float(row['replay_J']), rel_tol=0, abs_tol=2e-5),
              'archived replay cost for ' + row['map'])
    print(f'K={K} | 13 methods, {stages} stages, {commands} commands, 26 buildings, '
          '9 training files, 78 historical COPT reference rows')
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
