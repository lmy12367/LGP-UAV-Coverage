"""Entry point for individual runs on the shareable building subset."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
TRAIN = ROOT / 'data/train'
TEST = ROOT / 'data/test'
OUT = ROOT / 'results'
BASE = {'full': 'lgp', 'human_linear': 'human_linear'}
GATES = {'no_sdg': 'train_lgp_no_gate', 'no_ptrg': 'train_no_planner_guard',
         'no_both': 'train_no_both_gates'}
SPECIAL = {'simple_linear': 'simple_linear', 'learned_linear': 'sota.learned_linear',
           'ptrg': 'ptrg'}
METHODS = (*BASE, *GATES, *SPECIAL, 'no_ppo', 'greedy', 'ive', 'order_gp', 'copt')


def plan(method, stage, run=None, preview=False):
    """Build commands with absolute data paths. Always execute from code/."""
    models = OUT / 'models' / method
    dest = OUT / method
    args = ['--test-dir', TEST, '--output-dir', dest, '--num-runs', 3, '--eval-seed', 42]
    if stage == 'train':
        if method in BASE:
            return [['train_base.py', BASE[method], models]]
        if method in GATES:
            cmd = [GATES[method]+'.py', '--seed', 42, '--base_results_dir', models]
            if method != 'no_sdg':
                cmd += ['--train_dir', TRAIN]
            return [cmd]
        if method in SPECIAL:
            return [['-m', SPECIAL[method]+'.train', '--seed', 42, '--train-dir', TRAIN,
                     '--output-dir', models]]
        if method == 'no_ppo':
            return [['lgp_no_rl/train.py']]
        if method == 'order_gp':
            return [['-m', 'sota.OrderAwareGP.generate_targets', '--coverage', 3, '--seed', 42],
                    ['-m', 'sota.OrderAwareGP.train', '--coverage', 3, '--seed', 42,
                     '--target-seed', 42, '--output-dir', models]]
        raise ValueError('This method has no training stage.')
    if method in BASE or method in GATES:
        if not run:
            folders = sorted({p.parent for p in models.glob('run_*/training_checkpoint.pth')})
            if len(folders) == 1:
                run = folders[0]
            elif preview:
                run = models / 'run_TIMESTAMP'
            else:
                raise ValueError('Train first or specify one model directory with --run-dir.')
        cmd = ['evaluate.py', '--run_dir', run, '--test_dir', TEST, '--output_dir', dest,
               '--num_runs', 3, '--eval_seed', 42, '--max_steps', 600]
        if method in ('no_ptrg', 'no_both'):
            cmd[0] = 'evaluate_no_planner_guard.py'
            cmd += ['--expected_variant', 'no_planner_guard' if method == 'no_ptrg' else 'no_both_gates']
        return [cmd]
    if method in SPECIAL:
        return [['-m', SPECIAL[method]+'.evaluate', '--run-dir', run or models, *args]]
    if method == 'no_ppo':
        return [['lgp_no_rl/evaluate.py']]
    if method == 'greedy':
        return [['evaluate_greedy_baseline.py', '--k', 3, '--device', 'cpu', *args]]
    if method == 'ive':
        return [['-m', 'sota.JFR2025.run_jfr2025_eval', '--k', 3, *args]]
    if method == 'order_gp':
        return [['-m', 'sota.OrderAwareGP.evaluate', '--coverage', 3,
                 '--checkpoint', (run or models) / 'checkpoint.json', *args]]
    if method == 'copt':
        return [['copt_uav/run.py', '--k', 3, '--limit', 26, '--time-limit', 1500]]
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('train', 'evaluate'))
    ap.add_argument('method', choices=METHODS)
    ap.add_argument('--run-dir', type=Path, help='Select a trained run for evaluation.')
    ap.add_argument('--show', action='store_true', help='Print commands only.')
    a = ap.parse_args()
    if a.run_dir and (a.stage != 'evaluate' or a.method in ('no_ppo','ive','copt','greedy')):
        ap.error('--run-dir does not apply to this command.')
    try:
        commands = plan(a.method, a.stage, a.run_dir.resolve() if a.run_dir else None, a.show)
    except ValueError as exc:
        ap.error(str(exc))
    if not a.show:
        if len(list(TRAIN.glob('*.json'))) != 9 or len(list(TEST.rglob('*.json'))) != 26:
            ap.error('Expected the nine training files and 26 shared building instances.')
        if a.stage == 'evaluate' and a.method not in ('copt', 'no_ppo') and (OUT/a.method).exists():
            ap.error('Evaluation output exists. Choose a fresh working copy or use the native resume option.')
        OUT.mkdir(exist_ok=True)
        if a.stage == 'train':
            (OUT/'models').mkdir(exist_ok=True)
    for c in commands:
        cmd = [sys.executable, '-B', '-u', *map(str, c)]
        print('Working directory', CODE, flush=True)
        print(subprocess.list2cmdline(cmd), flush=True)
        if not a.show:
            subprocess.run(cmd, cwd=CODE, check=True)


if __name__ == '__main__':
    main()
