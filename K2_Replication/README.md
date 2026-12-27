# UAV coverage planning at K = 2

This package accompanies *Learning Symbolic Scoring Functions for Constrained Unmanned Aerial Vehicle Coverage Planning*. It covers the medium-coverage setting. Each sample requires two distinct viewpoint–direction pairs. A mission succeeds when the UAV completes coverage and returns to its start within 600 actions.

## Model selection

Methods with four-scene reevaluation use `308`, `44`, `296`, and `52` by default.

## What the data cover

The 26 JSON files in `data/test/building/` are the building-inspection subset of the 80 benchmark scenarios. The nine training files in `data/train/` are copies of nine of these same instances. The `training` column in `reference/instances.csv` identifies them. The remaining 17 building instances are outside the training set.

The other 54 scenarios were derived from UrbanScene3D. The [dataset terms](https://github.com/Linxius/UrbanScene3D) restrict redistribution of the data and their modified versions. See the [project page](https://vcc.tech/UrbanScene3D) for access to the original meshes. This release excludes those scenarios and the separate Dahongying case. The 26-instance averages therefore have a different denominator from the paper's 80-instance results.

## Check the package

Run these commands from the directory containing this file. The first checks the supplied data and reference records using the Python standard library. The second also uses NumPy to check the scene geometry through the COPT input reader. Both commands check files without running experiments. They do not test whether retraining reproduces the reported results.

```sh
python -B verify.py
python -B verify.py --geometry
```

- `code/copt_uav/full_lgp.csv` contains 78 Full LGP records for K = 2, one per building and evaluation seed (26 buildings × 3 seeds). COPT uses these fixed records for comparison, independently of new results in `results/`.

## Run a method

Use Python 3.10 or later with the packages in `requirements.txt` and a compatible CUDA-enabled PyTorch build for training. Graph visualization requires the Graphviz executable. The offline model requires a licensed COPT installation and its matching `coptpy` package. COPT uses one solver thread and a 500-second limit per instance.

Add `--show` to preview commands without launching them.

```sh
python -B run_k2.py train full --show
python -B run_k2.py evaluate full --show
python -B run_k2.py evaluate copt --show
```

Remove `--show` to run a command. Use the method identifiers below in place of `full`. No pretrained checkpoints are included. For methods with a training stage, run `train` before `evaluate`. The default training seed is 42 and the evaluation seeds are 42, 43 and 44.

| Identifier | Method | Stages | Main implementation under `code/` |
| --- | --- | --- | --- |
| `full` | Full LGP | Train, evaluate | `train_base.py`, `main_V5.py`, `evaluate.py` |
| `no_sdg` | w/o SDG | Train, evaluate | `train_lgp_no_gate.py` |
| `no_ptrg` | w/o PTRG | Train, evaluate | `train_no_planner_guard.py`, `evaluate_no_planner_guard.py` |
| `no_both` | w/o Both | Train, evaluate | `train_no_both_gates.py`, `evaluate_no_planner_guard.py` |
| `learned_linear` | Learned Linear | Train, evaluate | `sota/learned_linear/` |
| `ptrg` | PTRG-only | Train, evaluate | `ptrg/` |
| `no_ppo` | w/o PPO | Train, evaluate | `lgp_no_rl/` |
| `human_linear` | Human Linear | Train, evaluate | `train_base.py`, `main_V5.py` |
| `simple_linear` | Simple Linear | Train, evaluate | `simple_linear/` |
| `greedy` | Direct Greedy | Evaluate | `evaluate_greedy_baseline.py` |
| `ive` | Integrated viewpoint evaluation (IVE), adapted | Evaluate | `sota/JFR2025/` |
| `order_gp` | Order-aware GP | Train, evaluate | `sota/OrderAwareGP/` |
| `copt` | Offline mixed-integer model | Evaluate | `copt_uav/` |

Human Linear fixes the scoring rule and trains the operator policy. The w/o PPO variant evolves its scoring program with fixed operator rates. For Order-aware GP the training command first generates teacher targets.

For Full LGP, the training log records the planner input `p_mutation` after clipping to [0.18, 0.70]. The default search caps the mutation probability at 0.55.

For COPT, run the following commands with the interpreter that has access to the solver.

```sh
python -B code/copt_uav/run.py --k 2 --limit 26 --check
python -B run_k2.py evaluate copt
```

New outputs are written under `results/`. For Full LGP, Human Linear and the three gate ablations, specify `--run-dir` on evaluation if several training runs are present. Choose the directory containing `training_checkpoint.pth`. The fixed-rate variant uses `results/lgp_no_rl/seed42/` and `results/lgp_no_rl/seed42_eval26/`. Keep each new experiment in a fresh copy of the package to avoid mixing results.
