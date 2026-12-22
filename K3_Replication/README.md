# UAV coverage planning at K = 3

This package accompanies *Learning Symbolic Scoring Functions for Constrained Unmanned Aerial Vehicle Coverage Planning*. It covers the high-coverage setting. Each sample needs three distinct viewpoint–direction pairs. A mission succeeds when the UAV completes coverage and returns to its start within 600 actions.

## Model selection

Methods with four-scene reevaluation use `308`, `44`, `296`, and `52` by default.

For the Full LGP model reported in the paper, set `post_filter_full_map_stems` in `code/runtime_utils.py` to `("308", "44", "np_building1", "building1")` before training.

## What the data cover

The 26 JSON files in `data/test/building/` are the building-inspection subset of the 80 benchmark scenarios. The nine training files in `data/train/` are copies of nine of these same instances. The `training` column in `reference/instances.csv` identifies them. The remaining 17 building instances are outside the training set.

The other 54 scenarios were derived from UrbanScene3D. The [dataset terms](https://github.com/Linxius/UrbanScene3D) restrict redistribution of the data and their modified versions. See the [project page](https://vcc.tech/UrbanScene3D) for access to the original meshes. This release excludes those scenarios and the separate Dahongying case. The 26-instance averages therefore have a different denominator from the paper's 80-instance results.

## Check the archived results

Run the following commands from the directory containing this file. The first uses the Python standard library. The second also uses NumPy to load each instance through the COPT input reader. Neither command trains a model or calls the solver.

```sh
python -B verify.py
python -B verify.py --geometry
```

- `reference/online_runs.csv` contains three runs per instance for each of the 12 online methods. Each row identifies its method, map and evaluation seed. Terminal cost is the sum of `photo_ratio`, `precision_gap` and `energy_ratio`. Failed missions remain in the averages.
- `reference/copt_runs.csv` contains one solve per instance. Blank objective values indicate that the solver returned no feasible plan within the limit. The solver's `mip_gap` and the planner's `full_opt_gap_pct` measure different quantities.
- `code/copt_uav/full_lgp.csv` supplies the 78 matched Full LGP records for the offline comparison. New solver runs use this fixed reference.

For each of the seven instances with a proven optimum, the verification script averages Full LGP's three costs, subtracts the optimum, divides by the optimum and multiplies by 100. The mean of the seven percentages is 68.26%. This figure applies only to these seven instances. A feasible incumbent without proof of optimality is excluded from this calculation.

## Run a method

Use Python 3.10 or later with the packages in `requirements.txt`. The training runs used CUDA-enabled PyTorch 2.8. Use a compatible GPU and PyTorch build for training. Graph visualization also requires the Graphviz executable. Solving the offline model requires a licensed COPT installation and its matching `coptpy` package. The reported experiments used COPT 8.0.7, one solver thread and a 1,500-second limit per instance.

The launcher resolves paths from the package root. Add `--show` to preview a command without executing it. A quick CPU check for Direct Greedy on instance 9 should give 18 actions, 17 photographs and a terminal cost of approximately 3.330762.

```sh
python -B code/evaluate_greedy_baseline.py --k 3 --device cpu --map 9 --num-runs 1 --eval-seed 42 --test-dir data/test --output-dir results/example_9
python -B run_k3.py train full --show
python -B run_k3.py train full
python -B run_k3.py evaluate full
```

Use the method identifiers below in place of `full`. For methods with a training stage, run `train` before `evaluate`. The package contains source code and archived numeric outcomes. It does not contain pretrained binary checkpoints. The reference training seed is 42 and the evaluation seeds are 42, 43 and 44. Hardware, library versions and stochastic search may affect new results.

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

Human Linear fixes the scoring rule and trains the operator policy. The w/o PPO variant evolves its scoring program with fixed operator rates. For Order-aware GP the training command first generates teacher targets. For COPT, run the following commands with the interpreter that has access to the solver.

```sh
python -B code/copt_uav/run.py --k 3 --limit 26 --check
python -B run_k3.py evaluate copt
```

New outputs are written under `results/`. For Full LGP, Human Linear and the three gate ablations, specify `--run-dir` on evaluation if several training runs are present. Choose the directory containing `training_checkpoint.pth`. The fixed-rate variant uses `results/lgp_no_rl/seed42/` and `results/lgp_no_rl/seed42_eval26/`. Keep each new experiment in a fresh copy of the package to avoid mixing results. The verification script reads the archived CSV files independently of these new outputs.
