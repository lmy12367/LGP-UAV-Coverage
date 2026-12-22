# LGP-UAV-Coverage
Replication code and benchmark instances for "Learning Symbolic Scoring Functions for Constrained Unmanned Aerial Vehicle Coverage Planning", covering all three coverage levels (K = 1, 2, 3).

## Choose a coverage level

Each directory is self-contained. Choose one package and follow its guide. The mission must meet the required number of distinct viewpoint–direction pairs at each surface sample and return to the starting viewpoint within 600 actions.

| Coverage | Required observations per sample | Package guide | Launcher |
| --- | ---: | --- | --- |
| Low | 1 | [K1_Replication](K1_Replication/README.md) | [run_k1.py](K1_Replication/run_k1.py) |
| Medium | 2 | [K2_Replication](K2_Replication/README.md) | [run_k2.py](K2_Replication/run_k2.py) |
| High | 3 | [K3_Replication](K3_Replication/README.md) | [run_k3.py](K3_Replication/run_k3.py) |

## Check the download

Run the following commands from the repository root with Python 3.10 or later. These checks read the local files and validate the scene geometry without training models, evaluating planners, or solving an optimization problem. The geometry checks require NumPy. Omit `--geometry` for standard-library checks only.

```sh
python -B K1_Replication/verify.py --geometry
python -B K2_Replication/verify.py --geometry
python -B K3_Replication/verify.py --geometry
```

## Methods

Use the identifiers below with the launcher for the selected level. The implementation paths are relative to that package's `code/` directory.

| Group | Method | Identifier | Implementation |
| --- | --- | --- | --- |
| Proposed | Full LGP | `full` | `train_base.py`, `main_V5.py`, `evaluate.py` |
| Ablation | w/o SDG | `no_sdg` | `train_lgp_no_gate.py` |
| Ablation | w/o PTRG | `no_ptrg` | `train_no_planner_guard.py`, `evaluate_no_planner_guard.py` |
| Ablation | w/o Both | `no_both` | `train_no_both_gates.py`, `evaluate_no_planner_guard.py` |
| Ablation | Learned Linear | `learned_linear` | `sota/learned_linear/` |
| Ablation | PTRG-only | `ptrg` | `ptrg/` |
| Ablation | w/o PPO | `no_ppo` | `lgp_no_rl/` |
| Online baseline | Human Linear | `human_linear` | `train_base.py`, `main_V5.py` |
| Online baseline | Simple Linear | `simple_linear` | `simple_linear/` |
| Online baseline | Direct Greedy | `greedy` | `evaluate_greedy_baseline.py` |
| Online baseline | Integrated viewpoint evaluation (IVE) | `ive` | `sota/JFR2025/` |
| Online baseline | Order-aware GP | `order_gp` | `sota/OrderAwareGP/` |
| Offline optimization | COPT mixed-integer model | `copt` | `copt_uav/` |

## Preview a run

These examples print the commands that the launcher would execute. Keep `--show` to preview only.

```sh
python -B K1_Replication/run_k1.py train full --show
python -B K2_Replication/run_k2.py train no_sdg --show
python -B K3_Replication/run_k3.py evaluate ive --show
python -B K3_Replication/run_k3.py evaluate copt --show
```

For an actual run, install the dependencies in the selected package's `requirements.txt` and follow its guide. Training requires a compatible CUDA-enabled PyTorch build. Graph visualization uses the Graphviz executable. The offline model requires a licensed COPT installation and a matching `coptpy` package.

Direct Greedy, IVE and COPT run without training. For the remaining methods, train before evaluating. No pretrained checkpoints are bundled. The launcher writes new outputs under the selected package's `results/` directory. Keep the archived files in `reference/` separate from new results.

## Data and reference files

The packages share the same **26 building-inspection instances**. The nine training instances belong to this set. Counting the three directories together would count each building more than once.

| Path within each package | Contents |
| --- | --- |
| `data/test/building/` | All 26 building instances in JSON format |
| `data/train/` | The nine training instances |
| `reference/instances.csv` | Instance IDs, training membership, viewpoint counts and sample counts |
| `code/copt_uav/full_lgp.csv` | Fixed Full LGP reference records for the COPT comparison |

The paper reports aggregate results over 80 scenarios. The other 54 scenarios were derived from [UrbanScene3D](https://vcc.tech/UrbanScene3D) and are excluded under its [redistribution terms](https://github.com/Linxius/UrbanScene3D). The separate Dahongying case is also outside this release. Results computed from the 26 shared instances describe that subset only. See each package guide for the scope of its archived records and instructions for new runs.
