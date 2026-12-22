"""Train the fixed-coverage LGP from its initial population with constant GA rates."""

import argparse
import sys
from pathlib import Path

# Keep the local fixed-rate planner ahead of the shared package directory.
sys.path.append(str(Path(__file__).resolve().parents[1]))
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from evolution import LGPEvolutionEngine, _episode_cost_from_record
from gpu_uav_env import DEVICE, GpuUAVEnvironment
from lgp_scorer import count_dependent_features, decode_program_to_str, get_feature_names
from mission import run_mission
from settings import K, CONFIG, PROTOCOL, TRAIN_DIR, datasets, load_checkpoint, set_global_seed


def map_groups(envs, config):
    # Original main_V5 curriculum and full reevaluation set. Preferred IDs are
    # drawn from the hard group first, then filled by decreasing sample count.
    small = [name for name, env in envs.items() if env.N_samples <= 30] or list(envs)
    large = [name for name, env in envs.items() if env.N_samples > 30] or list(envs)
    priority = [name for name in config.post_filter_full_map_stems if name in large]
    by_size = sorted(envs, key=lambda name: (-envs[name].N_samples, name))
    audit = list(dict.fromkeys(priority + by_size))[:4]
    return small, large, audit


def training_map(episode, config, names, small, large, rng):
    rounds = config.lgp_pop_size * config.lgp_evals_per_program
    if episode < int(rounds * 0.5):
        pool = small
    elif episode < rounds * 2:
        pool = small if rng.random() < 0.7 else large
    else:
        pool = names
    return pool[episode % len(pool)]


def mission_record(metrics, name):
    return dict(
        J=metrics["J"], success=metrics["success"],
        constraints_met=metrics["constraints_met"], total_constraints=metrics["total_constraints"],
        dead_ret=metrics["dead_return_count"], rep_photo=metrics["repeat_pair_count"],
        zero_photo=metrics["zero_gain_photo_count"], photo_count=metrics["photo_count"],
        energy_ratio=metrics["energy_ratio"], map_name=name,
    )


def reevaluate(population, envs, audit, config, nr, records):
    def _episode_records_to_cost(records, program_tensor):
        if not records:
            return 999999999.0
        episode_costs = [_episode_cost_from_record(record) for record in records]
        mean_cost = sum(episode_costs) / len(episode_costs)
        map_costs = {}
        for record, episode_cost in zip(records, episode_costs):
            map_name = record.get("map", "unknown")
            map_costs.setdefault(map_name, []).append(episode_cost)
        worst_map_cost = max(sum(costs) / len(costs) for costs in map_costs.values()) if map_costs else mean_cost
        cost = 0.4 * mean_cost + 0.6 * worst_map_cost
        if count_dependent_features(program_tensor, config.lgp_num_features, nr) == 2:
            cost += 8.0
        return float(cost)

    costs = []
    for i, program in enumerate(population):
        tasks = []
        for name in audit:
            metrics, _ = run_mission(envs[name], program, config, "reeval")
            row = mission_record(metrics, name)
            row["map"] = row.pop("map_name")
            photos = max(1, row["photo_count"])
            row["catastrophic"] = (row["dead_ret"] / photos > 0.35
                                   or row["rep_photo"] / photos > 0.28
                                   or row["zero_photo"] / photos > 0.28)
            tasks.append(row)
        cost = _episode_records_to_cost(tasks, program)
        costs.append(cost)
        records.append({"candidate": i, "cost": cost, "missions": tasks})
        print(f"[reeval] {i + 1}/{len(population)} cost={cost:.3f}")
    if not any(np.isfinite(cost) for cost in costs):
        raise ValueError("All reevaluation costs were non-finite.")
    return costs


def save_checkpoint(out, config, engine, rng, history, audit, audits):
    finished = len(history)
    path = out / "training_checkpoint.pth"
    state = {
        "training_protocol_version": PROTOCOL, "required_coverage": K,
        "experiment_config": asdict(config),
        "last_completed_episode": finished,
        "is_formal_eval_candidate": finished == config.max_episodes and not any(engine.episode_records),
        "formal_best_lgp_program": engine.get_best_program().cpu(),
        "lgp_population": engine.population.cpu(),
        "lgp_active_idx": engine.active_idx,
        "lgp_episode_records": engine.episode_records,
        "lgp_global_best_cost": engine.global_best_cost,
        "lgp_generation": engine.generation_count,
        "history": history, "reevaluation_maps": audit, "reevaluations": audits,
        "curriculum_rng_state": rng.get_state(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore(state, engine, rng, audit):
    if state["reevaluation_maps"] != audit:
        raise ValueError("Reevaluation maps changed since checkpoint.")
    engine.population = state["lgp_population"].to(DEVICE)
    engine.active_idx = state["lgp_active_idx"]
    engine.episode_records = state["lgp_episode_records"]
    engine.global_best_program = state["formal_best_lgp_program"].to(DEVICE)
    engine.best_program_cache = engine.global_best_program.clone()
    engine.global_best_cost = state["lgp_global_best_cost"]
    engine.generation_count = state["lgp_generation"]
    rng.set_state(state["curriculum_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    if DEVICE.type == "cuda" and state["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng_state"])
    return state["history"], state["reevaluations"]


def save_generation(out, engine, episode, records):
    directory = out / "lgp_generation_snapshots" / f"gen_{engine.generation_count:03d}_ep_{episode:04d}"
    directory.mkdir(exist_ok=True, parents=True)
    best = engine.get_best_program().cpu()
    torch.save(best, directory / "history_best_program.pth")
    text = decode_program_to_str(best, get_feature_names(engine.num_features), engine.num_registers)
    (directory / "history_best_program.txt").write_text(text, encoding="utf-8")
    (directory / "reevaluation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[generation {engine.generation_count}] best cost={engine.global_best_cost:.3f}")


def train(paths, out, config=CONFIG, resume=False):
    if config.max_episodes % (config.lgp_pop_size * config.lgp_evals_per_program):
        raise ValueError("The training budget must finish on a generation boundary.")
    state = None
    if (out / "training_checkpoint.pth").exists():
        if not resume:
            raise FileExistsError(f"{out} already contains a run. Use --resume to continue.")
        state = load_checkpoint(out, config)
        if state["is_formal_eval_candidate"]:
            print(f"[resume] training complete at episode {state['last_completed_episode']}")
            return
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} has files but no training checkpoint.")
    set_global_seed(config.seed)
    envs = {p.stem: GpuUAVEnvironment(str(p), device=DEVICE) for p in paths}
    small, large, audit = map_groups(envs, config)
    names = list(envs)
    print(f"[train] device={DEVICE} seed={config.seed} reevaluation={audit}")
    rng = np.random.RandomState(config.seed)
    engine = LGPEvolutionEngine(
        pop_size=config.lgp_pop_size,
        num_features=config.lgp_num_features,
        evals_per_program=config.lgp_evals_per_program,
        crossover_rate=config.lgp_crossover_rate,
        mutation_rate=config.lgp_mutation_rate,
        elite_ratio=config.lgp_elite_ratio,
        enable_immigration=config.enable_immigration,
        device=DEVICE,
    )
    if state is not None:
        history, audits = restore(state, engine, rng, audit)
        print(f"[resume] next episode {len(history) + 1}")
    else:
        history, audits = [], []
        out.mkdir(parents=True, exist_ok=True)
        meta = dict(asdict(config), variant=PROTOCOL, required_coverage=K, device=str(DEVICE),
                    training_maps=names, reevaluation_maps=audit, torch_version=str(torch.__version__))
        (out / "ablation_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        save_checkpoint(out, config, engine, rng, history, audit, audits)

    for episode in range(len(history), config.max_episodes):
        name = training_map(episode, config, names, small, large, rng)
        start = time.perf_counter()
        metrics, _ = run_mission(envs[name], engine.get_active_program(), config, "train")
        row = dict(metrics, episode=episode + 1, map=name, program=engine.active_idx,
                   elapsed_sec=time.perf_counter() - start)
        history.append(row)
        engine.record_episode(**mission_record(metrics, name))
        print(f"[train] {episode + 1}/{config.max_episodes} {name} success={row['success']} "
              f"J={row['J']:.4f} steps={row['steps']} sec={row['elapsed_sec']:.1f}")
        if engine.should_evolve():
            records = []
            engine.evolve(
                post_filter_cost_fn=lambda pop: reevaluate(
                    pop, envs, audit, config, engine.num_registers, records
                ),
                raw_top_k=config.post_filter_raw_top_k,
            )
            audits.append(records)
            save_generation(out, engine, episode + 1, records)
        # Only save completed episodes, including the complete audit at a boundary.
        save_checkpoint(out, config, engine, rng, history, audit, audits)
    (out / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[train] finished {len(history)} missions, {engine.generation_count} generations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check paths and parameters without training.")
    args = parser.parse_args()
    training, tests = datasets()
    print(f"{PROTOCOL}  device={DEVICE}  train={len(training)}  test={len(tests)}  output={TRAIN_DIR}")
    if not args.check:
        train(training, TRAIN_DIR, resume=args.resume)
