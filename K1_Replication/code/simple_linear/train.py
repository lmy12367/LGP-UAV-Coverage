"""Learn ten linear weights with mission feedback; no LGP, PPO, or PTRG."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from simple_linear.cma_es import CMAES
from simple_linear.runtime import (
    DEVICE, FEATURE_NAMES, GpuUAVEnvironment, INITIAL_WEIGHTS, MODEL_TYPE,
    PROTOCOL, REQUIRED_COVERAGE, SimpleLinearConfig, TRAIN_MAP_STEMS, aggregate_cost, atomic_json,
    resource_usage, run_episode, set_eval_seed, validate_weights,
)


def training_maps(directory):
    paths = sorted(Path(directory).resolve().glob("*.json"))
    if {p.stem for p in paths} != set(TRAIN_MAP_STEMS):
        raise ValueError("Training requires exactly the original nine training maps; "
                         f"found {[p.stem for p in paths]}")
    return paths


def map_metadata(paths):
    return [{"path": str(p.resolve()), "size": p.stat().st_size,
             "mtime_ns": p.stat().st_mtime_ns} for p in paths]


def choose_training_map(episode, paths, envs, rng):
    """Preserve the original 40/160-mission curriculum boundaries."""
    easy = [p for p in paths if envs[str(p)].N_samples <= 30] or paths
    hard = [p for p in paths if envs[str(p)].N_samples > 30] or paths
    if episode < 40:
        return easy[episode % len(easy)]
    if episode < 160:
        pool = easy if rng.random_sample() < .7 else hard
        return pool[episode % len(pool)]
    return paths[episode % len(paths)]


def task_schedules(config, paths, envs):
    curriculum_rng = np.random.RandomState(config.seed)
    seed_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([config.seed, 741])))
    schedule = [{"map": choose_training_map(i, paths, envs, curriculum_rng).stem,
                 "seed": int(seed_rng.integers(0, 2**31))}
                for i in range(config.max_episodes)]
    # Every candidate and every generation sees the same audit tasks. Thus an
    # archived winner remains comparable without a moving PPO or validation set.
    audit = [{"map": stem, "seed": int(seed_rng.integers(0, 2**31))}
             for stem in config.audit_map_stems]
    return schedule, audit


def audit_candidates(population, costs, incumbent, count):
    order = sorted(range(len(costs)), key=lambda i: (costs[i], i))[:count]
    pool = [validate_weights(population[i]).tolist() for i in order]
    if incumbent is not None and list(incumbent) not in pool:
        pool[-1] = validate_weights(incumbent).tolist()
    unique = []
    for weights in pool:
        if weights not in unique:
            unique.append(weights)
    return unique


def _counter(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid checkpoint {name}")
    return value


def _finite_cost(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Checkpoint cost must be finite")
    return float(value)


def _validate_checkpoint(state):
    if state.get("protocol") != PROTOCOL or state.get("model_type") != MODEL_TYPE:
        raise ValueError("Not a Simple Linear checkpoint")
    if any(state.get(key) is not True for key in ("no_lgp", "no_ppo", "no_ptrg", "fixed_ga")):
        raise ValueError("Checkpoint includes incompatible planner components")
    if type(state.get("required_coverage")) is not int or state["required_coverage"] != REQUIRED_COVERAGE:
        raise ValueError("Checkpoint must explicitly record required_coverage=1")
    config = SimpleLinearConfig.from_dict(state["config"])
    if set(state["config"]) != set(config.to_dict()):
        raise ValueError("Checkpoint config must include every protocol field")
    if list(state["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("Checkpoint feature order is incompatible")
    paths = state["train_maps"]
    if len(paths) != len(TRAIN_MAP_STEMS) or {Path(p.replace("\\", "/")).stem for p in paths} != set(TRAIN_MAP_STEMS):
        raise ValueError("Invalid checkpoint training map set")
    if [m["path"] for m in state["train_map_metadata"]] != paths:
        raise ValueError("Training metadata paths disagree with training maps")
    for task in state["task_schedule"] + state["audit_schedule"]:
        if task["map"] not in set(TRAIN_MAP_STEMS) or not 0 <= _counter(task["seed"], "task seed") < 2**31:
            raise ValueError("Invalid scheduled task")
    if len(state["task_schedule"]) != config.max_episodes:
        raise ValueError("Training schedule does not match mission budget")
    if [task["map"] for task in state["audit_schedule"]] != list(config.audit_map_stems):
        raise ValueError("Audit schedule does not match configured maps")
    completed = _counter(state["completed_generations"], "generation count")
    episodes = _counter(state["completed_episodes"], "mission count")
    audit_episodes = _counter(state["audit_episodes"], "audit count")
    if completed > config.generations or episodes > config.max_episodes:
        raise ValueError("Checkpoint counters exceed training budget")
    records = state["pending_records"]
    if len(records) != config.population_size or any(len(r) > config.evals_per_candidate for r in records):
        raise ValueError("Invalid pending candidate records")
    # Candidates are evaluated consecutively; there cannot be a gap in a batch.
    lengths = [len(r) for r in records]
    if lengths != sorted(lengths, reverse=True) or sum(0 < n < config.evals_per_candidate for n in lengths) > 1:
        raise ValueError("Pending candidate records are not consecutive")
    pending = sum(lengths)
    block = config.population_size * config.evals_per_candidate
    if episodes != completed * block + pending:
        raise ValueError("Mission count disagrees with pending records")
    phase = state["phase"]
    if phase not in {"train", "audit", "complete"}:
        raise ValueError("Invalid checkpoint phase")
    if (state["training_complete"] is not (phase == "complete")
            or (phase == "complete") != (completed == config.generations)):
        raise ValueError("Inconsistent completion flag")
    optimizer = CMAES.from_state_dict(state["cma_state"])
    if optimizer.generation != completed or optimizer.population_size != config.population_size or optimizer.dimension != 10:
        raise ValueError("CMA state disagrees with training counters or configuration")
    population = state["pending_population"]
    if optimizer.awaiting_tell != (population is not None):
        raise ValueError("CMA pending batch disagrees with training state")
    if population is not None:
        if not np.array_equal(population, state["cma_state"]["pending_candidates"]):
            raise ValueError("Pending weights differ from the CMA batch")
    elif pending:
        raise ValueError("Task records have no candidate weights")
    if phase == "audit":
        if pending != block:
            raise ValueError("Audit started before the full training batch completed")
        costs, pool, audited = state["pending_costs"], state["audit_pool"], state["audit_records"]
        if len(costs) != config.population_size:
            raise ValueError("Invalid pending costs")
        for value in costs:
            _finite_cost(value)
        if not 1 <= len(pool) <= config.audit_top_k or len(pool) != len(audited):
            raise ValueError("Invalid audit pool")
        for weights in pool:
            validate_weights(weights)
        audit_lengths = [len(r) for r in audited]
        if (any(n > len(config.audit_map_stems) for n in audit_lengths)
                or audit_lengths != sorted(audit_lengths, reverse=True)
                or sum(0 < n < len(config.audit_map_stems) for n in audit_lengths) > 1):
            raise ValueError("Invalid audit task order")
    elif any(state[key] is not None for key in ("pending_costs", "audit_pool", "audit_records")):
        raise ValueError("Audit state exists outside audit phase")
    if len(state["generation_history"]) != completed:
        raise ValueError("Generation history count disagrees with checkpoint")
    train_history = [r for r in state["history"] if r["kind"] == "train"]
    audit_history = [r for r in state["history"] if r["kind"] == "audit"]
    if len(train_history) != episodes or len(audit_history) != audit_episodes or len(state["history"]) != episodes + audit_episodes:
        raise ValueError("Task history counts disagree with checkpoint")
    if audit_episodes > config.generations * config.audit_top_k * len(config.audit_map_stems):
        raise ValueError("Audit task count exceeds budget")
    for i, record in enumerate(train_history):
        task = state["task_schedule"][i]
        if (record["map"], record["task_seed"]) != (task["map"], task["seed"]):
            raise ValueError("Training history differs from task schedule")
    for record in audit_history:
        task = state["audit_schedule"][record["audit_map_index"]]
        if (record["map"], record["task_seed"]) != (task["map"], task["seed"]):
            raise ValueError("Audit history differs from fixed task schedule")
    best = state["formal_best_weights"]
    if best is not None:
        validate_weights(best)
        _finite_cost(state["formal_best_cost"])
        if not 1 <= _counter(state["formal_best_generation"], "selected generation") <= completed:
            raise ValueError("Selected generation has not completed")
    elif completed or state["formal_best_cost"] is not None or state["formal_best_generation"] is not None:
        raise ValueError("Completed generation is missing its selected model")
    if phase == "complete" and population is not None:
        raise ValueError("Completed run still has a pending CMA batch")
    return config


def validate_checkpoint(payload):
    """Validate the JSON checkpoint used by both resume and evaluation."""
    try:
        return _validate_checkpoint(payload)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid or incomplete Simple Linear checkpoint") from exc


def _export_model(run_dir, state):
    atomic_json(run_dir / "training_history.json", {"tasks": state["history"], "generations": state["generation_history"]})
    atomic_json(run_dir / "weights.json", {
        "protocol": PROTOCOL, "model_type": MODEL_TYPE, "required_coverage": REQUIRED_COVERAGE, "feature_names": list(FEATURE_NAMES),
        "weights": state["formal_best_weights"], "generation": state["formal_best_generation"],
        "audit_cost": state["formal_best_cost"], "training_complete": state["training_complete"],
        "selection": "lowest aggregate cost across fixed training-map audits; ties retain the earlier model",
    })
    if state["training_complete"]:
        keys = ("protocol", "model_type", "required_coverage", "training_complete", "completed_episodes", "audit_episodes",
                "training_environment_steps", "audit_environment_steps", "training_elapsed_seconds",
                "resource_usage", "formal_best_cost", "formal_best_generation")
        atomic_json(run_dir / "training_summary.json", {
            **{key: state[key] for key in keys}, "seed": state["config"]["seed"],
            "total_task_evaluations": state["completed_episodes"] + state["audit_episodes"],
            "weights": state["formal_best_weights"], "no_lgp": True, "no_ppo": True, "no_ptrg": True,
        })


def run_training(config, train_dir, output_dir, resume=False, dry_run=False, *,
                 env_factory=None, episode_runner=None):
    """Run explicit training, or validate a dry run without constructing scenes."""
    paths = training_maps(train_dir)
    metadata = map_metadata(paths)
    run_dir = Path(output_dir).resolve()
    state = None
    if resume:
        with (run_dir / "training_checkpoint.json").open(encoding="utf-8") as stream:
            state = json.load(stream)
        if validate_checkpoint(state) != config or state["train_map_metadata"] != metadata:
            raise ValueError("Resume requires identical configuration and training map metadata")
    elif run_dir.exists():
        raise ValueError("Output directory already exists; use --resume or select a new directory")
    if dry_run:
        result = {"dry_run": True, "protocol": PROTOCOL, "model_type": MODEL_TYPE, "required_coverage": REQUIRED_COVERAGE,
                  "config": config.to_dict(), "train_maps": [str(p) for p in paths],
                  "run_dir": str(run_dir), "regular_tasks": config.max_episodes,
                  "audit_tasks_upper_bound": config.generations * config.audit_top_k * len(config.audit_map_stems),
                  "no_lgp": True, "no_ppo": True, "no_ptrg": True, "will_train": False}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    if state is not None and state["training_complete"]:
        _export_model(run_dir, state)
        print("[Simple Linear K1] Training already complete; no missions started.", flush=True)
        return state
    env_factory = env_factory or GpuUAVEnvironment
    episode_runner = episode_runner or run_episode
    set_eval_seed(config.seed)
    print(f"[Simple Linear K1] Loading {len(paths)} training scenes; budget={config.max_episodes} "
          f"regular + at most {config.generations * config.audit_top_k * len(config.audit_map_stems)} audit missions.", flush=True)
    started = time.perf_counter()
    envs = {str(p): env_factory(str(p), device=DEVICE) for p in paths}
    by_stem = {p.stem: p for p in paths}
    if state is None:
        schedule, audits = task_schedules(config, paths, envs)
        optimizer = CMAES(INITIAL_WEIGHTS, sigma=config.initial_sigma,
                          population_size=config.population_size, seed=config.seed)
        state = {
            "protocol": PROTOCOL, "model_type": MODEL_TYPE, "required_coverage": REQUIRED_COVERAGE, "optimizer_name": "CMA-ES",
            "no_lgp": True, "no_ppo": True, "no_ptrg": True, "fixed_ga": True,
            "feature_names": list(FEATURE_NAMES), "config": config.to_dict(),
            "initial_weights": list(INITIAL_WEIGHTS), "train_maps": [str(p) for p in paths],
            "train_map_metadata": metadata, "task_schedule": schedule, "audit_schedule": audits,
            "phase": "train", "completed_episodes": 0, "completed_generations": 0, "audit_episodes": 0,
            "training_environment_steps": 0, "audit_environment_steps": 0,
            "pending_population": None, "pending_records": [[] for _ in range(config.population_size)],
            "pending_costs": None, "audit_pool": None, "audit_records": None,
            "formal_best_weights": None, "formal_best_cost": None, "formal_best_generation": None,
            "history": [], "generation_history": [], "training_complete": False,
            "training_elapsed_seconds": 0.0,
        }
        previous_elapsed = 0.0
        run_dir.mkdir(parents=True, exist_ok=False)
        atomic_json(run_dir / "config.json", {"protocol": PROTOCOL, "model_type": MODEL_TYPE, "required_coverage": REQUIRED_COVERAGE,
                    **config.to_dict(), "train_maps": state["train_maps"]})
    else:
        optimizer = CMAES.from_state_dict(state["cma_state"])
        previous_elapsed = state["training_elapsed_seconds"]

    def save():
        state["cma_state"] = optimizer.state_dict()
        state["training_elapsed_seconds"] = previous_elapsed + time.perf_counter() - started
        usage, previous = resource_usage(), state.get("resource_usage", {})
        state["resource_usage"] = {key: max(value or 0, previous.get(key) or 0)
                                   if value is not None or previous.get(key) is not None else None
                                   for key, value in usage.items()}
        atomic_json(run_dir / "training_checkpoint.json", state)

    def execute(task, weights):
        # Explicit per-task RNG resets make interruptions repeat only the
        # interrupted mission; no NumPy/Torch RNG pickles cross machines.
        set_eval_seed(task["seed"])
        record, _ = episode_runner(envs[str(by_stem[task["map"]])], validate_weights(weights),
                                   config, capture_trajectory=False)
        return {**record, "map": task["map"], "task_seed": task["seed"]}

    save()
    while state["completed_generations"] < config.generations:
        generation = state["completed_generations"] + 1
        if state["pending_population"] is None:
            state["pending_population"] = optimizer.ask().tolist()
            save()
        population = state["pending_population"]
        if state["phase"] == "train":
            for candidate in range(config.population_size):
                records = state["pending_records"][candidate]
                while len(records) < config.evals_per_candidate:
                    task = state["task_schedule"][state["completed_episodes"]]
                    record = execute(task, population[candidate])
                    records.append(record)
                    state["completed_episodes"] += 1
                    state["training_environment_steps"] += record["steps"]
                    state["history"].append({**record, "kind": "train", "generation": generation,
                                             "candidate": candidate, "weights": population[candidate]})
                    save()
                    print(f"[Simple Linear K1] train={state['completed_episodes']}/{config.max_episodes} "
                          f"generation={generation} candidate={candidate} map={record['map']} "
                          f"success={record['success']} J={record['J']:.4f}", flush=True)
            state["pending_costs"] = [aggregate_cost(records) for records in state["pending_records"]]
            state["audit_pool"] = audit_candidates(population, state["pending_costs"],
                                                   state["formal_best_weights"], config.audit_top_k)
            state["audit_records"] = [[] for _ in state["audit_pool"]]
            state["phase"] = "audit"
            save()
        for candidate, weights in enumerate(state["audit_pool"]):
            records = state["audit_records"][candidate]
            while len(records) < len(state["audit_schedule"]):
                index = len(records)
                record = execute(state["audit_schedule"][index], weights)
                records.append(record)
                state["audit_episodes"] += 1
                state["audit_environment_steps"] += record["steps"]
                state["history"].append({**record, "kind": "audit", "generation": generation,
                                         "candidate": candidate, "audit_map_index": index, "weights": weights})
                save()
                print(f"[Simple Linear K1] audit={state['audit_episodes']} generation={generation} "
                      f"candidate={candidate} map={record['map']} J={record['J']:.4f}", flush=True)
        audit_costs = [aggregate_cost(records) for records in state["audit_records"]]
        winner = int(np.argmin(audit_costs))
        if state["formal_best_cost"] is None or audit_costs[winner] < state["formal_best_cost"]:
            state["formal_best_weights"] = list(state["audit_pool"][winner])
            state["formal_best_cost"] = float(audit_costs[winner])
            state["formal_best_generation"] = generation
        optimizer.tell(population, state["pending_costs"])
        state["generation_history"].append({
            "generation": generation, "candidate_weights": population,
            "candidate_costs": state["pending_costs"], "audit_weights": state["audit_pool"],
            "audit_costs": audit_costs, "selected_weights": list(state["formal_best_weights"]),
            "selected_cost": state["formal_best_cost"], "selected_generation": state["formal_best_generation"],
            "sigma": float(optimizer.sigma),
        })
        state["completed_generations"] = generation
        state["pending_population"] = None
        state["pending_records"] = [[] for _ in range(config.population_size)]
        state["pending_costs"] = state["audit_pool"] = state["audit_records"] = None
        state["training_complete"] = generation == config.generations
        state["phase"] = "complete" if state["training_complete"] else "train"
        save()
        _export_model(run_dir, state)
        print(f"[Simple Linear K1] generation={generation} best audit cost={state['formal_best_cost']:.4f} "
              f"selected generation={state['formal_best_generation']}", flush=True)
    return state


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=CODE_DIR.parent / "data" / "train")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume --output-dir from its last completed mission")
    parser.add_argument("--dry-run", action="store_true", help="Validate metadata only; no missions or writes")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        config = SimpleLinearConfig(seed=args.seed)
        run_training(config, args.train_dir, args.output_dir, resume=args.resume, dry_run=args.dry_run)
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Use --resume with the same output directory; only the interrupted mission repeats.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
