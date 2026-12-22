"""Train ten scoring weights with CMA-ES and the existing task/PPO feedback."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from coverage_target import K
from sota.learned_linear.cma_es import CMAES
from sota.learned_linear.runtime import (
    BaselineConfig, DEVICE, FEATURE_NAMES, GpuUAVEnvironment, INITIAL_WEIGHTS, PROTOCOL,
    TRAIN_MAP_STEMS, aggregate_cost, atomic_checkpoint, atomic_json, capture_rng,
    cpu_copy, load_torch, make_agent, resource_usage, restore_rng, run_episode, seed_all,
    validate_weights,
)


def training_maps(directory):
    paths = sorted(Path(directory).resolve().glob("*.json"))
    if {p.stem for p in paths} != TRAIN_MAP_STEMS:
        raise ValueError("Formal training requires exactly the original nine maps in --train-dir; "
                         f"found {[p.stem for p in paths]}")
    return paths


def map_metadata(paths):
    return [{"path": str(p.resolve()), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in paths]


def choose_training_map(episode, paths, envs, curriculum_rng, rounds_per_generation=80):
    easy = [p for p in paths if envs[str(p)].N_samples <= 30]
    hard = [p for p in paths if envs[str(p)].N_samples > 30]
    easy = easy or list(paths)
    hard = hard or list(paths)
    if episode < int(rounds_per_generation * .5):
        return easy[episode % len(easy)]
    if episode < rounds_per_generation * 2:
        pool = easy if curriculum_rng.random_sample() < .7 else hard
        return pool[episode % len(pool)]
    return paths[episode % len(paths)]


def audit_candidates(population, costs, incumbent, count):
    """At most top-k vectors, including the incumbent, matching the audit budget."""
    order = sorted(range(len(costs)), key=lambda i: (costs[i], i))[:count]
    pool = [np.asarray(population[i], dtype=np.float64).copy() for i in order]
    if incumbent is not None and not any(np.array_equal(w, incumbent) for w in pool):
        pool[-1] = np.asarray(incumbent, dtype=np.float64).copy()
    unique = []
    for weights in pool:
        if not any(np.array_equal(weights, prior) for prior in unique):
            unique.append(weights)
    return unique


def _agent_state(agent):
    return {"policy": cpu_copy(agent.policy.state_dict()),
            "policy_old": cpu_copy(agent.policy_old.state_dict()),
            "optimizer": cpu_copy(agent.optimizer.state_dict())}


def _restore_agent(agent, state):
    agent.policy.load_state_dict(state["policy"])
    agent.policy_old.load_state_dict(state["policy_old"])
    agent.optimizer.load_state_dict(state["optimizer"])
    agent.memory.clear()


def validate_checkpoint(checkpoint):
    if checkpoint.get("protocol") != PROTOCOL:
        raise ValueError("Not a Learned Linear v1 checkpoint; LGP/Human Linear cannot be resumed here")
    config = BaselineConfig.from_dict(checkpoint["config"])
    if tuple(checkpoint.get("feature_names", ())) != FEATURE_NAMES:
        raise ValueError("Checkpoint feature order is incompatible")
    if checkpoint.get("phase") not in {"train", "audit", "complete"}:
        raise ValueError("Invalid checkpoint phase")
    completed = checkpoint["completed_generations"]
    episodes = checkpoint["completed_episodes"]
    block = config.population_size * config.evals_per_candidate
    if not 0 <= completed <= config.generations or not 0 <= episodes <= config.max_episodes:
        raise ValueError("Checkpoint counters exceed the configured budget")
    records = checkpoint["pending_records"]
    if len(records) != config.population_size or any(len(r) > config.evals_per_candidate for r in records):
        raise ValueError("Invalid pending candidate records")
    pending = sum(map(len, records))
    if episodes != completed * block + pending:
        raise ValueError("Checkpoint task counts do not match candidate records")
    if checkpoint["phase"] == "audit" and pending != block:
        raise ValueError("Audit began before every candidate received its task budget")
    complete = checkpoint["phase"] == "complete"
    if bool(checkpoint.get("training_complete")) != complete or complete != (completed == config.generations):
        raise ValueError("Inconsistent completion flag")
    if checkpoint.get("formal_best_weights") is not None:
        validate_weights(checkpoint["formal_best_weights"])
        if checkpoint.get("formal_best_policy_state") is None:
            raise ValueError("Selected weights are missing their paired PPO state")
    if complete and checkpoint.get("formal_best_weights") is None:
        raise ValueError("Completed training has no selected model")
    optimizer = CMAES.from_state_dict(checkpoint["cma_state"])
    if optimizer.generation != completed:
        raise ValueError("CMA generation count differs from training state")
    population = checkpoint["pending_population"]
    if optimizer.awaiting_tell != (population is not None):
        raise ValueError("CMA pending batch differs from the training phase")
    if population is not None and not np.array_equal(population, checkpoint["cma_state"]["pending_candidates"]):
        raise ValueError("Pending candidate weights differ from the CMA batch")
    if population is None and pending:
        raise ValueError("Task records have no corresponding candidate population")
    if checkpoint["phase"] == "audit":
        pool, audited = checkpoint["audit_pool"], checkpoint["audit_records"]
        if not pool or len(pool) != len(audited) or len(pool) > config.audit_top_k:
            raise ValueError("Invalid audit candidate pool")
        if any(len(r) > len(config.audit_map_stems) for r in audited):
            raise ValueError("Audit records exceed their map budget")
    return config


def train(config, paths, run_dir, resume=None, *, env_factory=None, agent_factory=None, episode_runner=None):
    """Run only on explicit CLI invocation. Factories permit synthetic orchestration tests."""
    env_factory = env_factory or GpuUAVEnvironment
    agent_factory = agent_factory or make_agent
    episode_runner = episode_runner or run_episode
    paths = [Path(p).resolve() for p in paths]
    run_dir = Path(run_dir).resolve()
    metadata = map_metadata(paths)
    if resume is not None:
        saved_config = validate_checkpoint(resume)
        if saved_config != config or resume["train_map_metadata"] != metadata:
            raise ValueError("Resume requires identical config and training map metadata")
        if resume["training_complete"]:
            raise ValueError("Training is already complete; no tasks were started")
    seed_all(config.seed)
    session_start = time.perf_counter()
    envs = {str(p): env_factory(str(p), device=DEVICE) for p in paths}
    agent = agent_factory()
    curriculum_rng = np.random.RandomState(config.seed)
    by_stem = {p.stem: p for p in paths}
    if any(stem not in by_stem for stem in config.audit_map_stems):
        raise ValueError("Every audit map must belong to the training set")
    audit_paths = [by_stem[stem] for stem in config.audit_map_stems]
    if resume is None:
        optimizer = CMAES(INITIAL_WEIGHTS, sigma=config.initial_sigma,
                          population_size=config.population_size, seed=config.seed)
        state = {
            "protocol": PROTOCOL, "required_coverage": K, "model_type": "learned_linear", "optimizer_name": "CMA-ES",
            "feature_names": list(FEATURE_NAMES), "config": config.to_dict(),
            "initial_weights": list(INITIAL_WEIGHTS), "train_maps": [str(p) for p in paths],
            "train_map_stems": [p.stem for p in paths], "train_map_metadata": metadata,
            "phase": "train", "completed_episodes": 0, "completed_generations": 0,
            "audit_episodes": 0, "training_environment_steps": 0, "audit_environment_steps": 0,
            "pending_population": None, "pending_records": [[] for _ in range(config.population_size)],
            "audit_pool": None, "audit_records": None, "pending_costs": None,
            "formal_best_weights": None, "formal_best_policy_state": None, "formal_best_cost": None,
            "formal_best_generation": None, "history": [], "generation_history": [],
            "training_complete": False, "training_elapsed_seconds": 0.0,
        }
        previous_elapsed = 0.0
    else:
        state = resume
        optimizer = CMAES.from_state_dict(state["cma_state"])
        _restore_agent(agent, state["current_agent_state"])
        curriculum_rng.set_state(state["curriculum_rng_state"])
        restore_rng(state["global_rng_state"])
        previous_elapsed = float(state["training_elapsed_seconds"])

    def save():
        state["cma_state"] = optimizer.state_dict()
        state["current_agent_state"] = _agent_state(agent)
        state["curriculum_rng_state"] = curriculum_rng.get_state()
        state["global_rng_state"] = capture_rng()
        state["training_elapsed_seconds"] = previous_elapsed + time.perf_counter() - session_start
        usage = resource_usage()
        previous_usage = state.get("resource_usage", {})
        state["resource_usage"] = {
            key: max(value or 0, previous_usage.get(key) or 0) if value is not None or previous_usage.get(key) is not None else None
            for key, value in usage.items()}
        atomic_checkpoint(run_dir / "training_checkpoint.pth", state)

    if resume is None:
        atomic_json(run_dir / "config.json", {"protocol": PROTOCOL, "required_coverage": K, "model_type": "learned_linear",
                                             **config.to_dict(), "train_maps": state["train_maps"]})
        save()
    while state["completed_generations"] < config.generations:
        generation = state["completed_generations"]
        if state["pending_population"] is None:
            state["pending_population"] = optimizer.ask()
            save()
        population = np.asarray(state["pending_population"])
        if state["phase"] == "train":
            for candidate in range(config.population_size):
                records = state["pending_records"][candidate]
                while len(records) < config.evals_per_candidate:
                    path = choose_training_map(state["completed_episodes"], paths, envs, curriculum_rng,
                                               config.population_size * config.evals_per_candidate)
                    record, _ = episode_runner(envs[str(path)], agent, population[candidate], config,
                                               training=True, capture_trajectory=False)
                    record = {**record, "map": path.stem}
                    records.append(record)
                    state["completed_episodes"] += 1
                    state["training_environment_steps"] += record["steps"]
                    state["history"].append({"kind": "train", "generation": generation + 1,
                                             "candidate": candidate, "weights": population[candidate].tolist(), **record})
                    save()
                    print(f"[Learned Linear] episode={state['completed_episodes']}/{config.max_episodes} "
                          f"generation={generation + 1} candidate={candidate} map={path.stem} "
                          f"success={record['success']} J={record['J']:.4f}", flush=True)
            costs = [aggregate_cost(records) for records in state["pending_records"]]
            state["pending_costs"] = costs
            state["audit_pool"] = audit_candidates(population, costs, state["formal_best_weights"], config.audit_top_k)
            state["audit_records"] = [[] for _ in state["audit_pool"]]
            state["phase"] = "audit"
            save()
        # PPO is frozen throughout this block; no choose_action/learn or memory writes.
        for candidate, weights in enumerate(state["audit_pool"]):
            records = state["audit_records"][candidate]
            while len(records) < len(audit_paths):
                path = audit_paths[len(records)]
                record, _ = episode_runner(envs[str(path)], agent, weights, config,
                                           training=False, capture_trajectory=False)
                record = {**record, "map": path.stem}
                records.append(record)
                state["audit_episodes"] += 1
                state["audit_environment_steps"] += record["steps"]
                state["history"].append({"kind": "audit", "generation": generation + 1,
                                         "candidate": candidate, "weights": np.asarray(weights).tolist(), **record})
                save()
        audit_costs = [aggregate_cost(records) for records in state["audit_records"]]
        winner = int(np.argmin(audit_costs))
        state["formal_best_weights"] = validate_weights(state["audit_pool"][winner]).tolist()
        state["formal_best_policy_state"] = cpu_copy(agent.policy.state_dict())
        state["formal_best_cost"] = audit_costs[winner]
        state["formal_best_generation"] = generation + 1
        # Standard CMA-ES uses all 16 candidates' task costs. Audits select the
        # deployed weight/PPO pair; they do not silently replace CMA ask samples.
        optimizer.tell(population, state["pending_costs"])
        state["generation_history"].append({
            "generation": generation + 1, "candidate_weights": population.tolist(),
            "candidate_costs": list(state["pending_costs"]),
            "audit_weights": [np.asarray(w).tolist() for w in state["audit_pool"]],
            "audit_costs": audit_costs, "selected_weights": state["formal_best_weights"],
            "selected_cost": state["formal_best_cost"], "sigma": float(optimizer.sigma),
        })
        state["completed_generations"] += 1
        state["pending_population"] = None
        state["pending_records"] = [[] for _ in range(config.population_size)]
        state["audit_pool"] = state["audit_records"] = state["pending_costs"] = None
        state["training_complete"] = state["completed_generations"] == config.generations
        state["phase"] = "complete" if state["training_complete"] else "train"
        save()
        atomic_json(run_dir / "training_history.json", {"tasks": state["history"], "generations": state["generation_history"]})
        atomic_json(run_dir / "weights.json", {
            "protocol": PROTOCOL, "required_coverage": K, "feature_names": list(FEATURE_NAMES),
            "weights": state["formal_best_weights"], "generation": state["formal_best_generation"],
            "audit_cost": state["formal_best_cost"], "training_complete": state["training_complete"],
            "note": "Use the paired PPO state in training_checkpoint.pth for evaluation.",
        })
        print(f"[Learned Linear] generation {generation + 1} selected cost={state['formal_best_cost']:.4f}", flush=True)
    atomic_json(run_dir / "training_summary.json", {
        "protocol": PROTOCOL, "required_coverage": K, "training_complete": True, "seed": config.seed,
        "completed_episodes": state["completed_episodes"], "audit_episodes": state["audit_episodes"],
        "total_task_evaluations": state["completed_episodes"] + state["audit_episodes"],
        "training_environment_steps": state["training_environment_steps"],
        "audit_environment_steps": state["audit_environment_steps"],
        "training_elapsed_seconds": state["training_elapsed_seconds"],
        "resource_usage": state["resource_usage"], "weights": state["formal_best_weights"],
        "formal_best_cost": state["formal_best_cost"],
    })
    return state


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New run directory; must not already exist")
    parser.add_argument("--resume", type=Path, help="Resume an existing run from its last completed task")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths/config only; no tasks or output writes")
    for name in ("seed", "population_size", "evals_per_candidate", "generations", "max_steps",
                 "planner_horizon", "planner_pop_size", "planner_generations", "audit_top_k"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    parser.add_argument("--initial-sigma", type=float)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        resume = None
        if args.resume:
            if args.output_dir:
                raise ValueError("--resume and --output-dir are mutually exclusive")
            run_dir = args.resume.resolve()
            resume = load_torch(run_dir / "training_checkpoint.pth")
            config = validate_checkpoint(resume)
            if resume["training_complete"]:
                raise ValueError("This run is already complete")
            train_dir = args.train_dir or Path(resume["train_maps"][0]).parent
        else:
            config = BaselineConfig()
            train_dir = args.train_dir or CODE_DIR.parent / "data" / "train"
            run_dir = args.output_dir or CODE_DIR.parent / "results" / "learned_linear" / (
                f"run_learned_linear_seed{args.seed if args.seed is not None else 42}_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        data = config.to_dict()
        for name in data:
            value = getattr(args, name, None)
            if value is not None:
                if resume is not None and value != data[name]:
                    raise ValueError(f"Cannot change {name} on resume")
                data[name] = value
        config = BaselineConfig.from_dict(data)
        paths = training_maps(train_dir)
        if resume is not None and resume["train_map_metadata"] != map_metadata(paths):
            raise ValueError("Training map paths/metadata changed since the checkpoint")
        if resume is None and run_dir.exists():
            raise ValueError("--output-dir already exists; choose a new directory or use --resume")
        if args.dry_run:
            print(json.dumps({"dry_run": True, "protocol": PROTOCOL, "required_coverage": K, "config": config.to_dict(),
                              "train_maps": [str(p) for p in paths], "run_dir": str(run_dir),
                              "regular_tasks": config.max_episodes,
                              "audit_tasks_upper_bound": config.generations * config.audit_top_k * len(config.audit_map_stems),
                              "will_train": False}, indent=2, ensure_ascii=False))
            return 0
        if resume is None:
            run_dir.mkdir(parents=True, exist_ok=False)
        train(config, paths, run_dir, resume=resume)
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Resume from the checkpoint of the last completed task; an interrupted task is repeated.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
