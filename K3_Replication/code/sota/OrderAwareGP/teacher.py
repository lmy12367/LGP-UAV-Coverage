"""Instance-specific standard GP used to generate target action rankings."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from dataclasses import asdict, dataclass
import multiprocessing as mp
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch

from .config import (
    ACTION_SET_SEMANTICS,
    FEATURE_NAMES,
    ProblemConfig,
    TeacherGPConfig,
    method_name,
    protocol_version,
    validate_artifact_metadata,
)
from .problem import CoveragePriorityProblem, K3PriorityProblem
from .semantics import DecisionDataset, DecisionPoint
from .tree import (
    Node,
    clone_tree,
    random_tree,
    standard_subtree_crossover,
    standard_subtree_mutation,
)


@dataclass(frozen=True)
class TeacherResult:
    tree: Node
    fitness: float
    history: tuple[dict, ...]


def _fitness_key(value: float) -> float:
    return float(value) if np.isfinite(value) else float("inf")


_WORKER_PROBLEM: CoveragePriorityProblem | None = None
_WORKER_SEED = 0


def _initialize_evaluation_worker(
    map_path: str,
    problem_config: ProblemConfig,
    seed: int,
    tsp_baseline_energy: float,
) -> None:
    """Create one reusable, isolated simulator in each evaluation process."""

    global _WORKER_PROBLEM, _WORKER_SEED
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A hosting process may already have initialised its inter-op pool.
        pass
    # The baseline is deterministic and already computed by the parent.
    # Seed the process-local cache so every worker does not repeat the costly
    # 2-opt calculation for the same large map.
    from .tsp_baseline import BASELINE_CACHE

    BASELINE_CACHE[map_path] = float(tsp_baseline_energy)
    _WORKER_PROBLEM = CoveragePriorityProblem(
        Path(map_path), problem_config, device="cpu"
    )
    _WORKER_SEED = int(seed)


def _evaluate_in_worker(tree: Node) -> float:
    if _WORKER_PROBLEM is None:  # pragma: no cover - worker contract guard
        raise RuntimeError("teacher evaluation worker was not initialized")
    return _fitness_key(_WORKER_PROBLEM.run(tree, seed=_WORKER_SEED).training_cost)


def evolve_instance_teacher(
    problem: CoveragePriorityProblem,
    config: TeacherGPConfig,
    *,
    seed: int,
    progress: Callable[[dict], None] | None = None,
    evaluation_workers: int = 1,
) -> TeacherResult:
    """Run the referenced family-replacement standard GP on one map."""

    config.validate()
    if evaluation_workers < 1:
        raise ValueError("evaluation_workers must be >= 1")
    rng = np.random.default_rng(seed)
    population = [
        random_tree(FEATURE_NAMES, rng, max_depth=config.initial_depth, method="full")
        for _ in range(config.population_size)
    ]

    def evaluate(tree: Node) -> float:
        result = problem.run(tree, seed=seed)
        return _fitness_key(result.training_cost)

    executor = None
    if evaluation_workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=evaluation_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_initialize_evaluation_worker,
            initargs=(
                str(problem.map_path),
                problem.config,
                seed,
                float(problem.env.tsp_baseline_energy),
            ),
        )

    def evaluate_many(trees: Sequence[Node]) -> list[float]:
        if executor is None:
            return [evaluate(tree) for tree in trees]
        return list(executor.map(_evaluate_in_worker, trees, chunksize=1))

    try:
        fitnesses = evaluate_many(population)
        history: list[dict] = []

        for generation in range(config.generations):
            best_index = int(np.argmin(fitnesses))
            record = {
                "generation": generation,
                "best_fitness": float(fitnesses[best_index]),
                "mean_fitness": float(np.mean(fitnesses)),
                "best_size": population[best_index].size,
                "best_depth": population[best_index].depth,
            }
            history.append(record)
            if progress is not None:
                progress(record)
            if generation + 1 >= config.generations:
                break

            order = rng.permutation(config.population_size)
            families: list[tuple[int, int, Node, Node, Node, Node]] = []
            children: list[Node] = []
            for offset in range(0, config.population_size, 2):
                index_a, index_b = int(order[offset]), int(order[offset + 1])
                parent_a, parent_b = population[index_a], population[index_b]

                if rng.random() <= config.crossover_rate:
                    child_a, child_b = standard_subtree_crossover(
                        parent_a,
                        parent_b,
                        rng,
                        max_depth=config.max_depth,
                        max_trials=config.max_operator_trials,
                    )
                else:
                    child_a, child_b = clone_tree(parent_a), clone_tree(parent_b)
                if rng.random() < config.mutation_rate:
                    child_a = standard_subtree_mutation(
                        child_a,
                        FEATURE_NAMES,
                        rng,
                        max_depth=config.max_depth,
                        max_trials=config.max_operator_trials,
                    )
                if rng.random() < config.mutation_rate:
                    child_b = standard_subtree_mutation(
                        child_b,
                        FEATURE_NAMES,
                        rng,
                        max_depth=config.max_depth,
                        max_trials=config.max_operator_trials,
                    )
                families.append(
                    (index_a, index_b, parent_a, parent_b, child_a, child_b)
                )
                children.extend((child_a, child_b))

            child_fitnesses = evaluate_many(children)
            next_population: list[Node] = []
            next_fitnesses: list[float] = []
            for family_index, family_members in enumerate(families):
                index_a, index_b, parent_a, parent_b, child_a, child_b = family_members
                family = [
                    (parent_a, fitnesses[index_a], False),
                    (parent_b, fitnesses[index_b], False),
                    (child_a, child_fitnesses[2 * family_index], True),
                    (child_b, child_fitnesses[2 * family_index + 1], True),
                ]
                child_entries = [entry for entry in family if entry[2]]
                best_child = min(child_entries, key=lambda entry: entry[1])
                remaining = [entry for entry in family if entry is not best_child]
                distinct = [
                    entry
                    for entry in remaining
                    if not np.isclose(entry[1], best_child[1], rtol=0.0, atol=1e-12)
                ]
                second = min(distinct or remaining, key=lambda entry: entry[1])
                next_population.extend(
                    (clone_tree(best_child[0]), clone_tree(second[0]))
                )
                next_fitnesses.extend((float(best_child[1]), float(second[1])))

            population, fitnesses = next_population, next_fitnesses
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    best_index = int(np.argmin(fitnesses))
    return TeacherResult(
        population[best_index], float(fitnesses[best_index]), tuple(history)
    )


def save_teacher(
    path: Path,
    result: TeacherResult,
    config: TeacherGPConfig,
    *,
    map_path: Path,
    seed: int,
    required_coverage: int = 3,
    problem_config: ProblemConfig | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": protocol_version(required_coverage),
        "method": method_name(required_coverage),
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "kind": "instance_specific_standard_gp_teacher",
        "required_coverage": int(required_coverage),
        "map_path": str(Path(map_path).resolve()),
        "seed": int(seed),
        "config": asdict(config),
        "problem_config": asdict(
            problem_config or ProblemConfig(required_coverage=required_coverage)
        ),
        "fitness": result.fitness,
        "feature_names": list(FEATURE_NAMES),
        "tree": result.tree.to_dict(),
        "tree_prefix": result.tree.prefix(),
        "history": list(result.history),
    }
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_teacher(
    path: Path,
    *,
    required_coverage: int = 3,
    map_path: Path | None = None,
    seed: int | None = None,
    config: TeacherGPConfig | None = None,
    problem_config: ProblemConfig | None = None,
) -> TeacherResult:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_artifact_metadata(
        payload, required_coverage, artifact=f"teacher checkpoint {path}"
    )
    if payload.get("kind") != "instance_specific_standard_gp_teacher":
        raise ValueError(f"not an OrderAwareGP teacher checkpoint: {path}")
    if map_path is not None and payload.get("map_path") != str(Path(map_path).resolve()):
        raise ValueError(f"teacher checkpoint map mismatch: {path}")
    if seed is not None and payload.get("seed") != seed:
        raise ValueError(f"teacher checkpoint seed mismatch: {path}")
    if config is not None and payload.get("config") != asdict(config):
        raise ValueError(f"teacher checkpoint configuration mismatch: {path}")
    if problem_config is not None and payload.get("problem_config") != asdict(problem_config):
        raise ValueError(f"teacher checkpoint problem configuration mismatch: {path}")
    return TeacherResult(
        tree=Node.from_dict(payload["tree"]),
        fitness=float(payload["fitness"]),
        history=tuple(payload.get("history", ())),
    )


def collect_target_decisions(
    map_paths: Sequence[Path],
    teachers: Sequence[Node],
    *,
    problem_config: ProblemConfig,
    seed: int,
    replays_per_map: int = 1,
    minimum_decisions: int | None = None,
    require_success: bool = True,
    max_attempts_per_map: int | None = None,
) -> tuple[list[DecisionPoint], list[dict]]:
    if len(map_paths) != len(teachers):
        raise ValueError("map_paths and teachers must have equal length")
    if replays_per_map < 1:
        raise ValueError("replays_per_map must be >= 1")
    if minimum_decisions is not None and minimum_decisions < 1:
        raise ValueError("minimum_decisions must be positive or None")
    if max_attempts_per_map is None:
        max_attempts_per_map = max(256, 8 * replays_per_map)
    if max_attempts_per_map < replays_per_map:
        raise ValueError("max_attempts_per_map must be >= replays_per_map")
    decisions: list[DecisionPoint] = []
    replay_summaries: list[dict] = []
    problems = [K3PriorityProblem(map_path, problem_config) for map_path in map_paths]
    accepted_counts = [0] * len(map_paths)
    attempt_counts = [0] * len(map_paths)
    completed_rounds = 0
    while completed_rounds < replays_per_map or (
        minimum_decisions is not None and len(decisions) < minimum_decisions
    ):
        for index, (map_path, tree, problem) in enumerate(
            zip(map_paths, teachers, problems)
        ):
            while True:
                attempt_index = attempt_counts[index]
                if attempt_index >= max_attempts_per_map:
                    raise RuntimeError(
                        "instance-specific teacher produced only "
                        f"{accepted_counts[index]} successful target replays "
                        f"out of {max_attempts_per_map} attempts on {map_path}; "
                        "refusing to admit failed trajectories into the "
                        "successful-replay target set"
                    )
                replay_seed = seed + attempt_index * len(map_paths) + index
                attempt_counts[index] += 1
                result = problem.run(tree, seed=replay_seed, record_decisions=True)
                success = bool(result.metrics["success"])
                accepted = success or not require_success
                summary = dict(result.metrics)
                summary.update(
                    {
                        "map_path": str(Path(map_path).resolve()),
                        "target_replay_attempt_index": attempt_index,
                        "accepted_target_replay_index": (
                            accepted_counts[index] if accepted else None
                        ),
                        "target_replay_seed": replay_seed,
                        "recorded_decision_points": len(result.decisions),
                        "accepted_for_targets": accepted,
                    }
                )
                replay_summaries.append(summary)
                if accepted:
                    decisions.extend(result.decisions)
                    accepted_counts[index] += 1
                    break
        completed_rounds += 1
    return decisions, replay_summaries


def make_fixed_target_dataset(
    decisions: Sequence[DecisionPoint],
    *,
    count: int,
    seed: int,
    metadata: dict | None = None,
) -> DecisionDataset:
    dataset = DecisionDataset(decisions, metadata)
    return dataset.sample(count, np.random.default_rng(seed))
