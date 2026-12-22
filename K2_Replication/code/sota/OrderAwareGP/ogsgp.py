"""Depth-limited Order-Aware Geometric Semantic GP (O-GSGP8)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import (
    ACTION_SET_SEMANTICS,
    FEATURE_NAMES,
    OGSGPConfig,
    method_name,
    protocol_version,
    validate_artifact_metadata,
)
from .semantics import DecisionDataset, semantic_preserving_prune
from .tree import (
    Node,
    clone_tree,
    paper_crossover,
    paper_mutation,
    ramped_half_and_half,
)


@dataclass(frozen=True)
class OGSGPResult:
    tree: Node
    fitness: float
    elapsed_seconds: float
    completed_generations: int
    stopping_reason: str
    history: tuple[dict, ...]


def _tournament(
    population: list[Node],
    fitnesses: list[float],
    rng: np.random.Generator,
    size: int,
) -> Node:
    indices = rng.integers(0, len(population), size=size)
    winner = min((int(index) for index in indices), key=lambda index: fitnesses[index])
    return population[winner]


def evolve_ogsgp(
    dataset: DecisionDataset,
    config: OGSGPConfig,
    *,
    seed: int,
    progress: Callable[[dict], None] | None = None,
) -> OGSGPResult:
    """Evolve O-GSGP8 using explicit offspring trees, as in the paper code."""

    config.validate()
    if len(dataset) != config.decision_point_count:
        raise ValueError(
            f"O-GSGP requires exactly {config.decision_point_count} fixed decision points; "
            f"dataset contains {len(dataset)}"
        )

    rng = np.random.default_rng(seed)
    started = time.monotonic()
    deadline = started + config.time_budget_seconds
    population = ramped_half_and_half(
        config.population_size,
        FEATURE_NAMES,
        rng,
        min_depth=config.initial_min_depth,
        max_depth=config.initial_max_depth,
    )

    def evaluate(tree: Node) -> float:
        value = dataset.fitness(tree)
        return value if np.isfinite(value) else float("inf")

    # Figure 4 evaluates each individual before pruning and carries that fitness
    # into selection; it does not perform a second full-set evaluation after
    # the sampled semantic-preserving pruning pass.
    fitnesses = [evaluate(tree) for tree in population]
    population = [
        semantic_preserving_prune(
            tree,
            dataset,
            rng,
            sample_size=config.pruning_sample_size,
        )
        for tree in population
    ]

    history: list[dict] = []
    completed_generations = 0
    stopping_reason = "unknown"
    while True:
        best_index = int(np.argmin(fitnesses))
        record = {
            "generation": completed_generations,
            "best_distance": float(fitnesses[best_index]),
            "mean_distance": float(np.mean(fitnesses)),
            "best_size": population[best_index].size,
            "best_depth": population[best_index].depth,
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(record)
        if progress is not None:
            progress(record)

        if (
            config.max_generations is not None
            and completed_generations >= config.max_generations
        ):
            stopping_reason = "max_generations"
            break
        if (
            time.monotonic() >= deadline
            and completed_generations >= config.minimum_generations
        ):
            stopping_reason = "time_budget_after_minimum_generations"
            break

        ranked = sorted(range(len(population)), key=lambda index: fitnesses[index])
        offspring = [
            clone_tree(population[index]) for index in ranked[: config.elite_count]
        ]
        while len(offspring) < config.population_size:
            draw = float(rng.random())
            if draw < config.crossover_rate:
                parent_a = _tournament(
                    population, fitnesses, rng, config.tournament_size
                )
                parent_b = _tournament(
                    population, fitnesses, rng, config.tournament_size
                )
                children = paper_crossover(
                    parent_a,
                    parent_b,
                    rng,
                    max_depth=config.max_depth,
                    max_trials=config.max_operator_trials,
                )
                offspring.extend(children[: config.population_size - len(offspring)])
            elif draw < config.crossover_rate + config.mutation_rate:
                parent = _tournament(population, fitnesses, rng, config.tournament_size)
                offspring.append(
                    paper_mutation(
                        parent,
                        FEATURE_NAMES,
                        rng,
                        mutation_step=config.mutation_step,
                        random_tree_min_depth=config.initial_min_depth,
                        random_tree_max_depth=config.initial_max_depth,
                        max_depth=config.max_depth,
                        max_trials=config.max_operator_trials,
                    )
                )
            else:
                offspring.append(
                    clone_tree(
                        _tournament(population, fitnesses, rng, config.tournament_size)
                    )
                )

        fitnesses = [evaluate(tree) for tree in offspring]
        population = [
            semantic_preserving_prune(
                tree,
                dataset,
                rng,
                sample_size=config.pruning_sample_size,
            )
            for tree in offspring
        ]
        completed_generations += 1

    best_index = int(np.argmin(fitnesses))
    return OGSGPResult(
        tree=population[best_index],
        fitness=float(fitnesses[best_index]),
        elapsed_seconds=time.monotonic() - started,
        completed_generations=completed_generations,
        stopping_reason=stopping_reason,
        history=tuple(history),
    )


def save_ogsgp_checkpoint(
    path: Path,
    result: OGSGPResult,
    config: OGSGPConfig,
    *,
    seed: int,
    target_dataset: Path,
    formal: bool,
    required_coverage: int = 2,
    target_seed: int | None = None,
    post_pruning_distance: float | None = None,
    post_pruning_diagnostic_seconds: float | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": protocol_version(required_coverage),
        "method": method_name(required_coverage),
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "kind": "formal_ogsgp8_rule" if formal else "debug_ogsgp8_rule",
        "required_coverage": int(required_coverage),
        "seed": int(seed),
        "config": asdict(config),
        "target_dataset": str(Path(target_dataset).resolve()),
        "target_seed": target_seed,
        "best_distance": result.fitness,
        "elapsed_seconds": result.elapsed_seconds,
        "completed_generations": result.completed_generations,
        "stopping_reason": result.stopping_reason,
        "feature_names": list(FEATURE_NAMES),
        "tree": result.tree.to_dict(),
        "tree_prefix": result.tree.prefix(),
        "tree_size": result.tree.size,
        "tree_depth": result.tree.depth,
        "history": list(result.history),
    }
    if post_pruning_distance is not None:
        payload.update(
            {
                "post_pruning_distance": float(post_pruning_distance),
                "post_pruning_distance_delta": float(post_pruning_distance)
                - result.fitness,
                "post_pruning_diagnostic_seconds": post_pruning_diagnostic_seconds,
                "post_pruning_diagnostic_scope": "full_fixed_target_dataset",
                "post_pruning_diagnostic_used_for_selection": False,
            }
        )
    # Training has no overwrite/resume mode. Preserve every previous rule,
    # including an explicitly selected output belonging to an older protocol.
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_ogsgp_checkpoint(
    path: Path, *, required_coverage: int | None = None
) -> tuple[Node, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload_coverage = int(payload.get("required_coverage", -1))
    expected_coverage = (
        payload_coverage if required_coverage is None else required_coverage
    )
    validate_artifact_metadata(
        payload, expected_coverage, artifact=f"O-GSGP checkpoint {path}"
    )
    if payload.get("kind") not in {"formal_ogsgp8_rule", "debug_ogsgp8_rule"}:
        raise ValueError(f"not an O-GSGP8 checkpoint: {path}")
    return Node.from_dict(payload["tree"]), payload
