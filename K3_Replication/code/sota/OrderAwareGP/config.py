"""Configuration and protocol constants for the isolated Order-Aware GP baseline.

The O-GSGP defaults are copied from Table 1 of the PPSN paper.  The problem
and evaluation defaults follow this repository's K3 coverage protocols.
Keeping those two groups separate makes the domain adaptation
auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


SUPPORTED_COVERAGES: Tuple[int, ...] = (3,)
REQUIRED_COVERAGE = 3  # Backward-compatible default for existing K3 artifacts.

# In-place services must add coverage or precision. Movement to a different
# view remains eligible whenever the shared environment permits that action,
# including zero-gain photos at already completed views. Exact self/OFF is idle.
ACTION_SET_SEMANTICS = "positive_in_place_service_or_legal_movement_v3"
ARTIFACT_TAG = "actionsv3"

# Figure 5 of the supplementary material reports O-GSGP8 through iteration 10.
# The explicit Python implementation in this repository can exceed the paper's
# 1200-second budget before reaching that observed search depth, so a formal
# adapted run must complete at least these ten evolutionary updates.
PAPER_OBSERVED_MIN_GENERATIONS = 10


def method_name(required_coverage: int) -> str:
    if required_coverage not in SUPPORTED_COVERAGES:
        raise ValueError(f"unsupported coverage K={required_coverage}")
    return f"PPSN2026_O_GSGP8_K{required_coverage}"


def protocol_version(required_coverage: int) -> str:
    if required_coverage not in SUPPORTED_COVERAGES:
        raise ValueError(f"unsupported coverage K={required_coverage}")
    return f"order_aware_gp_k{required_coverage}_v3"


def formal_target_kind(required_coverage: int) -> str:
    if required_coverage not in SUPPORTED_COVERAGES:
        raise ValueError(f"unsupported coverage K={required_coverage}")
    return f"formal_k{required_coverage}_adapted_paper_setting_actionsv3"


METHOD_NAME = method_name(REQUIRED_COVERAGE)
PROTOCOL_VERSION = protocol_version(REQUIRED_COVERAGE)

# The paper obtains its target corpus by replaying instance-specific teachers on
# 150 separate target-generation instances.  The frozen UAV protocol has only
# nine training maps and forbids using test maps for preprocessing.  Four
# independently seeded successful replays per training map form the minimum
# balanced collection.
MIN_TARGET_REPLAYS_PER_MAP = 4
K3_TARGET_REPLAYS_PER_MAP = MIN_TARGET_REPLAYS_PER_MAP

# The source priority-rule GP has five per-action task attributes, current
# time, candidate count, and the mean of each action attribute.  The UAV
# adaptation keeps that exact local structure.  None of these values contains
# a future route, a rollout result, or a TSP cost-to-go.
ACTION_FEATURE_NAMES: Tuple[str, ...] = (
    "hard_coverage_gain",
    "surface_precision_gain",
    "travel_energy",
    "photo_service_cost",
    "target_visit_count",
)
FEATURE_NAMES: Tuple[str, ...] = (
    ACTION_FEATURE_NAMES
    + (
        "current_step",
        "candidate_count",
    )
    + tuple(f"mean_{name}" for name in ACTION_FEATURE_NAMES)
)


def validate_artifact_metadata(
    metadata: dict, required_coverage: int, *, artifact: str
) -> None:
    """Require explicit current-protocol identity; never relabel old artifacts."""

    expected = {
        "required_coverage": required_coverage,
        "method": method_name(required_coverage),
        "protocol": protocol_version(required_coverage),
        "action_set_semantics": ACTION_SET_SEMANTICS,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{artifact} {key} mismatch: expected {value!r}")
    if tuple(metadata.get("feature_names", ())) != FEATURE_NAMES:
        raise ValueError(f"{artifact} feature schema mismatch")

# Fixed constant terminal set used by the source priority-rule GP.
PAPER_CONSTANTS: Tuple[float, ...] = tuple(i / 5.0 for i in range(1, 11))


@dataclass(frozen=True)
class ProblemConfig:
    required_coverage: int = REQUIRED_COVERAGE
    max_steps: int = 600

    def validate(self) -> None:
        if self.required_coverage not in SUPPORTED_COVERAGES:
            raise ValueError(
                "OrderAwareGP supports K3; got "
                f"required_coverage={self.required_coverage}."
            )
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")


@dataclass(frozen=True)
class TeacherGPConfig:
    """Standard GP used to create one instance-specific target rule per map.

    These defaults follow the priority-rule GP settings referenced by the
    O-GSGP paper: full initialization, population 200, 200 generations,
    initial depth 6, maximum depth 12, crossover probability 1, mutation
    probability 0.02, and at most 10 depth-repair trials.
    """

    population_size: int = 200
    generations: int = 200
    initial_depth: int = 6
    max_depth: int = 12
    crossover_rate: float = 1.0
    mutation_rate: float = 0.02
    max_operator_trials: int = 10

    def validate(self) -> None:
        if self.population_size < 2 or self.population_size % 2:
            raise ValueError("teacher population_size must be an even integer >= 2")
        if self.generations < 1:
            raise ValueError("teacher generations must be >= 1")
        if not 1 <= self.initial_depth <= self.max_depth:
            raise ValueError("teacher depths must satisfy 1 <= initial <= max")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("teacher crossover_rate must be in [0, 1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("teacher mutation_rate must be in [0, 1]")
        if self.max_operator_trials < 1:
            raise ValueError("teacher max_operator_trials must be >= 1")


@dataclass(frozen=True)
class OGSGPConfig:
    """O-GSGP8 settings reported in Table 1 of the source paper."""

    population_size: int = 1024
    time_budget_seconds: float = 1200.0
    initial_min_depth: int = 2
    initial_max_depth: int = 6
    elite_count: int = 10
    tournament_size: int = 7
    crossover_rate: float = 0.85
    mutation_rate: float = 0.10
    reproduction_rate: float = 0.05
    max_depth: int = 8
    pruning_sample_size: int = 100
    decision_point_count: int = 3500
    mutation_step: float = 5.0
    max_operator_trials: int = 10
    minimum_generations: int = PAPER_OBSERVED_MIN_GENERATIONS
    max_generations: int | None = None

    def validate(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.time_budget_seconds <= 0:
            raise ValueError("time_budget_seconds must be positive")
        if not 1 <= self.initial_min_depth <= self.initial_max_depth:
            raise ValueError("initial depths must satisfy 1 <= min <= max")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [0, population_size)")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("invalid tournament_size")
        rate_sum = self.crossover_rate + self.mutation_rate + self.reproduction_rate
        if abs(rate_sum - 1.0) > 1e-12:
            raise ValueError(
                "crossover, mutation, and reproduction rates must sum to 1"
            )
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if self.pruning_sample_size < 1:
            raise ValueError("pruning_sample_size must be >= 1")
        if self.decision_point_count < 1:
            raise ValueError("decision_point_count must be >= 1")
        if self.mutation_step <= 0:
            raise ValueError("mutation_step must be positive")
        if self.max_operator_trials < 1:
            raise ValueError("max_operator_trials must be >= 1")
        if self.minimum_generations < 0:
            raise ValueError("minimum_generations must be >= 0")
        if self.max_generations is not None and self.max_generations < 0:
            raise ValueError("max_generations must be >= 0 or None")
        if (
            self.max_generations is not None
            and self.max_generations < self.minimum_generations
        ):
            raise ValueError("max_generations must be >= minimum_generations")


def config_dict(config: object) -> Dict[str, Any]:
    return asdict(config)  # type: ignore[arg-type]
