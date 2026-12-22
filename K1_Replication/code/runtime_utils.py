from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch

from reevaluation import REEVALUATION_SCENES


FORMAL_LGP_PROGRAM_KEY = "formal_best_lgp_program"


ABLATION_KEY_MAP = {
    "SCORER_TYPE": "scorer_type",
    "LGP_NUM_FEATURES": "lgp_num_features",
    "ENABLE_THREE_MODE": "enable_three_mode",
    "ENABLE_GREEDY_SEED": "enable_greedy_seed",
    "ENABLE_TABU": "enable_tabu",
    "ENABLE_TARGET_AWARE": "enable_target_aware",
    "ENABLE_PREFIX_LAYERING": "enable_prefix_layering",
    "PREFIX_LAYER_STEPS": "prefix_layer_steps",
    "PREFIX_LAYER_TOP_K": "prefix_layer_top_k",
    "scorer_type": "scorer_type",
    "lgp_num_features": "lgp_num_features",
    "enable_three_mode": "enable_three_mode",
    "enable_greedy_seed": "enable_greedy_seed",
    "enable_tabu": "enable_tabu",
    "enable_target_aware": "enable_target_aware",
    "enable_prefix_layering": "enable_prefix_layering",
    "prefix_layer_steps": "prefix_layer_steps",
    "prefix_layer_top_k": "prefix_layer_top_k",
}


@dataclass(frozen=True)
class ExperimentConfig:
    scorer_type: str = "lgp"
    lgp_num_features: int = 10
    enable_three_mode: bool = False
    enable_greedy_seed: bool = False
    enable_tabu: bool = False
    enable_target_aware: bool = False
    lgp_pop_size: int = 16
    lgp_evals_per_program: int = 5
    lgp_crossover_rate: float = 0.6
    lgp_mutation_rate: float = 0.25
    lgp_elite_ratio: float = 0.25
    enable_immigration: bool = False
    planner_horizon: int = 12
    planner_pop_size: int = 512
    planner_generations: int = 10
    post_filter_raw_top_k: int = 4
    post_filter_full_map_stems: Tuple[str, ...] = REEVALUATION_SCENES
    max_episodes: int = 320
    max_steps: int = 600
    checkpoint_interval: int = 80
    seed: int = 42
    base_results_dir: str = "results/full"
    resume_training: bool = False
    resume_run_dir: str = ""
    resume_fix_legacy_episode_off_by_one: bool = False


@dataclass(frozen=True)
class EvalConfig:
    scorer_type: str
    lgp_num_features: int
    enable_three_mode: bool
    enable_greedy_seed: bool
    enable_tabu: bool
    enable_target_aware: bool
    enable_prefix_layering: bool
    prefix_layer_steps: int
    prefix_layer_top_k: int
    max_steps: int
    planner_horizon: int
    planner_pop_size: int
    planner_generations: int


@dataclass(frozen=True)
class StagnationUpdate:
    made_progress: bool
    bad_step: bool
    next_stagnation_steps: int


SAFE_EVAL_DEFAULTS: Dict[str, Any] = {
    "scorer_type": None,
    "lgp_num_features": 10,
    "enable_three_mode": False,
    "enable_greedy_seed": False,
    "enable_tabu": False,
    "enable_target_aware": False,
    "enable_prefix_layering": False,
    "prefix_layer_steps": 3,
    "prefix_layer_top_k": 3,
}

EVAL_EXPERIMENT_FIELDS = (
    "scorer_type",
    "lgp_num_features",
    "enable_three_mode",
    "enable_greedy_seed",
    "enable_tabu",
    "enable_target_aware",
)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_ablation_source(source: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not isinstance(source, Mapping):
        return {}
    normalized: Dict[str, Any] = {}
    for key, value in source.items():
        mapped = ABLATION_KEY_MAP.get(key)
        if mapped is not None and value is not None:
            normalized[mapped] = value
    return normalized


def validate_ablation_config(ablation: Mapping[str, Any]) -> None:
    scorer_type = ablation.get("scorer_type")
    if scorer_type == "linear":
        raise ValueError(
            "scorer_type='linear' is disabled in V10.2. "
            "The legacy old A-group path is tracked as linear = linear_A = old A-group. "
            "Use 'human_linear' or 'lgp' instead."
        )
    if scorer_type not in {"human_linear", "lgp"}:
        raise ValueError(
            f"Unsupported scorer_type={scorer_type!r}, expected 'human_linear' or 'lgp'."
        )
    lgp_num_features = int(ablation.get("lgp_num_features", 10))
    if lgp_num_features not in {3, 7, 9, 10}:
        raise ValueError(f"Unsupported lgp_num_features={lgp_num_features}, expected one of 3/7/9/10.")


def experiment_config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    return asdict(config)


def experiment_ablation_dict(config: ExperimentConfig) -> Dict[str, Any]:
    return {
        "SCORER_TYPE": config.scorer_type,
        "LGP_NUM_FEATURES": config.lgp_num_features,
        "ENABLE_THREE_MODE": config.enable_three_mode,
        "ENABLE_GREEDY_SEED": config.enable_greedy_seed,
        "ENABLE_TABU": config.enable_tabu,
        "ENABLE_TARGET_AWARE": config.enable_target_aware,
    }


def _migrate_legacy_experiment_config_fields(source: Mapping[str, Any]) -> Dict[str, Any]:
    migrated: Dict[str, Any] = dict(source)
    if "post_filter_raw_top_k" not in migrated and migrated.get("post_filter_top_k") is not None:
        migrated["post_filter_raw_top_k"] = migrated["post_filter_top_k"]
        print(">>> [CONFIG MIGRATION] post_filter_top_k -> post_filter_raw_top_k <<<")
    if migrated.get("post_filter_num_maps") is not None:
        print(">>> [CONFIG MIGRATION] legacy post_filter_num_maps detected; using current post_filter_full_map_stems/default instead. <<<")
    if migrated.get("post_filter_coarse_max_steps") is not None:
        print(">>> [CONFIG MIGRATION] legacy post_filter_coarse_max_steps detected; coarse stage is deprecated in v4. <<<")
    if migrated.get("checkpoint_on_full_map_cycle") is True:
        raise ValueError(
            "checkpoint_on_full_map_cycle is deprecated in formal_train_v4; full-map-cycle only updates metadata."
        )
    if migrated.get("post_filter_full_map_stems") is not None:
        migrated["post_filter_full_map_stems"] = tuple(migrated["post_filter_full_map_stems"])
    return migrated


def experiment_config_from_dict(
    source: Optional[Mapping[str, Any]],
    defaults: Optional[ExperimentConfig] = None,
) -> ExperimentConfig:
    base = experiment_config_to_dict(defaults or ExperimentConfig())
    if isinstance(source, Mapping):
        valid_fields = {f.name for f in fields(ExperimentConfig)}
        migrated_source = _migrate_legacy_experiment_config_fields(source)
        for key, value in migrated_source.items():
            if key in valid_fields and value is not None:
                base[key] = value
    config = ExperimentConfig(**base)
    validate_ablation_config({
        "scorer_type": config.scorer_type,
        "lgp_num_features": config.lgp_num_features,
    })
    return config


def resolve_eval_effective_config(
    cli_overrides: Optional[Mapping[str, Any]],
    checkpoint_ablation: Optional[Mapping[str, Any]],
    file_ablation: Optional[Mapping[str, Any]],
    checkpoint_payload: Optional[Mapping[str, Any]],
    *,
    max_steps: int,
    planner_horizon: Optional[int] = None,
    planner_pop_size: Optional[int] = None,
    planner_generations: Optional[int] = None,
) -> EvalConfig:
    ckpt = checkpoint_payload if isinstance(checkpoint_payload, Mapping) else {}
    normalized_file_ablation = _normalize_ablation_source(file_ablation)
    normalized_checkpoint_ablation = _normalize_ablation_source(checkpoint_ablation)
    normalized_cli_overrides = _normalize_ablation_source(cli_overrides)

    checkpoint_experiment_payload = ckpt.get("experiment_config")
    if isinstance(checkpoint_experiment_payload, Mapping):
        checkpoint_experiment = experiment_config_from_dict(checkpoint_experiment_payload)
    else:
        checkpoint_experiment = None

    effective = dict(SAFE_EVAL_DEFAULTS)
    if checkpoint_experiment is not None:
        for field_name in EVAL_EXPERIMENT_FIELDS:
            effective[field_name] = getattr(checkpoint_experiment, field_name)
    effective.update(normalized_file_ablation)
    effective.update(normalized_checkpoint_ablation)
    effective.update(normalized_cli_overrides)

    if effective["scorer_type"] is None:
        has_lgp_artifact = any(
            ckpt.get(key) is not None
            for key in (FORMAL_LGP_PROGRAM_KEY, "lgp_best_program", "best_lgp_program")
        )
        effective["scorer_type"] = "lgp" if has_lgp_artifact else "human_linear"
    explicit_lgp_nf = (
        checkpoint_experiment is not None
        or "lgp_num_features" in normalized_file_ablation
        or "lgp_num_features" in normalized_checkpoint_ablation
        or "lgp_num_features" in normalized_cli_overrides
    )
    if effective["scorer_type"] == "lgp" and not explicit_lgp_nf:
        legacy_nf = ckpt.get("lgp_num_features")
        if legacy_nf is not None:
            effective["lgp_num_features"] = int(legacy_nf)

    validate_ablation_config(effective)
    resolved_experiment = checkpoint_experiment or ExperimentConfig()
    resolved_horizon = (
        int(planner_horizon)
        if planner_horizon is not None
        else int(resolved_experiment.planner_horizon)
    )
    resolved_pop_size = (
        int(planner_pop_size)
        if planner_pop_size is not None
        else int(resolved_experiment.planner_pop_size)
    )
    resolved_generations = (
        int(planner_generations)
        if planner_generations is not None
        else int(resolved_experiment.planner_generations)
    )

    return EvalConfig(
        scorer_type=str(effective["scorer_type"]),
        lgp_num_features=int(effective["lgp_num_features"]),
        enable_three_mode=bool(effective["enable_three_mode"]),
        enable_greedy_seed=bool(effective["enable_greedy_seed"]),
        enable_tabu=bool(effective["enable_tabu"]),
        enable_target_aware=bool(effective["enable_target_aware"]),
        enable_prefix_layering=bool(effective["enable_prefix_layering"]),
        prefix_layer_steps=max(0, int(effective["prefix_layer_steps"])),
        prefix_layer_top_k=max(1, int(effective["prefix_layer_top_k"])),
        max_steps=int(max_steps),
        planner_horizon=resolved_horizon,
        planner_pop_size=resolved_pop_size,
        planner_generations=resolved_generations,
    )


def eval_config_to_dict(config: EvalConfig) -> Dict[str, Any]:
    return asdict(config)


def update_stagnation_steps(
    *,
    current_stagnation_steps: int,
    phase_before_step: int,
    info: Mapping[str, Any],
    prev_k_sum: int,
    curr_k_sum: int,
    prev_remaining: int,
    curr_remaining: int,
    done: bool,
    at_start: bool,
) -> StagnationUpdate:
    is_valid = bool(info.get("valid", True))
    dead_return = bool(info.get("dead_return", False))
    bad_step = bool(
        (not is_valid)
        or dead_return
        or info.get("repeat_pair", False)
        or info.get("zero_gain_photo", False)
    )

    made_progress = False
    if is_valid:
        if phase_before_step == 0:
            k_progress = curr_k_sum > prev_k_sum
            remaining_progress = curr_remaining < prev_remaining
            phase_changed = bool(info.get("phase_changed", False))
            made_progress = k_progress or remaining_progress or phase_changed
        else:
            made_progress = (not dead_return) or bool(done and at_start)

    next_stagnation_steps = 0 if (made_progress and not bad_step) else current_stagnation_steps + 1
    return StagnationUpdate(
        made_progress=made_progress,
        bad_step=bad_step,
        next_stagnation_steps=next_stagnation_steps,
    )
