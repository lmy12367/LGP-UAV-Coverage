"""Single coverage level, no external weights or model files."""

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Tuple

import numpy as np
import torch

# Keep the local fixed-rate modules first when launched from lgp_no_rl/.
_CODE_DIR = str(Path(__file__).resolve().parents[1])
if _CODE_DIR not in sys.path:
    sys.path.append(_CODE_DIR)
from reevaluation import REEVALUATION_SCENES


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
    # Inner trajectory GA. The outer program GA keeps its own original rates.
    fixed_p_crossover: float = 0.60
    fixed_p_mutation: float = 0.25
    enable_prefix_layering: bool = False
    prefix_layer_steps: int = 3
    prefix_layer_top_k: int = 3


CONFIG = ExperimentConfig()
from coverage_target import K
PROTOCOL = f"lgp_no_rl_k{K}_v1"
PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
OUTPUT = PROJECT / "results" / "lgp_no_rl"
TRAIN_DIR = OUTPUT / "seed42"
EVAL_DIR = OUTPUT / "seed42_eval26"
EVAL_SEEDS = (42, 43, 44)
TRAIN_STEMS = ("296", "308", "353", "44", "52", "73", "9", "building1", "np_building1")
TEST_COUNTS = {"building": 26}


def datasets(data=DATA):
    training = sorted((data / "train").glob("*.json"))
    if tuple(p.stem for p in training) != TRAIN_STEMS:
        raise ValueError(f"Expected {TRAIN_STEMS} in {data / 'train'}, got {[p.stem for p in training]}")
    tests = []
    for split, size in TEST_COUNTS.items():
        paths = sorted((data / "test" / split).glob("*.json"))
        if len(paths) != size:
            raise ValueError(f"{data / 'test' / split}: expected {size} maps, got {len(paths)}")
        tests.extend(paths)
    if len({p.stem for p in tests}) != len(tests):
        raise ValueError("Duplicate scene name in test data.")
    return training, tests


def load_checkpoint(directory, config=CONFIG):
    # Load only checkpoints produced by this separate run.
    ckpt = torch.load(directory / "training_checkpoint.pth", map_location="cpu", weights_only=False)
    if (ckpt.get("training_protocol_version") != PROTOCOL
            or ckpt.get("required_coverage") != K
            or ckpt.get("experiment_config") != asdict(config)):
        raise ValueError("Expected a matching fixed-rate retraining checkpoint.")
    return ckpt


@dataclass(frozen=True)
class StagnationUpdate:
    made_progress: bool
    bad_step: bool
    next_stagnation_steps: int


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
