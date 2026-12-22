"""K=2 linear scoring and mission execution without LGP, PPO or PTRG.

The shared GA supplies candidate simulation, sampling, repair, rolling memory,
stagnation-dependent horizon extension and return handling. Only its ranking
hook is replaced. No policy, LGP interpreter or program is constructed here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from gpu_uav_env import DEVICE, GpuUAVEnvironment
from gpu_uav_planner import TensorizedGAPlanner
from reevaluation import REEVALUATION_SCENES
from runtime_utils import set_global_seed, update_stagnation_steps
from coverage_target import K as REQUIRED_COVERAGE, validate_required_coverage
from simple_linear.fixed_ga import FixedRateGAPlanner

PROTOCOL = "simple_linear_fixed_ga_k2_v1"
MODEL_TYPE = "simple_linear_k2"
FEATURE_NAMES = (
    "photo_ratio", "precision_gap", "energy_ratio", "curr_view_gain",
    "dead_return_ratio", "repeat_ratio", "coverage_velocity", "centroid_drift",
    "zero_gain_ratio", "finished_return",
)
# Same untrained expert prior as the earlier Learned Linear baseline. These are
# not coefficients extracted from any trained Full LGP checkpoint.
INITIAL_WEIGHTS = (-1., -1., -1., 7., -2., -2., 0., -1., -2., 2.)
TRAIN_MAP_STEMS = frozenset(("296", "308", "353", "44", "52", "73", "9", "building1", "np_building1"))


@dataclass(frozen=True)
class SimpleLinearConfig:
    required_coverage: int = REQUIRED_COVERAGE
    population_size: int = 16
    evals_per_candidate: int = 5
    generations: int = 4
    initial_sigma: float = 1.0
    seed: int = 42
    max_steps: int = 600
    planner_horizon: int = 12
    planner_pop_size: int = 512
    planner_generations: int = 10
    audit_top_k: int = 4
    audit_map_stems: tuple[str, ...] = REEVALUATION_SCENES
    p_crossover: float = .60
    p_mutation: float = .25

    def __post_init__(self):
        validate_required_coverage(self.required_coverage, expected=REQUIRED_COVERAGE)
        for name in ("population_size", "evals_per_candidate", "generations", "max_steps",
                     "planner_horizon", "planner_pop_size", "planner_generations", "audit_top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.population_size < 4 or self.planner_pop_size < 4:
            raise ValueError("Both population sizes must be at least four")
        if not 1 <= self.audit_top_k <= self.population_size:
            raise ValueError("audit_top_k exceeds population_size")
        if isinstance(self.initial_sigma, bool) or not math.isfinite(self.initial_sigma) or self.initial_sigma <= 0:
            raise ValueError("initial_sigma must be finite and positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        if (not self.audit_map_stems or len(set(self.audit_map_stems)) != len(self.audit_map_stems)
                or not set(self.audit_map_stems) <= TRAIN_MAP_STEMS):
            raise ValueError("audit_map_stems must be unique training scenes")
        # Restrict to the parent planner's effective range: no silent clipping.
        for name, lower, upper in (("p_crossover", .10, .90), ("p_mutation", .18, .55)):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must lie in [{lower}, {upper}]")

    @property
    def max_episodes(self):
        return self.population_size * self.evals_per_candidate * self.generations

    def to_dict(self):
        result = asdict(self)
        result["audit_map_stems"] = list(self.audit_map_stems)
        return result

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or set(payload) != {f.name for f in fields(cls)}:
            raise ValueError("Config fields do not match the Simple Linear protocol")
        data = dict(payload)
        data["audit_map_stems"] = tuple(data["audit_map_stems"])
        return cls(**data)


def validate_weights(weights):
    raw = weights.detach().cpu().numpy() if torch.is_tensor(weights) else weights
    if np.iscomplexobj(raw):
        raise ValueError("Weights must be real numbers")
    array = np.asarray(raw, dtype=np.float64)
    if array.shape != (10,) or not np.isfinite(array).all():
        raise ValueError("Simple Linear requires exactly ten finite weights")
    if np.max(np.abs(array)) > np.finfo(np.float32).max:
        raise ValueError("Weights must be representable by the float32 planner")
    return array.copy()


class SimpleLinearPlanner(FixedRateGAPlanner):
    """Use the base GA with pure dot-product fitness and fixed operator rates."""
    model_type = MODEL_TYPE

    def __init__(self, env, weights, config):
        validate_required_coverage(env.required_coverage, expected=config.required_coverage)
        # The human_linear constructor creates neither a policy nor an LGP
        # interpreter. The dispatch string is switched only to obtain the ten
        # feature inputs in plan(); this class overrides that entire scorer.
        super().__init__(
            env, None, horizon=config.planner_horizon,
            pop_size=config.planner_pop_size, generations=config.planner_generations,
            scorer_type="human_linear", lgp_num_features=10,
            enable_three_mode=False, enable_greedy_seed=False, enable_tabu=False,
            enable_target_aware=False, enable_prefix_layering=False,
        )
        self.required_coverage = env.required_coverage
        self.scorer_type = "lgp"  # Internal dispatch only; no LGP object/program.
        self.weights = torch.tensor(validate_weights(weights), dtype=torch.float32, device=env.device)
        self.fixed_p_crossover = config.p_crossover
        self.fixed_p_mutation = config.p_mutation

    def plan(self, stagnation_steps=0):
        return super().plan(p_crossover=self.fixed_p_crossover,
                            p_mutation=self.fixed_p_mutation,
                            stagnation_steps=stagnation_steps)

    def _compute_fitness_lgp(
        self, norm_constraints, norm_tail, norm_k, norm_score, b_finished_return,
        norm_energy, norm_dist, norm_photo, norm_zero, norm_repeat, norm_dead,
        norm_invalid, value_bonus, b_final_views,
        abs_photo_count, abs_score, abs_energy,
    ):
        # Preserve the K3 Simple Linear feature definitions/scales, with K=2
        # coverage statistics.
        # All features are computed from the same candidate outcomes and the
        # planning-start state; fixed PTRG terms are deliberately absent.
        pairs = float(self.env.static_angle_mask[:, :self.env.real_angle_count].sum().item())
        precision = float(self.env.surface_weights.sum().item())
        _, _, residual_gain = self.env.compute_view_residual_gain()
        step_budget = max(400.0, float(self.env.N_samples) * 4.8)
        step_utilization = torch.clamp(
            torch.tensor(float(self.env.steps + 1) / step_budget, device=self.device), min=.05)
        features = torch.stack([
            abs_photo_count / max(1., pairs),
            1. - abs_score / max(1e-6, precision),
            (abs_energy / self.env.tsp_baseline_energy - 1.).clamp(min=0.) * 2.,
            residual_gain[b_final_views] / max(1., float(self.env.N_samples)) * 8.,
            norm_dead, norm_repeat,
            torch.clamp(norm_constraints / step_utilization, 0., 5.) * .4,
            self._compute_centroid_distance_norm(b_final_views), norm_zero,
            b_finished_return.float(),
        ], dim=1)
        fitness = features @ self.weights
        # Finite scores are not clipped/rescaled or multiplied by a health term.
        # Reject numerical failure rather than changing the scoring objective.
        if not torch.isfinite(fitness).all():
            raise FloatingPointError("Nonfinite Simple Linear trajectory score")
        return fitness


def seed_all(seed):
    random.seed(seed)
    set_global_seed(seed)


def set_eval_seed(seed):
    seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def resource_usage():
    peak = None
    if os.name == "nt":
        try:
            import psutil
            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        except ImportError:
            pass
    else:
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform != "darwin":
            peak *= 1024
    return {"process_peak_rss_bytes": peak,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None}


def _compute_advisor_J(env):
    """Same terminal metric as main_V5; no training controller is imported."""
    pairs = float(env.static_angle_mask[:, :env.real_angle_count].sum().item())
    precision = float(env.surface_weights.sum().item())
    return (float(env.photo_count) / max(1., pairs)
            + 1. - float(env.total_score.item()) / max(1e-6, precision)
            + float(env.total_energy.item()) / env.tsp_baseline_energy)


def _episode_cost_from_record(record):
    """Match main_V5's complete-mission training objective (not online PTRG)."""
    if "constraints_met" in record and "total_constraints" in record:
        total = max(1, int(record.get("total_constraints", 0)))
        met = int(record.get("constraints_met", 0))
        gap = max(0., float(total - met) / total)
        return_fail = float(met >= total and not bool(record.get("success", False)))
    else:
        gap = 0.
        return_fail = float(bool(record.get("fail", False)))
    photos = max(1, int(record.get("photo_count", 0)))
    dead = float(record.get("dead_ratio", float(record.get("dead_ret", 0)) / photos))
    repeated = float(record.get("rep_ratio", float(record.get("rep_photo", 0)) / photos))
    zero = float(record.get("zero_ratio", float(record.get("zero_photo", 0)) / photos))
    return (gap * 1_000_000. + return_fail * 100_000.
            + float(bool(record.get("catastrophic", False))) * 10_000.
            + dead * 4_000. + repeated * 4_500. + zero * 3_500.
            + float(record.get("energy_ratio", 0.)) * 1_500.
            + float(record.get("J", 0.)) * 100.)


def aggregate_cost(records):
    if not records:
        raise ValueError("Cannot evaluate weights without mission records")
    by_map, costs = {}, []
    for record in records:
        cost = float(_episode_cost_from_record(record))
        if not math.isfinite(cost):
            raise ValueError("Nonfinite mission cost")
        costs.append(cost)
        by_map.setdefault(record["map"], []).append(cost)
    return float(.4 * np.mean(costs) + .6 * max(np.mean(v) for v in by_map.values()))


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_episode(env, weights, config, capture_trajectory=False):
    """Execute fixed weights/rates; no learner is constructed or updated."""
    validate_required_coverage(env.required_coverage, expected=config.required_coverage)
    _sync(env.device)
    started = time.perf_counter()
    env.reset()
    planner = SimpleLinearPlanner(env, weights, config)
    prev_k = int(torch.clamp(env.sample_coverage_counts, max=config.required_coverage).sum().item())
    prev_remaining = int((env.sample_coverage_counts < config.required_coverage).sum().item())
    stagnation, total_reward, decision_seconds = 0, 0., 0.
    trajectory = []
    for step in range(config.max_steps):
        _sync(env.device)
        decision_start = time.perf_counter()
        action_tuple, _ = planner.plan(stagnation_steps=stagnation)
        _sync(env.device)
        decision_seconds += time.perf_counter() - decision_start
        phase_before = env.phase
        _, reward, done, info = env.step(action_tuple)
        curr_k = int(torch.clamp(env.sample_coverage_counts, max=config.required_coverage).sum().item())
        remaining = int((env.sample_coverage_counts < config.required_coverage).sum().item())
        update = update_stagnation_steps(
            current_stagnation_steps=stagnation, phase_before_step=phase_before, info=info,
            prev_k_sum=prev_k, curr_k_sum=curr_k, prev_remaining=prev_remaining,
            curr_remaining=remaining, done=done,
            at_start=(env.current_view_idx.item() == env.start_view_idx))
        stagnation = update.next_stagnation_steps
        valid = bool(info.get("valid", True))
        if valid:
            prev_k, prev_remaining = curr_k, remaining
        total_reward += float(reward)
        if capture_trajectory:
            coords = env.view_coords[env.current_view_idx].reshape(-1).detach().cpu().tolist()
            trajectory.append({"step": step,
                "view_id": env.view_points[env.current_view_idx.item()]["id"],
                "angle_id": action_tuple[1] if valid else None,
                "requested_angle_id": action_tuple[1], "executed_valid": valid,
                "x": coords[0], "y": coords[1], "z": coords[2],
                "phase": "return" if phase_before == 1 else "cover",
                "p_crossover": config.p_crossover, "p_mutation": config.p_mutation,
                **{key: info.get(key, 0) for key in ("energy_cost", "hard_gain", "surface_gain",
                    "photo_taken", "repeat_pair", "dead_return", "zero_gain_photo")}})
        if done:
            break
    _sync(env.device)
    met = int((env.sample_coverage_counts >= config.required_coverage).sum().item())
    success = bool(met == env.N_samples and env.phase == 1
                   and env.current_view_idx.item() == env.start_view_idx)
    photos = int(env.photo_count)
    energy, score = float(env.total_energy.item()), float(env.total_score.item())
    ratios = [float(v) / max(1, photos)
              for v in (env.dead_return_count, env.repeat_pair_count, env.zero_gain_photo_count)]
    record = {
        "required_coverage": config.required_coverage,
        "J": float(_compute_advisor_J(env)), "success": success,
        "constraints_met": met, "total_constraints": int(env.N_samples),
        "photo_count": photos, "energy": energy, "total_score": score, "steps": int(env.steps),
        "dead_ret": int(env.dead_return_count), "rep_photo": int(env.repeat_pair_count),
        "zero_photo": int(env.zero_gain_photo_count),
        "dead_ratio": ratios[0], "rep_ratio": ratios[1], "zero_ratio": ratios[2],
        "energy_ratio": energy / float(env.tsp_baseline_energy),
        "photo_ratio": photos / max(1., float(env.static_angle_mask[:, :env.real_angle_count].sum().item())),
        "precision_gap": 1. - score / max(1e-6, float(env.surface_weights.sum().item())),
        "fail": not success, "catastrophic": ratios[0] > .35 or ratios[1] > .28 or ratios[2] > .28,
        "elapsed_seconds": time.perf_counter() - started, "decision_seconds": decision_seconds,
        "decision_count": step + 1, "total_reward": total_reward,
        "N_samples": int(env.N_samples), "N_views": int(env.N_views),
    }
    record["episode_cost"] = float(_episode_cost_from_record(record))
    return record, trajectory
