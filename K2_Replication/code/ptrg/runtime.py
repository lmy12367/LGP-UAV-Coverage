"""Shared execution semantics for independently trained PTRG-only.

Only the symbolic score is replaced. The inherited planner still computes its
original progress reward, guarded penalties and catastrophic penalties.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from coverage_target import K

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from gpu_uav_env import DEVICE, GpuUAVEnvironment
from gpu_uav_planner import TensorizedGAPlanner
from main_V5 import _compute_advisor_J, _episode_cost_from_record
from ppo_agent import PPOAgent
from reevaluation import REEVALUATION_SCENES
from runtime_utils import set_global_seed, update_stagnation_steps

PROTOCOL = f"ptrg_retrained_ppo_k{K}_v1"
MODEL_TYPE = "ptrg_retrained"
TRAIN_MAP_STEMS = frozenset(("296", "308", "353", "44", "52", "73", "9", "building1", "np_building1"))


@dataclass(frozen=True)
class PTRGConfig:
    seed: int = 42
    max_episodes: int = 320
    audit_interval: int = 80
    audit_map_stems: tuple[str, ...] = REEVALUATION_SCENES
    audit_seed: int = 42000
    max_steps: int = 600
    planner_horizon: int = 12
    planner_pop_size: int = 512
    planner_generations: int = 10

    def __post_init__(self):
        for name in ("max_episodes", "audit_interval", "max_steps", "planner_horizon",
                     "planner_pop_size", "planner_generations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_episodes % self.audit_interval:
            raise ValueError("max_episodes must be divisible by audit_interval")
        if self.planner_pop_size < 4:
            raise ValueError("planner_pop_size must be at least four")
        for name in ("seed", "audit_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be a uint32 seed")
        if (not self.audit_map_stems or len(set(self.audit_map_stems)) != len(self.audit_map_stems)
                or not set(self.audit_map_stems) <= TRAIN_MAP_STEMS):
            raise ValueError("audit_map_stems must be unique members of the training set")
        if self.audit_seed + len(self.audit_map_stems) > 2**32:
            raise ValueError("audit seeds exceed uint32 range")

    def to_dict(self):
        result = asdict(self)
        result["audit_map_stems"] = list(self.audit_map_stems)
        return result

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError("config must be a dictionary")
        expected = {field.name for field in fields(cls)}
        if set(payload) != expected:
            raise ValueError("config fields do not match the PTRG training protocol")
        data = dict(payload)
        data["audit_map_stems"] = tuple(data["audit_map_stems"])
        return cls(**data)


class ZeroScorer:
    def execute(self, features, program=None):
        if features.ndim != 2 or features.shape[1] != 10:
            raise ValueError("PTRG-only requires ten-dimensional planner features")
        return features.new_zeros(features.shape[0])


class PTRGOnlyPlanner(TensorizedGAPlanner):
    """Use the original 10D fitness branch, with no learned program execution."""

    def __init__(self, env, policy_network, config):
        # The original constructor requires a program tensor to enter its 10D
        # branch. This inert placeholder is never interpreted or trained.
        placeholder = torch.zeros((1, 4), dtype=torch.long, device=env.device)
        super().__init__(
            env, policy_network, horizon=config.planner_horizon,
            pop_size=config.planner_pop_size, generations=config.planner_generations,
            scorer_type="lgp", lgp_program=placeholder, lgp_num_features=10,
            enable_three_mode=False, enable_greedy_seed=False, enable_tabu=False,
            enable_target_aware=False, enable_prefix_layering=False,
        )
        self.lgp_scorer = ZeroScorer()


@contextmanager
def numpy_pickle_compat():
    """Read trusted NumPy 2 checkpoints on the project's NumPy 1 environment."""
    aliases = {}
    if int(np.__version__.split(".")[0]) < 2:
        for suffix in ("", ".multiarray", ".numeric"):
            name = "numpy._core" + suffix
            if name not in sys.modules:
                aliases[name] = importlib.import_module("numpy.core" + suffix)
        sys.modules.update(aliases)
    try:
        yield
    finally:
        for name, module in aliases.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]


def load_torch(path):
    with numpy_pickle_compat():
        return torch.load(Path(path), map_location="cpu", weights_only=False)


def set_eval_seed(seed):
    seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@contextmanager
def isolated_evaluation():
    """Keep checkpoint selection from changing subsequent training randomness."""
    state = capture_rng()
    flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        yield
    finally:
        restore_rng(state)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags[:2]
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags[2:4]
        torch.use_deterministic_algorithms(flags[4], warn_only=flags[5])


def seed_all(seed):
    random.seed(seed)
    set_global_seed(seed)


def make_agent():
    return PPOAgent(state_dim=20, lr=2e-4, imitation_weight=0.0)


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("Cannot exactly resume a CUDA run without CUDA")
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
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


def aggregate_cost(records):
    if not records:
        raise ValueError("Cannot select a policy without complete task records")
    by_map = {}
    costs = []
    for record in records:
        cost = float(_episode_cost_from_record(record))
        if not math.isfinite(cost):
            raise ValueError("Nonfinite episode cost")
        costs.append(cost)
        by_map.setdefault(record["map"], []).append(cost)
    # No program exists here, so no LGP structural penalty is applied.
    return float(0.4 * np.mean(costs) + 0.6 * max(np.mean(v) for v in by_map.values()))


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def run_episode(env, agent, config, training=False, capture_trajectory=False):
    """Run one authorized task; training samples rates and updates PPO once.

    Audits/evaluation use frozen Beta means. The caller supplies the map label.
    The training budget truncation keeps the existing main_V5 PPO terminal
    handling (no extra artificial terminal reward or return after the budget).
    """
    _sync(env.device)
    started = time.perf_counter()
    state = env.reset()
    planner = PTRGOnlyPlanner(env, agent.policy, config)
    planner.reset_short_tabu()
    hidden = agent.get_init_hidden_state()
    prev_k = int(torch.clamp(env.sample_coverage_counts, max=K).sum().item())
    prev_remaining = int((env.sample_coverage_counts < K).sum().item())
    stagnation = 0
    total_reward = 0.0
    decision_seconds = 0.0
    trajectory = []
    for step in range(config.max_steps):
        _sync(env.device)
        decision_start = time.perf_counter()
        if training:
            action, next_hidden = agent.choose_action(state, hidden)
            pc, pm = float(action[0]), float(action[1])
        else:
            with torch.no_grad():
                bc, bm, _, next_hidden = agent.policy(state.detach()[None, None], hidden)
                pc = float((bc[0, -1, 0] / bc[0, -1].sum()).item())
                pm = float((bm[0, -1, 0] / bm[0, -1].sum()).item())
        pc, pm = float(np.clip(pc, .10, .90)), float(np.clip(pm, .18, .70))
        action_tuple, _ = planner.plan(p_crossover=pc, p_mutation=pm, stagnation_steps=stagnation)
        _sync(env.device)
        decision_seconds += time.perf_counter() - decision_start
        phase_before = env.phase
        next_state, reward, done, info = env.step(action_tuple)
        curr_k = int(torch.clamp(env.sample_coverage_counts, max=K).sum().item())
        remaining = int((env.sample_coverage_counts < K).sum().item())
        update = update_stagnation_steps(
            current_stagnation_steps=stagnation, phase_before_step=phase_before, info=info,
            prev_k_sum=prev_k, curr_k_sum=curr_k, prev_remaining=prev_remaining,
            curr_remaining=remaining, done=done,
            at_start=(env.current_view_idx.item() == env.start_view_idx))
        stagnation = update.next_stagnation_steps
        if bool(info.get("valid", True)):
            prev_k, prev_remaining = curr_k, remaining
        elif training:
            done = True
        planner.update_short_tabu(
            view_idx=env.current_view_idx.item(), angle_idx=env.angle_id_to_idx.get(action_tuple[1], 0),
            zero_gain=bool(info.get("zero_gain_photo", False)),
            dead_return=bool(info.get("dead_return", False)),
            residual_after=float(info.get("view_residual_gain_after", 0.)))
        total_reward += float(reward)
        if training:
            agent.memory.elite_actions.append(np.array([pc, pm], dtype=np.float32))
            agent.memory.elite_masks.append(float(update.made_progress and not update.bad_step))
            agent.memory.rewards.append(float(reward))
            agent.memory.is_terminals.append(done)
        if capture_trajectory:
            coords = env.view_coords[env.current_view_idx].reshape(-1).detach().cpu().tolist()
            valid = bool(info.get("valid", True))
            trajectory.append({"step": step, "view_id": env.view_points[env.current_view_idx.item()]["id"],
                               "angle_id": action_tuple[1] if valid else None,
                               "requested_angle_id": action_tuple[1], "executed_valid": valid,
                               "x": coords[0], "y": coords[1], "z": coords[2],
                               "phase": "return" if phase_before == 1 else "cover",
                               "p_crossover": pc, "p_mutation": pm,
                               **{k: info.get(k, 0) for k in ("energy_cost", "hard_gain", "surface_gain",
                                                            "photo_taken", "repeat_pair", "dead_return", "zero_gain_photo")}})
        state, hidden = next_state, next_hidden
        if done:
            break
    if training:
        agent.learn()
    _sync(env.device)
    constraints = int((env.sample_coverage_counts >= K).sum().item())
    success = bool(constraints == env.N_samples and env.phase == 1 and env.current_view_idx.item() == env.start_view_idx)
    photos = int(env.photo_count)
    energy = float(env.total_energy.item())
    score = float(env.total_score.item())
    ratios = [float(v) / max(1, photos) for v in (env.dead_return_count, env.repeat_pair_count, env.zero_gain_photo_count)]
    record = {"J": float(_compute_advisor_J(env)), "success": success,
              "constraints_met": constraints, "total_constraints": int(env.N_samples),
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
              "N_samples": int(env.N_samples), "N_views": int(env.N_views)}
    record["episode_cost"] = float(_episode_cost_from_record(record))
    return record, trajectory
