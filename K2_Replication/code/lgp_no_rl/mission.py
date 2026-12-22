"""Closed-loop fixed-rate rollout adapted from evaluate_fixed_ga_rates.py."""

import time

import torch
from coverage_target import K

from gpu_uav_planner import TensorizedGAPlanner
from settings import update_stagnation_steps


def compute_J(env):
    total_direction_pairs = float(env.static_angle_mask[:, :env.real_angle_count].sum().item())
    map_total_precision = float(env.surface_weights.sum().item())
    photo_ratio = float(env.photo_count) / max(1.0, total_direction_pairs)
    precision_gap = 1.0 - float(env.total_score.item()) / max(1e-6, map_total_precision)
    energy_ratio = float(env.total_energy.item()) / env.tsp_baseline_energy
    return {
        "J": photo_ratio + precision_gap + energy_ratio,
        "photo_ratio": photo_ratio,
        "precision_gap": precision_gap,
        "energy_ratio": energy_ratio,
        "photo_count": int(env.photo_count),
        "total_energy": float(env.total_energy.item()),
        "total_score": float(env.total_score.item()),
        "total_precision": map_total_precision,
        "tsp_baseline": env.tsp_baseline_energy,
    }


def run_mission(env, lgp_program, effective_cfg, stage):
    """Use a single fixed-rate search for training, champion selection and testing."""
    if stage not in ("train", "reeval", "eval"):
        raise ValueError(stage)
    p_crossover = effective_cfg.fixed_p_crossover
    p_mutation = effective_cfg.fixed_p_mutation
    measure = stage == "eval"
    env.reset()
    planner = TensorizedGAPlanner(
        env,
        horizon=effective_cfg.planner_horizon,
        pop_size=effective_cfg.planner_pop_size,
        generations=effective_cfg.planner_generations,
        scorer_type=effective_cfg.scorer_type,
        lgp_program=lgp_program,
        lgp_num_features=effective_cfg.lgp_num_features,
        enable_three_mode=effective_cfg.enable_three_mode,
        enable_greedy_seed=effective_cfg.enable_greedy_seed,
        enable_tabu=effective_cfg.enable_tabu,
        enable_target_aware=effective_cfg.enable_target_aware,
        enable_prefix_layering=effective_cfg.enable_prefix_layering,
        prefix_layer_steps=effective_cfg.prefix_layer_steps,
        prefix_layer_top_k=effective_cfg.prefix_layer_top_k,
    )
    planner.reset_short_tabu()

    trajectory = []
    ep_reward = 0.0
    stagnation_steps = 0
    prev_k_sum = int(torch.clamp(env.sample_coverage_counts, max=K).sum().item())
    prev_remaining = int((env.sample_coverage_counts < K).sum().item())

    for step in range(effective_cfg.max_steps):
        if measure:
            if env.device.type == "cuda":
                torch.cuda.synchronize(env.device)
            start = time.perf_counter()
        best_action_tuple, _ = planner.plan(
            p_crossover=p_crossover,
            p_mutation=p_mutation,
            stagnation_steps=stagnation_steps,
        )

        if measure:
            if env.device.type == "cuda":
                torch.cuda.synchronize(env.device)
            decision_sec = time.perf_counter() - start
        phase_before_step = env.phase
        _, reward, done, info = env.step(best_action_tuple)
        curr_k_sum = int(torch.clamp(env.sample_coverage_counts, max=K).sum().item())
        curr_remaining = int((env.sample_coverage_counts < K).sum().item())
        update = update_stagnation_steps(
            current_stagnation_steps=stagnation_steps,
            phase_before_step=phase_before_step,
            info=info,
            prev_k_sum=prev_k_sum,
            curr_k_sum=curr_k_sum,
            prev_remaining=prev_remaining,
            curr_remaining=curr_remaining,
            done=done,
            at_start=(env.current_view_idx.item() == env.start_view_idx),
        )
        stagnation_steps = update.next_stagnation_steps
        if bool(info.get("valid", True)):
            prev_k_sum = curr_k_sum
            prev_remaining = curr_remaining

        tabu_angle_idx = env.angle_id_to_idx.get(best_action_tuple[1], 0)
        planner.update_short_tabu(
            view_idx=env.current_view_idx.item(),
            angle_idx=tabu_angle_idx,
            zero_gain=bool(info.get("zero_gain_photo", False)),
            dead_return=bool(info.get("dead_return", False)),
            residual_after=float(info.get("view_residual_gain_after", 0.0)),
        )

        ep_reward += reward
        if measure:
            curr_coord = env.view_coords[env.current_view_idx].squeeze(0).detach().cpu().numpy()
            actual_view_id = env.view_points[env.current_view_idx.item()]["id"]
            executed_valid = bool(info.get("valid", True))
            requested_angle_id = best_action_tuple[1]
            trajectory.append(
                {
                    "step": step,
                    "view_id": actual_view_id,
                    "requested_angle_id": requested_angle_id,
                    "executed_valid": executed_valid,
                    "angle_id": requested_angle_id if executed_valid else None,
                    "x": float(curr_coord[0]),
                    "y": float(curr_coord[1]),
                    "z": float(curr_coord[2]),
                    "energy_cost": float(info.get("energy_cost", 0.0)),
                    "hard_gain": float(info.get("hard_gain", 0.0)),
                    "dead_return": bool(info.get("dead_return", False)),
                    "repeat_pair": bool(info.get("repeat_pair", False)),
                    "zero_gain_photo": bool(info.get("zero_gain_photo", False)),
                    "decision_sec": decision_sec,
                    "phase_before": "return" if phase_before_step == 1 else "cover",
                    "phase": "return" if env.phase == 1 else "cover",
                    "mode": planner._plan_mode,
                    "p_crossover": p_crossover,
                    "p_mutation": p_mutation,
                }
            )
        if done:
            break

    constraints_met = int((env.sample_coverage_counts >= K).sum().item())
    success = (
        constraints_met == env.N_samples
        and env.phase == 1
        and env.current_view_idx.item() == env.start_view_idx
    )
    # main_V5 records training success on the actual return step. Its reevaluation
    # and the formal evaluator check coverage and final location directly.
    if stage == "train":
        success = bool(phase_before_step == 1 and done and info.get("valid", True)
                       and env.current_view_idx.item() == env.start_view_idx)
    metrics = compute_J(env)
    metrics.update(
        {
            "success": success,
            "constraints_met": constraints_met,
            "total_constraints": env.N_samples,
            "steps": step + 1,
            "total_reward": float(ep_reward),
            "dead_return_count": int(env.dead_return_count),
            "repeat_pair_count": int(env.repeat_pair_count),
            "zero_gain_photo_count": int(env.zero_gain_photo_count),
            "N_views": env.N_views,
            "N_samples": env.N_samples,
            "fixed_p_crossover": p_crossover,
            "fixed_p_mutation": p_mutation,
        }
    )
    if measure:
        for phase in ("cover", "return"):
            times = [a["decision_sec"] for a in trajectory if a["phase_before"] == phase]
            metrics[f"{phase}_steps"] = len(times)
            metrics[f"{phase}_decision_sec"] = sum(times)
    return metrics, trajectory
