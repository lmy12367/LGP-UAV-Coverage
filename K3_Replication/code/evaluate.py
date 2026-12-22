"""Formal evaluation entrypoint for the UAV coverage planner."""

import argparse
import csv
import glob
import json
import os
import random
import time

import numpy as np
import torch

from gpu_uav_env import GpuUAVEnvironment, DEVICE
from gpu_uav_planner import TensorizedGAPlanner
from lgp_scorer import (
    decode_program_to_str,
    get_feature_names,
    is_canonical_nop_instruction,
    LGP_DIM_CONFIGS,
    NUM_REGISTERS,
)
from ppo_agent import PPOAgent
from runtime_utils import (
    eval_config_to_dict,
    resolve_eval_effective_config,
    set_global_seed,
    update_stagnation_steps,
)


DEFAULT_EVAL_MAX_STEPS = 600
EVAL_PROTOCOL_VERSION = "formal_train_v4"
COMPATIBLE_EVAL_PROTOCOL_VERSIONS = {EVAL_PROTOCOL_VERSION, "formal_train_v3"}
FORMAL_LGP_PROGRAM_KEY = "formal_best_lgp_program"
FORMAL_AGENT_STATE_KEY = "formal_best_agent_state"
DEFAULT_EVAL_HORIZON = 12
DEFAULT_EVAL_POP_SIZE = 512
DEFAULT_EVAL_GENERATIONS = 10
SUMMARY_J_RULE = (
    "J is always computed from the final environment state of every run, "
    "including failed and max-step-truncated runs."
)


def _set_eval_seed(seed: int) -> None:
    random.seed(seed)
    set_global_seed(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


OP_NAMES_VIZ = {0: "+", 1: "-", 2: "*", 3: "/", 4: "max", 5: "min"}
COLORS = {
    "feature": "#4ECDC4",
    "scratch": "#FFE66D",
    "output": "#FF6B6B",
    "op": "#A8D8EA",
    "nop": "#CCCCCC",
    "edge_active": "#2C3E50",
    "edge_weak": "#BDC3C7",
}


def _get_num_registers_for_features(num_features: int) -> int:
    cfg = LGP_DIM_CONFIGS.get(num_features)
    return cfg["num_registers"] if cfg else NUM_REGISTERS


def _reg_display_name(idx: int, num_features: int = 10) -> str:
    feature_names = get_feature_names(num_features)
    if idx < len(feature_names):
        return feature_names[idx]
    num_registers = _get_num_registers_for_features(num_features)
    if idx == num_registers - 1:
        return f"OUTPUT (R{idx})"
    return f"R{idx}"


def _is_nop(op, s1, s2, dst, num_features: int = 10) -> bool:
    return is_canonical_nop_instruction(
        op,
        s1,
        s2,
        dst,
        num_features=num_features,
        num_registers=_get_num_registers_for_features(num_features),
    )


def render_lgp_program_graphviz(
    program,
    output_path="lgp_program",
    title="LGP Champion Program",
    num_features: int = 10,
):
    try:
        import graphviz
    except ImportError:
        print("[EVAL] graphviz not installed, skip visualization.")
        return None

    num_registers = _get_num_registers_for_features(num_features)
    feature_names = get_feature_names(num_features)
    seq_len = program.shape[0]

    dot = graphviz.Digraph(name="LGP_Program", format="png", engine="dot")
    dot.attr(
        rankdir="TB",
        label=f"<<B>{title}</B><BR/>{seq_len} instructions, {num_registers} registers, {num_features} features>",
        labelloc="t",
        fontsize="16",
        fontname="Arial",
        bgcolor="white",
        dpi="150",
    )
    dot.attr("node", fontname="Arial", fontsize="11", style="filled")
    dot.attr("edge", fontname="Arial", fontsize="9")

    written_regs = set()
    read_regs = set()
    active_instructions = []
    for i in range(seq_len):
        op = int(program[i, 0].item())
        s1 = int(program[i, 1].item())
        s2 = int(program[i, 2].item())
        dst = int(program[i, 3].item())
        if _is_nop(op, s1, s2, dst, num_features):
            continue
        active_instructions.append((i, op, s1, s2, dst))
        written_regs.add(dst)
        read_regs.add(s1)
        read_regs.add(s2)

    output_reg = num_registers - 1
    needed_regs = {output_reg}
    for _, _, s1, s2, dst in reversed(active_instructions):
        if dst in needed_regs:
            needed_regs.add(s1)
            needed_regs.add(s2)

    with dot.subgraph(name="cluster_inputs") as cluster:
        cluster.attr(label="Input Features (READ-ONLY)", style="dashed", color="#4ECDC4", fontcolor="#2C3E50")
        for idx in range(num_features):
            fillcolor = COLORS["feature"] if idx in read_regs else "#E0E0E0"
            penwidth = "2" if idx in needed_regs else "1"
            cluster.node(
                f"reg_{idx}",
                label=f"R{idx}\n{feature_names[idx]}",
                shape="box",
                fillcolor=fillcolor,
                penwidth=penwidth,
            )

    with dot.subgraph(name="cluster_ops") as cluster:
        cluster.attr(label="Instruction Sequence", style="dashed", color="#A8D8EA", fontcolor="#2C3E50")
        for i, op, _, _, dst in active_instructions:
            op_symbol = OP_NAMES_VIZ.get(op, f"op{op}")
            is_needed = dst in needed_regs
            cluster.node(
                f"instr_{i}",
                label=f"[{i}] {op_symbol}\n-> {_reg_display_name(dst, num_features)}",
                shape="ellipse",
                fillcolor=COLORS["op"] if is_needed else COLORS["nop"],
                penwidth="2.5" if is_needed else "1",
            )

    for reg_idx in sorted(written_regs):
        if reg_idx < num_features:
            continue
        if reg_idx == output_reg:
            dot.node(
                f"reg_{reg_idx}",
                label=f"OUTPUT\n(R{reg_idx})",
                shape="doubleoctagon",
                fillcolor=COLORS["output"],
                penwidth="3",
                fontsize="13",
            )
        else:
            is_needed = reg_idx in needed_regs
            dot.node(
                f"reg_{reg_idx}",
                label=f"R{reg_idx}",
                shape="box",
                fillcolor=COLORS["scratch"] if is_needed else "#E8E8E8",
                penwidth="2" if is_needed else "1",
            )

    for i, _, s1, s2, dst in active_instructions:
        is_needed = dst in needed_regs
        color = COLORS["edge_active"] if is_needed else COLORS["edge_weak"]
        penwidth = "2" if is_needed else "0.8"
        style = "solid" if is_needed else "dashed"
        dot.edge(f"reg_{s1}", f"instr_{i}", label="src1", color=color, penwidth=penwidth, style=style)
        dot.edge(f"reg_{s2}", f"instr_{i}", label="src2", color=color, penwidth=penwidth, style=style)
        dot.edge(
            f"instr_{i}",
            f"reg_{dst}",
            color=color,
            penwidth=penwidth,
            style=style,
            arrowsize="1.2" if is_needed else "0.8",
        )

    try:
        rendered_path = dot.render(output_path, cleanup=True)
        print(f"[EVAL] LGP program graph saved: {rendered_path}")
        return rendered_path
    except Exception as exc:
        print(f"[EVAL] Graphviz render failed: {exc}")
        dot_path = output_path + ".dot"
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write(dot.source)
        return None


def render_lgp_expression_tree(
    program,
    output_path="lgp_expression_tree",
    title="LGP Expression Tree (OUTPUT)",
    num_features: int = 10,
):
    try:
        import graphviz
    except ImportError:
        print("[EVAL] graphviz not installed, skip expression tree.")
        return None

    num_registers = _get_num_registers_for_features(num_features)
    feature_names = get_feature_names(num_features)
    output_reg = num_registers - 1

    instructions = []
    for i in range(program.shape[0]):
        op = int(program[i, 0].item())
        s1 = int(program[i, 1].item())
        s2 = int(program[i, 2].item())
        dst = int(program[i, 3].item())
        if not _is_nop(op, s1, s2, dst, num_features):
            instructions.append((i, op, s1, s2, dst))

    last_writer = {}
    for i, op, s1, s2, dst in instructions:
        last_writer[dst] = (i, op, s1, s2)

    dot = graphviz.Digraph(name="Expression_Tree", format="png", engine="dot")
    dot.attr(rankdir="TB", label=f"<<B>{title}</B>>", labelloc="t", fontsize="14", fontname="Arial", bgcolor="white")
    dot.attr("node", fontname="Arial", fontsize="12", style="filled")
    dot.attr("edge", fontname="Arial", fontsize="10")

    node_counter = [0]

    def build_tree(reg_idx, active_path=None):
        if active_path is None:
            active_path = set()
        node_id = f"n{node_counter[0]}"
        node_counter[0] += 1
        if reg_idx < num_features:
            dot.node(node_id, label=feature_names[reg_idx], shape="box", fillcolor=COLORS["feature"], penwidth="2")
            return node_id
        if reg_idx not in last_writer:
            dot.node(node_id, label=f"0\n(R{reg_idx})", shape="box", fillcolor="#E0E0E0", penwidth="1")
            return node_id
        if reg_idx in active_path:
            dot.node(
                node_id,
                label=f"CYCLE\n(R{reg_idx})",
                shape="box",
                fillcolor=COLORS["nop"],
                penwidth="2",
            )
            return node_id

        _, op, s1, s2 = last_writer[reg_idx]
        op_symbol = OP_NAMES_VIZ.get(op, f"op{op}")
        dot.node(
            node_id,
            label=f"{op_symbol}\n-> {'OUTPUT' if reg_idx == output_reg else f'R{reg_idx}'}",
            shape="ellipse",
            fillcolor=COLORS["output"] if reg_idx == output_reg else COLORS["op"],
            penwidth="3" if reg_idx == output_reg else "2",
        )
        next_active_path = set(active_path)
        next_active_path.add(reg_idx)
        left_id = build_tree(s1, next_active_path)
        right_id = build_tree(s2, next_active_path)
        dot.edge(left_id, node_id, label="L", color=COLORS["edge_active"], penwidth="1.5")
        dot.edge(right_id, node_id, label="R", color=COLORS["edge_active"], penwidth="1.5")
        return node_id

    build_tree(output_reg)

    try:
        rendered_path = dot.render(output_path, cleanup=True)
        print(f"[EVAL] Expression tree saved: {rendered_path}")
        return rendered_path
    except Exception as exc:
        print(f"[EVAL] Graphviz render failed: {exc}")
        dot_path = output_path + ".dot"
        with open(dot_path, "w", encoding="utf-8") as f:
            f.write(dot.source)
        return None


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


def _write_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _load_existing_per_run(path: str, expected_stem: str, expected_run_idx: int):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[EVAL RESUME] Ignore unreadable existing result {path}: {exc}")
        return None

    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        print(f"[EVAL RESUME] Ignore existing result without metrics: {path}")
        return None
    if metrics.get("map") != expected_stem or int(metrics.get("run_idx", -1)) != expected_run_idx:
        print(f"[EVAL RESUME] Ignore mismatched existing result: {path}")
        return None
    return payload


def _mean_or_none(runs, key):
    if not runs:
        return None
    return float(sum(float(run[key]) for run in runs) / len(runs))


def _std_or_zero(runs, key):
    if len(runs) <= 1:
        return 0.0
    return float(np.std([float(run[key]) for run in runs]))


def _build_map_summary(map_results, category):
    success_runs = [run for run in map_results if run["success"]]
    failed_runs = [run for run in map_results if not run["success"]]
    return {
        "map": map_results[0]["map"],
        "category": category,
        "N_samples": map_results[0]["N_samples"],
        "N_views": map_results[0]["N_views"],
        "num_runs": len(map_results),
        "success_count": len(success_runs),
        "fail_count": len(failed_runs),
        "success_rate": len(success_runs) / max(1, len(map_results)) * 100.0,
        "j_definition": SUMMARY_J_RULE,
        "best_success_J": min((run["J"] for run in success_runs), default=None),
        "all_runs_mean_J": _mean_or_none(map_results, "J"),
        "success_only_mean_J": _mean_or_none(success_runs, "J"),
        "all_runs_std_J": _std_or_zero(map_results, "J"),
        "success_only_std_J": _std_or_zero(success_runs, "J"),
        "all_runs_mean_energy": _mean_or_none(map_results, "total_energy"),
        "success_only_mean_energy": _mean_or_none(success_runs, "total_energy"),
        "all_runs_mean_photos": _mean_or_none(map_results, "photo_count"),
        "success_only_mean_photos": _mean_or_none(success_runs, "photo_count"),
        "all_runs_mean_steps": _mean_or_none(map_results, "steps"),
        "success_only_mean_steps": _mean_or_none(success_runs, "steps"),
        "all_runs_mean_precision_gap": _mean_or_none(map_results, "precision_gap"),
        "success_only_mean_precision_gap": _mean_or_none(success_runs, "precision_gap"),
        "mean_dead_ret": _mean_or_none(map_results, "dead_return_count"),
        "mean_repeat": _mean_or_none(map_results, "repeat_pair_count"),
        "mean_zero": _mean_or_none(map_results, "zero_gain_photo_count"),
        "tsp_baseline": map_results[0]["tsp_baseline"],
    }


def _get_csv_fieldnames(rows, priority_fields):
    fieldnames = list(priority_fields)
    remaining = set()
    for row in rows:
        remaining.update(row.keys())
    for field in priority_fields:
        remaining.discard(field)
    fieldnames.extend(sorted(remaining))
    return fieldnames


def _write_csv_rows(path, rows, priority_fields):
    fieldnames = _get_csv_fieldnames(rows, priority_fields)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                field: "" if row.get(field) is None else row.get(field, "")
                for field in fieldnames
            })


def write_summary_csv(path, summary_by_map):
    rows = sorted(
        summary_by_map.values(),
        key=lambda row: (
            "" if row.get("map") is None else str(row.get("map")),
            "" if row.get("category") is None else str(row.get("category")),
        ),
    )
    _write_csv_rows(
        path,
        rows,
        [
            "map",
            "category",
            "num_runs",
            "success_count",
            "fail_count",
            "success_rate",
            "best_success_J",
        ],
    )


def write_all_runs_csv(path, all_results):
    def _run_idx_sort_value(row):
        run_idx = row.get("run_idx")
        try:
            return int(run_idx)
        except (TypeError, ValueError):
            return float("inf")

    rows = sorted(
        all_results,
        key=lambda row: (
            "" if row.get("map") is None else str(row.get("map")),
            "" if row.get("category") is None else str(row.get("category")),
            _run_idx_sort_value(row),
        ),
    )
    _write_csv_rows(
        path,
        rows,
        [
            "map",
            "category",
            "run_idx",
            "success",
            "J",
            "total_energy",
            "photo_count",
            "steps",
        ],
    )


def discover_test_maps(test_dir: str):
    maps = {}
    json_files = sorted(glob.glob(os.path.join(test_dir, "**", "*.json"), recursive=True))
    for json_path in json_files:
        rel_path = os.path.relpath(json_path, test_dir)
        parts = rel_path.replace("\\", "/").split("/")
        category = parts[0] if len(parts) >= 2 else "unknown"
        stem = os.path.splitext(os.path.basename(json_path))[0]
        maps[json_path] = {"path": json_path, "stem": stem, "category": category}
    return maps


def load_trained_model(
    run_dir: str,
    *,
    cli_overrides=None,
    max_steps: int = DEFAULT_EVAL_MAX_STEPS,
    lgp_program_path: str = None,
):
    checkpoint_path = os.path.join(run_dir, "training_checkpoint.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Missing training checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    checkpoint_seed = None
    checkpoint_experiment = checkpoint.get("experiment_config")
    if isinstance(checkpoint_experiment, dict) and checkpoint_experiment.get("seed") is not None:
        checkpoint_seed = int(checkpoint_experiment["seed"])
    checkpoint_protocol = checkpoint.get("training_protocol_version")
    if checkpoint_protocol not in COMPATIBLE_EVAL_PROTOCOL_VERSIONS:
        raise ValueError(
            f"Formal evaluation requires one of {sorted(COMPATIBLE_EVAL_PROTOCOL_VERSIONS)} checkpoints."
        )
    if not bool(checkpoint.get("is_formal_eval_candidate", False)):
        raise ValueError(
            "Formal evaluation requires a formal checkpoint candidate. "
            "Emergency or recovery checkpoints are not allowed."
        )
    ablation_json_path = os.path.join(run_dir, "ablation_config.json")
    file_ablation = {}
    if os.path.exists(ablation_json_path):
        with open(ablation_json_path, "r", encoding="utf-8") as f:
            file_ablation = json.load(f)

    cli_overrides = dict(cli_overrides or {})
    effective_cfg = resolve_eval_effective_config(
        cli_overrides=cli_overrides,
        checkpoint_ablation=checkpoint.get("ablation_config", {}),
        file_ablation=file_ablation,
        checkpoint_payload=checkpoint,
        max_steps=max_steps,
        planner_horizon=cli_overrides.get("planner_horizon"),
        planner_pop_size=cli_overrides.get("planner_pop_size"),
        planner_generations=cli_overrides.get("planner_generations"),
    )

    agent = PPOAgent(state_dim=20, lr=2e-4, imitation_weight=0.0)

    def _load_agent_payload(payload, source_label: str):
        if payload is None:
            raise FileNotFoundError(f"Missing agent payload from {source_label}")
        if "policy_state_dict" in payload:
            policy_state = payload["policy_state_dict"]
        elif "policy" in payload:
            policy_state = payload["policy"]
        else:
            raise KeyError(f"Unsupported PPO checkpoint format in {source_label}")
        agent.policy.load_state_dict(policy_state)
        agent.policy_old.load_state_dict(policy_state)

    def _load_latest_agent_from_run_dir():
        ppo_full_path = os.path.join(run_dir, "ppo_latest_full.pth")
        ppo_legacy_path = os.path.join(run_dir, "ppo_latest.pth")
        if os.path.exists(ppo_full_path):
            payload = torch.load(ppo_full_path, map_location=DEVICE, weights_only=False)
            _load_agent_payload(payload, ppo_full_path)
            return
        if os.path.exists(ppo_legacy_path):
            payload = torch.load(ppo_legacy_path, map_location=DEVICE, weights_only=False)
            if isinstance(payload, dict) and ("policy_state_dict" in payload or "policy" in payload):
                _load_agent_payload(payload, ppo_legacy_path)
            else:
                agent.policy.load_state_dict(payload)
                agent.policy_old.load_state_dict(payload)
            return
        raise FileNotFoundError(
            f"Missing PPO weights in {run_dir}: expected {ppo_full_path} or {ppo_legacy_path}"
        )

    formal_best_agent_state = checkpoint.get(FORMAL_AGENT_STATE_KEY)
    if checkpoint_protocol == EVAL_PROTOCOL_VERSION and formal_best_agent_state is not None:
        _load_agent_payload(formal_best_agent_state, f"{FORMAL_AGENT_STATE_KEY} in training_checkpoint.pth")
    elif checkpoint_protocol == EVAL_PROTOCOL_VERSION:
        print(
            f">>> [EVAL FALLBACK] Missing {FORMAL_AGENT_STATE_KEY} in v4 checkpoint; "
            "using latest PPO weights from run_dir. <<<"
        )
        _load_latest_agent_from_run_dir()
    elif effective_cfg.scorer_type == "lgp":
        print(">>> [EVAL FALLBACK] Using latest PPO weights for legacy v3 LGP checkpoint. <<<")
        _load_latest_agent_from_run_dir()
    else:
        _load_latest_agent_from_run_dir()

    lgp_program = None
    if effective_cfg.scorer_type == "lgp":
        if lgp_program_path is not None:
            lgp_payload = torch.load(lgp_program_path, map_location=DEVICE, weights_only=False)
            if isinstance(lgp_payload, dict):
                for key in (FORMAL_LGP_PROGRAM_KEY, "program", "lgp_program"):
                    if key in lgp_payload:
                        lgp_payload = lgp_payload[key]
                        break
            if not torch.is_tensor(lgp_payload):
                raise TypeError(f"Unsupported LGP program payload in {lgp_program_path}")
            lgp_program = lgp_payload
            print(f">>> [EVAL] Using LGP program override: {lgp_program_path} <<<")
        else:
            lgp_program = checkpoint.get(FORMAL_LGP_PROGRAM_KEY)
            if lgp_program is None:
                raise FileNotFoundError(
                    f"Formal LGP evaluation requires {FORMAL_LGP_PROGRAM_KEY} in training_checkpoint.pth"
                )
        lgp_program = lgp_program.to(DEVICE)

    return agent, lgp_program, effective_cfg, checkpoint_seed


def evaluate_single(env, agent, lgp_program, effective_cfg):
    env.reset()
    planner = TensorizedGAPlanner(
        env,
        agent.policy,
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

    hidden_state = agent.get_init_hidden_state()
    state = env.get_state()
    trajectory = []
    ep_reward = 0.0
    stagnation_steps = 0
    prev_k_sum = int(torch.clamp(env.sample_coverage_counts, max=3).sum().item())
    prev_remaining = int((env.sample_coverage_counts < 3).sum().item())

    for step in range(effective_cfg.max_steps):
        with torch.no_grad():
            state_tensor = state.clone().detach().unsqueeze(0).unsqueeze(0).to(DEVICE)
            beta_c_params, beta_m_params, _, hidden_state = agent.policy(state_tensor, hidden_state)
            beta_c_params = beta_c_params[:, -1, :]
            beta_m_params = beta_m_params[:, -1, :]
            p_crossover = float((beta_c_params[:, 0] / (beta_c_params[:, 0] + beta_c_params[:, 1])).item())
            p_mutation = float((beta_m_params[:, 0] / (beta_m_params[:, 0] + beta_m_params[:, 1])).item())

        p_crossover = float(np.clip(p_crossover, 0.10, 0.90))
        p_mutation = float(np.clip(p_mutation, 0.18, 0.70))
        best_action_tuple, _ = planner.plan(
            p_crossover=p_crossover,
            p_mutation=p_mutation,
            stagnation_steps=stagnation_steps,
        )

        phase_before_step = env.phase
        next_state, reward, done, info = env.step(best_action_tuple)
        curr_k_sum = int(torch.clamp(env.sample_coverage_counts, max=3).sum().item())
        curr_remaining = int((env.sample_coverage_counts < 3).sum().item())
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
        curr_coord = env.view_coords[env.current_view_idx].squeeze(0).detach().cpu().numpy()
        actual_view_id = env.view_points[env.current_view_idx.item()]["id"]
        executed_valid = bool(info.get("valid", True))
        requested_angle_id = best_action_tuple[1]
        trajectory.append({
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
            "phase": "return" if env.phase == 1 else "cover",
            "mode": planner._plan_mode,
        })

        state = next_state
        if done:
            break

    constraints_met = int((env.sample_coverage_counts >= 3).sum().item())
    success = (
        constraints_met == env.N_samples
        and env.phase == 1
        and env.current_view_idx.item() == env.start_view_idx
    )
    metrics = compute_J(env)
    metrics.update({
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
    })
    return metrics, trajectory


def run_evaluation(
    run_dir: str,
    test_dir: str,
    *,
    num_runs: int = 5,
    output_dir: str = "eval_results",
    cli_overrides=None,
    max_steps: int = DEFAULT_EVAL_MAX_STEPS,
    eval_seed=None,
    same_seed_each_run: bool = False,
    lgp_program_path: str = None,
    resume_existing: bool = True,
):
    agent, lgp_program, effective_cfg, checkpoint_seed = load_trained_model(
        run_dir,
        cli_overrides=cli_overrides,
        max_steps=max_steps,
        lgp_program_path=lgp_program_path,
    )
    base_eval_seed = int(eval_seed) if eval_seed is not None else int(checkpoint_seed if checkpoint_seed is not None else 42)
    test_maps = discover_test_maps(test_dir)
    if not test_maps:
        raise FileNotFoundError(f"No JSON test maps found in {test_dir}")

    os.makedirs(output_dir, exist_ok=True)
    per_run_dir = os.path.join(output_dir, "per_run")
    os.makedirs(per_run_dir, exist_ok=True)
    _write_json(os.path.join(output_dir, "eval_config.json"), {
        "run_dir": run_dir,
        "eval_base_seed": base_eval_seed,
        "same_seed_each_run": bool(same_seed_each_run),
        "resume_existing": bool(resume_existing),
        "lgp_program_path": lgp_program_path,
        **eval_config_to_dict(effective_cfg),
    })

    if lgp_program is not None and effective_cfg.scorer_type == "lgp":
        viz_dir = os.path.join(output_dir, "lgp_viz")
        os.makedirs(viz_dir, exist_ok=True)
        nf = effective_cfg.lgp_num_features
        cfg = LGP_DIM_CONFIGS.get(nf, {})
        nr = cfg.get("num_registers", NUM_REGISTERS)
        feature_names = get_feature_names(nf)
        render_lgp_program_graphviz(
            lgp_program,
            output_path=os.path.join(viz_dir, "lgp_best_program"),
            num_features=nf,
        )
        with open(os.path.join(viz_dir, "lgp_best_program.txt"), "w", encoding="utf-8") as f:
            f.write(decode_program_to_str(lgp_program, feature_names, nr))

    all_results = []
    summary_by_map = {}
    skipped_existing = 0
    newly_evaluated = 0
    for map_path, map_meta in test_maps.items():
        stem = map_meta["stem"]
        category = map_meta["category"]
        run_metrics = []
        for run_idx in range(num_runs):
            per_run_path = os.path.join(per_run_dir, f"{stem}_run{run_idx:02d}.json")
            if resume_existing:
                existing = _load_existing_per_run(per_run_path, stem, run_idx)
                if existing is not None:
                    metrics = dict(existing["metrics"])
                    run_metrics.append(metrics)
                    all_results.append(metrics)
                    skipped_existing += 1
                    print(f"[EVAL RESUME] Skip existing {stem} run {run_idx:02d}")
                    continue

            run_seed = base_eval_seed if same_seed_each_run else (base_eval_seed + run_idx)
            _set_eval_seed(run_seed)
            env = GpuUAVEnvironment(map_path, device=DEVICE)
            t0 = time.perf_counter()
            metrics, trajectory = evaluate_single(env, agent, lgp_program, effective_cfg)
            elapsed = time.perf_counter() - t0
            metrics.update({
                "map": stem,
                "category": category,
                "run_idx": run_idx,
                "eval_seed": run_seed,
                "elapsed_sec": elapsed,
                "constraints_met": metrics["constraints_met"],
                "total_constraints": metrics["total_constraints"],
            })
            run_metrics.append(metrics)
            all_results.append(metrics)
            newly_evaluated += 1
            _write_json(
                per_run_path,
                {
                    "map": map_path,
                    "category": category,
                    "run_idx": run_idx,
                    "metrics": metrics,
                    "trajectory": trajectory,
                },
            )

        summary_by_map[stem] = _build_map_summary(run_metrics, category)

    print(
        f"[EVAL RESUME] completed: skipped_existing={skipped_existing}, "
        f"newly_evaluated={newly_evaluated}, total_runs={len(all_results)}"
    )

    _write_json(
        os.path.join(output_dir, "summary.json"),
        {
            "run_dir": run_dir,
            "test_dir": test_dir,
            "num_runs": num_runs,
            "summary_J_rule": SUMMARY_J_RULE,
            "eval_base_seed": base_eval_seed,
            "same_seed_each_run": bool(same_seed_each_run),
            "resume_existing": bool(resume_existing),
            "lgp_program_path": lgp_program_path,
            "effective_config": eval_config_to_dict(effective_cfg),
            "per_map": summary_by_map,
        },
    )
    write_summary_csv(os.path.join(output_dir, "summary.csv"), summary_by_map)
    write_all_runs_csv(os.path.join(output_dir, "all_runs.csv"), all_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Formal UAV Coverage Planning Evaluation")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--test_dir", type=str, default="test")
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="eval_results")
    parser.add_argument("--max_steps", type=int, default=DEFAULT_EVAL_MAX_STEPS)
    parser.add_argument(
        "--scorer",
        type=str,
        default=None,
        choices=["lgp", "human_linear"],
        help="Override scorer type. V10.2 only exposes 'human_linear' and 'lgp'; legacy 'linear' (old A-group / linear_A) is disabled.",
    )
    parser.add_argument(
        "--nf",
        type=int,
        default=None,
        choices=[10],
        help="Override LGP feature count. V10.2 mainline only exposes 10D.",
    )
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--pop_size", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--prefix_layering", type=int, default=None, choices=[0, 1])
    parser.add_argument("--prefix_layer_steps", type=int, default=None)
    parser.add_argument("--prefix_layer_top_k", type=int, default=None)
    parser.add_argument("--tabu", type=int, default=None, choices=[0, 1])
    parser.add_argument("--target_aware", type=int, default=None, choices=[0, 1])
    parser.add_argument("--eval_seed", type=int, default=None)
    parser.add_argument("--same_seed_each_run", type=int, default=0, choices=[0, 1])
    parser.add_argument(
        "--resume_existing",
        type=int,
        default=1,
        choices=[0, 1],
        help="Skip completed per_run JSON files in output_dir/per_run and rebuild summaries.",
    )
    parser.add_argument(
        "--lgp_program_path",
        type=str,
        default=None,
        help="Optional LGP program .pth override for generation ablations. The final PPO agent/checkpoint is still used.",
    )
    cli_args = parser.parse_args()

    cli_overrides = {
        "scorer_type": cli_args.scorer,
        "lgp_num_features": cli_args.nf,
        "enable_prefix_layering": bool(cli_args.prefix_layering) if cli_args.prefix_layering is not None else None,
        "prefix_layer_steps": cli_args.prefix_layer_steps,
        "prefix_layer_top_k": cli_args.prefix_layer_top_k,
        "enable_tabu": bool(cli_args.tabu) if cli_args.tabu is not None else None,
        "enable_target_aware": bool(cli_args.target_aware) if cli_args.target_aware is not None else None,
        "planner_horizon": cli_args.horizon,
        "planner_pop_size": cli_args.pop_size,
        "planner_generations": cli_args.generations,
    }
    run_evaluation(
        run_dir=cli_args.run_dir,
        test_dir=cli_args.test_dir,
        num_runs=cli_args.num_runs,
        output_dir=cli_args.output_dir,
        cli_overrides=cli_overrides,
        max_steps=cli_args.max_steps,
        eval_seed=cli_args.eval_seed,
        same_seed_each_run=bool(cli_args.same_seed_each_run),
        lgp_program_path=cli_args.lgp_program_path,
        resume_existing=bool(cli_args.resume_existing),
    )
