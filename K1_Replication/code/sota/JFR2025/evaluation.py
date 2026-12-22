"""Isolated K1 evaluation for JFR with two-step local lookahead escape."""

from __future__ import annotations

import csv
import importlib
import json
import math
import os
import random
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import numpy as np
import torch

from evaluate import compute_J

from .jfr2025_baseline import (
    ALGORITHM_VERSION,
    JFR2025Planner,
    PlannerConfig,
    PlannerStopped,
)


EVALUATION_SCHEMA_VERSION = 5
J_DEFINITION = "J = photo_ratio + precision_gap + energy_ratio; online means include failed runs"
SEARCH_COVERAGE = "precomputed_sample_pairs_k_distinct"
CHILD_RELATION = "environment_adjacency"
BASELINE_NAME = "JFR2025_TWO_STEP_ESCAPE_V5"
LOCAL_STALL_ADAPTATION = "confirmed_zero_gain_local_cycle_reselect_positive_gain_child_by_ive"
TWO_STEP_ESCAPE_ADAPTATION = "confirmed_zero_gain_local_cycle_two_step_local_lookahead_to_positive_gain_child"


def environment_source(required_coverage: int) -> str:
    if required_coverage not in (1,):
        raise ValueError("required_coverage must be 1")
    return "gpu_uav_env"


def resolve_device(value: str | torch.device = "auto") -> torch.device:
    if str(value) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu")
    return device


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_csv(path: Path, rows: list[dict], priority: tuple[str, ...]) -> None:
    keys = {key for row in rows for key in row}
    fields = [key for key in priority if key in keys]
    fields.extend(sorted(keys.difference(fields)))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                    if isinstance(value, (dict, list, tuple)) else value
                    for key, value in row.items()
                })
            handle.flush()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _output_lock(output_dir: Path):
    """Keep one writer per output directory, including during resume."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".evaluation.lock").open("a+b") as handle:
        locked = False
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif os.name == "nt":
                import msvcrt
                if handle.seek(0, os.SEEK_END) == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                raise RuntimeError("Evaluation locking requires Linux or Windows")
            locked = True
            yield
        finally:
            if locked:
                if os.name == "posix":
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                elif os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot resume unreadable result: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _map_identity(path: Path, test_dir: Path) -> dict:
    stat = path.stat()
    return {
        "map_relpath": path.relative_to(test_dir).as_posix(),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def discover_test_maps(test_dir: Path, max_maps: int | None = None) -> list[Path]:
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    if max_maps is not None and max_maps <= 0:
        raise ValueError("max_maps must be positive")
    paths = sorted(test_dir.rglob("*.json"), key=lambda path: path.relative_to(test_dir).as_posix())
    if max_maps is not None:
        paths = paths[:max_maps]
    if not paths:
        raise FileNotFoundError(f"No test maps found in {test_dir}")
    return paths


def _success(env, required_coverage: int) -> bool:
    return bool(
        (env.sample_coverage_counts >= required_coverage).all().item()
        and int(env.phase) == 1
        and int(env.current_view_idx.item()) == int(env.start_view_idx)
    )


def _optional_float(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def evaluate_single_map(
    map_path: Path, *, planner_config: PlannerConfig,
    max_steps: int, seed: int, device: torch.device, report_geometry: bool = False,
) -> tuple[dict, list[dict], dict]:
    """Record expected planner stops as mission failures, retaining their final J."""
    required = int(planner_config.required_coverage)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    module = importlib.import_module(environment_source(required))
    kwargs = {"device": device}
    env = module.GpuUAVEnvironment(str(map_path), **kwargs)
    env.reset()
    planner = JFR2025Planner(env=env, config=planner_config, rng=np.random.default_rng(seed))
    geometry_summary = dict(planner.geometry_summary)
    if report_geometry:
        print(f"[JFR2025] GEOMETRY K={required} map={map_path.name} "
              f"{json.dumps(geometry_summary, sort_keys=True, allow_nan=False)}", flush=True)
    trajectory = []
    total_reward = 0.0
    failure_reason = None
    last_action = None
    last_mode = None
    started = time.perf_counter()
    for _ in range(max_steps):
        if _success(env, required):
            break
        try:
            action, decision = planner.choose_action(remaining_steps=max_steps - int(env.steps))
        except PlannerStopped as exc:
            failure_reason = str(getattr(exc, "reason", str(exc)))
            break
        last_action = list(action)
        last_mode = decision.mode
        _, reward, done, info = env.step(action)
        total_reward += float(reward)
        current = int(env.current_view_idx.item())
        coordinate = env.view_coords[current].detach().cpu().tolist()
        trajectory.append({
            "step": len(trajectory), "view_id": env.view_points[current]["id"],
            "requested_view_id": action[0], "requested_angle_id": action[1],
            "executed_valid": bool(info.get("valid", True)),
            "x": float(coordinate[0]), "y": float(coordinate[1]), "z": float(coordinate[2]),
            "energy_cost": float(info.get("energy_cost", 0.0)),
            "hard_gain": float(info.get("hard_gain", 0.0)),
            "score_gain": float(info.get("score_gain", 0.0)),
            "dead_return": bool(info.get("dead_return", False)),
            "repeat_pair": bool(info.get("repeat_pair", False)),
            "zero_gain_photo": bool(info.get("zero_gain_photo", False)),
            "phase": "return" if int(env.phase) == 1 else "cover",
            "constraints_met": int((env.sample_coverage_counts >= required).sum().item()),
            "planner_mode": decision.mode,
            "planner_candidate_count": int(decision.candidate_count),
            "planner_mcts_iterations": int(decision.mcts_iterations),
            "planner_selected_action_idx": decision.selected_action_idx,
            "planner_child_relation": decision.child_relation,
            "planner_ive": _optional_float(decision.chosen_ive),
            "planner_immediate_gain": _optional_float(decision.chosen_immediate_gain),
            "local_stall_cycle_detected": bool(decision.local_stall_cycle_detected),
            "local_stall_guard_triggered": bool(decision.local_stall_guard_triggered),
            "positive_gain_candidate_count": int(decision.positive_gain_candidate_count),
            "original_action_idx": decision.original_action_idx,
            "detected_cycle_length": int(decision.detected_cycle_length),
            "two_step_escape_stage": decision.two_step_escape_stage,
            "two_step_escape_candidate_count": int(decision.two_step_escape_candidate_count),
        })
        if done:
            if not _success(env, required):
                failure_reason = "invalid_action" if not info.get("valid", True) else "environment_terminated_before_success"
            break
    succeeded = _success(env, required)
    counts = env.sample_coverage_counts.detach().cpu().tolist()
    constraints_met = sum(int(count) >= required for count in counts)
    if succeeded:
        failure_reason = None
    elif failure_reason is None:
        failure_reason = "action_budget_exhausted"
    metrics = compute_J(env)
    metrics.update({
        "algorithm_version": ALGORITHM_VERSION, "required_coverage": required,
        "environment_source": environment_source(required),
        "search_coverage": SEARCH_COVERAGE, "geometry_summary": geometry_summary,
        "child_relation": CHILD_RELATION,
        "baseline_name": BASELINE_NAME, "success": succeeded,
        "local_stall_adaptation": LOCAL_STALL_ADAPTATION,
        "two_step_escape_adaptation": TWO_STEP_ESCAPE_ADAPTATION,
        "enable_local_stall_guard": bool(planner_config.enable_local_stall_guard),
        "enable_two_step_escape": bool(planner_config.enable_two_step_escape),
        "local_stall_guard_count": int(planner.local_stall_guard_count),
        "local_stall_cycle_detected_count": sum(step["local_stall_cycle_detected"] for step in trajectory),
        "two_step_escape_start_count": int(planner.two_step_escape_start_count),
        "two_step_escape_finish_count": int(planner.two_step_escape_finish_count),
        "failure_reason": failure_reason, "constraints_met": constraints_met,
        "total_constraints": int(env.N_samples),
        "coverage_fraction": constraints_met / max(1, int(env.N_samples)),
        "residual_coverage_units": sum(max(0, required - int(count)) for count in counts),
        "returned_to_start": int(env.current_view_idx.item()) == int(env.start_view_idx),
        "final_phase": int(env.phase), "steps": int(env.steps),
        "total_reward": total_reward, "dead_return_count": int(env.dead_return_count),
        "repeat_pair_count": int(env.repeat_pair_count),
        "zero_gain_photo_count": int(env.zero_gain_photo_count),
        "N_views": int(env.N_views), "N_samples": int(env.N_samples),
        "planner_mode": last_mode, "last_action": last_action,
        "elapsed_sec": time.perf_counter() - started,
    })
    final_state = {
        "sample_coverage_counts": [int(count) for count in counts],
        "current_view_idx": int(env.current_view_idx.item()),
        "start_view_idx": int(env.start_view_idx), "phase": int(env.phase),
    }
    return metrics, trajectory, final_state


def _summary(rows: list[dict]) -> dict:
    successes = [row for row in rows if row["success"]]
    result = {
        "num_runs": len(rows), "success_count": len(successes),
        "fail_count": len(rows) - len(successes),
        "success_rate": 100.0 * len(successes) / len(rows) if rows else None,
        "j_definition": J_DEFINITION,
        "failure_reasons": dict(Counter(row["failure_reason"] for row in rows if not row["success"])),
    }
    for label, key in (
        ("J", "J"), ("energy", "total_energy"), ("photos", "photo_count"),
        ("steps", "steps"), ("precision_gap", "precision_gap"),
    ):
        result[f"all_runs_mean_{label}"] = fmean(float(row[key]) for row in rows) if rows else None
        result[f"success_only_mean_{label}"] = fmean(float(row[key]) for row in successes) if successes else None
    result["all_runs_std_J"] = stdev(float(row["J"]) for row in rows) if len(rows) > 1 else 0.0
    result["success_only_std_J"] = stdev(float(row["J"]) for row in successes) if len(successes) > 1 else 0.0
    result["best_success_J"] = min((float(row["J"]) for row in successes), default=None)
    for label, key in (
        ("mean_zero", "zero_gain_photo_count"), ("mean_repeat", "repeat_pair_count"),
        ("mean_dead_ret", "dead_return_count"), ("mean_elapsed_sec", "elapsed_sec"),
        ("mean_local_stall_guard_count", "local_stall_guard_count"),
        ("mean_local_stall_cycle_detected_count", "local_stall_cycle_detected_count"),
        ("mean_two_step_escape_start_count", "two_step_escape_start_count"),
        ("mean_two_step_escape_finish_count", "two_step_escape_finish_count"),
    ):
        result[label] = fmean(float(row[key]) for row in rows) if rows else None
    return result


def _write_outputs(output_dir: Path, config: dict, rows: list[dict], resumed: int, evaluated: int) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["map_relpath"]].append(row)
    summaries = {}
    for relpath, group in sorted(grouped.items()):
        first = group[0]
        summaries[relpath] = {
            "map": first["map"], "map_relpath": relpath, "category": first["category"],
            "required_coverage": config["required_coverage"],
            "baseline_name": config["baseline_name"],
            "enable_local_stall_guard": config["enable_local_stall_guard"],
            "enable_two_step_escape": config["enable_two_step_escape"],
            "N_samples": first["N_samples"], "N_views": first["N_views"],
            "tsp_baseline": first["tsp_baseline"], **_summary(group),
        }
    expected_runs = len(config["maps"]) * config["num_runs"]
    complete = len(rows) == expected_runs
    overall = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "baseline_name": config["baseline_name"],
        "local_stall_adaptation": config["local_stall_adaptation"],
        "two_step_escape_adaptation": config["two_step_escape_adaptation"],
        "enable_local_stall_guard": config["enable_local_stall_guard"],
        "enable_two_step_escape": config["enable_two_step_escape"],
        "required_coverage": config["required_coverage"],
        "environment_source": config["environment_source"],
        "complete": complete, "total_maps": len(config["maps"]),
        "completed_maps": sum(len(group) == config["num_runs"] for group in grouped.values()),
        "total_runs": expected_runs, "completed_runs": len(rows),
        "remaining_runs": expected_runs - len(rows),
        "resumed_runs": resumed, "evaluated_runs": evaluated, **_summary(rows),
    }
    _atomic_json(output_dir / "summary.json", {"evaluation_config": config, "per_map": summaries})
    _atomic_csv(output_dir / "summary.csv", list(summaries.values()), ("map", "map_relpath", "category", "required_coverage", "num_runs", "success_count", "success_rate"))
    _atomic_csv(output_dir / "all_runs.csv", rows, ("map", "map_relpath", "category", "required_coverage", "run_idx", "eval_seed", "success", "failure_reason", "J", "photo_count", "steps"))
    _atomic_json(output_dir / "overall.json", overall)
    return overall


def _run_path(output_dir: Path, relative: str, run_idx: int) -> Path:
    map_path = Path(relative)
    return output_dir / "per_run" / map_path.parent / f"{map_path.stem}_run{run_idx:02d}.json"


def _load_completed_run(path: Path, identity: dict) -> dict:
    payload = _read_json(path)
    if payload.get("complete") is not True or payload.get("run_identity") != identity:
        raise ValueError(f"Refusing incompatible/legacy per-run result: {path}")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(payload.get("trajectory"), list) or not isinstance(payload.get("final_state"), dict):
        raise ValueError(f"Incomplete per-run result: {path}")
    expected = {
        "algorithm_version": identity["evaluation"]["algorithm_version"],
        "required_coverage": identity["evaluation"]["required_coverage"],
        "environment_source": identity["evaluation"]["environment_source"],
        "search_coverage": identity["evaluation"]["search_coverage"],
        "child_relation": identity["evaluation"]["child_relation"],
        "baseline_name": identity["evaluation"]["baseline_name"],
        "local_stall_adaptation": identity["evaluation"]["local_stall_adaptation"],
        "two_step_escape_adaptation": identity["evaluation"]["two_step_escape_adaptation"],
        "enable_local_stall_guard": identity["evaluation"]["enable_local_stall_guard"],
        "enable_two_step_escape": identity["evaluation"]["enable_two_step_escape"],
        "map_relpath": identity["map"]["map_relpath"],
        "run_idx": identity["run_idx"], "eval_seed": identity["eval_seed"],
    }
    relative = Path(expected["map_relpath"])
    expected["map"] = relative.stem
    expected["category"] = relative.parts[0] if len(relative.parts) > 1 else Path(identity["evaluation"]["test_dir"]).name
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Per-run metadata disagrees with its identity: {path}")
    required = ("success", "failure_reason", "J", "photo_count", "total_energy", "precision_gap", "steps", "zero_gain_photo_count", "repeat_pair_count", "dead_return_count", "elapsed_sec", "N_samples", "N_views", "tsp_baseline", "map", "category", "geometry_summary", "constraints_met", "total_constraints", "final_phase", "returned_to_start")
    if any(key not in metrics for key in required) or type(metrics["success"]) is not bool:
        raise ValueError(f"Missing required per-run metrics: {path}")
    if not math.isfinite(float(metrics["J"])):
        raise ValueError(f"Non-finite J in saved result: {path}")
    steps = metrics["steps"]
    if type(steps) is not int or not 0 <= steps <= identity["evaluation"]["max_steps"] or len(payload["trajectory"]) != steps:
        raise ValueError(f"Invalid action count/trajectory in saved result: {path}")
    enabled = identity["evaluation"]["enable_local_stall_guard"]
    two_step_enabled = identity["evaluation"]["enable_two_step_escape"]
    if (type(metrics.get("enable_local_stall_guard")) is not bool
            or type(enabled) is not bool
            or identity["evaluation"]["planner_config"].get("enable_local_stall_guard") is not enabled):
        raise ValueError(f"Inconsistent local stall guard configuration: {path}")
    if (type(metrics.get("enable_two_step_escape")) is not bool
            or type(two_step_enabled) is not bool
            or identity["evaluation"]["planner_config"].get("enable_two_step_escape") is not two_step_enabled):
        raise ValueError(f"Inconsistent two-step escape configuration: {path}")
    guard_count = cycle_count = 0
    escape_start_count = escape_finish_count = 0
    previous_step = None
    for step in payload["trajectory"]:
        if not isinstance(step, dict):
            raise ValueError(f"Invalid trajectory step in saved result: {path}")
        detected = step.get("local_stall_cycle_detected")
        triggered = step.get("local_stall_guard_triggered")
        candidates = step.get("positive_gain_candidate_count")
        length = step.get("detected_cycle_length")
        original = step.get("original_action_idx")
        if (type(detected) is not bool or type(triggered) is not bool
                or type(candidates) is not int or candidates < 0
                or type(length) is not int or length < 0
                or detected != (length > 0)
                or "original_action_idx" not in step
                or (original is not None and (type(original) is not int or original < 0))):
            raise ValueError(f"Missing/invalid local stall decision fields: {path}")
        if triggered and (not enabled or not detected or candidates == 0 or original is None
                          or original == step.get("planner_selected_action_idx")):
            raise ValueError(f"Inconsistent local stall guard decision: {path}")
        escape_stage = step.get("two_step_escape_stage")
        escape_candidates = step.get("two_step_escape_candidate_count")
        immediate_gain = step.get("planner_immediate_gain")
        if (type(escape_stage) is not str or escape_stage not in ("none", "start", "finish")
                or type(escape_candidates) is not int or escape_candidates < 0
                or (escape_stage != "start" and escape_candidates != 0)):
            raise ValueError(f"Missing/invalid two-step escape decision fields: {path}")
        if escape_stage != "none":
            if (not enabled or not two_step_enabled
                    or type(immediate_gain) not in (int, float)
                    or not math.isfinite(immediate_gain)):
                raise ValueError(f"Inconsistent two-step escape configuration/gain: {path}")
            if escape_stage == "start":
                if not detected or candidates != 0 or escape_candidates == 0 or immediate_gain != 0.0:
                    raise ValueError(f"Inconsistent two-step escape start: {path}")
                escape_start_count += 1
            else:
                if (previous_step is None or previous_step.get("two_step_escape_stage") != "start"
                        or previous_step.get("executed_valid") is not True
                        or candidates == 0 or immediate_gain <= 0.0):
                    raise ValueError(f"Inconsistent two-step escape finish: {path}")
                escape_finish_count += 1
        guard_count += triggered
        cycle_count += detected
        previous_step = step
    for key, expected_count in (
        ("local_stall_guard_count", guard_count),
        ("local_stall_cycle_detected_count", cycle_count),
        ("two_step_escape_start_count", escape_start_count),
        ("two_step_escape_finish_count", escape_finish_count),
    ):
        if type(metrics.get(key)) is not int or metrics[key] != expected_count:
            raise ValueError(f"Local stall/escape counts disagree with saved trajectory: {path}")
    state = payload["final_state"]
    counts = state.get("sample_coverage_counts")
    if not isinstance(counts, list) or len(counts) != metrics["N_samples"] or any(type(count) is not int or count < 0 for count in counts):
        raise ValueError(f"Invalid final coverage in saved result: {path}")
    coverage = identity["evaluation"]["required_coverage"]
    met = sum(count >= coverage for count in counts)
    returned = state.get("current_view_idx") == state.get("start_view_idx")
    succeeded = met == len(counts) and state.get("phase") == 1 and returned
    if not {"current_view_idx", "start_view_idx", "phase"}.issubset(state):
        raise ValueError(f"Missing final mission state: {path}")
    if (metrics["constraints_met"] != met or metrics["total_constraints"] != len(counts)
            or metrics["success"] != succeeded or metrics["final_phase"] != state["phase"]
            or metrics["returned_to_start"] != returned
            or (succeeded and metrics["failure_reason"] is not None)
            or (not succeeded and not isinstance(metrics["failure_reason"], str))):
        raise ValueError(f"Final mission state disagrees with saved metrics: {path}")
    return metrics


def _check_output_config(output_dir: Path, config: dict, resume: bool) -> None:
    if not output_dir.exists():
        return
    entries = [path for path in output_dir.iterdir() if path.name != ".evaluation.lock"]
    if entries and not resume:
        raise FileExistsError(f"Output directory is nonempty; use a new directory or --resume: {output_dir}")
    if entries:
        config_path = output_dir / "eval_config.json"
        if not config_path.is_file() or _read_json(config_path) != config:
            raise ValueError(f"Refusing output with different version/K/config/maps: {output_dir}")


def run_evaluation(
    *, test_dir: Path, output_dir: Path, planner_config: PlannerConfig,
    num_runs: int = 3, eval_seed: int = 42, max_steps: int = 600,
    device: str | torch.device = "auto", resume: bool = False,
    max_maps: int | None = None,
) -> dict:
    if num_runs <= 0 or max_steps <= 0 or not 0 <= eval_seed <= 2**32 - num_runs:
        raise ValueError("num_runs/max_steps must be positive and all evaluation seeds must fit uint32")
    required = int(planner_config.required_coverage)
    source = environment_source(required)
    selected_device = resolve_device(device)
    test_dir, output_dir = Path(test_dir).resolve(), Path(output_dir).resolve()
    if output_dir == test_dir or test_dir in output_dir.parents:
        raise ValueError("Evaluation output must not be inside the test-map directory")
    maps = discover_test_maps(test_dir, max_maps)
    identities = [_map_identity(path, test_dir) for path in maps]
    config = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "baseline_name": BASELINE_NAME,
        "local_stall_adaptation": LOCAL_STALL_ADAPTATION,
        "two_step_escape_adaptation": TWO_STEP_ESCAPE_ADAPTATION,
        "enable_local_stall_guard": bool(planner_config.enable_local_stall_guard),
        "enable_two_step_escape": bool(planner_config.enable_two_step_escape),
        "required_coverage": required, "environment_source": source,
        "search_coverage": SEARCH_COVERAGE,
        "child_relation": CHILD_RELATION,
        "planner_config": asdict(planner_config),
        "test_dir": str(test_dir), "num_runs": num_runs, "eval_seed": eval_seed,
        "same_seed_each_run": False, "max_steps": max_steps,
        "max_maps": max_maps, "device": str(selected_device), "maps": identities,
    }
    evaluation_identity = {key: value for key, value in config.items() if key != "maps"}
    # Reject old output directories before even creating a lock file in them.
    _check_output_config(output_dir, config, resume)
    with _output_lock(output_dir):
        _check_output_config(output_dir, config, resume)
        config_path = output_dir / "eval_config.json"
        expected_paths = {_run_path(output_dir, item["map_relpath"], index) for item in identities for index in range(num_runs)}
        existing_paths = set((output_dir / "per_run").rglob("*.json")) if (output_dir / "per_run").exists() else set()
        if existing_paths.difference(expected_paths):
            raise ValueError("Output contains per-run files outside the requested map/run set")
        cached = {}
        for map_id in identities:
            for run_idx in range(num_runs):
                path = _run_path(output_dir, map_id["map_relpath"], run_idx)
                if path.exists():
                    identity = {"evaluation": evaluation_identity, "map": map_id, "run_idx": run_idx, "eval_seed": eval_seed + run_idx}
                    cached[path] = _load_completed_run(path, identity)
        _atomic_json(config_path, config)
        rows, resumed, evaluated = list(cached.values()), len(cached), 0
        _write_outputs(output_dir, config, rows, resumed, evaluated)
        for map_path, map_id in zip(maps, identities):
            if _map_identity(map_path, test_dir) != map_id:
                raise ValueError(f"Map changed during evaluation: {map_path}")
            relative = map_id["map_relpath"]
            parts = Path(relative).parts
            category = parts[0] if len(parts) > 1 else test_dir.name
            for run_idx in range(num_runs):
                seed = eval_seed + run_idx
                identity = {"evaluation": evaluation_identity, "map": map_id, "run_idx": run_idx, "eval_seed": seed}
                path = _run_path(output_dir, relative, run_idx)
                reused = path in cached
                if reused:
                    metrics = cached[path]
                else:
                    print(f"[JFR2025] START K={required} map={relative} run={run_idx + 1}/{num_runs} seed={seed}", flush=True)
                    started = time.perf_counter()
                    metrics, trajectory, final_state = evaluate_single_map(
                        map_path, planner_config=planner_config, max_steps=max_steps,
                        seed=seed, device=selected_device, report_geometry=(run_idx == 0),
                    )
                    if _map_identity(map_path, test_dir) != map_id:
                        raise ValueError(f"Map changed during evaluation: {map_path}")
                    metrics.update({"map": map_path.stem, "map_relpath": relative, "category": category, "run_idx": run_idx, "eval_seed": seed, "elapsed_sec": time.perf_counter() - started})
                    _atomic_json(path, {"complete": True, "run_identity": identity, "metrics": metrics, "trajectory": trajectory, "final_state": final_state})
                    evaluated += 1
                    rows.append(metrics)
                    rows.sort(key=lambda row: (row["map_relpath"], row["run_idx"]))
                overall = _write_outputs(output_dir, config, rows, resumed, evaluated)
                action = "REUSED" if reused else "DONE"
                print(f"[JFR2025] {action} {len(rows)}/{len(expected_paths)} K={required} map={relative} seed={seed} success={metrics['success']} J={metrics['J']:.6f} steps={metrics['steps']} local_stall_guard_count={metrics['local_stall_guard_count']} two_step_escape_start_count={metrics['two_step_escape_start_count']} two_step_escape_finish_count={metrics['two_step_escape_finish_count']} reason={metrics['failure_reason']}", flush=True)
        print(f"[JFR2025] EVALUATION_COMPLETE algorithm={ALGORITHM_VERSION} K={required} runs={overall['completed_runs']}/{overall['total_runs']} success={overall['success_count']}/{overall['completed_runs']} output={output_dir}", flush=True)
        return overall
