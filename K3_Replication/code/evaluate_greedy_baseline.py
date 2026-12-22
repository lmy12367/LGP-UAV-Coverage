"""Direct greedy baseline for UAV coverage evaluation.

This diagnostic baseline intentionally removes the learned/search components:
no GA population, no PPO rate controller, and no LGP trajectory scorer.  At each
decision step it enumerates legal one-step actions from the current viewpoint,
chooses the best hand-coded coverage-return score, and uses the environment's
shortest-return action after the requested K-cover constraint is met.
"""

import argparse
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from evaluate import (
    DEFAULT_EVAL_MAX_STEPS,
    _build_map_summary,
    _set_eval_seed,
    compute_J,
    discover_test_maps,
    write_all_runs_csv,
    write_summary_csv,
)
from gpu_uav_env import DEVICE, GpuUAVEnvironment


ALGORITHM_VERSION = "direct_greedy_k3_v1"
CODE_DIR = Path(__file__).resolve().parent


def _validate_coverage(value):
    if type(value) is not int or value not in (3,):
        raise ValueError("required_coverage must be the integer 3")
    return value


def _resolve_device(value):
    device = torch.device(DEVICE if str(value) == "auto" else value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    return device


def _environment_source(required_coverage):
    return "gpu_uav_env"


def _write_json(path, payload):
    """Publish complete per-run results/configurations for safe resumption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _output_lock(output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".evaluation.lock").open("a+b") as handle:
        locked = False
        try:
            if os.name == "nt":
                import msvcrt
                if handle.seek(0, os.SEEK_END) == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
            yield
        finally:
            if locked:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _as_float(value) -> float:
    if torch.is_tensor(value):
        return float(value.item())
    return float(value)


def greedy_one_step_action(env: GpuUAVEnvironment):
    """Choose a legal one-step action with a hand-coded greedy score."""
    if env.phase == 1:
        action = env.next_return_action()
        if action is not None:
            return action
        curr_id = env.view_points[int(env.current_view_idx.item())]["id"]
        return curr_id, env.off_angle_id

    curr = int(env.current_view_idx.item())
    pair_hard_gain, pair_surface_gain, view_residual_gain = env.compute_view_residual_gain()
    phase_angle_mask = env.get_phase_angle_mask()

    neighbors = torch.nonzero(env.adj_matrix[curr], as_tuple=False).view(-1)
    if neighbors.numel() == 0:
        curr_id = env.view_points[curr]["id"]
        return curr_id, env.off_angle_id

    required_coverage = _validate_coverage(getattr(env, "required_coverage", 3))
    unsat_mask = env.sample_coverage_counts < required_coverage
    centroid = None
    if bool(unsat_mask.any().item()):
        centroid = env.sample_coords[unsat_mask].mean(dim=0)

    best_score = -float("inf")
    best_view = curr
    best_angle = env.off_angle_idx

    baseline_energy = max(float(env.tsp_baseline_energy), 500.0)
    scene_scale = max(float(env.max_scene_dist), 1.0)

    for view_tensor in neighbors:
        view_idx = int(view_tensor.item())
        legal_angles = torch.nonzero(phase_angle_mask[view_idx], as_tuple=False).view(-1)
        if legal_angles.numel() == 0:
            continue

        move_energy = _as_float(env.energy_matrix[curr, view_idx])
        return_dist = env.get_shortest_return_distance(view_idx)
        if return_dist == float("inf"):
            return_penalty = 1e6
        else:
            return_penalty = return_dist / baseline_energy

        centroid_bonus = 0.0
        if centroid is not None:
            dist = torch.norm(env.view_coords[view_idx] - centroid).item()
            centroid_bonus = 1.0 - dist / scene_scale

        view_future = _as_float(view_residual_gain[view_idx])
        revisit_penalty = 1.0 if int(env.visited_views[view_idx].item()) > 0 else 0.0

        for angle_tensor in legal_angles:
            angle_idx = int(angle_tensor.item())
            is_off = angle_idx == env.off_angle_idx
            hard_gain = _as_float(pair_hard_gain[view_idx, angle_idx])
            surface_gain = _as_float(pair_surface_gain[view_idx, angle_idx])
            repeat_pair = bool(env.visited_pairs[view_idx, angle_idx].item()) and not is_off
            zero_gain_photo = (not is_off) and hard_gain <= 1e-9 and surface_gain <= 1e-9

            score = (
                24.0 * hard_gain
                + 1.0 * surface_gain
                + 0.05 * view_future
                + 4.0 * centroid_bonus
                - 1.2 * (move_energy / scene_scale)
                - 0.8 * return_penalty
                - 3.0 * revisit_penalty
            )
            if repeat_pair:
                score -= 80.0
            if zero_gain_photo:
                score -= 40.0
            if is_off:
                score -= 1.0

            if score > best_score:
                best_score = score
                best_view = view_idx
                best_angle = angle_idx

    return env.view_points[best_view]["id"], env.angle_ids[best_angle]


def evaluate_single_map_run(map_path: str, seed: int, max_steps: int, *,
                            required_coverage: int = 3, device="auto"):
    required_coverage = _validate_coverage(required_coverage)
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    _set_eval_seed(seed)
    selected_device = _resolve_device(device)
    env = GpuUAVEnvironment(map_path, device=selected_device)
    env.reset()

    trajectory = []
    ep_reward = 0.0
    start_time = time.perf_counter()
    last_step = -1

    for step in range(max_steps):
        last_step = step
        action = greedy_one_step_action(env)
        _, reward, done, info = env.step(action)
        ep_reward += float(reward)

        curr_idx = int(env.current_view_idx.item())
        curr_coord = env.view_coords[curr_idx].detach().cpu().numpy()
        trajectory.append(
            {
                "step": step,
                "view_id": env.view_points[curr_idx]["id"],
                "requested_angle_id": action[1],
                "executed_valid": bool(info.get("valid", True)),
                "x": float(curr_coord[0]),
                "y": float(curr_coord[1]),
                "z": float(curr_coord[2]),
                "energy_cost": float(info.get("energy_cost", 0.0)),
                "hard_gain": float(info.get("hard_gain", 0.0)),
                "surface_gain": float(info.get("surface_gain", 0.0)),
                "dead_return": bool(info.get("dead_return", False)),
                "repeat_pair": bool(info.get("repeat_pair", False)),
                "zero_gain_photo": bool(info.get("zero_gain_photo", False)),
                "phase": "return" if env.phase == 1 else "cover",
                "mode": "direct_greedy",
            }
        )
        if done:
            break

    constraints_met = int((env.sample_coverage_counts >= required_coverage).sum().item())
    success = (
        constraints_met == env.N_samples
        and env.phase == 1
        and int(env.current_view_idx.item()) == env.start_view_idx
    )
    metrics = compute_J(env)
    metrics.update(
        {
            "algorithm_version": ALGORITHM_VERSION,
            "required_coverage": required_coverage,
            "environment_source": _environment_source(required_coverage),
            "success": bool(success),
            "failure_reason": None if success else (
                "invalid_action" if trajectory and not trajectory[-1]["executed_valid"]
                else "action_budget_exhausted" if last_step + 1 >= max_steps
                else "environment_terminated_before_success"
            ),
            "constraints_met": constraints_met,
            "total_constraints": env.N_samples,
            "final_sample_counts": env.sample_coverage_counts.detach().cpu().tolist(),
            "final_phase": int(env.phase),
            "returned_to_start": int(env.current_view_idx.item()) == env.start_view_idx,
            "steps": last_step + 1,
            "total_reward": float(ep_reward),
            "dead_return_count": int(env.dead_return_count),
            "repeat_pair_count": int(env.repeat_pair_count),
            "zero_gain_photo_count": int(env.zero_gain_photo_count),
            "N_views": env.N_views,
            "N_samples": env.N_samples,
            "elapsed_sec": time.perf_counter() - start_time,
        }
    )
    return metrics, trajectory


def _load_cached_run(path, identity):
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("identity") != identity:
        raise ValueError(f"Existing result has a different K, version, map or seed: {path}")
    metrics = payload.get("metrics", {})
    trajectory = payload.get("trajectory")
    k = identity["evaluation"]["required_coverage"]
    expected = {
        "algorithm_version": ALGORITHM_VERSION, "required_coverage": k,
        "environment_source": _environment_source(k), "run_idx": identity["run_idx"],
        "eval_seed": identity["eval_seed"], "map_relpath": identity["map"]["relative_path"],
    }
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Existing result metadata disagrees with its identity: {path}")
    counts = metrics.get("final_sample_counts")
    steps = metrics.get("steps")
    if (not isinstance(counts, list) or not counts or len(counts) != metrics.get("N_samples")
            or any(type(value) is not int or value < 0 for value in counts)
            or type(steps) is not int or not 0 <= steps <= identity["evaluation"]["max_steps"]
            or not isinstance(trajectory, list) or len(trajectory) != steps):
        raise ValueError(f"Existing result has incomplete coverage or trajectory: {path}")
    met = sum(value >= k for value in counts)
    succeeded = met == len(counts) and metrics.get("final_phase") == 1 and metrics.get("returned_to_start") is True
    if (type(metrics.get("success")) is not bool or metrics["success"] != succeeded
            or metrics.get("constraints_met") != met or metrics.get("total_constraints") != len(counts)
            or not math.isfinite(float(metrics.get("J", math.nan)))
            or (succeeded and metrics.get("failure_reason") is not None)
            or (not succeeded and not isinstance(metrics.get("failure_reason"), str))):
        raise ValueError(f"Existing result has inconsistent final metrics: {path}")
    return metrics


def run_greedy_evaluation(
    test_dir: str,
    output_dir: str,
    *,
    map_stem: str = None,
    num_runs: int = 3,
    max_steps: int = DEFAULT_EVAL_MAX_STEPS,
    eval_seed: int = 42,
    same_seed_each_run: bool = False,
    required_coverage: int = 3,
    device="auto",
    max_maps: int = None,
    resume_existing: bool = False,
):
    required_coverage = _validate_coverage(required_coverage)
    if type(num_runs) is not int or num_runs <= 0 or type(max_steps) is not int or max_steps <= 0:
        raise ValueError("num_runs and max_steps must be positive integers")
    if type(eval_seed) is not int or not 0 <= eval_seed <= 2**32 - num_runs:
        raise ValueError("All evaluation seeds must fit uint32")
    if max_maps is not None and (type(max_maps) is not int or max_maps <= 0):
        raise ValueError("max_maps must be a positive integer")
    selected_device = _resolve_device(device)
    test_root, output_root = Path(test_dir).resolve(), Path(output_dir).resolve()
    if output_root == test_root or test_root in output_root.parents:
        raise ValueError("Output must not be inside the test map directory")
    test_maps = discover_test_maps(str(test_root))
    if map_stem is not None:
        wanted = str(map_stem).removesuffix(".json")
        test_maps = {path: meta for path, meta in test_maps.items() if meta["stem"] == wanted}
    if max_maps is not None:
        test_maps = dict(list(test_maps.items())[:max_maps])
    if not test_maps:
        raise FileNotFoundError(f"No matching JSON maps found in {test_dir!r} for map={map_stem!r}")
    map_identities = {
        path: {"relative_path": Path(path).relative_to(test_root).as_posix(),
               "size_bytes": Path(path).stat().st_size, "mtime_ns": Path(path).stat().st_mtime_ns}
        for path in test_maps
    }
    config = {
        "schema_version": 1, "algorithm_version": ALGORITHM_VERSION,
        "baseline": "direct_greedy_no_ga_ppo_lgp", "required_coverage": required_coverage,
        "environment_source": _environment_source(required_coverage), "device": str(selected_device),
        "test_dir": str(test_root), "map": map_stem, "max_maps": max_maps,
        "num_runs": num_runs, "max_steps": max_steps, "eval_base_seed": eval_seed,
        "same_seed_each_run": bool(same_seed_each_run), "maps": list(map_identities.values()),
        "score_terms": {
            "hard_gain": 24.0, "surface_gain": 1.0, "view_future": 0.05,
            "centroid_bonus": 4.0, "move_energy_norm": -1.2, "return_dist_norm": -0.8,
            "revisit": -3.0, "repeat_pair": -80.0, "zero_gain_photo": -40.0, "off_angle": -1.0,
        },
    }
    with _output_lock(output_root):
        config_path = output_root / "eval_config.json"
        if config_path.exists():
            with config_path.open(encoding="utf-8") as handle:
                previous = json.load(handle)
            if previous != config:
                raise ValueError("Output has a different K/version/configuration; choose a separate output directory")
            if not resume_existing:
                raise ValueError("Output already exists; use --resume-existing 1 for the same evaluation")
        elif any(path.name != ".evaluation.lock" for path in output_root.iterdir()):
            raise ValueError("Nonempty output without matching versioned config cannot be overwritten")
        evaluation_identity = {key: value for key, value in config.items() if key != "maps"}
        jobs = []
        for map_path, map_meta in test_maps.items():
            map_identity = map_identities[map_path]
            relative = Path(map_identity["relative_path"])
            for run_idx in range(num_runs):
                run_seed = eval_seed if same_seed_each_run else eval_seed + run_idx
                path = output_root / "per_run" / relative.parent / f"{relative.stem}_run{run_idx:02d}.json"
                identity = {"evaluation": evaluation_identity, "map": map_identity,
                            "run_idx": run_idx, "eval_seed": run_seed}
                jobs.append((map_path, map_meta, run_idx, run_seed, path, identity))
        expected_paths = {job[4] for job in jobs}
        existing_paths = set((output_root / "per_run").rglob("*.json"))
        if existing_paths.difference(expected_paths):
            raise ValueError("Output contains results outside the requested map/run set")
        # Validate every stored run before replacing any summaries/configuration.
        cached = {path: _load_cached_run(path, identity)
                  for _, _, _, _, path, identity in jobs if path.exists()}
        output_root.mkdir(parents=True, exist_ok=True)
        _write_json(config_path, config)
        rows_by_path = dict(cached)
        summary_by_map = {}

        def write_progress():
            all_results = list(rows_by_path.values())
            grouped = {}
            for metrics in all_results:
                grouped.setdefault(metrics["map_relpath"], []).append(metrics)
            summary_by_map.clear()
            for relative, rows in grouped.items():
                summary = _build_map_summary(rows, rows[0]["category"])
                summary.update(required_coverage=required_coverage, algorithm_version=ALGORITHM_VERSION)
                summary_by_map[relative] = summary
            _write_json(output_root / "summary.json", {
                "baseline": config["baseline"], "algorithm_version": ALGORITHM_VERSION,
                "required_coverage": required_coverage, "test_dir": str(test_root),
                "num_runs": num_runs, "eval_base_seed": eval_seed,
                "same_seed_each_run": bool(same_seed_each_run), "per_map": summary_by_map,
                "completed_runs": len(all_results), "expected_runs": len(jobs),
            })
            write_summary_csv(str(output_root / "summary.csv"), summary_by_map)
            write_all_runs_csv(str(output_root / "all_runs.csv"), all_results)

        for job_number, (map_path, map_meta, run_idx, run_seed, path, identity) in enumerate(jobs, 1):
            relative = identity["map"]["relative_path"]
            stat = Path(map_path).stat()
            if (stat.st_size, stat.st_mtime_ns) != (identity["map"]["size_bytes"], identity["map"]["mtime_ns"]):
                raise ValueError(f"Map changed during evaluation: {map_path}")
            if path in cached:
                metrics = cached[path]
                label = "REUSED"
            else:
                print(f"[GREEDY] START K={required_coverage} map={relative} run={run_idx + 1}/{num_runs} seed={run_seed}", flush=True)
                metrics, trajectory = evaluate_single_map_run(
                    map_path, run_seed, max_steps, required_coverage=required_coverage, device=selected_device)
                metrics.update(map=map_meta["stem"], category=map_meta["category"], map_relpath=relative,
                               run_idx=run_idx, eval_seed=run_seed)
                _write_json(path, {"identity": identity, "map": map_path, "category": map_meta["category"],
                                  "run_idx": run_idx, "metrics": metrics, "trajectory": trajectory})
                rows_by_path[path] = metrics
                label = "DONE"
            write_progress()
            print(f"[GREEDY] {label} {job_number}/{len(jobs)} K={required_coverage} map={relative} "
                  f"seed={run_seed} success={metrics['success']} steps={metrics['steps']} "
                  f"photos={metrics['photo_count']} J={metrics['J']:.6f} reason={metrics['failure_reason']}", flush=True)
        all_results = list(rows_by_path.values())
        print(f"[GREEDY] EVALUATION_COMPLETE K={required_coverage} runs={len(all_results)}/{len(jobs)} "
              f"success={sum(row['success'] for row in all_results)}/{len(all_results)} output={output_root}", flush=True)
        return summary_by_map, all_results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Direct greedy UAV coverage baseline")
    parser.add_argument("--required-coverage", "--required_coverage", "--k", type=int, choices=(3,), default=3)
    parser.add_argument("--test-dir", "--test_dir", type=str, default=str(CODE_DIR.parent / "data" / "test"))
    parser.add_argument("--map", dest="map_stem", type=str, default=None)
    parser.add_argument("--num-runs", "--num_runs", type=int, default=3)
    parser.add_argument("--output-dir", "--output_dir", type=str, default=None)
    parser.add_argument("--max-steps", "--max_steps", type=int, default=DEFAULT_EVAL_MAX_STEPS)
    parser.add_argument("--eval-seed", "--eval_seed", type=int, default=42)
    parser.add_argument("--same-seed-each-run", "--same_seed_each_run", type=int, default=0, choices=[0, 1])
    parser.add_argument("--max-maps", "--max_maps", type=int, default=None)
    parser.add_argument("--resume-existing", "--resume_existing", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = parser.parse_args(argv)
    last_seed = args.eval_seed if args.same_seed_each_run else args.eval_seed + args.num_runs - 1
    output_dir = args.output_dir or str(
        CODE_DIR.parent / "results" / "Greedy_k3_v1"
        / f"cover{args.required_coverage}_seed{args.eval_seed}_to{last_seed}"
    )
    print(f"[GREEDY] algorithm={ALGORITHM_VERSION} K={args.required_coverage} output={output_dir}", flush=True)

    summary_by_map, all_results = run_greedy_evaluation(
        test_dir=args.test_dir,
        output_dir=output_dir,
        map_stem=args.map_stem,
        num_runs=args.num_runs,
        max_steps=args.max_steps,
        eval_seed=args.eval_seed,
        same_seed_each_run=bool(args.same_seed_each_run),
        required_coverage=args.required_coverage,
        device=args.device,
        max_maps=args.max_maps,
        resume_existing=bool(args.resume_existing),
    )

    total_success = sum(1 for row in all_results if row["success"])
    print(f"[GREEDY] total_success={total_success}/{len(all_results)}")
    for stem, summary in sorted(summary_by_map.items()):
        print(
            f"[GREEDY] {stem}: success={summary['success_count']}/{summary['num_runs']} "
            f"J={summary['all_runs_mean_J']:.3f} "
            f"energy={summary['all_runs_mean_energy']:.1f} "
            f"photos={summary['all_runs_mean_photos']:.1f} "
            f"steps={summary['all_runs_mean_steps']:.1f} "
            f"gap={summary['all_runs_mean_precision_gap']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
