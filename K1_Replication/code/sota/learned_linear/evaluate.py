"""Evaluate the paired formal-best linear scorer and PPO checkpoint.

Importing this module or using --dry-run never constructs an environment.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path


CHECKPOINT_NAME = "training_checkpoint.pth"
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coverage_target import K
EVAL_PROTOCOL = f"learned_linear_evaluation_k{K}_v1"
SUMMARY_J_RULE = "J includes every run, including failures and budget-truncated runs."
NUMERIC_METRICS = (
    "J", "constraints_met", "total_constraints", "photo_count", "energy",
    "total_score", "steps", "dead_ret", "rep_photo", "zero_photo",
    "energy_ratio", "photo_ratio", "precision_gap", "episode_cost",
    "elapsed_seconds", "decision_seconds", "decision_count", "N_samples", "N_views",
)


def _load_runtime():
    if __package__:
        return importlib.import_module(".runtime", __package__)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return importlib.import_module("runtime")


def _file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def discover_maps(directories):
    """Find scene JSON files; reject stems that would overwrite per-run results."""
    by_path = {}
    by_stem = {}
    for directory in directories:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise ValueError(f"Test directory does not exist: {root}")
        for path in sorted(root.rglob("*.json")):
            path = path.resolve()
            if path in by_path:
                continue
            key = path.stem.casefold()
            if key in by_stem:
                raise ValueError(f"Duplicate scene stem {path.stem!r}: {by_stem[key]} and {path}")
            by_stem[key] = path
            by_path[path] = {
                "stem": path.stem,
                "category": path.parent.name,
                "identity": _file_identity(path),
            }
    if not by_path:
        raise ValueError("No JSON scene files were found in the test directories.")
    return [by_path[path] for path in sorted(by_path)]


def _weights_as_list(weights):
    if hasattr(weights, "detach"):
        weights = weights.detach().cpu().tolist()
    elif hasattr(weights, "tolist"):
        weights = weights.tolist()
    if not isinstance(weights, (list, tuple)) or len(weights) != 10:
        raise ValueError("formal_best_weights must contain exactly 10 scalar weights.")
    try:
        result = [float(value) for value in weights]
    except (TypeError, ValueError) as exc:
        raise ValueError("formal_best_weights must contain 10 scalar weights.") from exc
    if not all(math.isfinite(value) for value in result):
        raise ValueError("formal_best_weights contains non-finite values.")
    return result


def load_formal_checkpoint(run_dir, runtime):
    path = Path(run_dir).resolve() / CHECKPOINT_NAME
    identity = _file_identity(path)
    payload = runtime.load_torch(path)
    if not isinstance(payload, dict) or payload.get("protocol") != runtime.PROTOCOL:
        raise ValueError("Checkpoint is not a supported Learned Linear training checkpoint.")
    if payload.get("training_complete") is not True:
        raise ValueError("Formal evaluation requires a completed training checkpoint.")
    policy = payload.get("formal_best_policy_state")
    if not isinstance(policy, dict) or not policy:
        raise ValueError("Missing paired formal_best_policy_state; latest policy is not a substitute.")
    weights = _weights_as_list(payload.get("formal_best_weights"))
    cost = float(payload["formal_best_cost"])
    if not math.isfinite(cost):
        raise ValueError("formal_best_cost must be finite.")
    config = runtime.BaselineConfig.from_dict(payload["config"])
    stems = payload.get("train_map_stems")
    if not isinstance(stems, list) or not stems or not all(isinstance(s, str) and s for s in stems):
        raise ValueError("Checkpoint must record its training scene stems.")
    if len({stem.casefold() for stem in stems}) != len(stems):
        raise ValueError("Training scene stems are not unique.")
    identity.update({
        "protocol": payload["protocol"],
        "config": json.loads(json.dumps(config.to_dict())),
        "formal_best_weights": weights,
        "formal_best_cost": cost,
        "completed_episodes": int(payload["completed_episodes"]),
        "completed_generations": int(payload["completed_generations"]),
        "train_map_stems": sorted(stems),
    })
    if _file_identity(path) != {key: identity[key] for key in ("path", "size", "mtime_ns")}:
        raise ValueError("Checkpoint changed while it was being loaded; retry with a stable checkpoint.")
    return payload, config, weights, identity


def _set_eval_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _make_environment(path):
    code_dir = Path(__file__).resolve().parents[2]
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from gpu_uav_env import DEVICE, GpuUAVEnvironment

    return GpuUAVEnvironment(str(path), device=DEVICE)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _validate_metrics(record):
    if not isinstance(record, dict) or not isinstance(record.get("success"), bool):
        raise ValueError("Episode result must contain a boolean success value.")
    for name in NUMERIC_METRICS:
        try:
            valid = name in record and math.isfinite(float(record[name]))
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"Episode result has missing or non-finite metric: {name}")


def _load_existing(path, expected_metadata):
    if not path.exists():
        return None
    payload = _read_json(path)
    if payload.get("metadata") != expected_metadata:
        raise ValueError(f"Existing result belongs to different checkpoint/map/seeds: {path}")
    _validate_metrics(payload.get("metrics"))
    if not isinstance(payload.get("trajectory"), list):
        raise ValueError(f"Existing result has no complete trajectory list: {path}")
    return payload["metrics"]


def summarize(records):
    successful = [record for record in records if record["success"]]
    output = {
        "num_maps": len({record["map"] for record in records}),
        "num_runs": len(records),
        "success_count": len(successful),
        "fail_count": len(records) - len(successful),
        "success_rate": 100.0 * len(successful) / len(records) if records else None,
        "j_definition": SUMMARY_J_RULE,
        "best_success_J": min((record["J"] for record in successful), default=None),
    }
    for prefix, group in (("all_runs", records), ("success_only", successful)):
        for field in ("J", "energy", "photo_count", "steps", "precision_gap", "episode_cost", "elapsed_seconds"):
            values = [float(record[field]) for record in group]
            output[f"{prefix}_mean_{field}"] = statistics.fmean(values) if values else None
        j_values = [float(record["J"]) for record in group]
        output[f"{prefix}_std_J"] = statistics.pstdev(j_values) if j_values else None
    decision_count = sum(record["decision_count"] for record in records)
    output["decision_count"] = decision_count
    output["decision_seconds"] = sum(record["decision_seconds"] for record in records)
    output["mean_decision_seconds"] = output["decision_seconds"] / decision_count if decision_count else None
    for field in ("dead_ret", "rep_photo", "zero_photo"):
        output[f"mean_{field}"] = statistics.fmean(record[field] for record in records) if records else None
    return output


def _write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(run_dir, test_dirs, output_dir=None, *, num_runs=3, eval_seed=42,
                   resume_existing=False, dry_run=False):
    if num_runs <= 0 or eval_seed < 0 or eval_seed + num_runs - 1 >= 2 ** 32:
        raise ValueError("num_runs must be positive and all evaluation seeds must be in [0, 2**32).")
    runtime = _load_runtime()
    checkpoint, config, weights, identity = load_formal_checkpoint(run_dir, runtime)
    scenes = discover_maps(test_dirs)
    train_stems = {stem.casefold() for stem in checkpoint["train_map_stems"]}
    output = Path(output_dir or Path(run_dir) / "evaluation").resolve()
    metadata = {
        "evaluation_protocol": EVAL_PROTOCOL, "required_coverage": K,
        "checkpoint": identity,
        "num_runs": num_runs,
        "eval_base_seed": eval_seed,
        "scenes": scenes,
    }
    config_path = output / "eval_config.json"
    if output.exists() and any(output.iterdir()):
        if not resume_existing:
            raise ValueError("Output directory is not empty; use --resume-existing for matching results.")
        if not config_path.is_file() or _read_json(config_path) != metadata:
            raise ValueError("Evaluation metadata does not match; use a new output directory.")
    plan = {
        "dry_run": dry_run,
        "checkpoint": str(Path(run_dir).resolve() / CHECKPOINT_NAME),
        "output_dir": str(output),
        "num_maps": len(scenes),
        "num_train_maps": sum(scene["stem"].casefold() in train_stems for scene in scenes),
        "num_unseen_maps": sum(scene["stem"].casefold() not in train_stems for scene in scenes),
        "planned_episodes": len(scenes) * num_runs,
        "eval_seeds": list(range(eval_seed, eval_seed + num_runs)),
        "effective_config": config.to_dict(),
    }
    if dry_run:
        return plan

    agent = runtime.make_agent()
    agent.policy.load_state_dict(checkpoint["formal_best_policy_state"])
    agent.policy_old.load_state_dict(checkpoint["formal_best_policy_state"])
    agent.policy.eval()
    agent.policy_old.eval()
    output.mkdir(parents=True, exist_ok=True)
    per_run_dir = output / "per_run"
    per_run_dir.mkdir(exist_ok=True)
    runtime.atomic_json(config_path, metadata)
    records = []
    per_map = {}
    skipped = 0
    started = time.perf_counter()
    for scene in scenes:
        map_records = []
        for run_idx in range(num_runs):
            seed = eval_seed + run_idx
            per_metadata = {
                "evaluation_protocol": EVAL_PROTOCOL, "required_coverage": K,
                "checkpoint": identity,
                "scene": scene,
                "run_idx": run_idx,
                "eval_seed": seed,
            }
            path = per_run_dir / f"{scene['stem']}_run{run_idx:02d}.json"
            record = _load_existing(path, per_metadata) if resume_existing else None
            if record is None:
                if _file_identity(scene["identity"]["path"]) != scene["identity"]:
                    raise ValueError(f"Scene changed after discovery: {scene['identity']['path']}")
                _set_eval_seed(seed)
                environment = _make_environment(scene["identity"]["path"])
                record, trajectory = runtime.run_episode(
                    environment, agent, weights, config, training=False, capture_trajectory=True,
                )
                _validate_metrics(record)
                if not isinstance(trajectory, list):
                    raise ValueError("Episode runner must return a trajectory list.")
                record = dict(record, required_coverage=K, map=scene["stem"], category=scene["category"],
                              run_idx=run_idx, eval_seed=seed,
                              is_training_map=scene["stem"].casefold() in train_stems)
                runtime.atomic_json(path, {
                    "metadata": per_metadata,
                    "metrics": record,
                    "trajectory": trajectory,
                    "resource_usage": runtime.resource_usage(),
                })
                del environment
            else:
                expected = {"map": scene["stem"], "run_idx": run_idx, "eval_seed": seed,
                            "category": scene["category"],
                            "is_training_map": scene["stem"].casefold() in train_stems}
                if any(record.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Existing result metrics do not match their metadata: {path}")
                skipped += 1
            records.append(record)
            map_records.append(record)
            print(f"[Learned Linear] {scene['stem']} run {run_idx:02d}: success={record['success']} J={record['J']:.6f}")
        per_map[scene["stem"]] = dict(summarize(map_records), map=scene["stem"], category=scene["category"])
    summary = {
        **plan,
        "summary_J_rule": SUMMARY_J_RULE,
        "overall": summarize(records),
        "training_scenes": summarize([record for record in records if record["is_training_map"]]),
        "unseen_scenes": summarize([record for record in records if not record["is_training_map"]]),
        "per_map": per_map,
        "skipped_existing": skipped,
        "newly_evaluated": len(records) - skipped,
        "current_invocation_seconds": time.perf_counter() - started,
        "resource_usage": runtime.resource_usage(),
    }
    runtime.atomic_json(output / "summary.json", summary)
    _write_csv(output / "all_runs.csv", records)
    _write_csv(output / "summary.csv", list(per_map.values()))
    _write_csv(output / "groups.csv", [dict(group=name, **summary[name]) for name in ("overall", "training_scenes", "unseen_scenes")])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--test-dir", nargs="+", action="extend", required=True, dest="test_dirs")
    parser.add_argument("--output-dir")
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--resume-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run_evaluation(**vars(args))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
