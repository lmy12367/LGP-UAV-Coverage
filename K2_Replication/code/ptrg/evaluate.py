"""Evaluate a completed PTRG-only run using its formally selected PPO policy.

Dry runs inspect checkpoints, scene metadata, and resume compatibility only.
They never construct an environment or policy and never write output files.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time


CHECKPOINT_NAME = "training_checkpoint.pth"
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_target import K
TRAINING_PROTOCOL = f"ptrg_retrained_ppo_k{K}_v1"
MODEL_TYPE = "ptrg_retrained"
EVAL_PROTOCOL = f"ptrg_retrained_eval_k{K}_v1"
PPO_SOURCE = "trained_from_scratch"
SCORER_TYPE = "ptrg_only"
SUMMARY_J_RULE = "J includes every run, including failures and budget-truncated runs."
NUMERIC_METRICS = (
    "J", "constraints_met", "total_constraints", "photo_count", "energy",
    "total_score", "steps", "dead_ret", "rep_photo", "zero_photo",
    "energy_ratio", "photo_ratio", "precision_gap", "episode_cost",
    "elapsed_seconds", "decision_seconds", "decision_count", "N_samples", "N_views",
)


def _load_runtime():
    # A qualified import avoids accidentally loading the root evaluator/runtime.
    code_dir = str(Path(__file__).resolve().parents[1])
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return importlib.import_module("ptrg.runtime")


def _file_identity(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def discover_maps(directories):
    """Discover scene JSONs and reject ambiguous stems used as result names."""
    by_path, by_stem = {}, {}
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


def load_formal_checkpoint(run_dir, runtime):
    """Load only the formal-best policy from the completed retraining protocol."""
    if runtime.PROTOCOL != TRAINING_PROTOCOL or runtime.MODEL_TYPE != MODEL_TYPE:
        raise ValueError("The evaluator requires the PTRG-only retraining runtime.")
    path = Path(run_dir).resolve() / CHECKPOINT_NAME
    file_identity = _file_identity(path)
    payload = runtime.load_torch(path)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must be a dictionary.")
    expected_tags = {
        "protocol": TRAINING_PROTOCOL, "model_type": MODEL_TYPE,
        "scorer_type": SCORER_TYPE, "ppo_source": PPO_SOURCE,
    }
    for key, expected in expected_tags.items():
        if payload.get(key) != expected:
            raise ValueError(f"Unsupported checkpoint {key}; expected {expected!r}.")
    zero = payload.get("lgp_score_constant")
    if isinstance(zero, bool) or not isinstance(zero, (int, float)) or zero != 0:
        raise ValueError("PTRG-only evaluation requires lgp_score_constant=0.0.")
    if payload.get("training_complete") is not True or payload.get("phase") != "complete":
        raise ValueError("Formal evaluation requires a completed training checkpoint.")
    policy = payload.get("formal_best_policy_state")
    if not isinstance(policy, dict) or not policy:
        raise ValueError("Missing formal_best_policy_state; the latest policy is not a substitute.")
    if payload.get("formal_best_weights") is not None or payload.get("lgp_program") is not None:
        raise ValueError("PTRG-only evaluation cannot load linear weights or an LGP program.")
    config = runtime.PTRGConfig.from_dict(payload["config"])
    max_episodes = _integer(config.max_episodes, "config.max_episodes", 1)
    audit_interval = _integer(config.audit_interval, "config.audit_interval", 1)
    if max_episodes % audit_interval:
        raise ValueError("max_episodes must be divisible by audit_interval.")
    completed = _integer(payload.get("completed_episodes"), "completed_episodes")
    audits = _integer(payload.get("completed_audits"), "completed_audits")
    if completed != max_episodes or audits != max_episodes // audit_interval:
        raise ValueError("Completed counters do not match the configured training and audit budgets.")
    for field, count in (("history", completed), ("audit_history", audits)):
        if not isinstance(payload.get(field), list) or len(payload[field]) != count:
            raise ValueError(f"{field} length does not match the completed counter.")
    best_episode = _integer(payload.get("formal_best_episode"), "formal_best_episode", 1)
    if best_episode > completed or best_episode % audit_interval:
        raise ValueError("formal_best_episode is not a completed formal-audit checkpoint.")
    best_cost = float(payload["formal_best_cost"])
    if not math.isfinite(best_cost):
        raise ValueError("formal_best_cost must be finite.")
    stems = payload.get("train_map_stems")
    if not isinstance(stems, list) or not stems or not all(isinstance(s, str) and s for s in stems):
        raise ValueError("Checkpoint must record its training scene stems.")
    if len({stem.casefold() for stem in stems}) != len(stems):
        raise ValueError("Training scene stems are not unique.")
    training_maps = payload.get("train_map_metadata")
    if not isinstance(training_maps, dict) or set(training_maps) != set(stems):
        raise ValueError("Training-map metadata must correspond to every recorded training stem.")
    for stem, item in training_maps.items():
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"]:
            raise ValueError(f"Missing training-map path for {stem}.")
        for key in ("size_bytes", "mtime_ns", "n_samples", "n_views"):
            _integer(item.get(key), f"train_map_metadata[{stem!r}].{key}", 1)
    identity = {
        **file_identity, **expected_tags, "lgp_score_constant": 0.0,
        "config": _json_value(config.to_dict()),
        "formal_best_cost": best_cost, "formal_best_episode": best_episode,
        "completed_episodes": completed, "completed_audits": audits,
        "train_map_stems": sorted(stems),
        "train_map_metadata": _json_value(training_maps),
    }
    if _file_identity(path) != file_identity:
        raise ValueError("Checkpoint changed while it was being loaded; use a stable checkpoint.")
    return payload, config, identity


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _validate_metrics(record):
    if not isinstance(record, dict) or not isinstance(record.get("success"), bool):
        raise ValueError("Episode result must contain a boolean success value.")
    for name in NUMERIC_METRICS:
        try:
            valid = name in record and not isinstance(record[name], bool) and math.isfinite(float(record[name]))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"Episode result has missing or non-finite metric: {name}")
    for name in ("elapsed_seconds", "decision_seconds", "decision_count", "steps"):
        if record[name] < 0:
            raise ValueError(f"Episode metric must be nonnegative: {name}")


def _record_labels(scene, run_idx, seed):
    return {
        "map": scene["stem"], "category": scene["category"],
        "run_idx": run_idx, "eval_seed": seed,
        "is_training_map": scene["is_training_map"],
        "is_unseen_map": not scene["is_training_map"],
        "evaluation_protocol": EVAL_PROTOCOL, "model_type": MODEL_TYPE,
        "ppo_source": PPO_SOURCE, "scorer_type": SCORER_TYPE,
        "lgp_score_constant": 0.0, "required_coverage": K,
    }


def _load_existing(path, expected_metadata, expected_labels):
    if not path.exists():
        return None
    payload = _read_json(path)
    if not isinstance(payload, dict) or payload.get("metadata") != expected_metadata:
        raise ValueError(f"Existing result belongs to different checkpoint/map/parameters: {path}")
    record = payload.get("metrics")
    _validate_metrics(record)
    if any(record.get(key) != value for key, value in expected_labels.items()):
        raise ValueError(f"Existing result metrics do not match their metadata: {path}")
    if not isinstance(payload.get("trajectory"), list):
        raise ValueError(f"Existing result has no complete trajectory list: {path}")
    return record


def _safe_output(run_dir, output_dir):
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else run_dir.parent / f"{run_dir.name}_evaluation"
    output = output.resolve()
    if output == run_dir or run_dir in output.parents or output in run_dir.parents:
        raise ValueError("Evaluation output must be separate from the training directory and its ancestors.")
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path is not a directory: {output}")
    return output


def _output_path(output, *parts):
    path = output.joinpath(*parts)
    resolved = path.resolve()
    if resolved != output and output not in resolved.parents:
        raise ValueError(f"Output path resolves outside the evaluation directory: {path}")
    return path


def _check_input_files(identity, scenes):
    expected = {key: identity[key] for key in ("path", "size", "mtime_ns")}
    if _file_identity(identity["path"]) != expected:
        raise ValueError("Training checkpoint changed after evaluation was configured.")
    for scene in scenes:
        if _file_identity(scene["identity"]["path"]) != scene["identity"]:
            raise ValueError(f"Scene changed after discovery: {scene['identity']['path']}")


def summarize(records):
    successful = [record for record in records if record["success"]]
    output = {
        "num_maps": len({record["map"] for record in records}),
        "num_runs": len(records), "success_count": len(successful),
        "fail_count": len(records) - len(successful),
        "success_rate": 100.0 * len(successful) / len(records) if records else None,
        "j_definition": SUMMARY_J_RULE,
        "best_success_J": min((float(record["J"]) for record in successful), default=None),
    }
    for prefix, group in (("all_runs", records), ("success_only", successful)):
        for field in ("J", "energy", "photo_count", "steps", "precision_gap", "episode_cost", "elapsed_seconds"):
            values = [float(record[field]) for record in group]
            output[f"{prefix}_mean_{field}"] = statistics.fmean(values) if values else None
        values = [float(record["J"]) for record in group]
        output[f"{prefix}_std_J"] = statistics.pstdev(values) if values else None
    count = sum(record["decision_count"] for record in records)
    seconds = sum(record["decision_seconds"] for record in records)
    output.update(decision_count=count, decision_seconds=seconds,
                  mean_decision_seconds=seconds / count if count else None)
    for field in ("dead_ret", "rep_photo", "zero_photo"):
        output[f"mean_{field}"] = statistics.fmean(float(record[field]) for record in records) if records else None
    return output


def _write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def run_evaluation(run_dir, test_dirs, output_dir=None, *, num_runs=3, eval_seed=42,
                   resume_existing=False, dry_run=False, runtime=None, environment_factory=None):
    """Evaluate frozen policies; dependencies can be injected for CPU-only tests."""
    _integer(num_runs, "num_runs", 1)
    _integer(eval_seed, "eval_seed")
    if eval_seed + num_runs - 1 >= 2 ** 32:
        raise ValueError("All evaluation seeds must be in [0, 2**32).")
    runtime = runtime if runtime is not None else _load_runtime()
    checkpoint, config, identity = load_formal_checkpoint(run_dir, runtime)
    scenes = discover_maps(test_dirs)
    train_stems = {stem.casefold() for stem in checkpoint["train_map_stems"]}
    for scene in scenes:
        scene["is_training_map"] = scene["stem"].casefold() in train_stems
    output = _safe_output(run_dir, output_dir)
    settings = {
        "evaluation_protocol": EVAL_PROTOCOL, "model_type": MODEL_TYPE,
        "ppo_source": PPO_SOURCE, "scorer_type": SCORER_TYPE,
        "lgp_score_constant": 0.0, "required_coverage": K,
        "num_runs": num_runs, "eval_base_seed": eval_seed,
        "effective_config": identity["config"],
    }
    metadata = {**settings, "checkpoint": identity, "scenes": scenes}
    config_path = _output_path(output, "eval_config.json")
    if output.exists() and any(output.iterdir()):
        if not resume_existing:
            raise ValueError("Output directory is not empty; use --resume-existing for matching results.")
        if not config_path.is_file() or _read_json(config_path) != metadata:
            raise ValueError("Evaluation metadata does not match; use a new output directory.")
    per_run_dir = _output_path(output, "per_run")
    tasks = []
    for scene in scenes:
        for run_idx in range(num_runs):
            seed = eval_seed + run_idx
            labels = _record_labels(scene, run_idx, seed)
            task_metadata = {**settings, "checkpoint": identity, "scene": scene,
                             "run_idx": run_idx, "eval_seed": seed}
            path = _output_path(output, "per_run", f"{scene['stem']}_run{run_idx:02d}.json")
            existing = _load_existing(path, task_metadata, labels) if resume_existing else None
            tasks.append((scene, seed, labels, task_metadata, path, existing))
    plan = {
        **settings, "dry_run": dry_run,
        "checkpoint": identity["path"], "output_dir": str(output),
        "num_maps": len(scenes),
        "num_train_maps": sum(scene["is_training_map"] for scene in scenes),
        "num_unseen_maps": sum(not scene["is_training_map"] for scene in scenes),
        "planned_episodes": len(tasks),
        "eval_seeds": list(range(eval_seed, eval_seed + num_runs)),
        "resume_eligible_episodes": sum(task[-1] is not None for task in tasks),
        "unseen_definition": "Scene stems absent from the recorded training scenes; no stronger distributional claim.",
    }
    _check_input_files(identity, scenes)
    if dry_run:
        return plan

    agent = None
    if any(task[-1] is None for task in tasks):
        agent = runtime.make_agent()
        for policy in (agent.policy, agent.policy_old):
            policy.load_state_dict(checkpoint["formal_best_policy_state"])
            policy.eval()
            for parameter in policy.parameters():
                parameter.requires_grad_(False)
    make_environment = environment_factory or (
        lambda path: runtime.GpuUAVEnvironment(str(path), device=runtime.DEVICE)
    )
    output.mkdir(parents=True, exist_ok=True)
    per_run_dir.mkdir(exist_ok=True)
    runtime.atomic_json(config_path, metadata)
    records, per_map = [], {}
    skipped = 0
    started = time.perf_counter()
    for scene, seed, labels, task_metadata, path, existing in tasks:
        _check_input_files(identity, [scene])
        if existing is None:
            runtime.set_eval_seed(seed)
            environment = make_environment(scene["identity"]["path"])
            try:
                record, trajectory = runtime.run_episode(
                    environment, agent, config, training=False, capture_trajectory=True,
                )
            finally:
                del environment
            _validate_metrics(record)
            if not isinstance(trajectory, list):
                raise ValueError("Episode runner must return a trajectory list.")
            record = dict(record, **labels)
            _check_input_files(identity, [scene])
            runtime.atomic_json(_output_path(output, "per_run", path.name), {
                "metadata": task_metadata, "metrics": record, "trajectory": trajectory,
            })
        else:
            record = existing
            skipped += 1
        records.append(record)
        print(f"[PTRG-only] {scene['stem']} run {labels['run_idx']:02d}: "
              f"success={record['success']} J={record['J']:.6f}")
    for scene in scenes:
        rows = [record for record in records if record["map"] == scene["stem"]]
        per_map[scene["stem"]] = {
            **summarize(rows), "map": scene["stem"], "category": scene["category"],
            "is_training_map": scene["is_training_map"],
        }
    summary = {
        **plan, "summary_J_rule": SUMMARY_J_RULE,
        "checkpoint_metadata": identity,
        "overall": summarize(records),
        "training_scenes": summarize([r for r in records if r["is_training_map"]]),
        "unseen_scenes": summarize([r for r in records if not r["is_training_map"]]),
        "per_map": per_map, "skipped_existing": skipped,
        "newly_evaluated": len(records) - skipped,
        "current_invocation_seconds": time.perf_counter() - started,
    }
    _check_input_files(identity, scenes)
    runtime.atomic_json(_output_path(output, "summary.json"), summary)
    _write_csv(_output_path(output, "all_runs.csv"), records)
    _write_csv(_output_path(output, "summary.csv"), list(per_map.values()))
    _write_csv(_output_path(output, "groups.csv"), [dict(group=name, **summary[name])
               for name in ("overall", "training_scenes", "unseen_scenes")])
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
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
