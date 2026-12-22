"""Evaluate frozen weights from completed Simple Linear training.

The evaluator does not load a policy or symbolic program.  A dry run validates
the checkpoint, scene file identities, and resumable results without creating
an environment or writing output files.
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


CHECKPOINT_NAME = "training_checkpoint.json"
TRAINING_PROTOCOL = "simple_linear_fixed_ga_k1_v1"
MODEL_TYPE = "simple_linear_k1"
REQUIRED_COVERAGE = 1
EVAL_PROTOCOL = "simple_linear_fixed_ga_eval_k1_v1"
SUMMARY_J_RULE = "J includes every run, including failures and budget-truncated runs."
NUMERIC_METRICS = (
    "J", "constraints_met", "total_constraints", "photo_count", "energy",
    "total_score", "steps", "dead_ret", "rep_photo", "zero_photo",
    "energy_ratio", "photo_ratio", "precision_gap", "episode_cost",
    "elapsed_seconds", "decision_seconds", "decision_count", "N_samples", "N_views",
)


def _load_module(name):
    code_dir = str(Path(__file__).resolve().parents[1])
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return importlib.import_module(f"simple_linear.{name}")


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _file_identity(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _training_stems(checkpoint):
    paths = checkpoint.get("train_maps")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        raise ValueError("Checkpoint must record its training scene paths.")
    # Checkpoints can be copied between Windows and Linux without reopening
    # their training files; only their recorded scene names define the groups.
    stems = [Path(path.replace("\\", "/")).stem for path in paths]
    if any(not stem for stem in stems) or len({s.casefold() for s in stems}) != len(stems):
        raise ValueError("Recorded training scene stems must be nonempty and unique.")
    return sorted(stems)


def discover_maps(directories):
    """Find scene JSON files and reject ambiguous per-run output names."""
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
            by_path[path] = {"stem": path.stem, "category": path.parent.name,
                             "identity": _file_identity(path)}
    if not by_path:
        raise ValueError("No JSON scene files were found in the test directories.")
    return [by_path[path] for path in sorted(by_path)]


def load_formal_checkpoint(run_dir, runtime, checkpoint_validator=None):
    """Validate a completed own-protocol checkpoint and its selected weights."""
    if runtime.PROTOCOL != TRAINING_PROTOCOL or runtime.MODEL_TYPE != MODEL_TYPE:
        raise ValueError("The evaluator requires the Simple Linear training runtime.")
    path = Path(run_dir).resolve() / CHECKPOINT_NAME
    file_identity = _file_identity(path)
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must be a dictionary.")
    if payload.get("protocol") != TRAINING_PROTOCOL or payload.get("model_type") != MODEL_TYPE:
        raise ValueError("Only Simple Linear checkpoints from this training protocol are supported.")
    if payload.get("training_complete") is not True or payload.get("phase") != "complete":
        raise ValueError("Formal evaluation requires a completed training checkpoint.")
    for key in ("no_lgp", "no_ppo", "no_ptrg", "fixed_ga"):
        if payload.get(key) is not True:
            raise ValueError(f"Simple Linear checkpoint must record {key}=true.")
    validator = checkpoint_validator or _load_module("train").validate_checkpoint
    config = validator(payload)
    weights = [float(value) for value in runtime.validate_weights(payload.get("formal_best_weights"))]
    if len(weights) != 10 or not all(math.isfinite(value) for value in weights):
        raise ValueError("Formal weights must be ten finite values.")
    best_cost = float(payload["formal_best_cost"])
    if not math.isfinite(best_cost):
        raise ValueError("formal_best_cost must be finite.")
    generation = _integer(payload.get("formal_best_generation"), "formal_best_generation", 1)
    stems = _training_stems(payload)
    identity = {
        **file_identity, "protocol": TRAINING_PROTOCOL, "model_type": MODEL_TYPE,
        "required_coverage": REQUIRED_COVERAGE,
        "config": _json_value(config.to_dict()), "formal_best_weights": weights,
        "formal_best_cost": best_cost, "formal_best_generation": generation,
        "completed_episodes": payload["completed_episodes"],
        "completed_generations": payload["completed_generations"],
        "audit_episodes": payload["audit_episodes"],
        "train_maps": payload["train_maps"], "train_map_stems": stems,
        "train_map_metadata": _json_value(payload["train_map_metadata"]),
        "feature_names": _json_value(payload["feature_names"]),
    }
    if _file_identity(path) != file_identity:
        raise ValueError("Checkpoint changed while being loaded; use a stable checkpoint.")
    return payload, config, identity


def _validate_metrics(record):
    if not isinstance(record, dict) or not isinstance(record.get("success"), bool):
        raise ValueError("Episode result must contain a boolean success value.")
    if type(record.get("required_coverage")) is not int or record["required_coverage"] != REQUIRED_COVERAGE:
        raise ValueError("Episode metrics must explicitly record required_coverage=1.")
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
    for name in ("decision_count", "steps", "constraints_met", "total_constraints"):
        if int(record[name]) != record[name]:
            raise ValueError(f"Episode metric must be an integer: {name}")
    if not 0 <= record["constraints_met"] <= record["total_constraints"]:
        raise ValueError("Episode coverage counts are inconsistent.")
    if record["success"] and record["constraints_met"] != record["total_constraints"]:
        raise ValueError("A successful mission must satisfy every coverage constraint.")


def _validate_trajectory(trajectory, record):
    if not isinstance(trajectory, list) or len(trajectory) != record["decision_count"]:
        raise ValueError("Trajectory must contain one entry per planning decision.")
    if any(not isinstance(item, dict) or item.get("step") != index
           for index, item in enumerate(trajectory)):
        raise ValueError("Trajectory entries must have consecutive zero-based step indices.")


def _record_labels(scene, run_idx, seed):
    return {
        "map": scene["stem"], "category": scene["category"],
        "run_idx": run_idx, "eval_seed": seed,
        "is_training_map": scene["is_training_map"],
        "is_unseen_map": not scene["is_training_map"],
        "evaluation_protocol": EVAL_PROTOCOL, "model_type": MODEL_TYPE,
        "no_lgp": True, "no_ppo": True, "no_ptrg": True, "fixed_ga": True,
        "required_coverage": REQUIRED_COVERAGE,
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
    _validate_trajectory(payload.get("trajectory"), record)
    return record


def _safe_output(run_dir, output_dir):
    run_dir = Path(run_dir).resolve()
    output = (Path(output_dir) if output_dir is not None else run_dir.parent / f"{run_dir.name}_evaluation").resolve()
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
                   resume_existing=False, dry_run=False, runtime=None, environment_factory=None,
                   checkpoint_validator=None):
    """Evaluate immutable weights; injected dependencies permit synthetic tests."""
    _integer(num_runs, "num_runs", 1)
    _integer(eval_seed, "eval_seed")
    if eval_seed + num_runs - 1 >= 2 ** 32:
        raise ValueError("All evaluation seeds must be in [0, 2**32).")
    runtime = runtime if runtime is not None else _load_module("runtime")
    checkpoint, config, identity = load_formal_checkpoint(run_dir, runtime, checkpoint_validator)
    scenes = discover_maps(test_dirs)
    train_stems = {stem.casefold() for stem in identity["train_map_stems"]}
    for scene in scenes:
        scene["is_training_map"] = scene["stem"].casefold() in train_stems
    output = _safe_output(run_dir, output_dir)
    for directory in test_dirs:
        test_root = Path(directory).resolve()
        if output == test_root or output in test_root.parents or test_root in output.parents:
            raise ValueError("Evaluation output must not overlap a test-data directory.")
    settings = {
        "evaluation_protocol": EVAL_PROTOCOL, "model_type": MODEL_TYPE,
        "no_lgp": True, "no_ppo": True, "no_ptrg": True, "fixed_ga": True,
        "required_coverage": REQUIRED_COVERAGE, "num_runs": num_runs, "eval_base_seed": eval_seed,
        "effective_config": identity["config"], "weights": identity["formal_best_weights"],
    }
    metadata = {**settings, "checkpoint": identity, "scenes": scenes}
    config_path = _output_path(output, "eval_config.json")
    if output.exists() and any(output.iterdir()):
        if not resume_existing:
            raise ValueError("Output directory is not empty; use --resume-existing for matching results.")
        if not config_path.is_file() or _read_json(config_path) != metadata:
            raise ValueError("Evaluation metadata does not match; use a new output directory.")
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
    per_run_dir = _output_path(output, "per_run")
    if per_run_dir.exists():
        expected_names = {task[4].name for task in tasks}
        extras = [path.name for path in per_run_dir.glob("*.json") if path.name not in expected_names]
        if extras:
            raise ValueError(f"Unexpected per-run files in evaluation output: {sorted(extras)}")
    plan = {
        **settings, "dry_run": dry_run, "checkpoint": identity["path"], "output_dir": str(output),
        "num_maps": len(scenes), "num_train_maps": sum(scene["is_training_map"] for scene in scenes),
        "num_unseen_maps": sum(not scene["is_training_map"] for scene in scenes),
        "planned_episodes": len(tasks), "eval_seeds": list(range(eval_seed, eval_seed + num_runs)),
        "resume_eligible_episodes": sum(task[-1] is not None for task in tasks),
        "unseen_definition": "Scene stems absent from the recorded training scenes; no stronger distributional claim.",
    }
    _check_input_files(identity, scenes)
    if dry_run:
        return plan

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
                # A fresh list protects the immutable evaluation identity from
                # an accidental in-place update inside a dependency.
                record, trajectory = runtime.run_episode(
                    environment, list(identity["formal_best_weights"]), config, capture_trajectory=True,
                )
            finally:
                del environment
            _validate_metrics(record)
            _validate_trajectory(trajectory, record)
            record = dict(record, **labels)
            _check_input_files(identity, [scene])
            runtime.atomic_json(_output_path(output, "per_run", path.name), {
                "metadata": task_metadata, "metrics": record, "trajectory": trajectory,
            })
        else:
            record = existing
            skipped += 1
        records.append(record)
        print(f"[Simple Linear K1] {scene['stem']} run {labels['run_idx']:02d}: "
              f"success={record['success']} J={record['J']:.6f}")
    for scene in scenes:
        rows = [record for record in records if record["map"] == scene["stem"]]
        per_map[scene["stem"]] = {
            **summarize(rows), "map": scene["stem"], "category": scene["category"],
            "is_training_map": scene["is_training_map"],
        }
    summary = {
        **plan, "summary_J_rule": SUMMARY_J_RULE, "checkpoint_metadata": identity,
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
