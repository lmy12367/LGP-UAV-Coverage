"""Evaluate the newly trained fixed-rate LGP on the 26 shared building scenes."""

import argparse
import sys
from pathlib import Path

# Keep the local fixed-rate planner ahead of the shared package directory.
sys.path.append(str(Path(__file__).resolve().parents[1]))
import csv
import json
import os
import random
import time

import numpy as np
import torch

from gpu_uav_env import DEVICE, GpuUAVEnvironment
from mission import run_mission
from settings import K, CONFIG, EVAL_DIR, EVAL_SEEDS, PROTOCOL, TRAIN_DIR, datasets, load_checkpoint, set_global_seed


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



def evaluate(paths, train_dir, out, config=CONFIG, resume=False):
    state = load_checkpoint(train_dir, config)
    if (not state["is_formal_eval_candidate"]
            or state["last_completed_episode"] != config.max_episodes
            or state["lgp_generation"] * config.lgp_pop_size * config.lgp_evals_per_program != config.max_episodes):
        raise ValueError("Training has not completed all generations.")
    program = state["formal_best_lgp_program"].to(DEVICE)
    meta = dict(
        variant=PROTOCOL, required_coverage=K, training_seed=config.seed, eval_seeds=list(EVAL_SEEDS),
        maps=[f"{p.parent.name}/{p.stem}" for p in paths],
        effective_config=state["experiment_config"], program=program.tolist(),
        device=str(DEVICE), torch_version=str(torch.__version__),
        timing="decision_sec measures planner.plan only. phase_before separates coverage from return.",
    )
    meta = json.loads(json.dumps(meta))
    config_path = out / "eval_config.json"
    if out.exists() and any(out.iterdir()):
        if not resume or not config_path.is_file():
            raise FileExistsError(f"Existing evaluation in {out}. Use --resume with the matching checkpoint.")
        if json.loads(config_path.read_text(encoding="utf-8")) != meta:
            raise ValueError("Evaluation settings, program or scenes differ from the previous run.")
    else:
        out.mkdir(exist_ok=True, parents=True)
        _write_json(config_path, meta)
    per_run = out / "per_run"
    per_run.mkdir(exist_ok=True)
    rows, by_map = [], {}
    expected = len(paths) * len(EVAL_SEEDS)
    for path in paths:
        name, category = path.stem, path.parent.name
        results = []
        for idx, seed in enumerate(EVAL_SEEDS):
            dest = per_run / f"{name}_run{idx:02d}.json"
            old = _load_existing_per_run(dest, name, idx) if resume else None
            if old is not None:
                metrics = old["metrics"]
                if (old.get("variant") != PROTOCOL or metrics["eval_seed"] != seed
                        or metrics["steps"] != len(old["trajectory"])
                        or metrics["fixed_p_crossover"] != config.fixed_p_crossover
                        or metrics["fixed_p_mutation"] != config.fixed_p_mutation):
                    raise ValueError(f"Inconsistent saved evaluation: {dest}")
            else:
                _set_eval_seed(seed)
                env = GpuUAVEnvironment(str(path), device=DEVICE)
                start = time.perf_counter()
                metrics, trajectory = run_mission(env, program, config, "eval")
                metrics.update(required_coverage=K, map=name, category=category, run_idx=idx, eval_seed=seed,
                               elapsed_sec=time.perf_counter() - start)
                record = dict(variant=PROTOCOL, map=str(path), category=category, run_idx=idx,
                              metrics=metrics, trajectory=trajectory)
                temp = dest.with_suffix(".tmp")
                _write_json(temp, record)
                temp.replace(dest)
                print(f"[eval] {len(rows)+1}/{expected} {name} seed={seed} "
                      f"success={metrics['success']} J={metrics['J']:.4f} steps={metrics['steps']}")
            results.append(metrics)
            rows.append(metrics)
        by_map[name] = _build_map_summary(results, category)

    if len({(row["map"], row["eval_seed"]) for row in rows}) != expected:
        raise ValueError("Duplicate or missing scene/seed pairing.")
    write_summary_csv(out / "summary.csv", by_map)
    write_all_runs_csv(out / "all_runs.csv", rows)
    cover_steps = sum(row["cover_steps"] for row in rows)
    cover_times = sum(row["cover_decision_sec"] for row in rows)
    overall = dict(
        runs=len(rows), success_count=sum(row["success"] for row in rows),
        success_rate=100 * sum(row["success"] for row in rows) / len(rows),
        mean_J=float(np.mean([row["J"] for row in rows])),
        mean_photos=float(np.mean([row["photo_count"] for row in rows])),
        mean_actions=float(np.mean([row["steps"] for row in rows])),
        mean_cover_decision_sec=cover_times / cover_steps if cover_steps else None,
    )
    _write_json(out / "summary.json", dict(
        variant=PROTOCOL, summary_J_rule=SUMMARY_J_RULE, overall=overall, per_map=by_map))
    print(f"[eval] {overall}")
    return overall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    _, tests = datasets()
    evaluate(tests, TRAIN_DIR, EVAL_DIR, resume=args.resume)
