"""Evaluate a frozen O-GSGP8 rule with the K3 protocol."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
import torch

from .config import (
    ACTION_SET_SEMANTICS,
    ARTIFACT_TAG,
    METHOD_NAME,
    PROTOCOL_VERSION,
    ProblemConfig,
    SUPPORTED_COVERAGES,
    method_name,
    protocol_version,
)
from .ogsgp import load_ogsgp_checkpoint
from .problem import CoveragePriorityProblem


CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
FORMAL_TEST_MAP_COUNT = 80
J_DEFINITION = (
    "J is always computed from the final environment state of every run, "
    "including failed and max-step-truncated runs."
)
DIAGNOSTIC_SUMMARIES = {
    "mean_max_no_progress_steps": "max_no_progress_steps",
    "mean_trailing_no_progress_steps": "trailing_no_progress_steps",
    "mean_no_progress_cycles": "no_progress_cycle_count",
    "mean_coverage_off_moves": "coverage_off_move_count",
    "mean_no_progress_moves": "no_progress_move_count",
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def discover_test_maps(
    test_dir: Path, map_names: set[str] | None = None
) -> list[tuple[str, Path]]:
    maps = []
    for path in test_dir.rglob("*.json"):
        if map_names and path.name not in map_names:
            continue
        category = path.parent.name if path.parent != test_dir else "root"
        maps.append((category, path.resolve()))
    maps.sort(key=lambda item: (item[0].lower(), item[1].name.lower()))
    if not maps:
        raise FileNotFoundError(f"no test maps found in {test_dir}")
    return maps


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean_or_none(rows: list[dict], key: str) -> float | None:
    return fmean(float(row[key]) for row in rows) if rows else None


def _std_or_zero(rows: list[dict], key: str) -> float:
    return pstdev(float(row[key]) for row in rows) if len(rows) > 1 else 0.0


def _diagnostic_means(rows: list[dict]) -> dict:
    # Missing legacy diagnostics are unavailable, not zero stagnation.
    return {
        name: (
            fmean(float(row[key]) for row in rows)
            if rows and all(row.get(key) is not None for row in rows)
            else None
        )
        for name, key in DIAGNOSTIC_SUMMARIES.items()
    }


def validate_output_directory(output_dir: Path, config: dict) -> None:
    """Never replace results belonging to a different protocol or run."""
    config_path = output_dir / "eval_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise RuntimeError(
                "existing evaluation configuration differs; use a new output "
                "directory (older results are never overwritten)"
            )
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            "nonempty evaluation directory has no configuration; use a new "
            "output directory to preserve existing files"
        )


def summarize(
    rows: list[dict],
    *,
    method: str = METHOD_NAME,
    protocol: str = PROTOCOL_VERSION,
) -> tuple[dict[str, dict], dict]:
    if not rows:
        raise ValueError("cannot summarize an empty evaluation")
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["category"]), str(row["map"]))].append(row)

    per_map: dict[str, dict] = {}
    for (category, map_name), group in sorted(grouped.items()):
        successes = [row for row in group if row["success"]]
        summary = {
            "map": map_name,
            "category": category,
            "N_samples": int(group[0]["N_samples"]),
            "N_views": int(group[0]["N_views"]),
            "num_runs": len(group),
            "success_count": len(successes),
            "fail_count": len(group) - len(successes),
            "success_rate": 100.0 * len(successes) / len(group),
            "j_definition": J_DEFINITION,
            "best_success_J": (
                min(float(row["J"]) for row in successes) if successes else None
            ),
            "all_runs_mean_J": _mean_or_none(group, "J"),
            "success_only_mean_J": _mean_or_none(successes, "J"),
            "all_runs_std_J": _std_or_zero(group, "J"),
            "success_only_std_J": _std_or_zero(successes, "J"),
            "all_runs_mean_energy": _mean_or_none(group, "total_energy"),
            "success_only_mean_energy": _mean_or_none(successes, "total_energy"),
            "all_runs_mean_photos": _mean_or_none(group, "photo_count"),
            "success_only_mean_photos": _mean_or_none(successes, "photo_count"),
            "all_runs_mean_steps": _mean_or_none(group, "steps"),
            "success_only_mean_steps": _mean_or_none(successes, "steps"),
            "all_runs_mean_precision_gap": _mean_or_none(group, "precision_gap"),
            "success_only_mean_precision_gap": _mean_or_none(
                successes, "precision_gap"
            ),
            "mean_dead_ret": _mean_or_none(group, "dead_return_count"),
            "mean_repeat": _mean_or_none(group, "repeat_pair_count"),
            "mean_zero": _mean_or_none(group, "zero_gain_photo_count"),
            "tsp_baseline": float(group[0]["tsp_baseline"]),
            **_diagnostic_means(group),
        }
        key = map_name if map_name not in per_map else f"{category}/{map_name}"
        per_map[key] = summary

    summaries = list(per_map.values())
    overall = {
        "method": method,
        "protocol": protocol,
        "num_maps": len(per_map),
        "num_runs": len(rows),
        "mean_of_map_mean_J": fmean(
            float(summary["all_runs_mean_J"]) for summary in summaries
        ),
        "mean_of_map_success_rate": fmean(
            float(summary["success_rate"]) for summary in summaries
        ),
        "mean_of_map_mean_energy": fmean(
            float(summary["all_runs_mean_energy"]) for summary in summaries
        ),
        "mean_of_map_mean_photos": fmean(
            float(summary["all_runs_mean_photos"]) for summary in summaries
        ),
        **_diagnostic_means(rows),
    }
    return per_map, overall


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a frozen K3 rule.")
    parser.add_argument(
        "--coverage", type=int, choices=SUPPORTED_COVERAGES, default=3
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, default=PROJECT_ROOT / "data" / "test")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory; default is coverage- and seed-specific.",
    )
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--map-name",
        action="append",
        default=[],
        help="Optional map filename filter; mainly useful for labelled smoke tests.",
    )
    parser.add_argument(
        "--allow-nonformal-checkpoint",
        action="store_true",
        help="Debug only: evaluate a checkpoint created with non-paper settings.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    coverage = int(args.coverage)
    current_method = method_name(coverage)
    current_protocol = protocol_version(coverage)
    if args.num_runs < 1:
        raise ValueError("num-runs must be positive")
    checkpoint_path = args.checkpoint.resolve()
    tree, checkpoint_payload = load_ogsgp_checkpoint(
        checkpoint_path, required_coverage=coverage
    )
    if (
        checkpoint_payload.get("kind") != "formal_ogsgp8_rule"
        and not args.allow_nonformal_checkpoint
    ):
        raise ValueError(
            "checkpoint was produced with debug/non-paper settings; pass "
            "--allow-nonformal-checkpoint only for a labelled smoke test"
        )
    test_dir = args.test_dir.resolve()
    test_maps = discover_test_maps(
        test_dir, set(args.map_name) if args.map_name else None
    )
    default_output_name = (
        f"eval_k{coverage}_seed{args.eval_seed}_to_"
        f"{args.eval_seed + args.num_runs - 1}_{ARTIFACT_TAG}"
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else PROJECT_ROOT
        / "results"
        / "sota"
        / "OrderAwareGP"
        / default_output_name
    ).resolve()
    per_run_dir = output_dir / "per_run"
    formal_evaluation = (
        checkpoint_payload.get("kind") == "formal_ogsgp8_rule"
        and int(checkpoint_payload.get("required_coverage", 3)) == coverage
        and test_dir == (PROJECT_ROOT / "data" / "test").resolve()
        and len(test_maps) == FORMAL_TEST_MAP_COUNT
        and not args.map_name
        and args.num_runs == 3
        and args.eval_seed == 42
        and args.max_steps == 600
    )
    run_kind = "formal" if formal_evaluation else ("building_subset" if len(test_maps) == 26 else "debug_or_nonpaper")
    eval_config = {
        "method": current_method,
        "protocol": current_protocol,
        "required_coverage": coverage,
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "run_kind": run_kind,
        "checkpoint": str(checkpoint_path),
        "checkpoint_kind": checkpoint_payload.get("kind"),
        "checkpoint_training_seed": checkpoint_payload.get("seed"),
        "test_dir": str(test_dir),
        "num_runs": int(args.num_runs),
        "eval_seed": int(args.eval_seed),
        "same_seed_each_run": False,
        "max_steps": int(args.max_steps),
        "map_names": list(args.map_name),
    }
    eval_config_path = output_dir / "eval_config.json"
    validate_output_directory(output_dir, eval_config)
    per_run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(eval_config_path, eval_config)

    rows: list[dict] = []
    resumed_runs = 0
    evaluated_runs = 0

    for category, map_path in test_maps:
        for run_index in range(args.num_runs):
            seed = args.eval_seed + run_index
            output_path = per_run_dir / f"{category}__{map_path.stem}__seed{seed}.json"
            if args.resume and output_path.exists():
                payload = json.loads(output_path.read_text(encoding="utf-8"))
                metrics = payload.get("metrics")
                if (
                    isinstance(metrics, dict)
                    and metrics.get("protocol") == current_protocol
                    and metrics.get("required_coverage") == coverage
                    and metrics.get("action_set_semantics") == ACTION_SET_SEMANTICS
                    and all(key in metrics for key in DIAGNOSTIC_SUMMARIES.values())
                    and metrics.get("category") == category
                    and metrics.get("map") == map_path.stem
                    and int(metrics.get("run_idx", -1)) == run_index
                    and int(metrics.get("eval_seed", -1)) == seed
                    and Path(str(metrics.get("checkpoint", ""))).resolve()
                    == checkpoint_path
                ):
                    rows.append(metrics)
                    resumed_runs += 1
                    continue
                raise RuntimeError(
                    f"saved run does not match the current evaluation: {output_path}; "
                    "use a new output directory"
                )

            _set_seed(seed)
            started = time.perf_counter()
            problem = CoveragePriorityProblem(
                map_path,
                ProblemConfig(
                    required_coverage=coverage, max_steps=args.max_steps
                ),
            )
            result = problem.run(tree, seed=seed, record_trajectory=True)
            elapsed_seconds = time.perf_counter() - started
            metrics = dict(result.metrics)
            metrics.update(
                {
                    "category": category,
                    "run_idx": run_index,
                    "eval_seed": seed,
                    "elapsed_sec": elapsed_seconds,
                    "baseline_name": current_method,
                    "protocol": current_protocol,
                    "run_kind": run_kind,
                    "checkpoint": str(checkpoint_path),
                }
            )
            rows.append(metrics)
            evaluated_runs += 1
            _write_json(
                output_path,
                {
                    "map_path": str(map_path),
                    "category": category,
                    "run_idx": run_index,
                    "metrics": metrics,
                    "trajectory": list(result.trajectory),
                    "checkpoint_training_seed": checkpoint_payload.get("seed"),
                },
            )
            print(
                f"[EVAL] {category}/{map_path.name} seed={seed} "
                f"success={metrics['success']} J={metrics['J']:.6f} "
                f"max_no_progress={metrics['max_no_progress_steps']} "
                f"cycles={metrics['no_progress_cycle_count']}",
                flush=True,
            )

    per_map, overall = summarize(
        rows, method=current_method, protocol=current_protocol
    )
    overall.update(
        {
            "run_kind": run_kind,
            "checkpoint": str(checkpoint_path),
            "resumed_runs": resumed_runs,
            "evaluated_runs": evaluated_runs,
        }
    )
    _write_csv(output_dir / "all_runs.csv", rows)
    _write_csv(output_dir / "summary.csv", list(per_map.values()))
    _write_json(output_dir / "summary.json", per_map)
    _write_json(output_dir / "overall.json", overall)
    print(
        f"[EVAL] maps={overall['num_maps']} runs={overall['num_runs']} "
        f"success={overall['mean_of_map_success_rate']:.2f}% "
        f"J={overall['mean_of_map_mean_J']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
