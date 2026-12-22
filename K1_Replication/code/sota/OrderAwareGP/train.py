"""Train the paper's depth-limited O-GSGP8 on a fixed target dataset."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from .config import (
    ACTION_SET_SEMANTICS,
    ARTIFACT_TAG,
    OGSGPConfig,
    PAPER_OBSERVED_MIN_GENERATIONS,
    SUPPORTED_COVERAGES,
    formal_target_kind,
    method_name,
    protocol_version,
    validate_artifact_metadata,
)
from .ogsgp import evolve_ogsgp, save_ogsgp_checkpoint
from .semantics import DecisionDataset


CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train PPSN O-GSGP8 for K coverage.")
    parser.add_argument(
        "--coverage", type=int, choices=SUPPORTED_COVERAGES, default=1
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=None,
        help="Explicit fixed target NPZ; overrides the --coverage/--target-seed path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory; default is coverage- and seed-specific.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Student GP evolution seed only."
    )
    parser.add_argument(
        "--target-seed",
        type=int,
        default=42,
        help="Seed selecting the default fixed target corpus, shared across student seeds.",
    )
    parser.add_argument("--population-size", type=int, default=1024)
    parser.add_argument("--time-budget-seconds", type=float, default=1200.0)
    parser.add_argument("--decision-points", type=int, default=3500)
    parser.add_argument(
        "--minimum-generations",
        type=int,
        default=PAPER_OBSERVED_MIN_GENERATIONS,
        help=(
            "Complete at least this many evolutionary updates before the "
            "time budget may stop training. The adapted formal default is 10, "
            "matching the search depth explicitly reported in Fig. 5."
        ),
    )
    parser.add_argument(
        "--max-generations",
        type=int,
        default=None,
        help="Optional hard upper guard. Formal adapted runs leave this unset.",
    )
    parser.add_argument("--elite-count", type=int, default=10)
    parser.add_argument("--tournament-size", type=int, default=7)
    parser.add_argument("--pruning-sample-size", type=int, default=100)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    coverage = int(args.coverage)
    dataset_path = (
        args.targets
        if args.targets is not None
        else PROJECT_ROOT
        / "derived"
        / "OrderAwareGP"
        / f"targets_k{coverage}_seed{args.target_seed}_{ARTIFACT_TAG}.npz"
    ).resolve()
    dataset = DecisionDataset.load(dataset_path)
    validate_artifact_metadata(dataset.metadata, coverage, artifact="target dataset")
    if dataset.metadata.get("target_kind") not in {
        formal_target_kind(coverage), "debug_or_nonpaper_setting"
    }:
        raise ValueError("target dataset kind is not a current-protocol target set")
    target_seed = dataset.metadata.get("selection_seed")
    if args.targets is None and target_seed != args.target_seed:
        raise ValueError("default target dataset selection_seed does not match --target-seed")

    default_output_name = f"train_k{coverage}_seed{args.seed}_{ARTIFACT_TAG}"
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else PROJECT_ROOT / "results" / "sota" / "OrderAwareGP" / default_output_name
    ).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"training output is not empty; choose a new directory: {output_dir}"
        )
    config = OGSGPConfig(
        population_size=args.population_size,
        time_budget_seconds=args.time_budget_seconds,
        elite_count=args.elite_count,
        tournament_size=args.tournament_size,
        pruning_sample_size=args.pruning_sample_size,
        decision_point_count=args.decision_points,
        minimum_generations=args.minimum_generations,
        max_generations=args.max_generations,
    )
    config.validate()
    print(
        "[O-GSGP8] "
        f"protocol={protocol_version(coverage)} "
        f"action_set={ACTION_SET_SEMANTICS} "
        f"student_seed={args.seed} target_seed={target_seed} "
        f"stop_after_time={config.time_budget_seconds:.0f}s "
        f"and_min_generations={config.minimum_generations} "
        f"max_generations={config.max_generations}",
        flush=True,
    )

    def report(record: dict) -> None:
        print(
            f"[O-GSGP8] generation={record['generation']} "
            f"distance={record['best_distance']:.8f} "
            f"size={record['best_size']} depth={record['best_depth']} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )

    result = evolve_ogsgp(dataset, config, seed=args.seed, progress=report)

    # Figure 4's stored pre-pruning fitness remains the selection/stopping
    # value. Inspect the final saved rule only after evolution has ended; this
    # full fixed-set diagnostic neither reselects a rule nor consumes GP time.
    diagnostic_started = time.perf_counter()
    post_pruning_distance = float(dataset.fitness(result.tree))
    diagnostic_seconds = time.perf_counter() - diagnostic_started
    diagnostics = {
        "post_pruning_distance": post_pruning_distance,
        "post_pruning_distance_delta": post_pruning_distance - result.fitness,
        "post_pruning_diagnostic_seconds": diagnostic_seconds,
        "post_pruning_diagnostic_scope": "full_fixed_target_dataset",
        "post_pruning_diagnostic_used_for_selection": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.json"
    formal = (
        config == OGSGPConfig()
        and dataset.metadata.get("target_kind") == formal_target_kind(coverage)
    )
    save_ogsgp_checkpoint(
        checkpoint,
        result,
        config,
        seed=args.seed,
        target_dataset=dataset_path,
        formal=formal,
        required_coverage=coverage,
        target_seed=target_seed,
        post_pruning_distance=post_pruning_distance,
        post_pruning_diagnostic_seconds=diagnostic_seconds,
    )
    summary = {
        "method": method_name(coverage),
        "protocol": protocol_version(coverage),
        "required_coverage": coverage,
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "seed": args.seed,
        "target_seed": target_seed,
        "target_dataset": str(dataset_path),
        "config": asdict(config),
        "best_distance": result.fitness,
        "tree_size": result.tree.size,
        "tree_depth": result.tree.depth,
        "completed_generations": result.completed_generations,
        "stopping_reason": result.stopping_reason,
        "elapsed_seconds": result.elapsed_seconds,
        "checkpoint": str(checkpoint),
        "run_kind": "formal" if formal else "debug_or_nonpaper",
        **diagnostics,
    }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(f"[O-GSGP8] checkpoint saved to {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
