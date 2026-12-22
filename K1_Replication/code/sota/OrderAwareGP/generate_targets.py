"""Generate fixed O-GSGP target semantics for K1."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
import os
from pathlib import Path

from .config import (
    ACTION_SET_SEMANTICS,
    ARTIFACT_TAG,
    MIN_TARGET_REPLAYS_PER_MAP,
    OGSGPConfig,
    ProblemConfig,
    SUPPORTED_COVERAGES,
    TeacherGPConfig,
    formal_target_kind,
    method_name,
    protocol_version,
    validate_artifact_metadata,
)
from .problem import CoveragePriorityProblem
from .semantics import DecisionDataset
from .teacher import (
    collect_target_decisions,
    evolve_instance_teacher,
    load_teacher,
    make_fixed_target_dataset,
    save_teacher,
)


CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train one standard GP per UAV training map, replay the best rules, "
            "and save the fixed ordered-semantic target set."
        )
    )
    parser.add_argument(
        "--coverage",
        type=int,
        choices=SUPPORTED_COVERAGES,
        default=1,
        help="Required coverage K; this release supports 1.",
    )
    parser.add_argument(
        "--train-dir", type=Path, default=PROJECT_ROOT / "data" / "train"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional target NPZ path; default is coverage- and seed-specific.",
    )
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=None,
        help="Optional teacher directory; default is coverage- and seed-specific.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decision-points", type=int, default=3500)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument(
        "--target-replays-per-map",
        type=int,
        default=MIN_TARGET_REPLAYS_PER_MAP,
        help=(
            "Minimum balanced successful replays per training map. Complete "
            "balanced rounds are added if needed to reach 3500 decision points."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help=(
            "Parallel CPU workers for independent teacher-fitness rollouts. "
            "This affects runtime only, not the GP method or formal label."
        ),
    )
    parser.add_argument(
        "--map-name",
        action="append",
        default=[],
        help="Optional training-map filename filter; mainly useful for labelled smoke tests.",
    )
    parser.add_argument(
        "--allow-failed-teachers",
        action="store_true",
        help="Debug only: allow failed coverage/return trajectories as targets.",
    )

    # Explicit overrides support a plumbing smoke test without silently changing
    # the paper defaults used by formal runs.
    parser.add_argument("--teacher-population", type=int, default=200)
    parser.add_argument("--teacher-generations", type=int, default=200)
    parser.add_argument("--teacher-initial-depth", type=int, default=6)
    parser.add_argument("--teacher-max-depth", type=int, default=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    coverage = int(args.coverage)
    train_dir = args.train_dir.resolve()
    output = (
        args.output
        if args.output is not None
        else PROJECT_ROOT
        / "derived"
        / "OrderAwareGP"
        / f"targets_k{coverage}_seed{args.seed}_{ARTIFACT_TAG}.npz"
    ).resolve()
    teacher_dir = (
        args.teacher_dir
        if args.teacher_dir is not None
        else PROJECT_ROOT
        / "derived"
        / "OrderAwareGP"
        / f"teachers_k{coverage}_seed{args.seed}_{ARTIFACT_TAG}"
    ).resolve()
    if args.map_name:
        map_paths = [(train_dir / name).resolve() for name in args.map_name]
        for path in map_paths:
            if (
                path.parent != train_dir
                or not path.is_file()
                or path.suffix.lower() != ".json"
            ):
                raise ValueError(f"invalid training map selection: {path}")
    else:
        map_paths = sorted(train_dir.glob("*.json"), key=lambda path: path.name.lower())
    if not map_paths:
        raise FileNotFoundError(f"no training maps found in {train_dir}")

    problem_config = ProblemConfig(
        required_coverage=coverage, max_steps=args.max_steps
    )
    teacher_config = TeacherGPConfig(
        population_size=args.teacher_population,
        generations=args.teacher_generations,
        initial_depth=args.teacher_initial_depth,
        max_depth=args.teacher_max_depth,
    )
    problem_config.validate()
    teacher_config.validate()
    print(
        f"[TARGET] protocol={protocol_version(coverage)} "
        f"action_set={ACTION_SET_SEMANTICS}",
        flush=True,
    )
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.target_replays_per_map < 1:
        raise ValueError("--target-replays-per-map must be >= 1")
    if output.suffix.lower() != ".npz":
        raise ValueError("target output path must end in .npz")
    teacher_paths = [
        teacher_dir / f"{path.stem}_seed{args.seed + index}.json"
        for index, path in enumerate(map_paths)
    ]
    target_kind = (
        formal_target_kind(coverage)
        if teacher_config == TeacherGPConfig()
        and problem_config == ProblemConfig(required_coverage=coverage)
        and args.decision_points == OGSGPConfig().decision_point_count
        and args.target_replays_per_map == MIN_TARGET_REPLAYS_PER_MAP
        and not args.map_name
        and not args.allow_failed_teachers
        else "debug_or_nonpaper_setting"
    )
    target_identity = {
        "source_train_dir": str(train_dir),
        "source_maps": [str(path) for path in map_paths],
        "teacher_checkpoints": [str(path) for path in teacher_paths],
        "teacher_config": asdict(teacher_config),
        "problem_config": asdict(problem_config),
        "selection_seed": args.seed,
        "target_replays_per_map": args.target_replays_per_map,
        "require_successful_replays": not args.allow_failed_teachers,
        "decision_point_count": args.decision_points,
        "target_kind": target_kind,
    }
    manifest_path = output.with_suffix(".json")
    if output.exists() or manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"target output already exists; use --resume to validate and reuse it: {output}"
            )
        if not output.is_file() or not manifest_path.is_file():
            raise ValueError("incomplete target output; preserve it and choose a new --output")
        existing = DecisionDataset.load(output)
        validate_artifact_metadata(existing.metadata, coverage, artifact="target dataset")
        for key, value in target_identity.items():
            if existing.metadata.get(key) != value:
                raise ValueError(f"existing target dataset {key} mismatch: {output}")
        if len(existing) != args.decision_points:
            raise ValueError("existing target dataset decision count mismatch")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != existing.metadata:
            raise ValueError("target manifest does not match the fixed target dataset")
        print(f"[TARGET] reuse {len(existing)} fixed decision points from {output}", flush=True)
        return

    # Validate the whole dedicated teacher directory before any evolution or
    # write, so an explicitly supplied older directory cannot become mixed.
    for checkpoint in sorted(teacher_dir.glob("*.json")):
        load_teacher(checkpoint, required_coverage=coverage)
        if not args.resume:
            raise FileExistsError(
                f"teacher output already exists; use --resume to validate it: {checkpoint}"
            )
    reusable_teachers = {}
    for index, (map_path, checkpoint) in enumerate(zip(map_paths, teacher_paths)):
        if checkpoint.exists():
            reusable_teachers[checkpoint] = load_teacher(
                checkpoint,
                required_coverage=coverage,
                map_path=map_path,
                seed=args.seed + index,
                config=teacher_config,
                problem_config=problem_config,
            )
    if os.name == "nt" and args.workers > 4:
        print(
            "[TARGET] warning: more than 4 spawn workers can increase Windows "
            "pagefile usage on C:; lower --workers if free space drops",
            flush=True,
        )

    teachers = []
    for index, (map_path, checkpoint) in enumerate(zip(map_paths, teacher_paths)):
        map_seed = args.seed + index
        if checkpoint in reusable_teachers:
            result = reusable_teachers[checkpoint]
            print(
                f"[TARGET] reuse {map_path.name}: fitness={result.fitness:.6f}, "
                f"size={result.tree.size}, depth={result.tree.depth}",
                flush=True,
            )
        else:
            print(f"[TARGET] evolve teacher for {map_path.name}", flush=True)
            problem = CoveragePriorityProblem(map_path, problem_config)

            def report(record: dict, *, _name: str = map_path.name) -> None:
                generation = int(record["generation"])
                if generation == 0 or (generation + 1) % 10 == 0:
                    print(
                        f"[TARGET:{_name}] generation={generation} "
                        f"best={record['best_fitness']:.6f}",
                        flush=True,
                    )

            result = evolve_instance_teacher(
                problem,
                teacher_config,
                seed=map_seed,
                progress=report,
                evaluation_workers=args.workers,
            )
            save_teacher(
                checkpoint,
                result,
                teacher_config,
                map_path=map_path,
                seed=map_seed,
                required_coverage=coverage,
                problem_config=problem_config,
            )
        teachers.append(result.tree)

    decisions, replay_summaries = collect_target_decisions(
        map_paths,
        teachers,
        problem_config=problem_config,
        # Start with the map-specific seed used during teacher evolution.  If
        # random tie breaking makes a replay fail, the collector records and
        # skips it rather than admitting a failed target trajectory. Success
        # establishes feasibility only, not near-optimal objective quality.
        seed=args.seed,
        replays_per_map=args.target_replays_per_map,
        minimum_decisions=args.decision_points,
        require_success=not args.allow_failed_teachers,
    )
    if len(decisions) < args.decision_points:
        raise RuntimeError(
            f"teacher replays produced {len(decisions)} multi-action decision points, "
            f"fewer than the required {args.decision_points}; no points were duplicated"
        )

    metadata = {
        "method": method_name(coverage),
        "protocol": protocol_version(coverage),
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "required_coverage": coverage,
        **target_identity,
        "evaluation_workers": args.workers,
        "execution_device": "cpu",
        "teacher_quality_claim": (
            "Successful replays satisfy coverage and return constraints; "
            "their objective quality is recorded, not certified near-optimal."
        ),
        "target_replay_attempt_count": len(replay_summaries),
        "successful_target_replay_count": sum(
            bool(summary["accepted_for_targets"])
            for summary in replay_summaries
        ),
        "rejected_target_replay_count": sum(
            not bool(summary["accepted_for_targets"])
            for summary in replay_summaries
        ),
        "target_collection_scope": f"k{coverage}_training_maps_only",
        "target_collection_adaptation": (
            "Independent seeded replays replace the source paper's separate "
            f"150-instance target corpus because the frozen K{coverage} protocol "
            "supplies nine training maps; test maps are never used."
        ),
        "available_decision_points": len(decisions),
        "teacher_replays": replay_summaries,
        "paper_ogsgp_defaults": asdict(OGSGPConfig()),
    }
    dataset = make_fixed_target_dataset(
        decisions,
        count=args.decision_points,
        seed=args.seed,
        metadata=metadata,
    )
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"target output appeared during generation: {output}")
    dataset.save(output)
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(dataset.metadata, handle, indent=2, sort_keys=True)
    print(
        f"[TARGET] saved {len(dataset)} fixed decision points to {output}", flush=True
    )


if __name__ == "__main__":
    main()
