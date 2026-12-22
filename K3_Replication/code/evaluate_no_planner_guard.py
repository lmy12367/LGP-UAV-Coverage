"""Fail-closed evaluation for no-planner-guard LGP checkpoints.

Do not use the default evaluate.py for these checkpoints: it imports the full
TensorizedGAPlanner and would silently re-enable the planner trajectory guard.
This wrapper reuses evaluate.py's evaluation pipeline after installing the
no-planner-guard planner class.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

import evaluate as base_eval
from train_no_planner_guard import NoPlannerGuardGAPlanner


def _merge_mapping(dst: Dict[str, Any], source: Optional[Mapping[str, Any]]) -> None:
    if isinstance(source, Mapping):
        dst.update(source)


def _load_eval_metadata(run_dir: str) -> Dict[str, Any]:
    run_path = Path(run_dir)
    checkpoint_path = run_path / "training_checkpoint.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing training checkpoint: {checkpoint_path}")

    metadata: Dict[str, Any] = {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _merge_mapping(metadata, checkpoint.get("experiment_config"))
    _merge_mapping(metadata, checkpoint.get("ablation_config"))

    ablation_path = run_path / "ablation_config.json"
    if ablation_path.exists():
        with ablation_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, Mapping):
            top_level = dict(payload)
            nested = top_level.pop("ablation_config", None)
            _merge_mapping(metadata, top_level)
            _merge_mapping(metadata, nested)

    return metadata


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _first(metadata: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in metadata and metadata[key] is not None:
            return metadata[key]
    return None


def _assert_no_planner_guard_checkpoint(
    run_dir: str,
    *,
    expected_variant: str = "any",
) -> Dict[str, Any]:
    metadata = _load_eval_metadata(run_dir)

    scorer_type = _first(metadata, "scorer_type", "SCORER_TYPE")
    if scorer_type != "lgp":
        raise ValueError(
            f"Refusing to evaluate with no-planner-guard entry: scorer_type={scorer_type!r}, expected 'lgp'."
        )

    nf = _first(metadata, "lgp_num_features", "LGP_NUM_FEATURES")
    if int(nf) != 10:
        raise ValueError(
            f"Refusing to evaluate with no-planner-guard entry: lgp_num_features={nf!r}, expected 10."
        )

    if not _as_bool(_first(metadata, "NO_PLANNER_GUARD", "no_planner_guard")):
        raise ValueError(
            "Refusing to evaluate: checkpoint is not marked NO_PLANNER_GUARD=True. "
            "Use paper1_code/evaluate.py for full/no-semantic checkpoints."
        )

    no_semantic = _as_bool(_first(metadata, "NO_SEMANTIC_GATE", "no_semantic_gate"))
    detected_variant = "no_both_gates" if no_semantic else "no_planner_guard"
    if expected_variant != "any" and expected_variant != detected_variant:
        raise ValueError(
            f"Refusing to evaluate: expected {expected_variant!r}, detected {detected_variant!r}."
        )

    metadata["detected_eval_variant"] = detected_variant
    return metadata


def _write_eval_marker(output_dir: str, metadata: Mapping[str, Any]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    marker = {
        "planner_variant": "no_planner_guard",
        "checkpoint_variant": metadata["detected_eval_variant"],
        "NO_PLANNER_GUARD": True,
        "NO_SEMANTIC_GATE": _as_bool(_first(metadata, "NO_SEMANTIC_GATE", "no_semantic_gate")),
        "scorer_type": "lgp",
        "lgp_num_features": 10,
    }

    marker_path = Path(output_dir) / "eval_variant.json"
    with marker_path.open("w", encoding="utf-8") as f:
        json.dump(marker, f, indent=2, ensure_ascii=False)

    for filename in ("eval_config.json", "summary.json"):
        path = Path(output_dir) / filename
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            payload.update(marker)
            with path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate no_planner_guard / no_both_gates LGP checkpoints."
    )
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--num_runs", type=int, default=3)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=base_eval.DEFAULT_EVAL_MAX_STEPS)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--pop_size", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--prefix_layering", type=int, default=None, choices=[0, 1])
    parser.add_argument("--prefix_layer_steps", type=int, default=None)
    parser.add_argument("--prefix_layer_top_k", type=int, default=None)
    parser.add_argument("--tabu", type=int, default=None, choices=[0, 1])
    parser.add_argument("--target_aware", type=int, default=None, choices=[0, 1])
    parser.add_argument("--eval_seed", type=int, default=42)
    parser.add_argument("--same_seed_each_run", type=int, default=0, choices=[0, 1])
    parser.add_argument("--resume_existing", type=int, default=1, choices=[0, 1])
    parser.add_argument("--lgp_program_path", type=str, default=None)
    parser.add_argument(
        "--expected_variant",
        type=str,
        default="any",
        choices=["any", "no_planner_guard", "no_both_gates"],
        help="Optional fail-closed check against checkpoint markers.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    metadata = _assert_no_planner_guard_checkpoint(
        args.run_dir,
        expected_variant=args.expected_variant,
    )

    base_eval.TensorizedGAPlanner = NoPlannerGuardGAPlanner
    cli_overrides = {
        "scorer_type": "lgp",
        "lgp_num_features": 10,
        "enable_prefix_layering": bool(args.prefix_layering) if args.prefix_layering is not None else None,
        "prefix_layer_steps": args.prefix_layer_steps,
        "prefix_layer_top_k": args.prefix_layer_top_k,
        "enable_tabu": bool(args.tabu) if args.tabu is not None else None,
        "enable_target_aware": bool(args.target_aware) if args.target_aware is not None else None,
        "planner_horizon": args.horizon,
        "planner_pop_size": args.pop_size,
        "planner_generations": args.generations,
    }

    print(
        "[NO-PLANNER-GUARD EVAL] "
        f"variant={metadata['detected_eval_variant']} "
        f"test_dir={args.test_dir} output_dir={args.output_dir}"
    )
    base_eval.run_evaluation(
        run_dir=args.run_dir,
        test_dir=args.test_dir,
        num_runs=args.num_runs,
        output_dir=args.output_dir,
        cli_overrides=cli_overrides,
        max_steps=args.max_steps,
        eval_seed=args.eval_seed,
        same_seed_each_run=bool(args.same_seed_each_run),
        lgp_program_path=args.lgp_program_path,
        resume_existing=bool(args.resume_existing),
    )
    _write_eval_marker(args.output_dir, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
