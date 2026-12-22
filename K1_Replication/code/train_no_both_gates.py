"""Train LGP with both ablation gates removed.

This ablation removes:

1. the LGP semantic feature-dependency gate during symbolic program evolution;
2. the explicit trajectory guard terms in rolling-GA candidate ranking.

The simulator still handles legal viewpoint-camera transitions, sample coverage,
energy accumulation, return-state updates, and action execution.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

import main_V5
from runtime_utils import ExperimentConfig
from train_no_planner_guard import (
    NoPlannerGuardGAPlanner,
    discover_json_paths,
)


ORIGINAL_LGP_ENGINE = main_V5.LGPEvolutionEngine
ORIGINAL_ABLATION_TAG = main_V5._ablation_tag
ORIGINAL_EXPERIMENT_ABLATION_DICT = main_V5.experiment_ablation_dict


class NoSemanticGateLGPEvolutionEngine(ORIGINAL_LGP_ENGINE):
    """Disable semantic feature-dependency gates but keep hard degeneracy checks."""

    def _program_semantic_guard(self, program: torch.Tensor):
        dependent_features = main_V5.get_dependent_feature_indices(
            program,
            self.num_features,
            self.num_registers,
        )
        return dependent_features, frozenset(), True, True


def install_no_both_gates(train_dir: str) -> None:
    main_V5.LGPEvolutionEngine = NoSemanticGateLGPEvolutionEngine
    main_V5.TensorizedGAPlanner = NoPlannerGuardGAPlanner

    def no_both_gates_ablation_tag(config: ExperimentConfig) -> str:
        return f"{ORIGINAL_ABLATION_TAG(config)}_no_both_gates"

    def no_both_gates_ablation_dict(config: ExperimentConfig) -> dict:
        data = dict(ORIGINAL_EXPERIMENT_ABLATION_DICT(config))
        data.update(
            {
                "NO_PLANNER_GUARD": True,
                "PLANNER_TRAJECTORY_GUARD": False,
                "NO_SEMANTIC_GATE": True,
                "SEMANTIC_LGP_GATE": False,
                "TRAIN_DIR": str(train_dir),
            }
        )
        return data

    main_V5._ablation_tag = no_both_gates_ablation_tag
    main_V5.experiment_ablation_dict = no_both_gates_ablation_dict


def assert_resume_marker(run_dir: str) -> None:
    ablation_path = Path(run_dir) / "ablation_config.json"
    checkpoint_path = Path(run_dir) / "training_checkpoint.pth"

    marker = None
    if ablation_path.exists():
        with ablation_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ablation = payload.get("ablation_config", payload)
        marker = bool(ablation.get("NO_PLANNER_GUARD", False)) and bool(
            ablation.get("NO_SEMANTIC_GATE", False)
        )
    elif checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ablation = payload.get("ablation_config", {})
        marker = bool(ablation.get("NO_PLANNER_GUARD", False)) and bool(
            ablation.get("NO_SEMANTIC_GATE", False)
        )

    if marker is not True:
        raise ValueError(
            "Refusing to resume: the target run is not marked as "
            "NO_PLANNER_GUARD=True and NO_SEMANTIC_GATE=True."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LGP without both ablation gates.")
    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--max_episodes", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_results_dir", type=str, default="results/no_both_gates")
    parser.add_argument("--checkpoint_interval", type=int, default=80)
    parser.add_argument("--resume_run_dir", type=str, default=None)
    parser.add_argument("--dry_run", type=int, default=0, choices=[0, 1])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    train_maps = discover_json_paths(args.train_dir)

    if args.dry_run:
        print("[NO-BOTH-GATES] dry run")
        print(f"train_dir={args.train_dir}")
        print(f"maps={len(train_maps)}")
        for path in train_maps:
            print(path)
        return 0

    if args.resume_run_dir:
        assert_resume_marker(args.resume_run_dir)

    install_no_both_gates(args.train_dir)
    config = replace(
        main_V5.DEFAULT_CONFIG,
        scorer_type="lgp",
        lgp_num_features=10,
        resume_training=bool(args.resume_run_dir),
        resume_run_dir=args.resume_run_dir or "",
        max_episodes=int(args.max_episodes),
        checkpoint_interval=int(args.checkpoint_interval),
        seed=int(args.seed),
        base_results_dir=args.base_results_dir,
    )
    print(
        "[NO-BOTH-GATES] "
        f"train_maps={len(train_maps)} episodes={config.max_episodes} "
        f"seed={config.seed} base_results_dir={config.base_results_dir}"
    )
    main_V5.run_training(config, json_paths=train_maps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
