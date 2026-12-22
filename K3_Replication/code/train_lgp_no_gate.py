"""No-gate LGP training entrypoint.

This file leaves the mature training code untouched. It imports main_V5,
replaces only the LGP evolution engine with a no-semantic-gate variant, and
then launches a fresh or resumed LGP training run. The no-gate variant disables the
required/progress/anti-stall feature-dependency gates used during LGP program
filtering and champion selection, while keeping the basic hard-degeneracy
checks for one-feature/constant programs.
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


ORIGINAL_ABLATION_TAG = main_V5._ablation_tag
ORIGINAL_EXPERIMENT_ABLATION_DICT = main_V5.experiment_ablation_dict


class NoGateLGPEvolutionEngine(main_V5.LGPEvolutionEngine):
    """LGP evolution engine without semantic feature-dependency gates."""

    def _program_semantic_guard(self, program: torch.Tensor):
        dependent_features = main_V5.get_dependent_feature_indices(
            program,
            self.num_features,
            self.num_registers,
        )
        return dependent_features, frozenset(), True, True


def _nogate_ablation_tag(config: ExperimentConfig) -> str:
    base_tag = ORIGINAL_ABLATION_TAG(config)
    return f"{base_tag}_nogate"


def _nogate_experiment_ablation_dict(config: ExperimentConfig) -> dict:
    data = dict(ORIGINAL_EXPERIMENT_ABLATION_DICT(config))
    data["NO_SEMANTIC_GATE"] = True
    return data


def _assert_nogate_resume_dir(run_dir: str) -> None:
    run_path = Path(run_dir)
    ablation_path = run_path / "ablation_config.json"
    checkpoint_path = run_path / "training_checkpoint.pth"

    marker = None
    if ablation_path.exists():
        with ablation_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ablation = payload.get("ablation_config", payload)
        marker = bool(ablation.get("NO_SEMANTIC_GATE", False))
    elif checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        marker = bool(payload.get("ablation_config", {}).get("NO_SEMANTIC_GATE", False))

    if marker is not True:
        raise ValueError(
            "Refusing to resume: the target run directory is not marked as NO_SEMANTIC_GATE=True. "
            "Use --resume_run_dir only with a run created by train_lgp_no_gate.py."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="LGP training without semantic LGP gates.")
    parser.add_argument("--max_episodes", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_results_dir", type=str, default="./results")
    parser.add_argument("--checkpoint_interval", type=int, default=80)
    parser.add_argument(
        "--resume_run_dir",
        type=str,
        default=None,
        help="Resume a no-gate run directory created by this script. Omit to start a fresh run.",
    )
    args = parser.parse_args()

    main_V5.LGPEvolutionEngine = NoGateLGPEvolutionEngine
    main_V5._ablation_tag = _nogate_ablation_tag
    main_V5.experiment_ablation_dict = _nogate_experiment_ablation_dict

    resume_training = bool(args.resume_run_dir)
    if resume_training:
        _assert_nogate_resume_dir(args.resume_run_dir)

    config = replace(
        main_V5.DEFAULT_CONFIG,
        scorer_type="lgp",
        lgp_num_features=10,
        resume_training=resume_training,
        resume_run_dir=args.resume_run_dir or "",
        max_episodes=int(args.max_episodes),
        checkpoint_interval=int(args.checkpoint_interval),
        seed=int(args.seed),
        base_results_dir=args.base_results_dir,
    )
    print(
        "[NO-GATE] "
        + (
            f"Resuming LGP no-gate training from {config.resume_run_dir}"
            if config.resume_training
            else "Starting fresh LGP no-gate training"
        )
        + f" (episodes={config.max_episodes}, seed={config.seed})."
    )
    main_V5.run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
