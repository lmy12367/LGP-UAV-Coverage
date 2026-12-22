"""Train LGP with the rolling-GA planner trajectory guard removed.

This ablation keeps the LGP semantic program gate in the evolution engine, but
changes the 10D LGP candidate-ranking score inside the rolling GA from

    alpha * h(tau) * s_LGP(phi(tau)) + R_prog(tau) - P_exp(tau) - P_cat(tau)

to the learned scorer term only:

    alpha * s_LGP(phi(tau)).

It does not change the simulator, legal viewpoint-camera transition handling,
sample-coverage accounting, or return-state updates.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

import main_V5
from runtime_utils import ExperimentConfig


ORIGINAL_PLANNER = main_V5.TensorizedGAPlanner
ORIGINAL_ABLATION_TAG = main_V5._ablation_tag
ORIGINAL_EXPERIMENT_ABLATION_DICT = main_V5.experiment_ablation_dict


class NoPlannerGuardGAPlanner(ORIGINAL_PLANNER):
    """Use only the learned 10D LGP score for rolling-GA trajectory ranking."""

    def _compute_fitness_lgp(
        self,
        norm_constraints,
        norm_tail,
        norm_k,
        norm_score,
        b_finished_return,
        norm_energy,
        norm_dist,
        norm_photo,
        norm_zero,
        norm_repeat,
        norm_dead,
        norm_invalid,
        value_bonus,
        b_final_views,
        abs_photo_count,
        abs_score,
        abs_energy,
    ) -> torch.Tensor:
        if self.lgp_num_features != 10:
            return super()._compute_fitness_lgp(
                norm_constraints,
                norm_tail,
                norm_k,
                norm_score,
                b_finished_return,
                norm_energy,
                norm_dist,
                norm_photo,
                norm_zero,
                norm_repeat,
                norm_dead,
                norm_invalid,
                value_bonus,
                b_final_views,
                abs_photo_count,
                abs_score,
                abs_energy,
            )

        scale = max(1.0, float(self.env.N_samples) / 30.0)
        total_direction_pairs = float(
            self.env.static_angle_mask[:, : self.env.real_angle_count].sum().item()
        )
        map_total_precision = float(self.env.surface_weights.sum().item())

        photo_ratio = abs_photo_count / max(1.0, total_direction_pairs)
        precision_gap = 1.0 - abs_score / max(1e-6, map_total_precision)
        energy_ratio = abs_energy / self.env.tsp_baseline_energy

        _, _, view_res_gain = self.env.compute_view_residual_gain()
        curr_view_gain = view_res_gain[b_final_views] / max(1.0, float(self.env.N_samples))
        curr_view_gain_scaled = curr_view_gain * 8.0

        steps_budget = max(400.0, float(self.env.N_samples) * 4.8)
        steps_util = torch.clamp(
            torch.tensor(float(self.env.steps + 1) / steps_budget, device=self.device),
            min=0.05,
        )
        coverage_velocity = torch.clamp(norm_constraints / steps_util, 0.0, 5.0)
        coverage_velocity_scaled = coverage_velocity * 0.4

        energy_ratio_norm = (energy_ratio - 1.0).clamp(min=0.0) * 2.0
        centroid_drift = self._compute_centroid_distance_norm(b_final_views)
        finished_return = b_finished_return.float()

        features = torch.stack(
            [
                photo_ratio,
                precision_gap,
                energy_ratio_norm,
                curr_view_gain_scaled,
                norm_dead,
                norm_repeat,
                coverage_velocity_scaled,
                centroid_drift,
                norm_zero,
                finished_return,
            ],
            dim=1,
        )
        lgp_score = self.lgp_scorer.execute(features, self.lgp_program)
        lgp_score = torch.nan_to_num(lgp_score, nan=-32.0, posinf=32.0, neginf=-32.0)
        return torch.clamp(lgp_score, min=-24.0, max=24.0) * (850.0 / scale)


def discover_json_paths(train_dir: str) -> List[str]:
    root = Path(train_dir)
    if root.is_file():
        if root.suffix.lower() != ".json":
            raise ValueError(f"Training file is not a json map: {root}")
        return [str(root)]
    if not root.is_dir():
        raise FileNotFoundError(f"Training directory not found: {root}")
    paths = sorted(p for p in root.rglob("*.json") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No json maps found under training directory: {root}")
    return [str(p) for p in paths]


def install_no_planner_guard(train_dir: str) -> None:
    main_V5.TensorizedGAPlanner = NoPlannerGuardGAPlanner

    def no_planner_guard_ablation_tag(config: ExperimentConfig) -> str:
        return f"{ORIGINAL_ABLATION_TAG(config)}_no_planner_guard"

    def no_planner_guard_ablation_dict(config: ExperimentConfig) -> dict:
        data = dict(ORIGINAL_EXPERIMENT_ABLATION_DICT(config))
        data.update(
            {
                "NO_PLANNER_GUARD": True,
                "PLANNER_TRAJECTORY_GUARD": False,
                "NO_SEMANTIC_GATE": False,
                "TRAIN_DIR": str(train_dir),
            }
        )
        return data

    main_V5._ablation_tag = no_planner_guard_ablation_tag
    main_V5.experiment_ablation_dict = no_planner_guard_ablation_dict


def assert_resume_marker(run_dir: str) -> None:
    ablation_path = Path(run_dir) / "ablation_config.json"
    checkpoint_path = Path(run_dir) / "training_checkpoint.pth"

    marker = None
    if ablation_path.exists():
        with ablation_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ablation = payload.get("ablation_config", payload)
        marker = bool(ablation.get("NO_PLANNER_GUARD", False)) and not bool(
            ablation.get("NO_SEMANTIC_GATE", False)
        )
    elif checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        ablation = payload.get("ablation_config", {})
        marker = bool(ablation.get("NO_PLANNER_GUARD", False)) and not bool(
            ablation.get("NO_SEMANTIC_GATE", False)
        )

    if marker is not True:
        raise ValueError(
            "Refusing to resume: the target run is not marked as "
            "NO_PLANNER_GUARD=True and NO_SEMANTIC_GATE=False."
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LGP without planner trajectory guard.")
    parser.add_argument("--train_dir", type=str, default="data/train")
    parser.add_argument("--max_episodes", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_results_dir", type=str, default="results/no_planner_guard")
    parser.add_argument("--checkpoint_interval", type=int, default=80)
    parser.add_argument("--resume_run_dir", type=str, default=None)
    parser.add_argument("--dry_run", type=int, default=0, choices=[0, 1])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    train_maps = discover_json_paths(args.train_dir)

    if args.dry_run:
        print("[NO-PLANNER-GUARD] dry run")
        print(f"train_dir={args.train_dir}")
        print(f"maps={len(train_maps)}")
        for path in train_maps:
            print(path)
        return 0

    if args.resume_run_dir:
        assert_resume_marker(args.resume_run_dir)

    install_no_planner_guard(args.train_dir)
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
        "[NO-PLANNER-GUARD] "
        f"train_maps={len(train_maps)} episodes={config.max_episodes} "
        f"seed={config.seed} base_results_dir={config.base_results_dir}"
    )
    main_V5.run_training(config, json_paths=train_maps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
