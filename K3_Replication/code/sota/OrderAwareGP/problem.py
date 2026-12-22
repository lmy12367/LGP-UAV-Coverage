"""K3 problem adapter used by the isolated O-GSGP baseline.

The package owns a private copy of the UAV environment.  Action selection, GP
training, target generation, and coverage-specific transitions therefore remain
inside this directory.  The TSP value remains an evaluation-time energy
normalizer and is deliberately absent from the policy feature schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import torch

from .config import ACTION_SET_SEMANTICS, FEATURE_NAMES, ProblemConfig
from .gpu_uav_env import GpuUAVEnvironment
from .semantics import DecisionPoint, first_in_strict_order, strict_order_from_scores
from .tree import Node


@dataclass(frozen=True)
class ActionCandidate:
    view_idx: int
    angle_idx: int
    action: tuple[str, str]
    features: np.ndarray
    target_view_dead: bool


@dataclass(frozen=True)
class _CandidateLayout:
    view_indices: np.ndarray
    angle_indices: np.ndarray
    pair_indices: np.ndarray
    travel_energy: np.ndarray
    photo_service: np.ndarray


@dataclass(frozen=True)
class _CandidateBatch:
    layout: _CandidateLayout
    features: np.ndarray
    target_view_dead: np.ndarray


@dataclass(frozen=True)
class EpisodeResult:
    metrics: dict
    trajectory: tuple[dict, ...]
    decisions: tuple[DecisionPoint, ...]

    @property
    def training_cost(self) -> float:
        return training_cost(self.metrics)


class _ProgressDiagnostics:
    """Observe coverage-phase stagnation without affecting policy decisions.

    A cycle means a return to a view since the last hard-coverage or surface
    precision gain. It is not a claim that the complete simulator state repeats.
    """

    def __init__(self, start_view: int):
        self.streak = 0
        self.maximum = 0
        self.no_progress_moves = 0
        self.off_moves = 0
        self.cycles = 0
        self.last_seen = {start_view: 0}
        self.captured_cycle = False

    def observe(
        self, *, source_view: int, target_view: int, coverage_phase: bool,
        valid: bool, is_off: bool, hard_gain: float, surface_gain: float,
    ) -> dict:
        cycle_length = 0
        capture = False
        if coverage_phase and valid:
            moved = source_view != target_view
            self.off_moves += int(is_off and moved)
            if hard_gain > 1e-6 or surface_gain > 1e-6:
                self.streak = 0
                self.last_seen = {target_view: 0}
                self.captured_cycle = False
            else:
                self.streak += 1
                self.maximum = max(self.maximum, self.streak)
                self.no_progress_moves += int(moved)
                previous = self.last_seen.get(target_view)
                if previous is not None:
                    cycle_length = self.streak - previous
                    self.cycles += 1
                    capture = not self.captured_cycle
                    self.captured_cycle = True
                self.last_seen[target_view] = self.streak
        return {
            "no_progress_streak": self.streak,
            "no_progress_cycle_length": cycle_length,
            "capture_cycle_snapshot": capture,
        }

    def metrics(self) -> dict:
        return {
            "trailing_no_progress_steps": self.streak,
            "max_no_progress_steps": self.maximum,
            "no_progress_move_count": self.no_progress_moves,
            "coverage_off_move_count": self.off_moves,
            "no_progress_cycle_count": self.cycles,
        }


def compute_metrics(
    env: GpuUAVEnvironment, required_coverage: int | None = None
) -> dict:
    coverage = int(
        required_coverage
        if required_coverage is not None
        else getattr(env, "required_coverage", 3)
    )
    total_direction_pairs = float(
        env.static_angle_mask[:, : env.real_angle_count].sum().item()
    )
    total_precision = float(env.surface_weights.sum().item())
    photo_ratio = float(env.photo_count) / max(1.0, total_direction_pairs)
    precision_gap = 1.0 - float(env.total_score.item()) / max(1e-6, total_precision)
    energy_ratio = float(env.total_energy.item()) / max(
        1e-6, float(env.tsp_baseline_energy)
    )
    constraints_met = int(
        (env.sample_coverage_counts >= coverage).sum().item()
    )
    residual_units = int(
        np.maximum(
            coverage - env.sample_coverage_counts.detach().cpu().numpy(),
            0,
        ).sum()
    )
    success = (
        constraints_met == env.N_samples
        and env.phase == 1
        and int(env.current_view_idx.item()) == env.start_view_idx
    )
    safe_photo_count = max(1, int(env.photo_count))
    dead_ratio = float(env.dead_return_count) / safe_photo_count
    repeat_ratio = float(env.repeat_pair_count) / safe_photo_count
    zero_ratio = float(env.zero_gain_photo_count) / safe_photo_count
    catastrophic = dead_ratio > 0.35 or repeat_ratio > 0.28 or zero_ratio > 0.28
    return {
        "action_set_semantics": ACTION_SET_SEMANTICS,
        "J": photo_ratio + precision_gap + energy_ratio,
        "success": bool(success),
        "constraints_met": constraints_met,
        "total_constraints": int(env.N_samples),
        "residual_coverage_units": residual_units,
        "photo_ratio": photo_ratio,
        "precision_gap": precision_gap,
        "energy_ratio": energy_ratio,
        "photo_count": int(env.photo_count),
        "total_energy": float(env.total_energy.item()),
        "total_score": float(env.total_score.item()),
        "total_precision": total_precision,
        "tsp_baseline": float(env.tsp_baseline_energy),
        "steps": int(env.steps),
        "dead_return_count": int(env.dead_return_count),
        "repeat_pair_count": int(env.repeat_pair_count),
        "zero_gain_photo_count": int(env.zero_gain_photo_count),
        "dead_ratio": dead_ratio,
        "repeat_ratio": repeat_ratio,
        "zero_gain_ratio": zero_ratio,
        "catastrophic": bool(catastrophic),
        "fail": not bool(success),
        "N_views": int(env.N_views),
        "N_samples": int(env.N_samples),
    }


def training_cost(metrics: dict) -> float:
    """Scalar simulation fitness matching the project's coverage priority."""

    total_constraints = max(1, int(metrics["total_constraints"]))
    constraints_met = int(metrics["constraints_met"])
    coverage_gap_ratio = max(
        0.0, (total_constraints - constraints_met) / total_constraints
    )
    return_failure = (
        1.0 if constraints_met >= total_constraints and not metrics["success"] else 0.0
    )
    photo_count = max(1, int(metrics["photo_count"]))
    dead_ratio = float(metrics["dead_return_count"]) / photo_count
    repeat_ratio = float(metrics["repeat_pair_count"]) / photo_count
    zero_ratio = float(metrics["zero_gain_photo_count"]) / photo_count
    return float(
        coverage_gap_ratio * 1_000_000.0
        + return_failure * 100_000.0
        + (10_000.0 if bool(metrics["catastrophic"]) else 0.0)
        + dead_ratio * 4_000.0
        + repeat_ratio * 4_500.0
        + zero_ratio * 3_500.0
        + float(metrics["energy_ratio"]) * 1_500.0
        + float(metrics["J"]) * 100.0
    )


class CoveragePriorityProblem:
    """Online next-action priority problem with no look-ahead information."""

    def __init__(
        self,
        map_path: Path | str,
        config: ProblemConfig | None = None,
        *,
        device: str | torch.device = "cpu",
    ):
        self.map_path = Path(map_path).resolve()
        self.config = config or ProblemConfig()
        self.config.validate()
        # These rollouts consist of many small, sequential tensor operations.
        # CPU avoids the kernel-launch and scalar-synchronisation cost incurred
        # by CUDA while preserving the environment equations and float32 state.
        self.device = torch.device(device)
        self.env = GpuUAVEnvironment(
            str(self.map_path),
            device=self.device,
            required_coverage=self.config.required_coverage,
        )
        self.feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        self._build_sparse_execution_cache()

    def _build_sparse_execution_cache(self) -> None:
        """Precompute static sparse visibility and legal-action layouts."""

        env = self.env
        pair_count = env.N_views * env.N_angles
        sample_visibility = (
            env.vis_sample.detach().cpu().numpy().reshape(pair_count, env.N_samples)
        )
        surface_visibility = (
            env.vis_surface.detach().cpu().numpy().reshape(pair_count, env.N_surfaces)
        )
        self._sample_visibility = csr_matrix(sample_visibility, dtype=np.float32)
        self._surface_visibility = csr_matrix(surface_visibility, dtype=np.float32)
        self._surface_weights = (
            env.surface_weights.detach().cpu().numpy().astype(np.float32, copy=False)
        )
        self._weighted_surface_visibility = self._surface_visibility.multiply(
            self._surface_weights
        ).tocsr()

        adjacency = env.adj_matrix.detach().cpu().numpy()
        allowed_angles = env.static_angle_mask.detach().cpu().numpy().copy()
        static_view_mask = env.static_view_mask.detach().cpu().numpy()
        allowed_angles[:, env.off_angle_idx] = False
        allowed_angles[~static_view_mask, env.off_angle_idx] = True
        energy_matrix = env.energy_matrix.detach().cpu().numpy()

        layouts: list[_CandidateLayout] = []
        for current_view in range(env.N_views):
            view_indices: list[int] = []
            angle_indices: list[int] = []
            for target_view in np.flatnonzero(adjacency[current_view]):
                for angle_index in np.flatnonzero(allowed_angles[target_view]):
                    view_indices.append(int(target_view))
                    angle_indices.append(int(angle_index))
            views = np.asarray(view_indices, dtype=np.int64)
            angles = np.asarray(angle_indices, dtype=np.int64)
            layouts.append(
                _CandidateLayout(
                    view_indices=views,
                    angle_indices=angles,
                    pair_indices=views * env.N_angles + angles,
                    travel_energy=energy_matrix[current_view, views].astype(
                        np.float64, copy=False
                    ),
                    photo_service=(angles != env.off_angle_idx).astype(np.float64),
                )
            )
        self._candidate_layouts = tuple(layouts)

    def _candidate_batch(self) -> _CandidateBatch | None:
        env = self.env
        if env.phase != 0:
            return None

        current_view = int(env.current_view_idx.item())
        layout = self._candidate_layouts[current_view]
        if layout.pair_indices.size == 0:
            return None

        sample_counts = env.sample_coverage_counts.detach().cpu().numpy()
        covered_surfaces = env.covered_surfaces.detach().cpu().numpy()
        visited_pairs = env.visited_pairs.detach().cpu().numpy().reshape(-1)
        hard_gain_all = np.asarray(
            self._sample_visibility.dot(
                (sample_counts < self.config.required_coverage).astype(np.float32)
            )
        ).reshape(-1)
        surface_gain_all = np.asarray(
            self._weighted_surface_visibility.dot(
                (~covered_surfaces).astype(np.float32)
            )
        ).reshape(-1)
        hard_gain_all[visited_pairs] = 0.0
        surface_gain_all[visited_pairs] = 0.0

        hard_gain = hard_gain_all[layout.pair_indices]
        surface_gain = surface_gain_all[layout.pair_indices]

        # UAV actions combine movement and photography. Completing a photo
        # service must not remove the legal edge to that view: coverage-phase
        # OFF is unavailable at photo-capable views in the shared environment.
        # Preserve every legal movement, including zero-gain/repeated photos;
        # only in-place service needs immediate gain. No route or look-ahead
        # information is added and all physical costs remain unchanged.
        local_visited = visited_pairs[layout.pair_indices]
        changes_view = layout.view_indices != current_view
        is_photo = layout.angle_indices != env.off_angle_idx
        available_service = (
            is_photo
            & (~local_visited)
            & ((hard_gain > 1e-6) | (surface_gain > 1e-6))
        )
        eligible = available_service | changes_view
        if not np.any(eligible):
            return None
        layout = _CandidateLayout(
            view_indices=layout.view_indices[eligible],
            angle_indices=layout.angle_indices[eligible],
            pair_indices=layout.pair_indices[eligible],
            travel_energy=layout.travel_energy[eligible],
            photo_service=layout.photo_service[eligible],
        )
        hard_gain = hard_gain[eligible]
        surface_gain = surface_gain[eligible]
        target_visits = env.visited_views.detach().cpu().numpy()[layout.view_indices]
        local_matrix = np.column_stack(
            (
                hard_gain,
                surface_gain,
                layout.travel_energy,
                layout.photo_service,
                target_visits,
            )
        ).astype(np.float64, copy=False)
        means = local_matrix.mean(axis=0)
        candidate_count = len(local_matrix)
        features = np.concatenate(
            (
                local_matrix,
                np.full((candidate_count, 1), float(env.steps)),
                np.full((candidate_count, 1), float(candidate_count)),
                np.broadcast_to(means, (candidate_count, len(means))),
            ),
            axis=1,
        )
        view_residual_gain = (
            (12.0 * hard_gain_all + surface_gain_all)
            .reshape(env.N_views, env.N_angles)
            .sum(axis=1, dtype=np.float32)
        )
        return _CandidateBatch(
            layout=layout,
            features=features,
            target_view_dead=view_residual_gain[layout.view_indices] <= 1e-6,
        )

    def candidates(self) -> list[ActionCandidate]:
        """Build the legal local candidate set from sparse visibility data.

        The visibility relationships and gain equations are unchanged.  CSR
        storage avoids repeatedly multiplying the many invisible zero entries.
        """

        batch = self._candidate_batch()
        if batch is None:
            return []
        env = self.env
        return [
            ActionCandidate(
                view_idx=int(view_idx),
                angle_idx=int(angle_idx),
                action=(
                    env.view_points[int(view_idx)]["id"],
                    env.angle_ids[int(angle_idx)],
                ),
                features=batch.features[index],
                target_view_dead=bool(batch.target_view_dead[index]),
            )
            for index, (view_idx, angle_idx) in enumerate(
                zip(batch.layout.view_indices, batch.layout.angle_indices)
            )
        ]

    def _reset_fast(self) -> None:
        """Reset mutable state without constructing an unused RL observation."""

        env = self.env
        env.current_view_idx.fill_(env.start_view_idx)
        env.covered_surfaces.zero_()
        env.sample_coverage_counts.zero_()
        env.visited_pairs.zero_()
        env.visited_views.zero_()
        env.visited_views[env.start_view_idx] = 1
        env.phase = 0
        env.total_score.zero_()
        env.total_energy.zero_()
        env.steps = 0
        env.photo_count = 0
        env.phase_switch_step = -1
        env.dead_return_count = 0
        env.repeat_pair_count = 0
        env.zero_gain_photo_count = 0
        env.return_path_buffer.clear()
        env.last_action_info = {}

    def _reference_candidates(self) -> list[ActionCandidate]:
        """Original full-grid candidate calculation retained for tests."""

        env = self.env
        if env.phase != 0:
            return []

        current_view = int(env.current_view_idx.item())
        phase_mask = env.get_phase_angle_mask()
        pair_hard_gain, pair_surface_gain = env.compute_pair_gains()
        view_dead = (12.0 * pair_hard_gain + pair_surface_gain).sum(dim=1) <= 1e-6
        raw: list[tuple[int, int, tuple[str, str], np.ndarray, bool]] = []

        adjacent = (
            env.adj_matrix[current_view].nonzero(as_tuple=False).view(-1).tolist()
        )
        for view_idx in adjacent:
            target_view_dead = bool(view_dead[view_idx].item())
            for angle_idx in (
                phase_mask[view_idx].nonzero(as_tuple=False).view(-1).tolist()
            ):
                is_photo = angle_idx != env.off_angle_idx
                if is_photo:
                    hard_gain = float(pair_hard_gain[view_idx, angle_idx].item())
                    surface_gain = float(pair_surface_gain[view_idx, angle_idx].item())
                else:
                    hard_gain = 0.0
                    surface_gain = 0.0

                pair_visited = bool(env.visited_pairs[view_idx, angle_idx].item())
                changes_view = view_idx != current_view
                available_service = (
                    is_photo
                    and not pair_visited
                    and (hard_gain > 1e-6 or surface_gain > 1e-6)
                )
                if not (available_service or changes_view):
                    continue

                action = (env.view_points[view_idx]["id"], env.angle_ids[angle_idx])
                local_values = np.asarray(
                    [
                        hard_gain,
                        surface_gain,
                        env.edge_energy(current_view, view_idx),
                        1.0 if is_photo else 0.0,
                        float(env.visited_views[view_idx].item()),
                    ],
                    dtype=np.float64,
                )
                raw.append(
                    (
                        view_idx,
                        angle_idx,
                        action,
                        local_values,
                        target_view_dead,
                    )
                )

        if not raw:
            return []
        local_matrix = np.stack([item[3] for item in raw], axis=0)
        means = local_matrix.mean(axis=0)
        shared = np.asarray([float(env.steps), float(len(raw))], dtype=np.float64)
        return [
            ActionCandidate(
                view_idx=view_idx,
                angle_idx=angle_idx,
                action=action,
                features=np.concatenate((local_values, shared, means)),
                target_view_dead=target_view_dead,
            )
            for view_idx, angle_idx, action, local_values, target_view_dead in raw
        ]

    def _step_fast(
        self,
        action: tuple[str, str],
        candidate: ActionCandidate | None,
    ) -> tuple[float, bool, bool, bool, float, float, float]:
        """Apply the environment transition without unused RL observations.

        The equations and counters mirror ``GpuUAVEnvironment.step``.  Gains
        already calculated for priority scoring are reused.  The compact tuple
        contains only values consumed by this external baseline.
        """

        env = self.env
        target_v_id, target_a_id = action
        target_v_idx = env.view_id_to_idx[target_v_id]
        target_a_idx = env.angle_id_to_idx[target_a_id]
        curr_v_idx = int(env.current_view_idx.item())

        is_off = target_a_idx == env.off_angle_idx
        is_valid_move = bool(env.adj_matrix[curr_v_idx, target_v_idx].item())
        if env.phase == 0:
            is_valid_angle = (
                not bool(env.static_view_mask[target_v_idx].item())
                if is_off
                else bool(env.static_angle_mask[target_v_idx, target_a_idx].item())
            )
        else:
            is_valid_angle = is_off
        if not is_valid_move or not is_valid_angle:
            env.steps += 1
            env.last_action_info = {"repeat_pair": 0.0}
            return -2000.0, True, False, False, 0.0, 0.0, 0.0

        if candidate is None:
            hard_gain = 0.0
            surface_gain = 0.0
            target_view_dead = False
        else:
            hard_gain = float(candidate.features[0])
            surface_gain = float(candidate.features[1])
            target_view_dead = candidate.target_view_dead
        revisit_view = bool(env.visited_views[target_v_idx].item() > 0)
        repeat_pair = bool(env.visited_pairs[target_v_idx, target_a_idx].item())

        move_energy_tensor = env.energy_matrix[curr_v_idx, target_v_idx]
        env.total_energy += move_energy_tensor
        move_energy = float(move_energy_tensor.item())
        env.current_view_idx.fill_(target_v_idx)
        env.visited_views[target_v_idx] += 1
        env.steps += 1

        reward = -2.0 - 0.42 * move_energy
        if not is_off:
            env.photo_count += 1
        if env.phase == 0 and revisit_view and target_view_dead:
            reward -= 220.0
            env.dead_return_count += 1
        if repeat_pair and not is_off:
            reward -= 320.0
            env.repeat_pair_count += 1
        if not is_off and hard_gain <= 1e-6 and surface_gain <= 1e-6:
            reward -= 140.0
            env.zero_gain_photo_count += 1

        score_gain = 0.0
        if not is_off and not repeat_pair:
            vis_surf = env.vis_surface[target_v_idx, target_a_idx]
            new_surf = vis_surf & (~env.covered_surfaces)
            if new_surf.any():
                score_gain = float(
                    (new_surf.float() * env.surface_weights).sum().item()
                )
                env.covered_surfaces |= new_surf
                env.total_score.add_(score_gain)

            vis_samp = env.vis_sample[target_v_idx, target_a_idx]
            if vis_samp.any():
                env.sample_coverage_counts += vis_samp.int()
            env.visited_pairs[target_v_idx, target_a_idx] = True

        if hard_gain > 0.0:
            reward += 110.0 * hard_gain
        if score_gain > 0.0:
            reward += (
                8.0
                * torch.log(torch.tensor(1.0 + score_gain, device=env.device)).item()
            )

        constraints_met = int(
            (
                env.sample_coverage_counts >= self.config.required_coverage
            ).sum().item()
        )
        if env.phase == 0 and constraints_met == env.N_samples:
            env.phase = 1
            env.phase_switch_step = env.steps
            env.build_return_path(target_v_idx)
            reward += 500.0

        done = False
        return_unreachable = False
        if env.phase == 1:
            if not is_off:
                reward -= 500.0
            return_distance = env.get_shortest_return_distance(target_v_idx)
            if return_distance == float("inf") and target_v_idx != env.start_view_idx:
                reward -= 5000.0
                done = True
                return_unreachable = True
            else:
                reward -= 0.10 * return_distance / max(1.0, env.max_scene_dist)
                if target_v_idx == env.start_view_idx:
                    reward += 1200.0
                    done = True

        env.last_action_info = {"repeat_pair": 1.0 if repeat_pair else 0.0}
        return (
            float(reward),
            done,
            not return_unreachable,
            return_unreachable,
            move_energy,
            hard_gain,
            surface_gain,
        )

    def run(
        self,
        tree: Node,
        *,
        seed: int,
        record_trajectory: bool = False,
        record_decisions: bool = False,
        _reference_execution: bool = False,
    ) -> EpisodeResult:
        env = self.env
        if _reference_execution:
            env.reset()
        else:
            self._reset_fast()
        rng = np.random.default_rng(seed)
        trajectory: list[dict] = []
        decisions: list[DecisionPoint] = []
        failure_reason: str | None = None
        total_reward = 0.0
        progress = _ProgressDiagnostics(int(env.current_view_idx.item()))

        for step in range(self.config.max_steps):
            chosen: ActionCandidate | None = None
            source_view = int(env.current_view_idx.item())
            coverage_phase = env.phase == 0
            candidate_diagnostics = {}
            if env.phase == 1:
                action = env.next_return_action()
                if action is None:
                    failure_reason = "return_path_unavailable"
                    break
                candidate_count = 1
                chosen_score = None
            else:
                if _reference_execution:
                    candidates = self._reference_candidates()
                    if not candidates:
                        failure_reason = "no_feasible_action"
                        break
                    feature_matrix = np.stack(
                        [candidate.features for candidate in candidates], axis=0
                    )
                    view_indices = np.asarray([item.view_idx for item in candidates])
                    angle_indices = np.asarray([item.angle_idx for item in candidates])
                    target_view_dead = np.asarray(
                        [item.target_view_dead for item in candidates]
                    )
                else:
                    batch = self._candidate_batch()
                    if batch is None:
                        failure_reason = "no_feasible_action"
                        break
                    feature_matrix = batch.features
                    view_indices = batch.layout.view_indices
                    angle_indices = batch.layout.angle_indices
                    target_view_dead = batch.target_view_dead
                scores = tree.evaluate(feature_matrix, self.feature_index)
                if record_decisions and len(feature_matrix) > 1:
                    target_order = strict_order_from_scores(scores, rng)
                    chosen_index = int(target_order[0])
                else:
                    target_order = None
                    chosen_index = first_in_strict_order(scores, rng)
                chosen_view = int(view_indices[chosen_index])
                chosen_angle = int(angle_indices[chosen_index])
                chosen = ActionCandidate(
                    view_idx=chosen_view,
                    angle_idx=chosen_angle,
                    action=(
                        env.view_points[chosen_view]["id"],
                        env.angle_ids[chosen_angle],
                    ),
                    features=feature_matrix[chosen_index],
                    target_view_dead=bool(target_view_dead[chosen_index]),
                )
                action = chosen.action
                candidate_count = len(feature_matrix)
                chosen_score = float(scores[chosen_index])
                if record_trajectory:
                    positive = (feature_matrix[:, 0] > 1e-6) | (
                        feature_matrix[:, 1] > 1e-6
                    )
                    moved = view_indices != source_view
                    photos = angle_indices != env.off_angle_idx
                    candidate_diagnostics = {
                        "positive_gain_candidate_count": int(positive.sum()),
                        "movement_candidate_count": int(moved.sum()),
                        "off_candidate_count": int((~photos).sum()),
                        "zero_gain_photo_move_candidate_count": int(
                            (moved & photos & ~positive).sum()
                        ),
                    }

                if record_decisions and candidate_count > 1:
                    assert target_order is not None
                    decisions.append(
                        DecisionPoint(
                            features=feature_matrix,
                            target_order=target_order,
                            view_indices=view_indices.copy(),
                            angle_indices=angle_indices.copy(),
                            map_name=self.map_path.stem,
                            step=step,
                        )
                    )

            if _reference_execution:
                _, reward, done, info = env.step(action)
                valid = bool(info.get("valid", False))
                return_unreachable = bool(info.get("return_unreachable", False))
                move_energy = float(info.get("energy_cost", 0.0))
                hard_gain = float(info.get("hard_gain", 0.0))
                surface_gain = float(info.get("surface_gain", 0.0))
            else:
                (
                    reward,
                    done,
                    valid,
                    return_unreachable,
                    move_energy,
                    hard_gain,
                    surface_gain,
                ) = self._step_fast(action, chosen)
            total_reward += float(reward)
            observed = progress.observe(
                source_view=source_view,
                target_view=int(env.current_view_idx.item()),
                coverage_phase=coverage_phase,
                valid=valid,
                is_off=env.angle_id_to_idx[action[1]] == env.off_angle_idx,
                hard_gain=hard_gain,
                surface_gain=surface_gain,
            )
            if record_trajectory:
                cycle_snapshot = None
                if observed["capture_cycle_snapshot"] and chosen is not None:
                    # Diagnostic sorting has no random tie breaking and never
                    # feeds back into selection. Bound saved data to one
                    # snapshot per no-progress episode, rather than all 600
                    # repeats of the same cycle.
                    ranked = np.argsort(-scores, kind="stable")
                    indices = ranked[:5].tolist()
                    if chosen_index not in indices:
                        indices.append(chosen_index)
                    positive_ranked = ranked[positive[ranked]]
                    if len(positive_ranked):
                        best_positive = int(positive_ranked[0])
                        if best_positive not in indices:
                            indices.append(best_positive)
                    cycle_snapshot = {
                        "selected_candidate_index": chosen_index,
                        "tie_display_order": "original_candidate_order",
                        "candidates": [
                            {
                                "candidate_index": int(index),
                                "view_id": env.view_points[int(view_indices[index])]["id"],
                                "angle_id": env.angle_ids[int(angle_indices[index])],
                                "priority": float(scores[index]),
                                "features": dict(zip(
                                    FEATURE_NAMES,
                                    (float(value) for value in feature_matrix[index]),
                                )),
                            }
                            for index in indices
                        ],
                    }
                trajectory.append(
                    {
                        "step": step,
                        "source_view_id": env.view_points[source_view]["id"],
                        "view_id": action[0],
                        "angle_id": action[1],
                        "phase": "return" if env.phase == 1 else "cover",
                        "candidate_count": candidate_count,
                        "chosen_priority": chosen_score,
                        "reward": float(reward),
                        "energy_cost": move_energy,
                        "hard_gain": hard_gain,
                        "surface_gain": surface_gain,
                        "valid": valid,
                        "no_progress_streak": observed["no_progress_streak"],
                        "no_progress_cycle_length": observed["no_progress_cycle_length"],
                        "cycle_candidate_snapshot": cycle_snapshot,
                        **candidate_diagnostics,
                    }
                )
            if done:
                if not valid:
                    failure_reason = (
                        "return_path_unavailable"
                        if return_unreachable
                        else "invalid_action"
                    )
                break
        else:
            failure_reason = "max_steps"

        metrics = compute_metrics(env, self.config.required_coverage)
        metrics.update(progress.metrics())
        metrics.update(
            {
                "map": self.map_path.stem,
                "failure_reason": None if metrics["success"] else failure_reason,
                "required_coverage": self.config.required_coverage,
                "total_reward": total_reward,
            }
        )
        return EpisodeResult(metrics, tuple(trajectory), tuple(decisions))


# Backward-compatible public name for existing K3 scripts and checkpoints.
K3PriorityProblem = CoveragePriorityProblem
