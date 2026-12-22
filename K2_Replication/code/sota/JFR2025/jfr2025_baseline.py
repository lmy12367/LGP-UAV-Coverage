"""Wang et al. (JFR 2025) IVE, adapted to the shared discrete UAV geometry.

Geometry/visibility and execution come from the benchmark. The search uses
precomputed mandatory-sample visibility, with K distinct observation pairs per sample.
No reward shaping, global routing, angle pruning, or neighborhood score is used.
Environment return-to-start behavior is handled only after phase changes.
A local guard can break an observed zero-progress execution cycle by selecting
the highest original IVE score among immediate positive-coverage children.
If none exists, an optional two-action lookahead admits a zero-gain bridge
followed by a positive-coverage action. This is an additional local adaptation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

ALGORITHM_VERSION = "jfr2025_two_step_escape_v5"


@dataclass(frozen=True)
class PlannerConfig:
    required_coverage: int = 2
    c1: float = 1.0
    c2: float = 0.5
    enable_local_stall_guard: bool = True
    enable_two_step_escape: bool = True

    def __post_init__(self):
        if type(self.required_coverage) is not int or self.required_coverage not in (2,):
            raise ValueError("required_coverage must be the integer 2")
        for name in ("c1", "c2"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.c1 < 0 or self.c2 < 0:
            raise ValueError("IVE coefficients must be nonnegative")
        if type(self.enable_local_stall_guard) is not bool:
            raise ValueError("enable_local_stall_guard must be a boolean")
        if type(self.enable_two_step_escape) is not bool:
            raise ValueError("enable_two_step_escape must be a boolean")


class PlannerStopped(RuntimeError):
    """No paper-defined continuation is possible in the supplied action graph."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class ActionMeta:
    action_idx: int
    view_idx: int
    angle_idx: int
    view_id: str
    angle_id: str
    is_transit: bool


@dataclass
class SearchState:
    current_view_idx: int
    sample_counts: np.ndarray
    visited_actions: np.ndarray
    current_action_idx: Optional[int] = None


@dataclass
class SimulationResult:
    reward: float
    path: list[int]
    stop_reason: str


@dataclass
class StepDecision:
    mode: str
    selected_action_idx: Optional[int]
    candidate_count: int
    child_relation: str
    mcts_iterations: int
    chosen_ive: Optional[float]
    chosen_immediate_gain: Optional[float]
    local_stall_cycle_detected: bool = False
    local_stall_guard_triggered: bool = False
    positive_gain_candidate_count: int = 0
    original_action_idx: Optional[int] = None
    detected_cycle_length: int = 0
    two_step_escape_stage: str = "none"
    two_step_escape_candidate_count: int = 0


class JFR2025Planner:
    def __init__(self, env, config: PlannerConfig, rng: np.random.Generator):
        self.env, self.cfg, self.rng = env, config, rng
        self.required_coverage = config.required_coverage
        if int(getattr(env, "required_coverage", 2)) != self.required_coverage:
            raise ValueError("Planner K does not match environment K")
        if env.N_samples <= 0:
            raise ValueError("JFR needs at least one mandatory sample")
        self.num_samples = env.N_samples
        self.child_relation = "environment_adjacency"
        self.adj_matrix = env.adj_matrix.detach().cpu().numpy().astype(bool)
        self.static_angle_mask = env.static_angle_mask.detach().cpu().numpy().astype(bool)
        self.static_view_mask = env.static_view_mask.detach().cpu().numpy().astype(bool)
        self.view_ids = [v["id"] for v in env.view_points]
        self.raw_sample_masks = env.vis_sample.detach().cpu().numpy().astype(bool)
        # The benchmark supplies visibility for discrete (view, angle) poses.
        # In particular, legacy rotate_directions do not establish a world-space
        # optical axis. Do not reinterpret them and discard supplied visibility.
        self.actions: list[ActionMeta] = []
        masks = []
        for view_idx in range(env.N_views):
            if not self.static_view_mask[view_idx]:
                # The environment permits OFF while covering only at transit
                # nodes. This is a zero-coverage graph action, not a reroute.
                self._add_action(view_idx, env.off_angle_idx, True)
                masks.append(np.zeros(self.num_samples, dtype=bool))
                continue
            for angle_idx in range(env.real_angle_count):
                if not self.static_angle_mask[view_idx, angle_idx]:
                    continue
                self._add_action(view_idx, angle_idx, False)
                # Preserve hemisphere-only legal photos too. They contribute to
                # environment precision/J even when their sample gain is zero.
                masks.append(self.raw_sample_masks[view_idx, angle_idx])
        self.action_sample_masks = np.asarray(masks, dtype=bool).reshape(-1, self.num_samples)
        self.action_view_idx = np.asarray([a.view_idx for a in self.actions], dtype=np.int32)
        self.action_angle_idx = np.asarray([a.angle_idx for a in self.actions], dtype=np.int32)
        self.action_is_transit = np.asarray([a.is_transit for a in self.actions], dtype=bool)
        self.num_actions = len(self.actions)
        # Adapt Eq. 15 to the shared collision graph, whose spacing differs from
        # the paper's generated viewpoints. No additional metric cutoff is
        # introduced; each action still traverses only one legal edge.
        child_views = self.adj_matrix
        self.children_by_view = [
            np.flatnonzero(child_views[v, self.action_view_idx]) for v in range(env.N_views)
        ]
        # Eq. 20: coverage of the UNION of the supplied viewpoint set / its
        # size. Overlap is not summed repeatedly as in mean per-view gain.
        attainable = np.minimum(self.action_sample_masks.sum(axis=0), self.required_coverage)
        total_coverage = float(attainable.sum()) / (self.required_coverage * self.num_samples)
        self.c_std = total_coverage / max(1, self.num_actions)
        self.visit_counts = np.zeros(self.num_actions, dtype=np.int64)
        self.q_sums = np.zeros(self.num_actions, dtype=np.float64)
        self.expanded = np.zeros(self.num_actions, dtype=bool)
        self.path_actions: set[int] = set()
        self.current_action_idx: Optional[int] = None
        self.root_visits = 0
        self.last_search: dict = {}
        self.local_stall_guard_count = 0
        self.two_step_escape_start_count = 0
        self.two_step_escape_finish_count = 0
        self._two_step_escape_pending = False
        self._guard_last_execution_matches = False
        self._guard_observed_step = int(env.steps)
        self._guard_coverage_units = int(np.minimum(
            env.sample_coverage_counts.detach().cpu().numpy(), self.required_coverage
        ).sum())
        self._guard_precision = float(env.total_score.item())
        self._guard_seen_actions: dict[int, int] = {}
        self._guard_pending_action: Optional[int] = None
        self._guard_pending_step: Optional[int] = None
        self._guard_pending_visit_count: Optional[int] = None
        self.geometry_summary = {
            "retained_photo_actions": int((~self.action_is_transit).sum()),
            "transit_actions": int(self.action_is_transit.sum()),
            "coverage_feasible_samples": int((attainable >= self.required_coverage).sum()),
            "total_samples": self.num_samples,
            "real_angle_count": int(env.real_angle_count),
            "child_relation": self.child_relation,
            "initial_child_actions": int(sum(
                not (self.action_is_transit[i] and self.action_view_idx[i] == env.start_view_idx)
                for i in self.children_by_view[env.start_view_idx]
            )),
            "directed_child_view_edges": int((child_views & ~np.eye(env.N_views, dtype=bool)).sum()),
            "c_std": self.c_std,
        }

    def _add_action(self, view_idx: int, angle_idx: int, is_transit: bool):
        self.actions.append(ActionMeta(
            len(self.actions), view_idx, angle_idx, self.view_ids[view_idx],
            self.env.angle_ids[angle_idx], is_transit,
        ))

    def _search_state_from_env(self) -> SearchState:
        pairs = self.env.visited_pairs.detach().cpu().numpy().astype(bool)
        visited = pairs[self.action_view_idx, self.action_angle_idx] & ~self.action_is_transit
        counts = self.env.sample_coverage_counts.detach().cpu().numpy().astype(np.int32)
        return SearchState(int(self.env.current_view_idx.item()), counts, visited, self.current_action_idx)

    def _coverage_value(self, state: SearchState) -> float:
        return float(np.minimum(state.sample_counts, self.required_coverage).sum()) / (
            self.required_coverage * self.num_samples
        )

    def _is_coverage_complete(self, state: SearchState) -> bool:
        return bool(np.all(state.sample_counts >= self.required_coverage))

    def _candidate_actions(self, state: SearchState) -> np.ndarray:
        ids = self.children_by_view[state.current_view_idx]
        # Paper Eq. 15 defines another viewpoint as a child; other camera poses
        # at the same position are distinct viewpoints and remain candidates.
        if state.current_action_idx is not None:
            return ids[ids != state.current_action_idx]
        # The initial virtual root already represents home. OFF at that same
        # transit-only position is the root itself, not another viewpoint.
        return ids[~(self.action_is_transit[ids] & (self.action_view_idx[ids] == state.current_view_idx))]

    def _gains(self, state: SearchState, action_ids: np.ndarray) -> np.ndarray:
        needed = state.sample_counts < self.required_coverage
        gains = (self.action_sample_masks[action_ids] & needed).sum(axis=1).astype(np.float64)
        gains[state.visited_actions[action_ids]] = 0.0
        return gains / (self.required_coverage * self.num_samples)

    def _immediate_coverage_gain(self, state: SearchState, action_idx: int) -> float:
        return float(self._gains(state, np.asarray([action_idx]))[0])

    def _apply_action(self, state: SearchState, action_idx: int) -> SearchState:
        counts, visited = state.sample_counts.copy(), state.visited_actions.copy()
        if not self.action_is_transit[action_idx] and not visited[action_idx]:
            counts += self.action_sample_masks[action_idx]
            visited[action_idx] = True
        return SearchState(int(self.action_view_idx[action_idx]), counts, visited, action_idx)

    def _random_argmax(self, values: np.ndarray) -> int:
        # Only actual equality constitutes a paper argmax tie.
        return int(self.rng.choice(np.flatnonzero(values == np.max(values))))

    def _observe_completed_action(self, state: SearchState) -> int:
        """Return the length of an actual execution cycle with no task progress.

        Only a completed, valid env.step corresponding to the last proposal is
        recorded. A proposal alone is not a visit. K-capped sample units and
        weighted hemisphere precision define progress, including for OFF moves.
        A new gain resets the history; no fixed stall threshold is tuned.
        """
        self._guard_last_execution_matches = False
        step = int(self.env.steps)
        if step == self._guard_observed_step:
            return 0
        units = int(np.minimum(state.sample_counts, self.required_coverage).sum())
        precision = float(self.env.total_score.item())
        action_idx = self._guard_pending_action
        followed_proposal = (
            step == self._guard_observed_step + 1
            and self._guard_pending_step == self._guard_observed_step
            and action_idx is not None
            and state.current_view_idx == self.actions[action_idx].view_idx
            # Both shared environments increment visited_views only for valid
            # execution, including OFF. last_action_info keeps no valid flag.
            and int(self.env.visited_views[state.current_view_idx].item())
            == self._guard_pending_visit_count + 1
        )
        progressed = units > self._guard_coverage_units or precision > self._guard_precision
        self._guard_last_execution_matches = followed_proposal
        cycle_length = 0
        if not followed_proposal or progressed:
            self._guard_seen_actions.clear()
        if followed_proposal:
            if action_idx in self._guard_seen_actions:
                cycle_length = step - self._guard_seen_actions[action_idx]
            self._guard_seen_actions[action_idx] = step
        self._guard_observed_step = step
        self._guard_coverage_units = units
        self._guard_precision = precision
        self._guard_pending_action = None
        self._guard_pending_step = None
        self._guard_pending_visit_count = None
        return cycle_length

    def _two_step_bridge_indices(self, state: SearchState, children: np.ndarray) -> np.ndarray:
        """Indices of first-step children with a positive legal second action.

        Called only when every current child has zero hard coverage gain. This
        checks existence within exactly two actions, without accumulating gains
        or scoring distant targets. It does not simulate/update N/Q or use RNG.
        """
        eligible = []
        for local_idx, action_idx in enumerate(children):
            after = self._apply_action(state, int(action_idx))
            second = self._candidate_actions(after)
            if len(second) and np.any(self._gains(after, second) > 0.0):
                eligible.append(local_idx)
        return np.asarray(eligible, dtype=np.int64)

    def _simulate_from_child(self, root_state: SearchState, child_action_idx: int,
                             remaining_steps: int) -> SimulationResult:
        """Eq. 17/19: greedily simulate coverage, then return coverage per view."""
        start_value = self._coverage_value(root_state)
        state = self._apply_action(root_state, child_action_idx)
        path = [child_action_idx]
        seen = {(child_action_idx, state.visited_actions.tobytes())}
        reason = "step_budget"
        while len(path) < remaining_steps:
            if self._is_coverage_complete(state):
                reason = "coverage_complete"
                break
            children = self._candidate_actions(state)
            if not len(children):
                reason = "no_child_viewpoint"
                break
            gains = self._gains(state, children)
            action_idx = int(children[self._random_argmax(gains)])
            state = self._apply_action(state, action_idx)
            path.append(action_idx)
            signature = (action_idx, state.visited_actions.tobytes())
            if signature in seen:
                reason = "repeated_simulation_state"
                break
            seen.add(signature)
        if self._is_coverage_complete(state):
            reason = "coverage_complete"
        reward = (self._coverage_value(state) - start_value) / (len(path) * self.c_std)
        return SimulationResult(float(reward), path, reason)

    def _backpropagate(self, simulation: SimulationResult):
        # Algorithm 2, lines 30–34: update EACH simulated viewpoint absent from
        # the actual inspection path. Repeated appearances are the same node.
        for action_idx in set(simulation.path) - self.path_actions:
            self.visit_counts[action_idx] += 1
            self.q_sums[action_idx] += simulation.reward

    def _ive_scores(self, state: SearchState, children: np.ndarray) -> np.ndarray:
        visits = self.visit_counts[children]
        if np.any(visits <= 0):
            raise RuntimeError("IVE selection attempted before every child received a simulation")
        parent_visits = self.root_visits if state.current_action_idx is None else int(
            self.visit_counts[state.current_action_idx]
        )
        return (
            self.q_sums[children] / visits
            + self.cfg.c1 * np.sqrt(math.log(max(1, parent_visits)) / visits)
            + self.cfg.c2 * self._gains(state, children) / self.c_std
        )

    def choose_action(self, remaining_steps: int = 600):
        if remaining_steps < 1:
            raise PlannerStopped("step_budget")
        if self.env.phase == 1:
            self._two_step_escape_pending = False
            action = self.env.next_return_action()
            if action is None:
                raise PlannerStopped("no_return_path")
            return action, StepDecision("return", None, 0, self.child_relation, 0, None, None)
        if self.c_std <= 0:
            raise PlannerStopped("no_effective_viewpoints")
        state = self._search_state_from_env()
        cycle_length = self._observe_completed_action(state)
        finish_escape = self._two_step_escape_pending and self._guard_last_execution_matches
        self._two_step_escape_pending = False
        children = self._candidate_actions(state)
        if not len(children):
            raise PlannerStopped("no_child_viewpoint")
        simulations = []
        # Algorithm 2: expand every still-unexpanded child, simulate, and
        # backpropagate INSIDE this loop. N and Q persist between actual steps.
        for action_idx in self.rng.permutation(children[~self.expanded[children]]):
            action_idx = int(action_idx)
            simulation = self._simulate_from_child(state, action_idx, remaining_steps)
            self._backpropagate(simulation)
            self.expanded[action_idx] = True
            if state.current_action_idx is None:
                self.root_visits += 1
            simulations.append({"child": action_idx, "steps": len(simulation.path),
                                "stop_reason": simulation.stop_reason})
        scores = self._ive_scores(state, children)
        local_idx = self._random_argmax(scores)
        original_idx = int(children[local_idx])
        gains = self._gains(state, children)
        positive = np.flatnonzero(gains > 0.0)
        escape_stage = "none"
        escape_candidate_count = 0
        guard_triggered = bool(
            self.cfg.enable_local_stall_guard and cycle_length > 0
            and gains[local_idx] <= 0.0 and len(positive) > 0
        )
        if finish_escape and len(positive) > 0:
            # Complete the committed second action even if the zero-hard-gain
            # bridge improved precision and thus cleared the cycle detector.
            local_idx = int(positive[self._random_argmax(scores[positive])])
            escape_stage = "finish"
            self.two_step_escape_finish_count += 1
            guard_triggered = False
        elif guard_triggered:
            # One-hop eligibility filter only: retain the existing IVE scores,
            # statistics and simulation budget. No distant target or route.
            local_idx = int(positive[self._random_argmax(scores[positive])])
            self.local_stall_guard_count += 1
        elif (self.cfg.enable_local_stall_guard and self.cfg.enable_two_step_escape
              and cycle_length > 0 and len(positive) == 0 and remaining_steps >= 2):
            bridge = self._two_step_bridge_indices(state, children)
            if len(bridge):
                local_idx = int(bridge[self._random_argmax(scores[bridge])])
                escape_candidate_count = len(bridge)
                escape_stage = "start"
                self.two_step_escape_start_count += 1
                self._two_step_escape_pending = True
        selected_idx = int(children[local_idx])
        selected = self.actions[selected_idx]
        self.last_search = {
            "candidate_ids": children.tolist(),
            "simulations": simulations,
            "candidate_visits": self.visit_counts[children].tolist(),
            "ive_scores": scores.tolist(),
            "local_stall_cycle_detected": cycle_length > 0,
            "local_stall_guard_triggered": guard_triggered,
            "positive_gain_candidate_count": len(positive),
            "original_action_idx": original_idx,
            "detected_cycle_length": cycle_length,
            "two_step_escape_stage": escape_stage,
            "two_step_escape_candidate_count": escape_candidate_count,
        }
        self.path_actions.add(selected_idx)
        self.current_action_idx = selected_idx
        self._guard_pending_action = selected_idx
        self._guard_pending_step = int(self.env.steps)
        self._guard_pending_visit_count = int(self.env.visited_views[selected.view_idx].item())
        return (selected.view_id, selected.angle_id), StepDecision(
            f"ive_two_step_escape_{escape_stage}" if escape_stage != "none" else
            "ive_local_stall_guard" if guard_triggered else "ive",
            selected_idx, len(children), self.child_relation,
            len(simulations), float(scores[local_idx]),
            float(gains[local_idx]), cycle_length > 0, guard_triggered,
            len(positive), original_idx, cycle_length,
            escape_stage, escape_candidate_count,
        )


def evaluate_single_map(*args, **kwargs):
    """Compatibility with callers of the former combined baseline module."""
    from .evaluation import evaluate_single_map as evaluate
    return evaluate(*args, **kwargs)


def run_evaluation(*args, **kwargs):
    """Compatibility with callers of the former combined baseline module."""
    from .evaluation import run_evaluation as evaluate
    return evaluate(*args, **kwargs)
