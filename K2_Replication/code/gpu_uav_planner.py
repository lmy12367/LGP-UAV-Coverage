"""
gpu_uav_planner.py — V10.1 planner line

新增消融开关（全部通过构造函数传入）：
  enable_three_mode    — 三模式状态机 (Explore/Commit/Exit)
  enable_greedy_seed   — Greedy Seed 注入（5%种群）
  enable_tabu          — View + Pair 两级 Tabu
  enable_target_aware  — Target-Aware Seed（精确制导）

新增方法：
  _generate_target_aware_path() — BFS 精确制导路径
  _bfs_shortest_path()          — BFS 最短路径（沿邻接矩阵）

当开关关闭时的行为：
  enable_three_mode=False    → plan() 始终 explore 模式，不调用 _update_plan_mode
  enable_greedy_seed=False   → plan() 不注入 greedy path
  enable_tabu=False          → _apply_short_tabu / _apply_pair_tabu_to_angles 直接返回原值
  enable_target_aware=False  → plan() 不注入 target-aware path
"""

import torch
from coverage_target import K
from typing import Optional
from collections import deque

from lgp_scorer import (
    TensorizedLGPScorer,
    LGP_DIM_CONFIGS,
    get_feature_names,
    NUM_FEATURES as DEFAULT_NUM_FEATURES,
    NUM_REGISTERS as DEFAULT_NUM_REGISTERS,
)


# Sealed planner constants used by the formal A vs L9 comparison.
PAIR_REPEAT_PENALTY_STRICT = 600.0
PAIR_REPEAT_PENALTY_RELAXED = 300.0
LGP_GP_TERM_WEIGHT = 6000.0
LGP_CENTROID_PENALTY = 2500.0


class TensorizedGAPlanner:
    def __init__(
            self,
            env,
            policy_network,
            horizon=8,
            pop_size=512,
            generations=10,
            scorer_type: str = "human_linear",   # "human_linear" | "lgp"
            lgp_program: Optional[torch.Tensor] = None,
            lgp_num_features: int = 10,     # 3 | 7 | 9 | 10（仅 lgp 模式有效）
            # ── 消融实验开关 ──────────────────────────────
            enable_three_mode:   bool = False,
            enable_greedy_seed:  bool = False,
            enable_tabu:         bool = False,
            enable_target_aware: bool = False,
            enable_prefix_layering: bool = False,
            prefix_layer_steps: int = 3,
            prefix_layer_top_k: int = 3,
    ):
        self.env = env
        self.policy = policy_network
        self.horizon = horizon
        self.pop_size = pop_size
        self.generations = generations
        self.device = env.device
        if scorer_type == "linear":
            raise ValueError(
                "scorer_type='linear' is disabled in V10.2. "
                "The legacy old A-group path is tracked as linear = linear_A = old A-group. "
                "Use 'human_linear' or 'lgp' instead."
            )
        if scorer_type not in {"human_linear", "lgp"}:
            raise ValueError(
                f"Unsupported scorer_type={scorer_type!r}, expected 'human_linear' or 'lgp'."
            )
        self.scorer_type = scorer_type

        # 消融开关
        self.enable_three_mode   = enable_three_mode
        self.enable_greedy_seed  = enable_greedy_seed
        self.enable_tabu         = enable_tabu
        self.enable_target_aware = enable_target_aware
        self.enable_prefix_layering = enable_prefix_layering
        self.prefix_layer_steps = max(0, int(prefix_layer_steps))
        self.prefix_layer_top_k = max(1, int(prefix_layer_top_k))

        # Memory-Augmented Rolling GA state
        self.prev_best_path = None
        self.prev_expected_next_view = None
        self.prev_plan_hard_gain = 0.0
        self.prev_plan_dead_return = 0.0
        self.memory_cooldown = 0
        self.last_memory_reuse = False

        # Rolling-GA knobs
        self.seed_ratio = 0.03
        self.tail_resample_k = 2
        self.prefix_cross_ratio = 0.70
        self.local_mut_ratio = 0.15
        self.reuse_max_stagnation = 6
        self.max_dead_return_for_reuse = 1.0

        self.debug_rollinga = False
        self.debug_log_interval = 25
        self._plan_call_count = 0

        # 三模式状态机
        self._plan_mode = "explore"
        if env.N_samples <= 30:
            commit_threshold = max(0.92, 1.0 - (env.N_samples / 500.0))
        else:
            # 自适应: 保证剩余>=max(20, N*0.08)个样本时不进入commit
            min_remaining = max(20.0, env.N_samples * 0.08)
            commit_threshold = max(0.80, 1.0 - min_remaining / env.N_samples)
            # N=110: 0.818, N=248: 0.919, N=391: 0.949
        self._mode_enter_threshold = {"commit": commit_threshold, "exit": 0.96}
        self._mode_exit_threshold  = {"commit": commit_threshold - 0.05, "exit_stag": 5}

        # Tabu
        base_tabu = min(max(4, int(env.N_samples / 12.0)), 10)
        self.short_tabu_len   = base_tabu
        self.short_tabu_views = deque(maxlen=base_tabu)
        self.short_tabu_pairs = deque(maxlen=base_tabu * 2)
        self.short_tabu_hits  = 0

        # Greedy seed
        self.greedy_seed_ratio = 0.05
        self.greedy_seed_count = 0
        self.target_aware_seed_count = 0  # telemetry: target-aware seeds injected per plan() call

        # LGP scorer
        self.lgp_program = None
        self.lgp_scorer  = None
        self.lgp_num_features  = lgp_num_features
        self.lgp_num_registers = DEFAULT_NUM_REGISTERS

        if scorer_type == "lgp":
            assert lgp_program is not None, "scorer_type='lgp' requires lgp_program tensor"
            assert lgp_program.dtype == torch.long

            # 根据 lgp_num_features 确定正确的 num_registers
            cfg = LGP_DIM_CONFIGS.get(lgp_num_features)
            if cfg is None:
                raise ValueError(f"Unsupported lgp_num_features={lgp_num_features}, must be 3/7/9/10")
            self.lgp_num_features  = cfg["num_features"]
            self.lgp_num_registers = cfg["num_registers"]

            self.lgp_program = lgp_program.to(self.device)
            self.lgp_scorer  = TensorizedLGPScorer(
                num_registers=self.lgp_num_registers,
                num_features=self.lgp_num_features,
                device=self.device,
            )

    # ══════════════════════════════════════════════════════════
    # Tabu 管理
    # ══════════════════════════════════════════════════════════

    def reset_short_tabu(self):
        base_tabu = min(max(4, int(self.env.N_samples / 12.0)), 10)
        self.short_tabu_len   = base_tabu
        self.short_tabu_views = deque(maxlen=base_tabu)
        self.short_tabu_pairs = deque(maxlen=base_tabu * 2)
        self.short_tabu_hits  = 0
        self._plan_mode       = "explore"
        self.greedy_seed_count = 0
        self.target_aware_seed_count = 0

    def update_short_tabu(self, view_idx: int, angle_idx: int,
                          zero_gain: bool, dead_return: bool, residual_after: float):
        if not self.enable_tabu:
            return
        is_bad = zero_gain or dead_return or (residual_after <= 1e-6)
        if is_bad:
            v = int(view_idx)
            if v not in self.short_tabu_views:
                self.short_tabu_views.append(v)
            pair = (int(view_idx), int(angle_idx))
            if pair not in self.short_tabu_pairs:
                self.short_tabu_pairs.append(pair)

    def _update_plan_mode(self, stagnation_steps: int):
        constraint_ratio = float(
            (self.env.sample_coverage_counts >= K).sum().item()
        ) / max(1.0, float(self.env.N_samples))

        if self._plan_mode == "explore":
            if constraint_ratio >= self._mode_enter_threshold["commit"]:
                self._plan_mode = "commit"
        elif self._plan_mode == "commit":
            if constraint_ratio < self._mode_exit_threshold["commit"]:
                self._plan_mode = "explore"
            elif constraint_ratio >= self._mode_enter_threshold["exit"] and stagnation_steps >= 10:
                self._plan_mode = "exit"
        elif self._plan_mode == "exit":
            if stagnation_steps < self._mode_exit_threshold["exit_stag"]:
                self._plan_mode = "commit"
        return self._plan_mode

    def _adaptive_control(self, stagnation_steps: int, mode: str):
        if mode == "exit":
            return 6, 0.0

        base_horizon = self.horizon
        if mode == "commit":
            base_horizon = min(int(self.horizon * 1.5), 20)

        if stagnation_steps >= 8:
            base_horizon = min(base_horizon + 4, 24)
        if stagnation_steps >= 16:
            base_horizon = min(base_horizon + 8, 32)

        mutation_boost = 0.0
        if stagnation_steps >= 8:
            mutation_boost = 0.10
        if stagnation_steps >= 16:
            mutation_boost = 0.20
        if mode == "commit":
            mutation_boost += 0.05

        base_tabu = min(max(4, int(self.env.N_samples / 12.0)), 10)
        if mode == "commit":
            base_tabu = min(base_tabu + 2, 12)
        if self.env.N_samples <= 30:
            base_tabu = min(base_tabu, 4)
        self.short_tabu_views = deque(self.short_tabu_views, maxlen=base_tabu)
        self.short_tabu_pairs = deque(self.short_tabu_pairs, maxlen=base_tabu * 2)

        return base_horizon, mutation_boost

    def _apply_short_tabu(self, neigh_mask, curr_views, prev_views):
        """View-level tabu。enable_tabu=False 时直接返回原始 mask。"""
        if not self.enable_tabu:
            return neigh_mask
        if len(self.short_tabu_views) == 0:
            return neigh_mask
        if self.env.N_samples <= 30:
            return neigh_mask

        tabu_idx = torch.tensor(list(self.short_tabu_views), dtype=torch.long, device=self.device)
        orig_mask = neigh_mask.clone()
        neigh_mask[:, tabu_idx] = False
        self.short_tabu_hits += 1

        dead_rows = ~neigh_mask.any(dim=1)
        if dead_rows.any():
            neigh_mask[dead_rows] = orig_mask[dead_rows]
        return neigh_mask

    def _apply_pair_tabu_to_angles(self, views, logits):
        """Pair-level tabu。enable_tabu=False 时直接返回原始 logits。"""
        if not self.enable_tabu:
            return logits
        if len(self.short_tabu_pairs) == 0:
            return logits
        if self.env.N_samples <= 30:
            return logits

        orig_logits = logits.clone()
        for v_tabu, a_tabu in self.short_tabu_pairs:
            mask = (views == v_tabu)
            if mask.any() and a_tabu < logits.shape[1]:
                logits[mask, a_tabu] = -1e9

        all_blocked = (logits <= -1e8).all(dim=1)
        if all_blocked.any():
            logits[all_blocked] = orig_logits[all_blocked]
        return logits

    # ══════════════════════════════════════════════════════════
    # BFS 最短路径（沿邻接矩阵）
    # ══════════════════════════════════════════════════════════

    def _bfs_shortest_path(self, start: int, goal: int) -> list:
        """
        BFS 在邻接矩阵上找从 start 到 goal 的最短路径。
        返回路径节点列表（含 start 和 goal），找不到则返回 []。
        """
        if start == goal:
            return [start]

        N = self.env.N_views
        visited = [False] * N
        parent  = [-1]    * N
        queue   = deque()

        visited[start] = True
        queue.append(start)

        adj = self.env.adj_matrix  # [N_views, N_views] bool

        while queue:
            curr = queue.popleft()
            # 取邻居（避免重复调用 nonzero）
            neighbors = torch.nonzero(adj[curr], as_tuple=False).view(-1).tolist()
            for nxt in neighbors:
                if not visited[nxt]:
                    visited[nxt] = True
                    parent[nxt]  = curr
                    if nxt == goal:
                        # 回溯路径
                        path = []
                        node = goal
                        while node != -1:
                            path.append(node)
                            node = parent[node]
                        path.reverse()
                        return path
                    queue.append(nxt)

        return []  # 不可达

    # ══════════════════════════════════════════════════════════
    # Target-Aware Seed
    # ══════════════════════════════════════════════════════════

    def _generate_target_aware_path(self, start_view: int, h_len: int) -> Optional[torch.Tensor]:
        """
        View-driven 精确制导路径生成（残局补丁，commit 阶段才触发）。
        返回 [h_len, 2] 路径，或 None（无可达目标或已全覆盖时）。

        算法（view-driven，不是 sample-driven）：
        1. 确认存在 unsatisfied samples（coverage < K），否则 None
        2. 找所有 view_residual_gain > 0 的 candidate views
           （view-driven：直接找对当前状态有收益的视点，不从 sample 反推）
        3. 按到当前 view 的物理距离从近到远排序
        4. 遍历前 5 个候选，找第一个 BFS 可达的目标 view
        5. BFS 路径中途步骤用 off_angle（只走路不拍照）
        6. 到达目标 view 时换最优 angle 拍照
        7. 剩余 horizon 步贪心填充（排除 prev 避免 oscillation）
        """
        if not self.enable_target_aware:
            return None

        unsat_mask = self.env.sample_coverage_counts < K
        if not unsat_mask.any():
            return None

        _, _, view_res_gain = self.env.compute_view_residual_gain()

        # 找有收益的 view（能覆盖 unsatisfied samples）
        candidate_views = torch.nonzero(view_res_gain > 0, as_tuple=False).view(-1)
        if candidate_views.numel() == 0:
            return None

        # 按到当前 view 的物理距离排序
        curr_coord  = self.env.view_coords[start_view]
        cand_coords = self.env.view_coords[candidate_views]
        dists = torch.norm(cand_coords - curr_coord.unsqueeze(0), dim=1)
        sorted_idx = torch.argsort(dists)

        # 选前几个候选，找第一个 BFS 可达的
        target_view = None
        bfs_path    = []
        for i in sorted_idx[:min(5, len(sorted_idx))].tolist():
            tv = int(candidate_views[i].item())
            if tv == start_view:
                target_view = tv
                bfs_path    = [tv]
                break
            path = self._bfs_shortest_path(start_view, tv)
            if path:
                target_view = tv
                bfs_path    = path
                break

        if target_view is None or not bfs_path:
            return None

        # 构建路径张量 [h_len, 2]
        result = torch.zeros((h_len, 2), dtype=torch.long, device=self.device)
        pair_hard_gain, pair_surface_gain, _ = self.env.compute_view_residual_gain()

        # 填充 BFS 路径段（去掉第一个节点，它是当前位置）
        bfs_steps = bfs_path[1:]  # 从第一步开始
        h = 0
        for v in bfs_steps:
            if h >= h_len:
                break
            # 路径中间用 off_angle（不拍照，只走路）
            result[h, 0] = v
            result[h, 1] = self.env.off_angle_idx
            h += 1

        # 到达目标 view 后，替换最后一步的 angle 为最优拍照
        if h > 0 and bfs_steps:
            final_v = bfs_steps[min(len(bfs_steps) - 1, h_len - 1)]
            if final_v < self.env.N_views:
                h_target = min(len(bfs_steps) - 1, h_len - 1)
                phase_mask  = self.env.get_phase_angle_mask()[final_v]
                hard  = pair_hard_gain[final_v]
                surf  = pair_surface_gain[final_v]
                is_repeat = self.env.visited_pairs[final_v].float()
                angle_score = 11.0 * hard + 0.7 * surf - PAIR_REPEAT_PENALTY_STRICT * is_repeat
                angle_score = torch.where(phase_mask, angle_score, torch.full_like(angle_score, -1e9))
                best_angle  = int(torch.argmax(angle_score).item())
                result[h_target, 1] = best_angle

        # 剩余步骤：贪心填充（排除 prev，避免来回 oscillation）
        if h < h_len:
            curr = int(result[h - 1, 0].item()) if h > 0 else start_view
            prev = start_view
            for hh in range(h, h_len):
                neighbors = self.env.adj_matrix[curr].clone()
                neighbors[curr] = False
                # 排除上一步，与 _generate_greedy_path 行为对齐
                if prev != curr:
                    has_other = neighbors.sum() > 1
                    if has_other:
                        neighbors[prev] = False
                valid_n = torch.nonzero(neighbors, as_tuple=False).view(-1)
                if valid_n.numel() == 0:
                    result[hh, 0] = curr
                    result[hh, 1] = self.env.off_angle_idx
                    continue

                scores = view_res_gain[valid_n] - 0.5 * self.env.energy_matrix[curr, valid_n]
                best_v = int(valid_n[torch.argmax(scores)].item())

                phase_mask  = self.env.get_phase_angle_mask()[best_v]
                hard  = pair_hard_gain[best_v]
                surf  = pair_surface_gain[best_v]
                is_rep = self.env.visited_pairs[best_v].float()
                angle_score = 11.0 * hard + 0.7 * surf - PAIR_REPEAT_PENALTY_RELAXED * is_rep
                angle_score = torch.where(phase_mask, angle_score, torch.full_like(angle_score, -1e9))
                best_a = int(torch.argmax(angle_score).item())

                result[hh, 0] = best_v
                result[hh, 1] = best_a
                prev = curr
                curr = best_v

        return result

    # ══════════════════════════════════════════════════════════
    # Greedy actions
    # ══════════════════════════════════════════════════════════

    def _greedy_next_action(self):
        curr = int(self.env.current_view_idx.item())
        pair_hard_gain, pair_surface_gain, view_res_gain = self.env.compute_view_residual_gain()

        neighbors = torch.nonzero(self.env.adj_matrix[curr], as_tuple=False).view(-1)
        if neighbors.numel() == 0:
            v_id = self.env.view_points[curr]["id"]
            return (v_id, self.env.off_angle_id)

        scores = view_res_gain[neighbors]
        unsat_mask = self.env.sample_coverage_counts < K
        if unsat_mask.any():
            centroid = self.env.sample_coords[unsat_mask].mean(dim=0)
            neigh_coords = self.env.view_coords[neighbors]
            dist_to_centroid = torch.norm(neigh_coords - centroid.unsqueeze(0), dim=1)
            proximity_bonus = 1.0 - dist_to_centroid / (self.env.max_scene_dist + 1e-6)
            scores = scores + proximity_bonus * 5.0

        best_neigh_idx = torch.argmax(scores)
        best_view = int(neighbors[best_neigh_idx].item())

        phase_mask = self.env.get_phase_angle_mask()[best_view]
        hard = pair_hard_gain[best_view]
        surf = pair_surface_gain[best_view]
        is_repeat = self.env.visited_pairs[best_view].float()
        angle_score = 11.0 * hard + 0.7 * surf - PAIR_REPEAT_PENALTY_STRICT * is_repeat
        angle_score = torch.where(phase_mask, angle_score, torch.full_like(angle_score, -1e9))
        best_angle = int(torch.argmax(angle_score).item())

        v_id = self.env.view_points[best_view]["id"]
        a_id = self.env.angle_ids[best_angle]
        return (v_id, a_id)

    def _generate_greedy_path(self, start_view: int, h_len: int, temperature: float = 0.0, cached_gains=None):
        path = torch.zeros((h_len, 2), dtype=torch.long, device=self.device)
        curr = start_view
        prev = curr

        if cached_gains is not None:
            pair_hard_gain, pair_surface_gain, view_res_gain = cached_gains
        else:
            pair_hard_gain, pair_surface_gain, view_res_gain = self.env.compute_view_residual_gain()

        local_visited = torch.zeros(self.env.N_views, self.env.N_angles, dtype=torch.bool, device=self.device)
        local_visited |= self.env.visited_pairs

        for h in range(h_len):
            neighbors = self.env.adj_matrix[curr].clone()
            neighbors[curr] = False
            if prev != curr:
                neighbors[prev] = False

            valid_neighbors = torch.nonzero(neighbors, as_tuple=False).view(-1)
            if valid_neighbors.numel() == 0:
                path[h, 0] = curr
                path[h, 1] = self.env.off_angle_idx
                continue

            n_gain    = view_res_gain[valid_neighbors]
            n_energy  = self.env.energy_matrix[curr, valid_neighbors]
            n_revisit = (self.env.visited_views[valid_neighbors] > 0).float()
            # 大图revisit惩罚降低，避免绕远路（四方共识）
            revisit_penalty = 200.0 if self.env.N_samples <= 110 else 90.0
            view_score = 11.0 * n_gain - 1.75 * n_energy - revisit_penalty * n_revisit

            if temperature <= 0.0:
                best_idx = torch.argmax(view_score)
            else:
                probs = torch.softmax(view_score / max(temperature, 0.01), dim=0)
                best_idx = torch.multinomial(probs, 1).squeeze()

            next_view = int(valid_neighbors[best_idx].item())

            phase_mask  = self.env.get_phase_angle_mask()[next_view]
            hard = pair_hard_gain[next_view]
            surf = pair_surface_gain[next_view]
            is_repeat = local_visited[next_view].float()
            angle_score = (
                11.0 * hard + 0.7 * surf
                - (
                    PAIR_REPEAT_PENALTY_STRICT
                    if self.env.N_samples <= 110 else PAIR_REPEAT_PENALTY_RELAXED
                ) * is_repeat
                - 200.0 * (hard < 0.01).float() * (self.env.visited_views[next_view] > 0).float()
                - 80.0  * (view_res_gain[next_view] < 0.01).float()
            )
            angle_score = torch.where(phase_mask, angle_score, torch.full_like(angle_score, -1e9))

            if not phase_mask.any():
                best_angle = int(self.env.off_angle_idx)
            elif temperature <= 0.0:
                best_angle = int(torch.argmax(angle_score).item())
            else:
                a_probs = torch.softmax(angle_score / max(temperature, 0.01), dim=0)
                best_angle = int(torch.multinomial(a_probs, 1).squeeze().item())

            path[h, 0] = next_view
            path[h, 1] = best_angle
            local_visited[next_view, best_angle] = True
            prev = curr
            curr = next_view

        return path

    # ══════════════════════════════════════════════════════════
    # Coverage phase tracker（不变，原样保留）
    # ══════════════════════════════════════════════════════════

    def _update_coverage_phase_tracker(self, views, angles, samp_counts, visited_pairs_track, in_dynamic_phase1):
        bsz = views.shape[0]
        arange_b = torch.arange(bsz, device=self.device)

        is_photo    = (angles != self.env.off_angle_idx) & ~in_dynamic_phase1
        is_new_pair = ~visited_pairs_track[arange_b, views, angles] & is_photo

        new_samp_hits = self.env.vis_sample[views, angles] & is_new_pair.unsqueeze(-1)
        samp_counts  += new_samp_hits.int()
        visited_pairs_track[arange_b, views, angles] |= is_photo

        just_completed = ~in_dynamic_phase1 & (samp_counts >= K).all(dim=1)
        in_dynamic_phase1 = in_dynamic_phase1 | just_completed

        return samp_counts, visited_pairs_track, in_dynamic_phase1

    def _init_dynamic_phase_tracker(self, batch_size: int):
        samp_counts         = self.env.sample_coverage_counts.unsqueeze(0).expand(batch_size, -1).clone()
        visited_pairs_track = self.env.visited_pairs.unsqueeze(0).expand(batch_size, -1, -1).clone()
        in_dynamic_phase1   = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        return samp_counts, visited_pairs_track, in_dynamic_phase1

    def _advance_dynamic_phase_tracker_over_prefix(self, prefix_paths, samp_counts, visited_pairs_track, in_dynamic_phase1):
        if prefix_paths.numel() == 0:
            return samp_counts, visited_pairs_track, in_dynamic_phase1
        prefix_len = prefix_paths.shape[1]
        for h in range(prefix_len):
            samp_counts, visited_pairs_track, in_dynamic_phase1 = self._update_coverage_phase_tracker(
                prefix_paths[:, h, 0], prefix_paths[:, h, 1], samp_counts, visited_pairs_track, in_dynamic_phase1,
            )
        return samp_counts, visited_pairs_track, in_dynamic_phase1

    # ══════════════════════════════════════════════════════════
    # Angle & view sampling
    # ══════════════════════════════════════════════════════════

    def _sample_angles_for_views(self, views, pair_hard_gain, pair_surface_gain,
                                  _force_off_mask=None, _intra_visited_pairs=None):
        phase_mask = self.env.get_phase_angle_mask()[views]
        hard = pair_hard_gain[views]
        surf = pair_surface_gain[views]

        if _intra_visited_pairs is not None:
            arange_b = torch.arange(views.shape[0], device=self.device)
            is_repeat = _intra_visited_pairs[arange_b, views].float()
            intra_mask = _intra_visited_pairs[arange_b, views]
            hard = torch.where(intra_mask, torch.zeros_like(hard), hard)
            surf = torch.where(intra_mask, torch.zeros_like(surf), surf)
        else:
            is_repeat = self.env.visited_pairs[views].float()

        is_off = torch.zeros_like(hard)
        is_off[:, self.env.off_angle_idx] = 1.0
        total_gain = 11.0 * hard + 0.7 * surf - PAIR_REPEAT_PENALTY_RELAXED * is_repeat
        total_gain = torch.where(is_off.bool(), torch.zeros_like(total_gain), total_gain)
        logits = torch.where(phase_mask, total_gain, torch.full_like(total_gain, -1e9))

        # Pair-level tabu（enable_tabu=False 时 _apply_pair_tabu_to_angles 直接返回）
        logits = self._apply_pair_tabu_to_angles(views, logits)

        if _force_off_mask is not None and _force_off_mask.any():
            phase1_logits = torch.full_like(logits, -1e9)
            phase1_logits[:, self.env.off_angle_idx] = 0.0
            logits = torch.where(
                _force_off_mask.unsqueeze(1).expand_as(logits),
                phase1_logits, logits,
            )

        valid_rows = phase_mask.any(dim=1)
        sampled = torch.full((views.shape[0],), int(self.env.off_angle_idx), dtype=torch.long, device=self.device)

        if valid_rows.any():
            probs = torch.softmax(logits[valid_rows], dim=1)
            sampled[valid_rows] = torch.multinomial(probs, num_samples=1).squeeze(1)

        return sampled

    def _sample_next_views(self, curr_views, prev_views, pair_hard_gain, pair_surface_gain,
                            _force_return_mask=None, _horizon_visit_counts=None, _disable_stay: bool = False):
        bsz = curr_views.shape[0]
        next_views = curr_views.clone()
        arange_b   = torch.arange(bsz, device=self.device)

        neigh_mask = self.env.adj_matrix[curr_views].clone()
        neigh_mask[arange_b, curr_views] = False

        has_other_options = (neigh_mask.sum(dim=1) > 1)
        can_tabu          = has_other_options & (prev_views != curr_views)
        neigh_mask[arange_b[can_tabu], prev_views[can_tabu]] = False

        # View-level tabu（enable_tabu=False 时直接返回原始 mask）
        neigh_mask = self._apply_short_tabu(neigh_mask, curr_views, prev_views)

        residual_gain    = (11.0 * pair_hard_gain + 0.7 * pair_surface_gain).sum(dim=1)
        neighbor_gain    = residual_gain.unsqueeze(0).repeat(bsz, 1)
        neighbor_energy  = self.env.energy_matrix[curr_views]
        neighbor_repeat  = self.env.visited_views.float().unsqueeze(0).repeat(bsz, 1)
        return_bias      = self.env.return_dist.unsqueeze(0).repeat(bsz, 1)
        dead_neighbor_penalty = (neighbor_gain <= 1e-6).float() * 150.0

        horizon_revisit_penalty = torch.zeros_like(neighbor_gain)
        if _horizon_visit_counts is not None:
            horizon_revisit_penalty = _horizon_visit_counts.float() * 120.0

        move_score = (
            1.25 * neighbor_gain
            - 1.75 * neighbor_energy
            - 70.0 * neighbor_repeat
            - 0.42 * return_bias
            - dead_neighbor_penalty
            - horizon_revisit_penalty
        )

        # Commit mode: centroid attraction（enable_three_mode=False 时 _plan_mode 永远是 explore）
        if self._plan_mode == "commit" and self._cached_centroid_attraction is not None:
            move_score = move_score + 0.8 * self._cached_centroid_attraction.unsqueeze(0).repeat(bsz, 1) * 100.0

        valid_rows = neigh_mask.any(dim=1)
        if valid_rows.any():
            masked_score = torch.where(
                neigh_mask[valid_rows],
                move_score[valid_rows],
                torch.full_like(move_score[valid_rows], -1e9),
            )
            probs   = torch.softmax(masked_score, dim=1)
            sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
            next_views[valid_rows] = sampled

        no_move_rows = ~valid_rows
        if no_move_rows.any():
            next_views[no_move_rows] = curr_views[no_move_rows]

        if not _disable_stay:
            stay_gain    = residual_gain[curr_views]
            stay_allowed = stay_gain > 2.5
            stay_prob    = torch.clamp(stay_gain / 25.0, min=0.0, max=0.35)
            do_stay      = stay_allowed & (torch.rand(bsz, device=self.device) < stay_prob)
            if _force_return_mask is not None:
                do_stay = do_stay & (~_force_return_mask)
            next_views = torch.where(do_stay, curr_views, next_views)

        if _force_return_mask is not None and _force_return_mask.any():
            return_nxt  = self.env.return_next[curr_views]
            valid_return = (return_nxt >= 0) & _force_return_mask
            next_views  = torch.where(valid_return, return_nxt, next_views)

        return next_views

    def _sample_prefix_layered_next_views(
            self,
            curr_views,
            prev_views,
            pair_hard_gain,
            pair_surface_gain,
            layer_ranks,
            _force_return_mask=None,
            _horizon_visit_counts=None,
    ):
        bsz = curr_views.shape[0]
        next_views = curr_views.clone()
        arange_b   = torch.arange(bsz, device=self.device)

        neigh_mask = self.env.adj_matrix[curr_views].clone()
        neigh_mask[arange_b, curr_views] = False

        has_other_options = (neigh_mask.sum(dim=1) > 1)
        can_tabu          = has_other_options & (prev_views != curr_views)
        neigh_mask[arange_b[can_tabu], prev_views[can_tabu]] = False

        neigh_mask = self._apply_short_tabu(neigh_mask, curr_views, prev_views)

        residual_gain    = (11.0 * pair_hard_gain + 0.7 * pair_surface_gain).sum(dim=1)
        neighbor_gain    = residual_gain.unsqueeze(0).repeat(bsz, 1)
        neighbor_energy  = self.env.energy_matrix[curr_views]
        neighbor_repeat  = self.env.visited_views.float().unsqueeze(0).repeat(bsz, 1)
        return_bias      = self.env.return_dist.unsqueeze(0).repeat(bsz, 1)
        dead_neighbor_penalty = (neighbor_gain <= 1e-6).float() * 150.0

        horizon_revisit_penalty = torch.zeros_like(neighbor_gain)
        if _horizon_visit_counts is not None:
            horizon_revisit_penalty = _horizon_visit_counts.float() * 120.0

        move_score = (
            1.25 * neighbor_gain
            - 1.75 * neighbor_energy
            - 70.0 * neighbor_repeat
            - 0.42 * return_bias
            - dead_neighbor_penalty
            - horizon_revisit_penalty
        )

        if self._plan_mode == "commit" and self._cached_centroid_attraction is not None:
            move_score = move_score + 0.8 * self._cached_centroid_attraction.unsqueeze(0).repeat(bsz, 1) * 100.0

        valid_rows = neigh_mask.any(dim=1)
        if valid_rows.any():
            masked_score = torch.where(
                neigh_mask[valid_rows],
                move_score[valid_rows],
                torch.full_like(move_score[valid_rows], -1e9),
            )
            active_top_k = max(1, min(self.prefix_layer_top_k, int(masked_score.shape[1])))
            topk_indices = torch.topk(masked_score, k=active_top_k, dim=1).indices
            valid_counts = neigh_mask[valid_rows].sum(dim=1).to(dtype=torch.long)
            safe_counts = torch.clamp(valid_counts, min=1)
            rank_choices = torch.remainder(layer_ranks[valid_rows].to(dtype=torch.long), safe_counts)
            row_idx = torch.arange(topk_indices.shape[0], device=self.device)
            next_views[valid_rows] = topk_indices[row_idx, rank_choices]

        no_move_rows = ~valid_rows
        if no_move_rows.any():
            next_views[no_move_rows] = curr_views[no_move_rows]

        if _force_return_mask is not None and _force_return_mask.any():
            return_nxt  = self.env.return_next[curr_views]
            valid_return = (return_nxt >= 0) & _force_return_mask
            next_views  = torch.where(valid_return, return_nxt, next_views)

        return next_views

    # ══════════════════════════════════════════════════════════
    # Population init & repair（原样保留）
    # ══════════════════════════════════════════════════════════

    def _should_reuse_memory(self, start_view_idx: int, stagnation_steps: int) -> bool:
        return bool(
            self.prev_best_path is not None
            and self.prev_expected_next_view is not None
            and int(start_view_idx) == int(self.prev_expected_next_view)
            and self.env.phase == 0
            and self.memory_cooldown <= 0
            and stagnation_steps < self.reuse_max_stagnation
            and float(self.prev_plan_dead_return) <= self.max_dead_return_for_reuse
        )

    def _init_population(self, start_view_idx: int, custom_horizon=None, stagnation_steps: int = 0):
        h_len = custom_horizon if custom_horizon else self.horizon
        pop       = torch.zeros((self.pop_size, h_len, 2), dtype=torch.long, device=self.device)
        curr_views = torch.full((self.pop_size,), int(start_view_idx), dtype=torch.long, device=self.device)
        prev_views = curr_views.clone()

        pair_hard_gain, pair_surface_gain, _ = self.env.compute_view_residual_gain()

        _do_dyn = (self.env.phase == 0)
        if _do_dyn:
            _sc, _vp, _dp1 = self._init_dynamic_phase_tracker(self.pop_size)
            _hvc = torch.zeros(self.pop_size, self.env.N_views, dtype=torch.int32, device=self.device)

        prefix_layer_steps = 0
        prefix_layer_ranks = None
        if self.enable_prefix_layering and self.env.phase == 0 and h_len > 0:
            prefix_layer_steps = min(self.prefix_layer_steps, h_len)
            if prefix_layer_steps > 0:
                prefix_layer_ranks = torch.remainder(
                    torch.randperm(self.pop_size, device=self.device),
                    self.prefix_layer_top_k,
                )

        for h in range(h_len):
            if self.env.phase == 1:
                nxt = self.env.get_shortest_return_next_view(int(curr_views[0].item()))
                if nxt is None:
                    next_views  = curr_views.clone()
                else:
                    next_views  = torch.full_like(curr_views, nxt)
                next_angles = torch.full_like(curr_views, self.env.off_angle_idx)
            else:
                if prefix_layer_steps > 0 and h < prefix_layer_steps:
                    next_views = self._sample_prefix_layered_next_views(
                        curr_views,
                        prev_views,
                        pair_hard_gain,
                        pair_surface_gain,
                        prefix_layer_ranks,
                        _force_return_mask=_dp1 if _do_dyn else None,
                        _horizon_visit_counts=_hvc if _do_dyn else None,
                    )
                else:
                    next_views  = self._sample_next_views(
                        curr_views, prev_views, pair_hard_gain, pair_surface_gain,
                        _force_return_mask=_dp1 if _do_dyn else None,
                        _horizon_visit_counts=_hvc if _do_dyn else None,
                    )
                next_angles = self._sample_angles_for_views(
                    next_views, pair_hard_gain, pair_surface_gain,
                    _force_off_mask=_dp1 if _do_dyn else None,
                    _intra_visited_pairs=_vp if _do_dyn else None,
                )

            pop[:, h, 0] = next_views
            pop[:, h, 1] = next_angles

            if _do_dyn:
                _sc, _vp, _dp1 = self._update_coverage_phase_tracker(next_views, next_angles, _sc, _vp, _dp1)
                _hvc[torch.arange(self.pop_size, device=self.device), next_views] += 1

            prev_views = curr_views
            curr_views = next_views

        reuse = self._should_reuse_memory(start_view_idx, stagnation_steps)
        self.last_memory_reuse = reuse
        if not reuse:
            return pop

        shifted = self.prev_best_path[1:].clone()
        if shifted.shape[0] > h_len:
            seed_path = shifted[:h_len].clone()
        else:
            seed_path = torch.zeros((h_len, 2), dtype=torch.long, device=self.device)
            if shifted.shape[0] > 0:
                seed_path[:shifted.shape[0]] = shifted

            fill_start = int(shifted.shape[0])
            if fill_start < h_len:
                fill_len  = h_len - fill_start
                fill_prev = torch.full((1,), int(start_view_idx), dtype=torch.long, device=self.device)
                fill_curr = fill_prev.clone() if fill_start == 0 else seed_path[fill_start - 1, 0].view(1)
                if fill_start >= 2:
                    fill_prev = seed_path[fill_start - 2, 0].view(1)
                elif fill_start == 1:
                    fill_prev = torch.full((1,), int(start_view_idx), dtype=torch.long, device=self.device)

                if _do_dyn:
                    _fill_sc, _fill_vp, _fill_dp1 = self._init_dynamic_phase_tracker(1)
                    _fill_hvc = torch.zeros(1, self.env.N_views, dtype=torch.int32, device=self.device)
                    if fill_start > 0:
                        _fill_sc, _fill_vp, _fill_dp1 = self._advance_dynamic_phase_tracker_over_prefix(
                            seed_path[:fill_start].unsqueeze(0), _fill_sc, _fill_vp, _fill_dp1,
                        )
                        for _ph in range(fill_start):
                            _fill_hvc[0, int(seed_path[_ph, 0].item())] += 1

                tail_paths = torch.zeros((1, fill_len, 2), dtype=torch.long, device=self.device)
                for h in range(fill_len):
                    nv = self._sample_next_views(
                        fill_curr, fill_prev, pair_hard_gain, pair_surface_gain,
                        _force_return_mask=_fill_dp1 if _do_dyn else None,
                        _horizon_visit_counts=_fill_hvc if _do_dyn else None,
                    )
                    na = self._sample_angles_for_views(
                        nv, pair_hard_gain, pair_surface_gain,
                        _force_off_mask=_fill_dp1 if _do_dyn else None,
                        _intra_visited_pairs=_fill_vp if _do_dyn else None,
                    )
                    tail_paths[:, h, 0] = nv
                    tail_paths[:, h, 1] = na
                    if _do_dyn:
                        _fill_sc, _fill_vp, _fill_dp1 = self._update_coverage_phase_tracker(nv, na, _fill_sc, _fill_vp, _fill_dp1)
                        _fill_hvc[torch.arange(1, device=self.device), nv] += 1
                    fill_prev = fill_curr
                    fill_curr = nv
                seed_path[fill_start:] = tail_paths[0]

        seed_path = self._repair_population_paths(seed_path.unsqueeze(0), start_view_idx)[0]
        num_seed  = max(1, int(self.pop_size * self.seed_ratio))
        tail_k    = min(self.tail_resample_k, h_len)

        if num_seed > 0:
            seeds = seed_path.unsqueeze(0).repeat(num_seed, 1, 1)
            if num_seed > 1 and tail_k > 0:
                prefix_len = h_len - tail_k
                var_prev   = torch.full((num_seed - 1,), int(start_view_idx), dtype=torch.long, device=self.device)
                var_curr   = var_prev.clone()

                if _do_dyn:
                    _seed_sc, _seed_vp, _seed_dp1 = self._init_dynamic_phase_tracker(num_seed - 1)
                    _seed_hvc = torch.zeros(num_seed - 1, self.env.N_views, dtype=torch.int32, device=self.device)

                if prefix_len > 0:
                    seeds[1:, :prefix_len] = seed_path[:prefix_len].unsqueeze(0).repeat(num_seed - 1, 1, 1)
                    var_curr = seeds[1:, prefix_len - 1, 0]
                    if prefix_len >= 2:
                        var_prev = seeds[1:, prefix_len - 2, 0]
                    if _do_dyn:
                        _seed_sc, _seed_vp, _seed_dp1 = self._advance_dynamic_phase_tracker_over_prefix(
                            seeds[1:, :prefix_len], _seed_sc, _seed_vp, _seed_dp1,
                        )
                        for _ph in range(prefix_len):
                            _seed_hvc[torch.arange(num_seed - 1, device=self.device), seeds[1:, _ph, 0]] += 1

                for h in range(prefix_len, h_len):
                    nv = self._sample_next_views(
                        var_curr, var_prev, pair_hard_gain, pair_surface_gain,
                        _force_return_mask=_seed_dp1 if _do_dyn else None,
                        _horizon_visit_counts=_seed_hvc if _do_dyn else None,
                    )
                    na = self._sample_angles_for_views(
                        nv, pair_hard_gain, pair_surface_gain,
                        _force_off_mask=_seed_dp1 if _do_dyn else None,
                        _intra_visited_pairs=_seed_vp if _do_dyn else None,
                    )
                    seeds[1:, h, 0] = nv
                    seeds[1:, h, 1] = na
                    if _do_dyn:
                        _seed_sc, _seed_vp, _seed_dp1 = self._update_coverage_phase_tracker(nv, na, _seed_sc, _seed_vp, _seed_dp1)
                        _seed_hvc[torch.arange(num_seed - 1, device=self.device), nv] += 1
                    var_prev = var_curr
                    var_curr = nv

            seeds = self._repair_population_paths(seeds, start_view_idx)
            pop[:num_seed] = seeds

        return pop

    def _compute_centroid_distance_norm(self, final_views):
        unsat_mask = self.env.sample_coverage_counts < K
        if not unsat_mask.any():
            return torch.zeros_like(final_views, dtype=torch.float32, device=self.device)
        centroid = self.env.sample_coords[unsat_mask].mean(dim=0)
        final_view_coords = self.env.view_coords[final_views]
        dists = torch.norm(final_view_coords - centroid, dim=1)
        return torch.clamp(dists / self.env.max_scene_dist, 0.0, 1.0)

    def _repair_population_paths(self, paths: torch.Tensor, start_view_idx: int) -> torch.Tensor:
        bsz, horizon, _ = paths.shape
        repaired = paths.clone()
        prev_views = torch.full((bsz,), int(start_view_idx), dtype=torch.long, device=self.device)
        phase_angle_mask = self.env.get_phase_angle_mask()

        _do_dyn = (self.env.phase == 0)
        if _do_dyn:
            _sc, _vp, _dp1 = self._init_dynamic_phase_tracker(bsz)

        for h in range(horizon):
            prop_v     = repaired[:, h, 0]
            prop_a     = repaired[:, h, 1]
            valid_move = self.env.adj_matrix[prev_views, prop_v]

            bad_move_rows = torch.nonzero(~valid_move, as_tuple=False).view(-1)
            if bad_move_rows.numel() > 0:
                prev = prev_views[bad_move_rows]
                neigh_mask = self.env.adj_matrix[prev].clone()
                neigh_mask[torch.arange(bad_move_rows.numel(), device=self.device), prev] = False
                fallback_mask = ~neigh_mask.any(dim=1)
                if fallback_mask.any():
                    neigh_mask[fallback_mask, prev[fallback_mask]] = True
                probs_v = neigh_mask.float()
                probs_v = probs_v / probs_v.sum(dim=1, keepdim=True)
                repaired[bad_move_rows, h, 0] = torch.multinomial(probs_v, num_samples=1).squeeze(1)

            fixed_v = repaired[:, h, 0]
            prop_a  = repaired[:, h, 1]

            if _do_dyn and _dp1.any():
                static_valid  = phase_angle_mask[fixed_v, prop_a]
                dynamic_valid = (prop_a == self.env.off_angle_idx)
                valid_a       = torch.where(_dp1, dynamic_valid, static_valid)
            else:
                valid_a = phase_angle_mask[fixed_v, prop_a]

            bad_a_rows = torch.nonzero(~valid_a, as_tuple=False).view(-1)
            if bad_a_rows.numel() > 0:
                base_angle_mask = phase_angle_mask[fixed_v[bad_a_rows]].float()
                if _do_dyn and _dp1.any():
                    dp1_in_bad = _dp1[bad_a_rows]
                    if dp1_in_bad.any():
                        phase1_only = torch.zeros_like(base_angle_mask)
                        phase1_only[:, self.env.off_angle_idx] = 1.0
                        base_angle_mask = torch.where(
                            dp1_in_bad.unsqueeze(1).expand_as(base_angle_mask),
                            phase1_only, base_angle_mask,
                        )
                row_sums  = base_angle_mask.sum(dim=1, keepdim=True)
                safe_sums = torch.where(row_sums > 0, row_sums, torch.ones_like(row_sums))
                base_angle_mask = base_angle_mask / safe_sums
                fallback_mask = (row_sums == 0).squeeze(-1)
                if fallback_mask.any():
                    base_angle_mask[fallback_mask, self.env.off_angle_idx] = 1.0
                repaired[bad_a_rows, h, 1] = torch.multinomial(base_angle_mask, num_samples=1).squeeze(1)

            if _do_dyn:
                _sc, _vp, _dp1 = self._update_coverage_phase_tracker(repaired[:, h, 0], repaired[:, h, 1], _sc, _vp, _dp1)

            prev_views = repaired[:, h, 0]

        return repaired

    # ══════════════════════════════════════════════════════════
    # Fitness computation
    # ══════════════════════════════════════════════════════════

    def _compute_fitness_linear(
            self, norm_constraints, norm_tail, norm_k, norm_score, b_finished_return,
            norm_energy, norm_dist, norm_photo, norm_zero, norm_repeat, norm_dead,
            norm_invalid, value_bonus, b_final_views,
    ) -> torch.Tensor:
        base = (
            norm_constraints * 18000.0 + norm_tail * 3600.0 + norm_k * 700.0
            + norm_score * 180.0 + b_finished_return * 2200.0
            - norm_energy * 18500.0 - norm_dist * 3200.0 - norm_photo * 2400.0
            - norm_zero * 25000.0 - norm_repeat * 30000.0 - norm_dead * 25000.0
            - norm_invalid * 45000.0 + value_bonus * 0.15
        )
        norm_centroid     = self._compute_centroid_distance_norm(b_final_views)
        dead_ret_hard     = torch.clamp(norm_dead   - 0.10, min=0.0) * 20000.0
        repeat_hard       = torch.clamp(norm_repeat - 0.08, min=0.0) * 16000.0
        zero_hard         = torch.clamp(norm_zero   - 0.08, min=0.0) * 16000.0
        tail_failure      = dead_ret_hard + repeat_hard + zero_hard
        long_path_penalty = torch.clamp(norm_photo - 0.88, min=0.0) * LGP_GP_TERM_WEIGHT
        fitness = base - LGP_CENTROID_PENALTY * norm_centroid - long_path_penalty - tail_failure
        catastrophic = ((norm_dead > 0.20) | (norm_repeat > 0.15) | (norm_zero > 0.15)).float()
        return fitness - catastrophic * 100000.0

    def _compute_fitness_human_linear(
            self,
            b_finished_return,
            norm_energy,
            norm_photo,
            norm_zero,
            norm_repeat,
            norm_dead,
            b_final_views,
            abs_photo_count,
            abs_energy,
    ) -> torch.Tensor:
        total_direction_pairs = float(self.env.static_angle_mask[:, :self.env.real_angle_count].sum().item())
        _, _, view_res_gain = self.env.compute_view_residual_gain()

        curr_view_gain_raw = view_res_gain[b_final_views] / max(1.0, float(self.env.N_samples))
        curr_view_gain_norm = torch.clamp(curr_view_gain_raw * 8.0, min=0.0, max=1.0)
        dead_return_ratio = torch.clamp(norm_dead, min=0.0, max=1.0)
        repeat_ratio = torch.clamp(norm_repeat, min=0.0, max=1.0)
        zero_gain_ratio = torch.clamp(norm_zero, min=0.0, max=1.0)
        energy_ratio = torch.clamp(abs_energy / self.env.tsp_baseline_energy, min=0.0, max=3.0)
        photo_ratio = torch.clamp(abs_photo_count / max(1.0, total_direction_pairs), min=0.0, max=1.5)
        centroid_drift = torch.clamp(self._compute_centroid_distance_norm(b_final_views), min=0.0, max=1.0)
        finished_return = b_finished_return.float()

        return (
            + 6.0 * curr_view_gain_norm
            - 3.5 * dead_return_ratio
            - 2.8 * repeat_ratio
            - 2.2 * zero_gain_ratio
            - 1.6 * energy_ratio
            - 1.0 * centroid_drift
            - 0.8 * photo_ratio
            + 0.6 * finished_return
        )

    def _compute_fitness_lgp(
            self, norm_constraints, norm_tail, norm_k, norm_score, b_finished_return,
            norm_energy, norm_dist, norm_photo, norm_zero, norm_repeat, norm_dead,
            norm_invalid, value_bonus, b_final_views,
            abs_photo_count, abs_score, abs_energy,
    ) -> torch.Tensor:
        norm_centroid = self._compute_centroid_distance_norm(b_final_views)
        scale = max(1.0, float(self.env.N_samples) / 30.0)

        # 关键原则：
        # LGP 版必须 = Linear skeleton / scale + gp_term
        # 这样 A vs L9 才是纯 scorer 对比。
        base = (
            norm_constraints * (18000.0 / scale)
            + norm_tail * (3600.0 / scale)
            + norm_k * (700.0 / scale)
            + norm_score * (180.0 / scale)
            + b_finished_return * (2200.0 / scale)
            - norm_energy * (18500.0 / scale)
            - norm_dist * (3200.0 / scale)
            - norm_photo * (2400.0 / scale)
            - norm_zero * (25000.0 / scale)
            - norm_repeat * (30000.0 / scale)
            - norm_dead * (25000.0 / scale)
            - norm_invalid * (45000.0 / scale)
            + value_bonus * (0.15 / scale)
        )

        dead_ret_hard = torch.clamp(norm_dead   - 0.10, min=0.0) * (20000.0 / scale)
        repeat_hard   = torch.clamp(norm_repeat - 0.08, min=0.0) * (16000.0 / scale)
        zero_hard     = torch.clamp(norm_zero   - 0.08, min=0.0) * (16000.0 / scale)
        tail_failure  = dead_ret_hard + repeat_hard + zero_hard

        total_direction_pairs = float(self.env.static_angle_mask[:, :self.env.real_angle_count].sum().item())
        map_total_precision   = float(self.env.surface_weights.sum().item())

        photo_ratio   = abs_photo_count / max(1.0, total_direction_pairs)
        precision_gap = 1.0 - abs_score / max(1e-6, map_total_precision)
        energy_ratio  = abs_energy / self.env.tsp_baseline_energy

        _, _, view_res_gain = self.env.compute_view_residual_gain()
        curr_view_gain = view_res_gain[b_final_views] / max(1.0, float(self.env.N_samples))

        dead_return_ratio = norm_dead
        repeat_ratio      = norm_repeat

        steps_budget = max(400.0, float(self.env.N_samples) * 4.8)
        steps_util = torch.clamp(
            torch.tensor(float(self.env.steps + 1) / steps_budget, device=self.device), min=0.05,
        )
        coverage_velocity = torch.clamp(norm_constraints / steps_util, 0.0, 5.0)
        centroid_drift    = norm_centroid
        zero_gain_ratio   = norm_zero

        # 特征尺度归一化
        curr_view_gain_scaled      = curr_view_gain * 8.0
        energy_ratio_norm          = (energy_ratio - 1.0).clamp(min=0.0) * 2.0
        coverage_velocity_scaled   = coverage_velocity * 0.4
        finished_return            = b_finished_return.float()

        if self.lgp_num_features == 3:
            features = torch.stack([
                photo_ratio, precision_gap, energy_ratio_norm
            ], dim=1)
        elif self.lgp_num_features == 7:
            features = torch.stack([
                photo_ratio, precision_gap, energy_ratio_norm,
                curr_view_gain_scaled, dead_return_ratio, repeat_ratio, coverage_velocity_scaled,
            ], dim=1)
        elif self.lgp_num_features == 10:
            features = torch.stack([
                photo_ratio, precision_gap, energy_ratio_norm,
                curr_view_gain_scaled, dead_return_ratio, repeat_ratio, coverage_velocity_scaled,
                centroid_drift, zero_gain_ratio, finished_return,
            ], dim=1)
        else:  # 9
            features = torch.stack([
                photo_ratio, precision_gap, energy_ratio_norm,
                curr_view_gain_scaled, dead_return_ratio, repeat_ratio, coverage_velocity_scaled,
                centroid_drift, zero_gain_ratio,
            ], dim=1)

        lgp_score = self.lgp_scorer.execute(features, self.lgp_program)
        lgp_score = torch.nan_to_num(lgp_score, nan=-32.0, posinf=32.0, neginf=-32.0)

        if self.lgp_num_features == 10:
            # Keep V10.1 as standalone.
            # Add only light guarded pressure; do not collapse it into human_linear.
            lgp_score = torch.clamp(lgp_score, min=-24.0, max=24.0)

            uncovered_ratio = torch.clamp(1.0 - norm_constraints, min=0.0, max=1.0)
            not_returned = 1.0 - finished_return

            soft_health = torch.clamp(
                1.0 - (0.45 * norm_dead + 0.45 * norm_repeat + 0.35 * norm_zero + 0.20 * norm_invalid),
                min=0.25,
                max=1.0,
            )

            progress_reward = (
                + 900.0 * curr_view_gain_scaled
                + 500.0 * coverage_velocity_scaled
                + 800.0 * finished_return
            ) / scale

            guarded_penalty = (
                uncovered_ratio * 45000.0
                + not_returned * 12000.0
                + precision_gap * 3000.0
                + norm_energy * 7000.0
                + norm_dead * 12000.0
                + norm_repeat * 14000.0
                + norm_zero * 12000.0
                + norm_invalid * 45000.0
                + norm_photo * 1800.0
                + norm_centroid * 1200.0
            ) / scale

            catastrophic = (
                (norm_dead > 0.20) |
                (norm_repeat > 0.15) |
                (norm_zero > 0.15)
            ).float()
            return (
                lgp_score * (850.0 / scale) * soft_health
                + progress_reward
                - guarded_penalty
                - catastrophic * (100000.0 / scale)
            )

        lgp_score = torch.clamp(lgp_score, min=-8.0, max=8.0)

        soft_health = torch.clamp(
            1.0 - (0.5 * norm_dead + 0.5 * norm_repeat + 0.3 * norm_zero),
            min=0.50, max=1.0,
        )

        # 暂时保留当前代码里的 6000/scale，不再同时改第三个变量
        gp_term = lgp_score * (LGP_GP_TERM_WEIGHT / scale) * soft_health

        long_path_penalty = torch.clamp(norm_photo - 0.88, min=0.0) * (LGP_GP_TERM_WEIGHT / scale)

        fitness = base - (LGP_CENTROID_PENALTY / scale) * norm_centroid - long_path_penalty - tail_failure + gp_term

        catastrophic = (
            (norm_dead > 0.20) |
            (norm_repeat > 0.15) |
            (norm_zero > 0.15)
        ).float()
        return fitness - catastrophic * (100000.0 / scale)

    # ══════════════════════════════════════════════════════════
    # plan()
    # ══════════════════════════════════════════════════════════

    def plan(self, p_crossover=0.4, p_mutation=0.4, stagnation_steps=0):
        if self.env.phase == 1:
            act = self.env.next_return_action()
            if act is not None:
                return act, None
            curr_id = self.env.view_points[self.env.current_view_idx.item()]["id"]
            return (curr_id, self.env.off_angle_id), None

        self._plan_call_count += 1
        if self.memory_cooldown > 0:
            self.memory_cooldown -= 1

        # 三模式状态机（enable_three_mode=False 时跳过，永远 explore）
        if self.enable_three_mode:
            mode = self._update_plan_mode(stagnation_steps)
        else:
            mode = "explore"
            self._plan_mode = "explore"

        # Exit mode（仅当 enable_three_mode=True 时才会触发）
        if mode == "exit" and self.enable_three_mode:
            print(f"    [V10.1 EXIT] step={self._plan_call_count} → greedy toward uncovered centroid")
            action = self._greedy_next_action()
            return action, None

        # 自适应控制
        if self.enable_three_mode:
            active_horizon, mutation_boost = self._adaptive_control(stagnation_steps, mode)
        else:
            active_horizon = self.horizon
            mutation_boost = 0.0
            if stagnation_steps >= 8:
                active_horizon = min(self.horizon + 4, 24)
            if stagnation_steps >= 16:
                active_horizon = min(self.horizon + 8, 32)

        active_mutation = min(max(float(p_mutation), 0.18), 0.55) + mutation_boost
        active_mutation = min(active_mutation, 0.80)
        active_cross    = min(max(float(p_crossover), 0.10), 0.90)

        # Commit mode centroid attraction 缓存
        self._cached_centroid_attraction = None
        if mode == "commit" and self.enable_three_mode:
            unsat_mask = self.env.sample_coverage_counts < K
            if unsat_mask.any():
                centroid = self.env.sample_coords[unsat_mask].mean(dim=0)
                dist_to_centroid = torch.norm(self.env.view_coords - centroid.unsqueeze(0), dim=1)
                dist_norm = dist_to_centroid / (self.env.max_scene_dist + 1e-6)
                self._cached_centroid_attraction = 1.0 - dist_norm

        start_view = int(self.env.current_view_idx.item())
        population = self._init_population(start_view, custom_horizon=active_horizon, stagnation_steps=stagnation_steps)

        # Greedy seed 注入（enable_greedy_seed=True 时）
        num_greedy = max(1, int(self.pop_size * self.greedy_seed_ratio))  # 始终计算，供 target-aware 定位用
        if self.enable_greedy_seed:
            _greedy_gains = self.env.compute_view_residual_gain()
            population[-1] = self._generate_greedy_path(start_view, active_horizon, temperature=0.0, cached_gains=_greedy_gains)
            for gi in range(1, num_greedy):
                population[-(gi + 1)] = self._generate_greedy_path(start_view, active_horizon, temperature=0.3, cached_gains=_greedy_gains)
            self.greedy_seed_count = num_greedy
        else:
            self.greedy_seed_count = 0

        # Target-Aware Seed 注入（enable_target_aware=True 时）
        # Gating：只在 commit/exit 阶段（constraint_ratio >= commit_threshold）才注入。
        # 定位是"残局定向补丁"，explore 阶段不打，避免干扰早期搜索分布。
        self.target_aware_seed_count = 0
        if self.enable_target_aware:
            _constraint_ratio = float(
                (self.env.sample_coverage_counts >= K).sum().item()
            ) / max(1.0, float(self.env.N_samples))
            _ta_gate = (_constraint_ratio >= self._mode_enter_threshold["commit"])
            if _ta_gate:
                for ta_slot in range(2):
                    ta_path = self._generate_target_aware_path(start_view, active_horizon)
                    if ta_path is not None:
                        # 放在 greedy 区间之前，确保不覆盖任何 greedy seed
                        insert_slot = self.pop_size - (num_greedy + ta_slot + 1)
                        population[insert_slot] = ta_path
                        self.target_aware_seed_count += 1

        current_real_state = self.env.get_state()
        unsatisfied_mask   = self.env.sample_coverage_counts < K
        fitness   = None
        best_path = None
        total_prefix_cross  = 0
        total_local_replace = 0
        best_progress_final   = None
        best_dead_return_final = None
        best_repeat_final      = None

        pair_hard_gain, pair_surface_gain, _ = self.env.compute_view_residual_gain()

        for gen_idx in range(self.generations):
            with torch.no_grad():
                (
                    b_energy, b_score, b_constraints, b_dist, b_final_views,
                    b_k_progress, b_tail_progress, b_repeat_pair_count,
                    b_dead_return_count, b_photo_count, b_zero_gain_photo_count,
                    b_finished_return, b_invalid_count,
                ) = self.env.batch_simulate_horizon(
                    torch.tensor(start_view, device=self.device),
                    population,
                    self.env.covered_surfaces,
                    self.env.sample_coverage_counts,
                    self.env.visited_pairs,
                    unsatisfied_mask,
                )

                hypothetical_next_states = current_real_state.unsqueeze(0).repeat(self.pop_size, 1)
                hypothetical_next_states[:, 1] = torch.clamp(b_constraints / max(1, self.env.N_samples), 0.0, 1.0)

                baseline = max(float(self.env.tsp_baseline_energy), 500.0)
                hypothetical_next_states[:, 4] = torch.clamp(
                    (self.env.total_energy + b_energy) / (baseline * 1.6), max=1.0,
                )
                hypothetical_next_states[:, 5] = min(
                    1.0, float(self.env.steps + 1) / max(400.0, float(self.env.N_samples) * 4.8)
                )
                hypothetical_next_states[:, 8]  = torch.clamp(b_dist / self.env.max_scene_dist, max=1.0)
                hypothetical_next_states[:, 19] = torch.clamp(
                    self.env.return_dist[b_final_views] / (baseline * 1.25), max=1.0,
                )

                dummy_h = torch.zeros(1, self.pop_size, 128, device=self.device)
                _, _, v_values, _ = self.policy(hypothetical_next_states.unsqueeze(1), dummy_h)
                value_bonus = v_values[:, -1, 0]

                norm_constraints = b_constraints / max(1.0, float(self.env.N_samples))
                norm_tail    = b_tail_progress / max(1.0, float(self.env.N_samples))
                norm_k       = b_k_progress / max(1.0, float(self.env.N_samples))
                norm_repeat  = b_repeat_pair_count / max(1.0, float(active_horizon))
                norm_dead    = b_dead_return_count  / max(1.0, float(active_horizon))
                norm_zero    = b_zero_gain_photo_count / max(1.0, float(active_horizon))
                norm_photo   = b_photo_count / max(1.0, float(active_horizon))
                norm_invalid = b_invalid_count / max(1.0, float(active_horizon))
                norm_energy  = b_energy / (self.env.max_scene_dist * active_horizon)
                norm_score   = b_score / max(1.0, float(self.env.surface_weights.sum().item()))
                norm_dist    = b_dist  / max(1.0, float(self.env.max_scene_dist))

                if self.scorer_type == "lgp":
                    abs_photo_count = float(self.env.photo_count) + b_photo_count
                    abs_score  = self.env.total_score + b_score
                    abs_energy = self.env.total_energy + b_energy
                    fitness = self._compute_fitness_lgp(
                        norm_constraints, norm_tail, norm_k, norm_score, b_finished_return,
                        norm_energy, norm_dist, norm_photo, norm_zero, norm_repeat, norm_dead,
                        norm_invalid, value_bonus, b_final_views,
                        abs_photo_count, abs_score, abs_energy,
                    )
                elif self.scorer_type == "human_linear":
                    abs_photo_count = float(self.env.photo_count) + b_photo_count
                    abs_energy = self.env.total_energy + b_energy
                    fitness = self._compute_fitness_human_linear(
                        b_finished_return,
                        norm_energy,
                        norm_photo,
                        norm_zero,
                        norm_repeat,
                        norm_dead,
                        b_final_views,
                        abs_photo_count,
                        abs_energy,
                    )
                else:
                    raise ValueError(
                        f"Unsupported planner scorer_type={self.scorer_type!r}; "
                        "V10.2 only exposes 'human_linear' and 'lgp'."
                    )

            if gen_idx == self.generations - 1:
                best_idx = torch.argmax(fitness)
                best_path = population[best_idx].clone()
                best_progress_final    = float(b_k_progress[best_idx].item()) + float(b_score[best_idx].item())
                best_dead_return_final = float(b_dead_return_count[best_idx].item())
                best_repeat_final      = float(b_repeat_pair_count[best_idx].item())
                break

            num_elites   = max(2, int(self.pop_size * 0.2))
            elite_indices = torch.topk(fitness, num_elites).indices
            elites       = population[elite_indices]

            next_pop      = torch.zeros_like(population)
            next_pop[:num_elites] = elites
            num_children  = self.pop_size - num_elites

            p1 = elites[torch.randint(0, num_elites, (num_children,), device=self.device)]
            p2 = elites[torch.randint(0, num_elites, (num_children,), device=self.device)]
            do_cross = (torch.rand(num_children, device=self.device) < active_cross)

            if active_horizon > 1:
                std_cut = torch.randint(1, active_horizon, (num_children,), device=self.device)
                prefix_low = max(1, active_horizon // 2)
                prefix_high_exclusive = max(prefix_low + 1, active_horizon)
                prefix_cut = torch.randint(prefix_low, prefix_high_exclusive, (num_children,), device=self.device)
                use_prefix  = do_cross & (torch.rand(num_children, device=self.device) < self.prefix_cross_ratio)
                total_prefix_cross += int(use_prefix.sum().item())
                cut_points  = torch.where(use_prefix, prefix_cut, std_cut).view(num_children, 1, 1)
                seq_idx     = torch.arange(active_horizon, device=self.device).view(1, -1, 1)
                child       = torch.where(seq_idx < cut_points, p1, p2)
            else:
                child = p1.clone()

            offspring = torch.where(do_cross.view(num_children, 1, 1), child, p1)
            do_mut    = (torch.rand(num_children, device=self.device) < active_mutation)
            local_mask = do_mut & (torch.rand(num_children, device=self.device) < self.local_mut_ratio) & (active_horizon >= 3)

            if local_mask.any():
                local_idx   = torch.nonzero(local_mask, as_tuple=False).view(-1)
                local_paths = offspring[local_idx].clone()
                n_local     = local_paths.shape[0]

                t_low = 1
                t_high_exclusive = active_horizon - 1
                if t_high_exclusive > t_low:
                    t_idx = torch.randint(t_low, t_high_exclusive, (n_local,), device=self.device)
                else:
                    t_idx = torch.ones(n_local, dtype=torch.long, device=self.device)

                row_idx   = torch.arange(n_local, device=self.device)
                prev_view = local_paths[row_idx, t_idx - 1, 0]
                next_view = local_paths[row_idx, t_idx + 1, 0]

                adj_prev  = self.env.adj_matrix[prev_view]
                adj_next_transposed = self.env.adj_matrix[:, next_view].T
                common_mask = adj_prev & adj_next_transposed

                view_gain_score = (
                    5.0 * pair_hard_gain.max(dim=1).values + 0.5 * pair_surface_gain.max(dim=1).values
                )
                useful_mask     = (view_gain_score > 0).unsqueeze(0).expand(n_local, -1)
                candidate_mask  = common_mask & useful_mask
                current_view    = local_paths[row_idx, t_idx, 0]
                has_candidate   = candidate_mask.any(dim=1)
                fallback_view   = current_view
                safe_probs      = candidate_mask.float().clone()
                safe_probs[~has_candidate, 0] = 1.0
                sampled_view    = torch.multinomial(safe_probs, num_samples=1).squeeze(1)
                new_view        = torch.where(has_candidate, sampled_view, fallback_view)
                actual_replace  = has_candidate & (new_view != current_view)
                total_local_replace += int(actual_replace.sum().item())
                local_paths[row_idx, t_idx, 0] = new_view

                if actual_replace.any():
                    angle_rows  = torch.nonzero(actual_replace, as_tuple=False).view(-1)
                    angle_views = new_view[angle_rows]
                    _loc_sc, _loc_vp, _loc_dp1 = self._init_dynamic_phase_tracker(angle_rows.shape[0])
                    max_t = int(t_idx[angle_rows].max().item())
                    if max_t > 0:
                        prefix_subset = local_paths[angle_rows, :max_t, :]
                        _loc_sc, _loc_vp, _loc_dp1 = self._advance_dynamic_phase_tracker_over_prefix(
                            prefix_subset, _loc_sc, _loc_vp, _loc_dp1,
                        )
                    new_angles = self._sample_angles_for_views(
                        angle_views, pair_hard_gain, pair_surface_gain,
                        _force_off_mask=_loc_dp1, _intra_visited_pairs=_loc_vp,
                    )
                    local_paths[angle_rows, t_idx[angle_rows], 1] = new_angles
                offspring[local_idx] = local_paths

            random_mut_mask = do_mut & (~local_mask)
            if random_mut_mask.any():
                random_idx   = torch.nonzero(random_mut_mask, as_tuple=False).view(-1)
                random_paths = self._init_population(start_view, custom_horizon=active_horizon, stagnation_steps=stagnation_steps)[:random_idx.numel()]
                offspring[random_idx] = random_paths

            offspring = self._repair_population_paths(offspring, start_view)
            next_pop[num_elites:] = offspring
            population = next_pop

        if best_path is None:
            best_idx = torch.argmax(fitness)
            best_path = population[best_idx].clone()
            best_progress_final    = float(b_k_progress[best_idx].item()) + float(b_score[best_idx].item())
            best_dead_return_final = float(b_dead_return_count[best_idx].item())
            best_repeat_final      = float(b_repeat_pair_count[best_idx].item())

        if stagnation_steps >= self.reuse_max_stagnation:
            self.prev_best_path         = None
            self.prev_expected_next_view = None
            self.prev_plan_hard_gain     = 0.0
            self.prev_plan_dead_return   = best_dead_return_final
            self.memory_cooldown         = 3
        else:
            self.prev_best_path         = best_path.clone()
            self.prev_expected_next_view = int(best_path[0, 0].item())
            self.prev_plan_hard_gain     = best_progress_final
            self.prev_plan_dead_return   = best_dead_return_final

        should_log = (
            self.debug_rollinga and (
                self._plan_call_count % self.debug_log_interval == 0
                or self.last_memory_reuse or total_local_replace > 0
            )
        )
        if should_log:
            print(
                f"[RollingGA] step={self._plan_call_count} reuse={self.last_memory_reuse} "
                f"prefix_cross={total_prefix_cross} local_replace={total_local_replace} "
                f"cooldown={self.memory_cooldown}"
            )

        v_id = self.env.view_points[int(best_path[0, 0].item())]["id"]
        a_id = self.env.angle_ids[int(best_path[0, 1].item())]
        return (v_id, a_id), best_path.float()
