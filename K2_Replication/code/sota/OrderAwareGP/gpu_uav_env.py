import json
import re
import heapq
from collections import deque
from typing import Dict, List, Optional, Tuple

import torch

from .tsp_baseline import compute_tsp_baseline_energy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GpuUAVEnvironment:
    def __init__(self, json_path: str, device=DEVICE, required_coverage: int = 2):
        if required_coverage not in (2,):
            raise ValueError("required_coverage must be 2")
        self.device = device
        self.json_path = json_path
        self.required_coverage = int(required_coverage)
        self._load_and_tensorize()
        self.reset()

    def _load_and_tensorize(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.view_points = data.get("view_points", [])
        self.sample_points = data.get("sample_points", [])
        self.hemisphere_points = data.get("hemisphere_points", [])

        self.N_views = len(self.view_points)
        self.N_samples = len(self.sample_points)
        self.N_surfaces = len(self.hemisphere_points)

        self.view_id_to_idx = {vp["id"]: i for i, vp in enumerate(self.view_points)}
        self.sample_id_to_idx = {sp["id"]: i for i, sp in enumerate(self.sample_points)}
        self.surface_id_to_idx = {hp["id"]: i for i, hp in enumerate(self.hemisphere_points)}

        self.real_angle_count = int(data["metadata"]["num_rotate_directions"])
        self.off_angle_id = f"a{self.real_angle_count + 1}"
        self.angle_ids = [f"a{i + 1}" for i in range(self.real_angle_count)] + [self.off_angle_id]
        self.N_angles = len(self.angle_ids)
        self.angle_id_to_idx = {a: i for i, a in enumerate(self.angle_ids)}
        self.off_angle_idx = self.angle_id_to_idx[self.off_angle_id]

        self.start_view_idx = 0
        for vp in self.view_points:
            if vp.get("is_mandatory") is True:
                self.start_view_idx = self.view_id_to_idx[vp["id"]]
                break

        view_coords = [[vp["coordinate"]["x"], vp["coordinate"]["y"], vp["coordinate"]["z"]] for vp in self.view_points]
        self.view_coords = torch.tensor(view_coords, dtype=torch.float32, device=self.device)

        sample_coords = [[sp["coordinate"]["x"], sp["coordinate"]["y"], sp["coordinate"]["z"]] for sp in self.sample_points]
        self.sample_coords = torch.tensor(sample_coords, dtype=torch.float32, device=self.device)

        xy_coords = self.view_coords[:, [0, 2]]
        self.max_scene_dist = float(torch.max(torch.cdist(xy_coords, xy_coords)).item()) if self.N_views > 1 else 500.0
        if self.max_scene_dist < 1.0:
            self.max_scene_dist = 500.0

        raw_matrix = data.get("collision_matrix", [])
        self.adj_matrix = torch.zeros((self.N_views, self.N_views), dtype=torch.bool, device=self.device)
        for r in range(self.N_views):
            for c in range(self.N_views):
                if r == c or raw_matrix[r][c] == 1:
                    self.adj_matrix[r, c] = True

        p1 = self.view_coords.unsqueeze(1)
        p2 = self.view_coords.unsqueeze(0)
        dist_xz = torch.sqrt((p1[:, :, 0] - p2[:, :, 0]) ** 2 + (p1[:, :, 2] - p2[:, :, 2]) ** 2)
        y_diff = p2[:, :, 1] - p1[:, :, 1]
        climb = torch.clamp(y_diff, min=0)
        descend = torch.clamp(-y_diff, min=0)
        self.energy_matrix = 0.5 * dist_xz + 5.0 * climb + 3.0 * descend

        self.vis_sample = torch.zeros((self.N_views, self.N_angles, self.N_samples), dtype=torch.bool, device=self.device)
        self.vis_surface = torch.zeros((self.N_views, self.N_angles, self.N_surfaces), dtype=torch.bool, device=self.device)
        self.surface_weights = torch.zeros(self.N_surfaces, dtype=torch.float32, device=self.device)

        for sp in self.sample_points:
            s_idx = self.sample_id_to_idx[sp["id"]]
            for v_id, a_id in sp.get("covering_pairs", []):
                if a_id not in self.angle_id_to_idx:
                    continue
                self.vis_sample[self.view_id_to_idx[v_id], self.angle_id_to_idx[a_id], s_idx] = True

        for hp in self.hemisphere_points:
            h_idx = self.surface_id_to_idx[hp["id"]]
            self.surface_weights[h_idx] = float(hp.get("weight", 0.0))
            for v_id, a_id in hp.get("covering_pairs", []):
                if a_id not in self.angle_id_to_idx:
                    continue
                self.vis_surface[self.view_id_to_idx[v_id], self.angle_id_to_idx[a_id], h_idx] = True

        self.static_angle_mask = self.vis_sample.any(dim=-1) | self.vis_surface.any(dim=-1)
        self.static_view_mask = self.static_angle_mask[:, :self.real_angle_count].any(dim=1)

        w_re = re.compile(r"^w(\d+)$")
        s_re = re.compile(r"^s(\d+)h(\d+)$")
        num_to_sample_id = {}
        for sp in self.sample_points:
            m = w_re.match(sp["id"])
            if m:
                num_to_sample_id[int(m.group(1))] = sp["id"]

        tmp = {sp["id"]: [] for sp in self.sample_points}
        for hp in self.hemisphere_points:
            m = s_re.match(hp["id"])
            if not m:
                continue
            num = int(m.group(1))
            if num in num_to_sample_id:
                tmp[num_to_sample_id[num]].append(self.surface_id_to_idx[hp["id"]])

        self.sample_to_surface_indices = {
            sid: torch.tensor(lst, dtype=torch.long, device=self.device)
            if lst else torch.empty((0,), dtype=torch.long, device=self.device)
            for sid, lst in tmp.items()
        }

        self._build_return_cache()

        # [V9.2.3 Fix 3] Heuristic TSP baseline over ALL viewpoints (including transit nodes)
        # — full-viewpoint closed-loop baseline for energy normalization
        self.tsp_baseline_energy = compute_tsp_baseline_energy(
            energy_matrix=self.energy_matrix,
            valid_view_mask=None,
            cache_key=self.json_path,
        )

    def _build_return_cache(self):
        self.return_dist = torch.full((self.N_views,), float("inf"), dtype=torch.float32, device=self.device)
        self.return_next = torch.full((self.N_views,), -1, dtype=torch.long, device=self.device)
        self.return_dist[self.start_view_idx] = 0.0

        pq: List[Tuple[float, int]] = [(0.0, self.start_view_idx)]
        reverse_adj = self.adj_matrix.transpose(0, 1)

        while pq:
            d, u = heapq.heappop(pq)
            if d > float(self.return_dist[u].item()) + 1e-9:
                continue
            predecessors = torch.nonzero(reverse_adj[u], as_tuple=False).view(-1).tolist()
            for prev in predecessors:
                if prev == u:
                    continue
                nd = d + float(self.energy_matrix[prev, u].item())
                if nd + 1e-9 < float(self.return_dist[prev].item()):
                    self.return_dist[prev] = nd
                    self.return_next[prev] = u
                    heapq.heappush(pq, (nd, prev))

    def reset(self):
        self.current_view_idx = torch.tensor([self.start_view_idx], dtype=torch.long, device=self.device)
        self.covered_surfaces = torch.zeros(self.N_surfaces, dtype=torch.bool, device=self.device)
        self.sample_coverage_counts = torch.zeros(self.N_samples, dtype=torch.int32, device=self.device)
        self.visited_pairs = torch.zeros((self.N_views, self.N_angles), dtype=torch.bool, device=self.device)
        self.visited_views = torch.zeros(self.N_views, dtype=torch.int32, device=self.device)
        self.visited_views[self.start_view_idx] = 1

        self.phase = 0
        self.total_score = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.total_energy = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.steps = 0
        self.photo_count = 0
        self.phase_switch_step = -1
        self.dead_return_count = 0
        self.repeat_pair_count = 0
        self.zero_gain_photo_count = 0
        # [P2-deque] 使用 deque 替代 list，避免 pop(0) 的 O(n) 开销
        self.return_path_buffer: deque = deque()
        self.last_action_info: Dict[str, float] = {}
        return self.get_state()

    def get_phase_angle_mask(self):
        phase_mask = self.static_angle_mask.clone()
        if self.phase == 0:
            phase_mask[:, self.off_angle_idx] = False
            transit_mask = ~self.static_view_mask
            phase_mask[transit_mask, self.off_angle_idx] = True
        else:
            phase_mask[:, :self.real_angle_count] = False
            phase_mask[:, self.off_angle_idx] = True
        return phase_mask

    def edge_energy(self, from_idx: int, to_idx: int) -> float:
        return float(self.energy_matrix[from_idx, to_idx].item())

    def get_shortest_return_distance(self, view_idx):
        idx = int(view_idx.item()) if torch.is_tensor(view_idx) else int(view_idx)
        return float(self.return_dist[idx].item())

    def get_shortest_return_next_view(self, view_idx):
        idx = int(view_idx.item()) if torch.is_tensor(view_idx) else int(view_idx)
        nxt = int(self.return_next[idx].item())
        return None if nxt < 0 else nxt

    def compute_pair_gains(self):
        unsat_mask = self.sample_coverage_counts < self.required_coverage
        uncovered_surface = ~self.covered_surfaces

        pair_hard_gain = (self.vis_sample & unsat_mask.view(1, 1, -1)).sum(dim=-1).float()
        pair_surface_gain = (
            (self.vis_surface & uncovered_surface.view(1, 1, -1)).float() * self.surface_weights.view(1, 1, -1)
        ).sum(dim=-1)

        pair_hard_gain = torch.where(self.visited_pairs, torch.zeros_like(pair_hard_gain), pair_hard_gain)
        pair_surface_gain = torch.where(self.visited_pairs, torch.zeros_like(pair_surface_gain), pair_surface_gain)
        pair_hard_gain[:, self.off_angle_idx] = 0.0
        pair_surface_gain[:, self.off_angle_idx] = 0.0
        return pair_hard_gain, pair_surface_gain

    def compute_view_residual_gain(self):
        pair_hard_gain, pair_surface_gain = self.compute_pair_gains()
        pair_total_gain = 12.0 * pair_hard_gain + pair_surface_gain
        return pair_hard_gain, pair_surface_gain, pair_total_gain.sum(dim=1)

    def _compute_selected_view_residual_gain(
        self,
        view_indices,
        *,
        sample_counts=None,
        covered_surfaces=None,
        visited_pairs=None,
    ):
        if sample_counts is None:
            sample_counts = self.sample_coverage_counts
        if covered_surfaces is None:
            covered_surfaces = self.covered_surfaces
        if visited_pairs is None:
            visited_pairs = self.visited_pairs

        view_idx = (
            view_indices.to(device=self.device, dtype=torch.long)
            if torch.is_tensor(view_indices)
            else torch.tensor(view_indices, dtype=torch.long, device=self.device)
        )

        if sample_counts.dim() == 1:
            selected_vis_sample = self.vis_sample[view_idx]
            selected_vis_surface = self.vis_surface[view_idx]
            selected_visited_pairs = visited_pairs[view_idx]
            unsat_mask = sample_counts < self.required_coverage
            uncovered_surface = ~covered_surfaces

            if selected_vis_sample.dim() == 2:
                pair_hard_gain = (selected_vis_sample & unsat_mask.view(1, -1)).sum(dim=-1).float()
                pair_surface_gain = (
                    (selected_vis_surface & uncovered_surface.view(1, -1)).float()
                    * self.surface_weights.view(1, -1)
                ).sum(dim=-1)
            else:
                pair_hard_gain = (selected_vis_sample & unsat_mask.view(1, 1, -1)).sum(dim=-1).float()
                pair_surface_gain = (
                    (selected_vis_surface & uncovered_surface.view(1, 1, -1)).float()
                    * self.surface_weights.view(1, 1, -1)
                ).sum(dim=-1)
        elif sample_counts.dim() == 2:
            batch_size = sample_counts.shape[0]
            if view_idx.dim() == 0:
                view_idx = view_idx.expand(batch_size)
            elif view_idx.shape[0] != batch_size:
                raise ValueError("Batched view_indices must match batch_size.")

            batch_idx = torch.arange(batch_size, device=self.device)
            selected_vis_sample = self.vis_sample[view_idx]
            selected_vis_surface = self.vis_surface[view_idx]
            selected_visited_pairs = visited_pairs[batch_idx, view_idx]
            unsat_mask = sample_counts < self.required_coverage
            uncovered_surface = ~covered_surfaces

            pair_hard_gain = (selected_vis_sample & unsat_mask.unsqueeze(1)).sum(dim=-1).float()
            pair_surface_gain = (
                (selected_vis_surface & uncovered_surface.unsqueeze(1)).float()
                * self.surface_weights.view(1, 1, -1)
            ).sum(dim=-1)
        else:
            raise ValueError("sample_counts must be rank-1 or rank-2.")

        pair_hard_gain = torch.where(selected_visited_pairs, torch.zeros_like(pair_hard_gain), pair_hard_gain)
        pair_surface_gain = torch.where(selected_visited_pairs, torch.zeros_like(pair_surface_gain), pair_surface_gain)
        pair_hard_gain[..., self.off_angle_idx] = 0.0
        pair_surface_gain[..., self.off_angle_idx] = 0.0

        view_residual_gain = (12.0 * pair_hard_gain + pair_surface_gain).sum(dim=-1)
        return pair_hard_gain, pair_surface_gain, view_residual_gain

    def compute_dead_view_mask(
        self,
        view_indices,
        *,
        sample_counts=None,
        covered_surfaces=None,
        visited_pairs=None,
    ):
        view_idx = (
            view_indices.to(device=self.device, dtype=torch.long)
            if torch.is_tensor(view_indices)
            else torch.tensor(view_indices, dtype=torch.long, device=self.device)
        )
        _, _, view_residual_gain = self._compute_selected_view_residual_gain(
            view_idx,
            sample_counts=sample_counts,
            covered_surfaces=covered_surfaces,
            visited_pairs=visited_pairs,
        )
        return view_residual_gain <= 1e-6

    def build_return_path(self, start_idx: int):
        if start_idx == self.start_view_idx:
            self.return_path_buffer = deque([self.start_view_idx])
            return

        path = []
        cur = start_idx
        visited_guard = set()
        while cur != self.start_view_idx:
            if cur in visited_guard:
                self.return_path_buffer = deque()
                return
            visited_guard.add(cur)
            nxt = self.get_shortest_return_next_view(cur)
            if nxt is None:
                self.return_path_buffer = deque()
                return
            path.append(nxt)
            cur = nxt
        self.return_path_buffer = deque(path)

    def next_return_action(self) -> Optional[Tuple[str, str]]:
        if self.phase != 1:
            return None
        if not self.return_path_buffer:
            self.build_return_path(int(self.current_view_idx.item()))
        if not self.return_path_buffer:
            return None
        # [P2-deque] O(1) popleft 替代 O(n) pop(0)
        nxt = self.return_path_buffer.popleft()
        return self.view_points[nxt]["id"], self.off_angle_id


    def _base_state(self):
        coverage_ratio = float(self.covered_surfaces.sum().item()) / max(1.0, float(self.N_surfaces))
        constraint_ratio = float((self.sample_coverage_counts >= self.required_coverage).sum().item()) / max(1.0, float(self.N_samples))
        coverage_scale = float(self.required_coverage)
        mean_cov = float(torch.clamp(self.sample_coverage_counts.float(), max=coverage_scale).mean().item()) / coverage_scale if self.N_samples > 0 else 0.0
        min_cov = float(self.sample_coverage_counts.min().item()) / coverage_scale if self.N_samples > 0 else 0.0

        # === [V7.1 最终安全版 - 双端同步动态归一化] ===
        # 已吸收 Gemini/GPT 全部意见：加下界保护 + steps真正放宽 + slack可调
        baseline = max(float(self.tsp_baseline_energy), 500.0)   # GPT epsilon保护，防止极小 baseline 爆炸

        energy_norm = min(1.0, float(self.total_energy.item()) / (baseline * 1.6))
        
        # steps_norm 彻底解决 GPT 指出的 max() bug（大图 110 samples → 528 步，真正放宽）
        steps_norm = min(1.0, float(self.steps) / max(400.0, float(self.N_samples) * 4.8))
        
        phase_flag = float(self.phase)

        curr = int(self.current_view_idx.item())
        home = self.start_view_idx
        dist_home = float(torch.norm(self.view_coords[curr] - self.view_coords[home]).item()) / self.max_scene_dist
        shortest_return_norm = min(1.0, self.get_shortest_return_distance(curr) / (baseline * 1.25))

        unsat_mask = self.sample_coverage_counts < self.required_coverage
        if unsat_mask.any():
            centroid = self.sample_coords[unsat_mask].mean(dim=0)
            curr_coord = self.view_coords[curr]
            dcent = torch.norm(curr_coord - centroid).item() / self.max_scene_dist
            centroid_x = float(centroid[0].item()) / 1000.0
            centroid_y = float(centroid[1].item()) / 1000.0
            centroid_z = float(centroid[2].item()) / 1000.0
        else:
            dcent = 0.0
            centroid_x = centroid_y = centroid_z = 0.0

        pair_hard_gain, pair_surface_gain, view_residual_gain = self.compute_view_residual_gain()
        curr_view_gain = float(view_residual_gain[curr].item()) / max(1.0, float(self.N_samples))
        curr_view_hard_gain = float(pair_hard_gain[curr].sum().item()) / max(1.0, float(self.N_samples))
        denom_surface = max(1.0, float(self.surface_weights.sum().item()))
        curr_view_surface_gain = float(pair_surface_gain[curr].sum().item()) / denom_surface
        curr_view_dead = bool(self.compute_dead_view_mask(curr).item())
        dead_return_flag = 1.0 if (self.visited_views[curr].item() > 1 and curr_view_dead) else 0.0
        repeat_pair_flag = float(self.last_action_info.get("repeat_pair", 0.0))
        total_direction_pairs = float(self.static_angle_mask[:, :self.real_angle_count].sum().item())
        photo_norm = min(1.0, float(self.photo_count) / max(1.0, total_direction_pairs))

        feats = [
            coverage_ratio,
            constraint_ratio,
            mean_cov,
            min_cov,
            energy_norm,
            steps_norm,
            phase_flag,
            dcent,
            dist_home,
            centroid_x,
            centroid_y,
            centroid_z,
            float(self.dead_return_count) / 100.0,
            curr_view_gain,
            curr_view_hard_gain,
            curr_view_surface_gain,
            dead_return_flag,
            repeat_pair_flag,
            photo_norm,
            shortest_return_norm,
        ]
        return torch.tensor(feats, dtype=torch.float32, device=self.device)



    def get_state(self):
        return self._base_state()

    # =========================================================================
    #  batch_simulate_horizon — 包含以下修复:
    #    [P1-4]  删除 visited_views[:, start_idx] += 1 溢出
    #    [P0-2]  return_nxt == -1 时用 curr_views 替代 clamp(0)
    #    [P1-3]  统一 Phase 掩码语义，支持 batch 内 phase 向量化
    #    [P2-12] phase 初始化继承真实环境 self.phase
    # =========================================================================
    def batch_simulate_horizon(
        self,
        start_view_idx,
        paths,
        current_covered_surfaces,
        current_sample_counts,
        current_visited_pairs,
        unsatisfied_mask,
    ):
        batch_size, horizon, _ = paths.shape
        start_idx = int(start_view_idx.item()) if torch.is_tensor(start_view_idx) else int(start_view_idx)

        batch_energy = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_score_gain = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_constraints_met = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_dist_to_home = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_k_progress = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_tail_progress = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_repeat_pair_count = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_dead_return_count = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_photo_count = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_zero_gain_photo_count = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_finished_return = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        batch_invalid_count = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

        total_samp_counts = current_sample_counts.unsqueeze(0).repeat(batch_size, 1).clone()
        covered_surfaces = current_covered_surfaces.unsqueeze(0).repeat(batch_size, 1).clone()
        visited_pairs = current_visited_pairs.unsqueeze(0).repeat(batch_size, 1, 1).clone()

        # [P1-4] 直接继承真实 visited_views，不再对起点额外 +1
        visited_views = self.visited_views.unsqueeze(0).repeat(batch_size, 1).clone()

        curr_views = torch.full((batch_size,), start_idx, dtype=torch.long, device=self.device)

        # [P2-12] 继承真实环境的 phase 状态，而非硬编码 0
        phase = torch.full((batch_size,), self.phase, dtype=torch.long, device=self.device)

        arange_b = torch.arange(batch_size, device=self.device)

        # [P1-3] 预计算 transit 节点掩码（不随步骤变化的静态信息）
        is_transit_node = ~self.static_view_mask  # shape: (N_views,)

        # [V9.2.2] 一击毙命存活掩码：与真实 step() 的 done=True 规则一致
        # [P0 correctness] Death is irreversible within a rollout once any step becomes invalid.
        alive_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)

        for _t in range(horizon):
            prop_v = paths[:, _t, 0].long()
            prop_a = paths[:, _t, 1].long()

            return_nxt = self.return_next[curr_views]
            use_return = phase == 1

            # [P0-2] 对 return_nxt == -1（无路可退）用 curr_views 替代，
            #         避免 clamp(min=0) 指向伪索引 0 污染后续统计
            return_nxt_safe = torch.where(return_nxt >= 0, return_nxt, curr_views)

            v_idx = torch.where(use_return, return_nxt_safe, prop_v)
            a_idx = torch.where(use_return, torch.full_like(prop_a, self.off_angle_idx), prop_a)

            # [P0-2] 对 Phase 1 中 return_nxt 原本为 -1 的行标记为无效
            return_unreachable = use_return & (return_nxt < 0)

            safe_v = torch.clamp(v_idx, min=0, max=self.N_views - 1)
            safe_a = torch.clamp(a_idx, min=0, max=self.N_angles - 1)

            valid_move = self.adj_matrix[curr_views, safe_v]
            # [P0-2] 返航不可达的行强制标记为非法移动
            valid_move = valid_move & (~return_unreachable)

            # ----------------------------------------------------------
            # [P1-3] 构造向量化的 Phase 掩码，统一模拟器与真实环境规则
            # Phase 0: 允许 static_angle_mask 中的真实角度
            #          + 对 transit 节点允许 OFF
            #          + 对非 transit 节点禁止 OFF
            # Phase 1: 只允许 OFF
            # ----------------------------------------------------------
            is_phase0 = (phase == 0)
            is_phase1 = (phase == 1)

            # 基础合法性：使用 static_angle_mask
            valid_angle_base = self.static_angle_mask[safe_v, safe_a]

            # Phase 0 的 OFF 角度规则
            is_off_action = (safe_a == self.off_angle_idx)
            node_is_transit = is_transit_node[safe_v]
            # Phase 0: OFF 只在 transit 节点合法
            phase0_off_ok = is_off_action & node_is_transit
            # Phase 0: 非 OFF 角度看 static_angle_mask
            phase0_valid = torch.where(is_off_action, phase0_off_ok, valid_angle_base)

            # Phase 1: 只有 OFF 合法
            phase1_valid = is_off_action

            valid_angle = torch.where(is_phase0, phase0_valid, phase1_valid)

            valid = valid_move & valid_angle

            # [V9.2.2] 只有存活轨迹的合法动作才算"活着的有效步"
            step_alive = alive_mask & valid

            # [V9.1 Fix Module 1B] 仅存活且合法动作累计物理能耗
            edge_e = torch.where(
                step_alive,
                self.energy_matrix[curr_views, safe_v],
                torch.zeros(batch_size, dtype=torch.float32, device=self.device),
            )
            batch_energy += edge_e

            # [V9.2.3 Fix 4] 仅对存活 rollout 的非法动作累计惩罚，不鞭尸
            batch_invalid_count += (alive_mask & ~valid).float()

            is_photo = (safe_a != self.off_angle_idx) & is_phase0
            photo_mask = step_alive & is_photo
            batch_photo_count += photo_mask.float()

            repeat_pair = visited_pairs[arange_b, safe_v, safe_a] & photo_mask
            batch_repeat_pair_count += repeat_pair.float()

            effective_photo = photo_mask & (~repeat_pair)

            pair_hard_hit = self.vis_sample[safe_v, safe_a] & (
                total_samp_counts < self.required_coverage
            )
            pair_surface_hit = self.vis_surface[safe_v, safe_a] & (~covered_surfaces)

            pair_hard_gain = (pair_hard_hit & effective_photo.unsqueeze(-1)).sum(dim=1).float()
            pair_surface_gain = (
                (pair_surface_hit & effective_photo.unsqueeze(-1)).float() * self.surface_weights.unsqueeze(0)
            ).sum(dim=1)

            zero_gain_photo = photo_mask & (pair_hard_gain <= 1e-6) & (pair_surface_gain <= 1e-6)
            batch_zero_gain_photo_count += zero_gain_photo.float()

            dead_view = self.compute_dead_view_mask(
                safe_v,
                sample_counts=total_samp_counts,
                covered_surfaces=covered_surfaces,
                visited_pairs=visited_pairs,
            )
            dead_return = step_alive & is_phase0 & (visited_views[arange_b, safe_v] > 0) & dead_view
            batch_dead_return_count += dead_return.float()

            new_surf = self.vis_surface[safe_v, safe_a] & (~covered_surfaces) & effective_photo.unsqueeze(-1)
            batch_score_gain += (new_surf.float() * self.surface_weights.unsqueeze(0)).sum(dim=1)
            covered_surfaces |= new_surf

            samp_hit = self.vis_sample[safe_v, safe_a] & effective_photo.unsqueeze(-1)
            total_samp_counts += samp_hit.int()

            visited_pairs[arange_b, safe_v, safe_a] |= effective_photo
            visited_views[arange_b, safe_v] += step_alive.int()
            curr_views = torch.where(step_alive, safe_v, curr_views)

            just_finished = (
                is_phase0
                & (total_samp_counts >= self.required_coverage).all(dim=1)
                & alive_mask
            )
            phase = torch.where(just_finished, torch.ones_like(phase), phase)
            stranded_on_phase_switch = (
                just_finished
                & (self.return_dist[safe_v] == float("inf"))
                & (safe_v != self.start_view_idx)
            )
            batch_invalid_count += stranded_on_phase_switch.float()

            # [V9.2.2] 一旦死亡，后续永不复活
            # [P0 correctness] Downstream energy/photo/invalid/dead_return stats keep using the accumulated alive mask.
            alive_mask = alive_mask & step_alive & (~stranded_on_phase_switch)

        batch_constraints_met = (
            total_samp_counts >= self.required_coverage
        ).sum(dim=1).float()

        progress_delta = (
            torch.clamp(total_samp_counts, max=self.required_coverage)
            - torch.clamp(
                current_sample_counts.unsqueeze(0), max=self.required_coverage
            )
        ).sum(dim=1).float()
        batch_k_progress = progress_delta

        batch_tail_progress = (
            (
                torch.clamp(total_samp_counts, max=self.required_coverage)
                - torch.clamp(
                    current_sample_counts.unsqueeze(0), max=self.required_coverage
                )
            ) * unsatisfied_mask.unsqueeze(0)
        ).sum(dim=1).float()

        batch_dist_to_home = torch.norm(self.view_coords[curr_views] - self.view_coords[self.start_view_idx], dim=1)
        batch_finished_return = ((phase == 1) & (curr_views == self.start_view_idx)).float()

        return (
            batch_energy,
            batch_score_gain,
            batch_constraints_met,
            batch_dist_to_home,
            curr_views,             # ← [P0-1] 真实推演落脚点，Planner 需接住此值
            batch_k_progress,
            batch_tail_progress,
            batch_repeat_pair_count,
            batch_dead_return_count,
            batch_photo_count,
            batch_zero_gain_photo_count,
            batch_finished_return,
            batch_invalid_count,
        )

    # =========================================================================
    #  step — 包含以下修复:
    #    [P0-2] Phase 1 返航不可达时立即终止
    # =========================================================================
    def step(self, action_tuple: Tuple[str, str]):
        target_v_id, target_a_id = action_tuple
        target_v_idx = self.view_id_to_idx[target_v_id]
        target_a_idx = self.angle_id_to_idx[target_a_id]
        curr_v_idx = int(self.current_view_idx.item())

        phase_angle_mask = self.get_phase_angle_mask()

        info: Dict[str, float] = {
            "current_view": target_v_id,
            "valid": False,
            "energy_cost": 0.0,
            "score_gain": 0.0,
            "hard_constraints_met_count": int(
                (
                    self.sample_coverage_counts >= self.required_coverage
                ).sum().item()
            ),
            "photo_taken": 0.0,
            "repeat_pair": False,
            "dead_return": False,
            "zero_gain_photo": False,
            "hard_gain": 0.0,
            "surface_gain": 0.0,
            "view_residual_gain_after": 0.0,
            "phase_changed": False,
            "return_unreachable": False,
        }

        is_valid_move = bool(self.adj_matrix[curr_v_idx, target_v_idx].item())
        is_valid_angle = bool(phase_angle_mask[target_v_idx, target_a_idx].item())
        if (not is_valid_move) or (not is_valid_angle):
            # [V9.1 Fix Module 1A] 非法动作不移动，物理能耗为 0，不污染 total_energy
            self.steps += 1
            self.last_action_info = {"repeat_pair": 0.0}
            return self.get_state(), -2000.0, True, info

        pair_hard_gain, pair_surface_gain, view_residual_gain = self.compute_view_residual_gain()
        revisit_view = self.visited_views[target_v_idx].item() > 0
        target_view_dead = bool(self.compute_dead_view_mask(target_v_idx).item())
        repeat_pair = bool(self.visited_pairs[target_v_idx, target_a_idx].item())
        hard_gain = float(pair_hard_gain[target_v_idx, target_a_idx].item())
        surface_gain = float(pair_surface_gain[target_v_idx, target_a_idx].item())
        is_off = target_a_idx == self.off_angle_idx

        move_energy_tensor = self.energy_matrix[curr_v_idx, target_v_idx]
        self.total_energy += move_energy_tensor
        move_energy = float(move_energy_tensor.item())

        self.current_view_idx = torch.tensor([target_v_idx], dtype=torch.long, device=self.device)
        self.visited_views[target_v_idx] += 1
        self.steps += 1

        reward = -2.0 - 0.42 * move_energy

        if not is_off:
            self.photo_count += 1
            info["photo_taken"] = 1.0

        if self.phase == 0 and revisit_view and target_view_dead:
            reward -= 220.0
            self.dead_return_count += 1
            info["dead_return"] = True

        if repeat_pair and not is_off:
            reward -= 320.0
            self.repeat_pair_count += 1
            info["repeat_pair"] = True

        if (not is_off) and hard_gain <= 1e-6 and surface_gain <= 1e-6:
            reward -= 140.0
            self.zero_gain_photo_count += 1
            info["zero_gain_photo"] = True

        score_gain = 0.0
        if not is_off and not repeat_pair:
            vis_surf = self.vis_surface[target_v_idx, target_a_idx]
            new_surf = vis_surf & (~self.covered_surfaces)
            if new_surf.any():
                score_gain = float((new_surf.float() * self.surface_weights).sum().item())
                self.covered_surfaces |= new_surf
                self.total_score += torch.tensor(score_gain, dtype=torch.float32, device=self.device)

            vis_samp = self.vis_sample[target_v_idx, target_a_idx]
            if vis_samp.any():
                self.sample_coverage_counts += vis_samp.int()

            self.visited_pairs[target_v_idx, target_a_idx] = True

        if hard_gain > 0.0:
            reward += 110.0 * hard_gain
        if score_gain > 0.0:
            reward += 8.0 * torch.log(torch.tensor(1.0 + score_gain, device=self.device)).item()

        constraints_met = int(
            (self.sample_coverage_counts >= self.required_coverage).sum().item()
        )
        if self.phase == 0 and constraints_met == self.N_samples:
            self.phase = 1
            self.phase_switch_step = self.steps
            self.build_return_path(target_v_idx)
            reward += 500.0
            info["phase_changed"] = True

        done = False
        if self.phase == 1:
            if not is_off:
                reward -= 500.0
            ret_dist = self.get_shortest_return_distance(target_v_idx)

            # [P0-2] 返航卡死检测：如果 Phase 1 中无法返航，立即终止
            if ret_dist == float("inf") and target_v_idx != self.start_view_idx:
                reward -= 5000.0
                done = True
                info["return_unreachable"] = True
            else:
                reward -= 0.10 * ret_dist / max(1.0, self.max_scene_dist)
                if target_v_idx == self.start_view_idx:
                    reward += 1200.0
                    done = True

        _, _, vg2 = self.compute_view_residual_gain()
        info.update(
            {
                "valid": not bool(info["return_unreachable"]),
                "energy_cost": move_energy,
                "score_gain": score_gain,
                "hard_constraints_met_count": constraints_met,
                "hard_gain": hard_gain,
                "surface_gain": surface_gain,
                "view_residual_gain_after": float(vg2[target_v_idx].item()),
            }
        )
        self.last_action_info = {"repeat_pair": 1.0 if info["repeat_pair"] else 0.0}
        return self.get_state(), float(reward), done, info
