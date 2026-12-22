"""Shared rolling-GA search with the unused PPO critic call removed.

Copied from TensorizedGAPlanner.plan; all candidate search, memory, adaptive
horizon, simulation, repair and return logic are retained. Only the hypothetical
state/critic block is replaced by a zero legacy argument. This local copy keeps
existing Full LGP and other baseline files unchanged. Coverage predicates
use the explicit K=2 environment requirement; other search semantics match K3
Simple Linear, including the 6-step rolling-memory reuse threshold.
"""
import torch
from gpu_uav_planner import TensorizedGAPlanner


class FixedRateGAPlanner(TensorizedGAPlanner):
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
            unsat_mask = self.env.sample_coverage_counts < self.required_coverage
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
                (self.env.sample_coverage_counts >= self.required_coverage).sum().item()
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
        unsatisfied_mask   = self.env.sample_coverage_counts < self.required_coverage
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

                # No PPO critic is constructed or evaluated. The pure linear
                # scorer does not consume this legacy argument.
                value_bonus = torch.zeros_like(b_energy)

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

