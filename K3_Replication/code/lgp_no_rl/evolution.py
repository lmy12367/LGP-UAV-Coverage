"""LGP program evolution and mission cost."""

import numpy as np
import torch

from settings import CONFIG as DEFAULT_CONFIG
from lgp_scorer import (
    make_smoke_test_program,
    make_human_prior_program_10d,
    get_feature_names,
    LGP_DIM_CONFIGS,
    init_lgp_population,
    lgp_crossover,
    lgp_mutation,
    repair_program_population,
    assert_output_protection,
    get_dependent_feature_indices,
    count_dependent_features,
    semantic_variance,
)


def get_lgp_dim_params(num_features: int):
    cfg = LGP_DIM_CONFIGS.get(num_features)
    if cfg is None:
        raise ValueError(f"Unsupported LGP_NUM_FEATURES={num_features}, must be 3/7/9/10")
    return cfg["num_features"], cfg["num_registers"], cfg["seq_len"]


def _make_initial_lgp_program(device: str, num_features: int) -> torch.Tensor:
    """Return the deterministic LGP cold-start seed used for training initialization.

    This helper belongs to training initialization only. It is not an evaluation
    fallback and it is not the default smoke-test entrypoint.
    """
    if int(num_features) == 10:
        return make_human_prior_program_10d(device=device)
    return make_smoke_test_program(device=device, num_features=num_features)


def _episode_cost_from_record(record: dict) -> float:
    """
    Lexicographic + ratio-based outer cost.

    Priority:
      1) finish 3-cover
      2) return safely
      3) lower J
      4) lower dead/rep/zero/energy among feasible runs
    """
    has_constraint_fields = ("constraints_met" in record) and ("total_constraints" in record)
    if has_constraint_fields:
        total_constraints = max(1, int(record.get("total_constraints", 0)))
        constraints_met = int(record.get("constraints_met", 0))
        success = bool(record.get("success", False))
        coverage_gap_ratio = max(
            0.0, float(total_constraints - constraints_met) / float(total_constraints)
        )
        return_fail = 1.0 if (constraints_met >= total_constraints and not success) else 0.0
    else:
        coverage_gap_ratio = 0.0
        return_fail = 1.0 if bool(record.get("fail", False)) else 0.0

    photo_count = max(1, int(record.get("photo_count", 0)))
    dead_ratio = float(record.get("dead_ratio", float(record.get("dead_ret", 0)) / float(photo_count)))
    rep_ratio = float(record.get("rep_ratio", float(record.get("rep_photo", 0)) / float(photo_count)))
    zero_ratio = float(record.get("zero_ratio", float(record.get("zero_photo", 0)) / float(photo_count)))
    energy_ratio = float(record.get("energy_ratio", 0.0))
    j_value = float(record.get("J", 0.0))
    catastrophic = 1.0 if bool(record.get("catastrophic", False)) else 0.0

    return (
        coverage_gap_ratio * 1_000_000.0
        + return_fail * 100_000.0
        + catastrophic * 10_000.0
        + dead_ratio * 4_000.0
        + rep_ratio * 4_500.0
        + zero_ratio * 3_500.0
        + energy_ratio * 1_500.0
        + j_value * 100.0
    )




class LGPEvolutionEngine:
    """
    Outer-loop LGP evolution engine with output protection and optional immigration.
    """

    def __init__(
        self,
        pop_size:          int   = DEFAULT_CONFIG.lgp_pop_size,
        num_features:      int   = DEFAULT_CONFIG.lgp_num_features,
        evals_per_program: int   = DEFAULT_CONFIG.lgp_evals_per_program,
        crossover_rate:    float = DEFAULT_CONFIG.lgp_crossover_rate,
        mutation_rate:     float = DEFAULT_CONFIG.lgp_mutation_rate,
        elite_ratio:       float = DEFAULT_CONFIG.lgp_elite_ratio,
        enable_immigration: bool = DEFAULT_CONFIG.enable_immigration,
        device: str = "cpu",
    ):
        self.pop_size          = pop_size
        self.num_features      = num_features
        self.evals_per_program = evals_per_program
        self.crossover_rate    = crossover_rate
        self.mutation_rate     = mutation_rate
        self.elite_ratio       = elite_ratio
        self.enable_immigration = enable_immigration
        self.device            = str(device)

        _, self.num_registers, self.seq_len = get_lgp_dim_params(num_features)

        self.initial_seed_program = _make_initial_lgp_program(device=self.device, num_features=num_features)
        self._last_hard_replaced = 0
        self._last_weak_flagged = 0
        self._last_missing_required_replaced = 0
        self._last_missing_progress_replaced = 0
        self._last_missing_antistall_replaced = 0
        self.last_generation_champion_program = None
        self.last_generation_champion_cost = None
        self.last_generation_history_best_program = None
        self.last_generation_history_best_cost = None
        self._semantic_required_feature_indices = frozenset()
        self._semantic_progress_feature_indices = frozenset()
        self._semantic_antistall_feature_indices = frozenset()
        if int(self.num_features) == 10:
            feature_names = get_feature_names(self.num_features)
            name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
            self._semantic_required_feature_indices = frozenset(
                name_to_idx[name]
                for name in ("photo_ratio", "precision_gap", "energy_ratio", "finished_return")
                if name in name_to_idx
            )
            self._semantic_progress_feature_indices = frozenset(
                name_to_idx[name]
                for name in ("curr_view_gain", "coverage_velocity")
                if name in name_to_idx
            )
            self._semantic_antistall_feature_indices = frozenset(
                name_to_idx[name]
                for name in ("dead_return_ratio", "repeat_ratio", "zero_gain_ratio")
                if name in name_to_idx
            )
        self.population = self._build_initial_population()

        assert_output_protection(self.population, self.num_registers)
        self.episode_records: list = [[] for _ in range(pop_size)]
        self.active_idx       = 0
        self.best_program_cache = self._select_post_filter_champion(self.population)
        self.global_best_program = self.best_program_cache.clone()
        if self.population.shape[0] > 0:
            self.population[0] = self.global_best_program.clone()
        self.global_best_cost = float("inf")
        self.generation_count   = 0
        self.last_history_best_updated = False

    def get_active_program(self) -> torch.Tensor:
        return self.population[self.active_idx]

    def record_episode(
        self,
        J: float,
        success: bool,
        constraints_met: int,
        total_constraints: int,
        dead_ret: int,
        rep_photo: int,
        zero_photo: int,
        photo_count: int,
        energy_ratio: float,
        map_name: str = "",
    ):
        safe_photo_count = max(1, int(photo_count))
        dead_ratio = float(dead_ret) / float(safe_photo_count)
        rep_ratio = float(rep_photo) / float(safe_photo_count)
        zero_ratio = float(zero_photo) / float(safe_photo_count)

        is_fail = (not success) or (constraints_met < total_constraints)
        is_catastrophic = (
            dead_ratio > 0.35
            or rep_ratio > 0.28
            or zero_ratio > 0.28
        )
        self.episode_records[self.active_idx].append({
            "J": float(J),
            "success": bool(success),
            "constraints_met": int(constraints_met),
            "total_constraints": int(total_constraints),
            "dead_ret": int(dead_ret),
            "rep_photo": int(rep_photo),
            "zero_photo": int(zero_photo),
            "photo_count": int(photo_count),
            "dead_ratio": float(dead_ratio),
            "rep_ratio": float(rep_ratio),
            "zero_ratio": float(zero_ratio),
            "energy_ratio": float(energy_ratio),
            "fail": bool(is_fail),
            "catastrophic": bool(is_catastrophic),
            "map": map_name,
        })
        self.active_idx = (self.active_idx + 1) % self.pop_size

    def should_evolve(self) -> bool:
        return all(len(records) >= self.evals_per_program for records in self.episode_records)

    def _program_metrics(self, program: torch.Tensor):
        dependent_feature_count = count_dependent_features(program, self.num_features, self.num_registers)
        variance = semantic_variance(program, self.num_features, self.num_registers, self.device)
        return dependent_feature_count, variance

    def _program_semantic_guard(self, program: torch.Tensor):
        dependent_features = get_dependent_feature_indices(program, self.num_features, self.num_registers)
        missing_required = self._semantic_required_feature_indices - dependent_features
        has_progress = (
            True
            if not self._semantic_progress_feature_indices
            else bool(dependent_features & self._semantic_progress_feature_indices)
        )
        has_antistall = (
            True
            if not self._semantic_antistall_feature_indices
            else bool(dependent_features & self._semantic_antistall_feature_indices)
        )
        return dependent_features, missing_required, has_progress, has_antistall

    def _make_light_initial_seed(self) -> torch.Tensor:
        non_terminal_len = max(1, self.seq_len - 1)

        for _ in range(32):
            program = self.initial_seed_program.clone()
            num_mutations = min(
                non_terminal_len,
                int(torch.randint(2, 4, (1,), device=self.device).item()),
            )
            instr_idx = torch.randperm(non_terminal_len, device=self.device)[:num_mutations]
            program[instr_idx, 1] = torch.randint(
                0, self.num_registers, (num_mutations,), device=self.device
            )
            program[instr_idx, 2] = torch.randint(
                0, self.num_registers, (num_mutations,), device=self.device
            )
            repaired = repair_program_population(
                program.unsqueeze(0), self.num_features, self.num_registers
            )[0]
            dependent_feature_count, variance = self._program_metrics(repaired)
            _, missing_required, has_progress, has_antistall = self._program_semantic_guard(repaired)
            if (
                dependent_feature_count > 2
                and variance >= 1e-5
                and not missing_required
                and has_progress
                and has_antistall
            ):
                return repaired

        return repair_program_population(
            self.initial_seed_program.unsqueeze(0), self.num_features, self.num_registers
        )[0]

    def _build_initial_population(self) -> torch.Tensor:
        population = init_lgp_population(
            pop_size=self.pop_size,
            seq_len=self.seq_len,
            num_features=self.num_features,
            num_registers=self.num_registers,
            device=self.device,
        )
        warm_start_count = min(8, self.pop_size)
        for idx in range(warm_start_count):
            population[idx] = self._make_light_initial_seed()
        return repair_program_population(population, self.num_features, self.num_registers)

    def _filter_degenerate_programs(self, population: torch.Tensor) -> torch.Tensor:
        filtered = population.clone()
        hard_replaced = 0
        weak_flagged = 0
        missing_required_replaced = 0
        missing_progress_replaced = 0
        missing_antistall_replaced = 0

        for idx in range(filtered.shape[0]):
            dependent_feature_count, variance = self._program_metrics(filtered[idx])
            _, missing_required, has_progress, has_antistall = self._program_semantic_guard(filtered[idx])
            if (
                dependent_feature_count <= 1
                or variance < 1e-5
                or missing_required
                or not has_progress
                or not has_antistall
            ):
                filtered[idx] = self._make_light_initial_seed()
                hard_replaced += 1
                if missing_required:
                    missing_required_replaced += 1
                if not has_progress:
                    missing_progress_replaced += 1
                if not has_antistall:
                    missing_antistall_replaced += 1
            elif dependent_feature_count == 2:
                weak_flagged += 1

        self._last_hard_replaced = hard_replaced
        self._last_weak_flagged = weak_flagged
        self._last_missing_required_replaced = missing_required_replaced
        self._last_missing_progress_replaced = missing_progress_replaced
        self._last_missing_antistall_replaced = missing_antistall_replaced
        return repair_program_population(filtered, self.num_features, self.num_registers)

    def _select_post_filter_champion_info(
        self,
        population: torch.Tensor,
        candidate_costs: list = None,
    ):
        if candidate_costs is None or len(candidate_costs) != population.shape[0]:
            candidate_costs = [float("inf")] * population.shape[0]

        best_idx = None
        best_key = None
        first_non_hard_idx = None

        for idx in range(population.shape[0]):
            dependent_feature_count, variance = self._program_metrics(population[idx])
            _, missing_required, has_progress, has_antistall = self._program_semantic_guard(population[idx])
            is_hard_degenerate = (dependent_feature_count <= 1) or (variance < 1e-5)
            if is_hard_degenerate or missing_required or not has_progress or not has_antistall:
                continue

            if first_non_hard_idx is None:
                first_non_hard_idx = idx

            key = (candidate_costs[idx], idx)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        if best_idx is not None:
            return (
                population[best_idx].clone().to(dtype=torch.long),
                int(best_idx),
                float(candidate_costs[best_idx]),
            )
        if first_non_hard_idx is not None:
            return (
                population[first_non_hard_idx].clone().to(dtype=torch.long),
                int(first_non_hard_idx),
                float(candidate_costs[first_non_hard_idx]),
            )
        return self._make_light_initial_seed().clone().to(dtype=torch.long), None, float("inf")

    def _select_post_filter_champion(
        self,
        population: torch.Tensor,
        candidate_costs: list = None,
    ) -> torch.Tensor:
        champion_program, _, _ = self._select_post_filter_champion_info(
            population,
            candidate_costs,
        )
        return champion_program

    def _compute_program_costs(self) -> list:
        costs = []
        for idx, records in enumerate(self.episode_records):
            if not records:
                costs.append(999999999.0)
                continue

            episode_costs = [_episode_cost_from_record(r) for r in records]
            mean_cost = sum(episode_costs) / len(episode_costs)
            map_costs = {}
            for r, ec in zip(records, episode_costs):
                m = r.get("map", "unknown")
                map_costs.setdefault(m, []).append(ec)
            worst_map_cost = max(sum(cs) / len(cs) for cs in map_costs.values()) if map_costs else mean_cost
            cost = (0.4 * mean_cost + 0.6 * worst_map_cost)
            dependent_feature_count = count_dependent_features(
                self.population[idx], self.num_features, self.num_registers
            )
            if dependent_feature_count == 2:
                cost += 8.0
            costs.append(cost)
        return costs

    def _evaluate_single_program_cost(self, program: torch.Tensor, post_filter_cost_fn) -> float:
        if program is None:
            return float("inf")
        candidate_costs = post_filter_cost_fn(program.unsqueeze(0))
        if len(candidate_costs) != 1:
            raise ValueError(
                f"post_filter_cost_fn returned {len(candidate_costs)} costs for single program, expected 1."
            )
        return float(candidate_costs[0])

    def evolve(self, post_filter_cost_fn=None, raw_top_k: int = 4):
        """Run full audit on raw top-k from the old population before breeding.
        Champion refresh, breeding elites, and archive preservation share one pressure.
        """
        self.generation_count += 1
        self.last_history_best_updated = False
        costs = self._compute_program_costs()

        fail_counts = [sum(1 for r in recs if r["fail"]) if recs else 999 for recs in self.episode_records]
        cat_counts  = [sum(1 for r in recs if r["catastrophic"]) if recs else 999 for recs in self.episode_records]

        sortable = [(costs[i], i) for i in range(self.pop_size)]
        sortable.sort(key=lambda x: x[0])

        best_idx     = sortable[0][1]
        best_records = self.episode_records[best_idx]
        has_fail     = any(r["fail"] for r in best_records)

        best_cost   = costs[best_idx]
        worst_cost  = max(costs)
        total_fails = sum(f if f < 999 else 0 for f in fail_counts)
        print(
            f"    [LGP evolve gen={self.generation_count}] "
            f"best_cost={best_cost:.3f} worst_cost={worst_cost:.3f} "
            f"total_fails={total_fails} raw_best_has_no_fail={not has_fail} "
            f"immigration={self.enable_immigration}"
        )

        if post_filter_cost_fn is None:
            raise ValueError("LGPEvolutionEngine.evolve requires post_filter_cost_fn for real champion refresh.")

        num_elites = min(self.pop_size, max(2, int(self.pop_size * self.elite_ratio)))
        audited_pool_size = min(self.pop_size, max(max(1, int(raw_top_k)), num_elites))
        raw_candidate_indices = [int(x[1]) for x in sortable[:audited_pool_size]]
        archive_idx = 0 if self.global_best_program is not None and self.pop_size > 0 else None
        if archive_idx is not None and archive_idx not in raw_candidate_indices:
            if len(raw_candidate_indices) >= audited_pool_size:
                raw_candidate_indices = raw_candidate_indices[:-1]
            raw_candidate_indices = [archive_idx] + raw_candidate_indices
        raw_candidate_indices = list(dict.fromkeys(raw_candidate_indices))
        if len(raw_candidate_indices) < num_elites:
            raise ValueError(
                f"Audited candidate pool has {len(raw_candidate_indices)} programs, fewer than num_elites={num_elites}."
            )

        raw_candidate_tensor = torch.tensor(raw_candidate_indices, dtype=torch.long, device=self.device)
        candidate_population = self.population[raw_candidate_tensor].clone()
        candidate_costs_post_filter = [None] * candidate_population.shape[0]
        reused_exact_program_costs = 0

        representative_local_indices = []
        duplicate_local_to_rep = {}
        for local_idx in range(candidate_population.shape[0]):
            representative_idx = None
            for rep_local_idx in representative_local_indices:
                if torch.equal(candidate_population[local_idx], candidate_population[rep_local_idx]):
                    representative_idx = rep_local_idx
                    break
            if representative_idx is None:
                representative_local_indices.append(local_idx)
            else:
                duplicate_local_to_rep[local_idx] = representative_idx
                reused_exact_program_costs += 1

        if representative_local_indices:
            representative_tensor = torch.tensor(
                representative_local_indices,
                dtype=torch.long,
                device=self.device,
            )
            representative_population = candidate_population[representative_tensor]
            representative_costs = post_filter_cost_fn(representative_population)
            if len(representative_costs) != representative_population.shape[0]:
                raise ValueError(
                    f"post_filter_cost_fn returned {len(representative_costs)} costs, "
                    f"expected {representative_population.shape[0]}."
                )
            for local_idx, cost in zip(representative_local_indices, representative_costs):
                candidate_costs_post_filter[local_idx] = float(cost)
            for duplicate_local_idx, representative_idx in duplicate_local_to_rep.items():
                candidate_costs_post_filter[duplicate_local_idx] = float(
                    candidate_costs_post_filter[representative_idx]
                )

        if any(cost is None for cost in candidate_costs_post_filter):
            raise ValueError("Failed to resolve all post-filter candidate costs.")

        selected_program, current_best_local_idx, current_best_cost = self._select_post_filter_champion_info(
            candidate_population,
            candidate_costs_post_filter,
        )
        self.last_generation_champion_program = selected_program.clone()
        self.last_generation_champion_cost = float(current_best_cost)
        self.best_program_cache = selected_program.clone()

        incumbent_cost = self.global_best_cost
        if self.global_best_program is not None:
            matching_incumbent_costs = [
                float(candidate_costs_post_filter[local_idx])
                for local_idx in range(candidate_population.shape[0])
                if torch.equal(candidate_population[local_idx], self.global_best_program)
            ]
            if matching_incumbent_costs:
                incumbent_cost = min(matching_incumbent_costs)
                self.global_best_cost = incumbent_cost
            else:
                incumbent_cost = self._evaluate_single_program_cost(self.global_best_program, post_filter_cost_fn)
                self.global_best_cost = incumbent_cost

        if self.global_best_program is None or current_best_cost < incumbent_cost:
            self.global_best_program = self.best_program_cache.clone()
            self.global_best_cost = current_best_cost
            self.last_history_best_updated = True

        self.best_program_cache = self.global_best_program.clone()
        self.last_generation_history_best_program = self.best_program_cache.clone()
        self.last_generation_history_best_cost = (
            float(self.global_best_cost) if np.isfinite(self.global_best_cost) else None
        )
        post_filter_feature_count, post_filter_variance = self._program_metrics(self.best_program_cache)

        full_rank_local = list(range(len(raw_candidate_indices)))
        full_rank_local.sort(
            key=lambda local_idx: (
                float(candidate_costs_post_filter[local_idx]),
                int(raw_candidate_indices[local_idx]),
            )
        )

        breeding_elite_indices = []
        used_global_indices = set()
        for local_idx in full_rank_local:
            global_idx = int(raw_candidate_indices[local_idx])
            if global_idx in used_global_indices:
                continue
            breeding_elite_indices.append(global_idx)
            used_global_indices.add(global_idx)
            if len(breeding_elite_indices) >= num_elites:
                break

        if len(breeding_elite_indices) != num_elites:
            raise ValueError(
                f"Failed to build breeding elites: got {len(breeding_elite_indices)}, expected {num_elites}."
            )

        print(
            f"    [LGP full-audit] requested_raw_top_k={raw_top_k} audited_pool_size={audited_pool_size} "
            f"current_best_cost={current_best_cost:.3f} global_best_cost={self.global_best_cost:.3f} "
            f"history_best_updated={self.last_history_best_updated} breeding_elites={breeding_elite_indices} "
            f"reused_exact_program_costs={reused_exact_program_costs}"
        )

        elite_indices = torch.tensor(breeding_elite_indices, dtype=torch.long, device=self.device)
        breeding_pool = self.population[elite_indices].clone()
        archive_program = self.global_best_program if self.global_best_program is not None else self.best_program_cache

        next_pop = torch.zeros_like(self.population)
        if num_elites > 1:
            carry_elites = []
            carry_target = max(0, num_elites - 1)
            for elite in breeding_pool:
                if len(carry_elites) >= carry_target:
                    break
                if torch.equal(elite, archive_program):
                    continue
                carry_elites.append(elite)
            if len(carry_elites) < carry_target:
                for elite in breeding_pool:
                    if len(carry_elites) >= carry_target:
                        break
                    carry_elites.append(elite)
            if carry_elites:
                next_pop[1:1 + len(carry_elites)] = torch.stack(carry_elites, dim=0)

        num_children = self.pop_size - num_elites
        num_immigrants = 2 if self.enable_immigration else 0
        num_offspring  = max(0, num_children - num_immigrants)

        if num_offspring > 0:
            p1_idx = torch.randint(0, num_elites, (num_offspring,), device=self.device)
            p2_idx = torch.randint(0, num_elites, (num_offspring,), device=self.device)
            p1 = breeding_pool[p1_idx]
            p2 = breeding_pool[p2_idx]

            do_cross = torch.rand(num_offspring, device=self.device) < self.crossover_rate
            children = lgp_crossover(p1, p2, self.num_features, self.num_registers, device=self.device)
            offspring = torch.where(do_cross.view(num_offspring, 1, 1), children, p1)
            offspring = lgp_mutation(
                offspring,
                self.mutation_rate,
                self.num_features,
                self.num_registers,
                device=self.device,
            )
            next_pop[num_elites:num_elites + num_offspring] = offspring

        if num_immigrants > 0:
            immigrants = init_lgp_population(
                pop_size=num_immigrants,
                seq_len=self.seq_len,
                num_features=self.num_features,
                num_registers=self.num_registers,
                device=self.device,
            )
            next_pop[num_elites + num_offspring:] = immigrants
            print(f"    [LGP immigration] injected {num_immigrants} new random program(s)")

        tail_population = next_pop[1:].clone()
        repaired_tail = repair_program_population(tail_population, self.num_features, self.num_registers)
        filtered_tail = self._filter_degenerate_programs(repaired_tail)
        self.population = torch.zeros_like(self.population)
        self.population[1:] = filtered_tail

        archive_program = self.global_best_program if self.global_best_program is not None else self.best_program_cache
        self.population[0] = archive_program.clone()

        assert_output_protection(self.population, self.num_registers)
        print(
            f"    [LGP anti-degen] hard_replaced={self._last_hard_replaced} "
            f"weak_flagged={self._last_weak_flagged} "
            f"missing_required_replaced={self._last_missing_required_replaced} "
            f"missing_progress_replaced={self._last_missing_progress_replaced} "
            f"missing_antistall_replaced={self._last_missing_antistall_replaced} "
            f"archive_slot=0"
        )
        print(
            f"    [LGP champion refresh] post_filter_feature_count={post_filter_feature_count} "
            f"post_filter_variance={post_filter_variance:.6f}"
        )

        self.episode_records = [[] for _ in range(self.pop_size)]
        self.active_idx = 0

    def get_best_program(self) -> torch.Tensor:
        if self.global_best_program is not None:
            return self.global_best_program.clone()
        if self.best_program_cache is None:
            self.best_program_cache = self._select_post_filter_champion(self.population)
        return self.best_program_cache.clone()

    def reset_episode(self):
        pass
