"""Formal training entrypoint for the UAV coverage planner."""

import argparse
import copy
import datetime
import glob
import json
import os
import time

import numpy as np
import torch

from gpu_uav_env import GpuUAVEnvironment, DEVICE
from gpu_uav_planner import TensorizedGAPlanner
from lgp_scorer import (
    TensorizedLGPScorer,
    make_smoke_test_program,
    make_human_prior_program_10d,
    decode_program_to_str,
    get_feature_names,
    LGP_DIM_CONFIGS,
    LGP_FEATURE_NAMES,
    init_lgp_population,
    lgp_crossover,
    lgp_mutation,
    repair_program_population,
    assert_output_protection,
    get_dependent_feature_indices,
    count_dependent_features,
    semantic_variance,
)
from ppo_agent import PPOAgent
from runtime_utils import (
    ExperimentConfig,
    experiment_ablation_dict,
    experiment_config_from_dict,
    experiment_config_to_dict,
    set_global_seed,
    update_stagnation_steps,
)


DEFAULT_CONFIG = ExperimentConfig()
TRAINING_PROTOCOL_VERSION = "formal_train_v4"
COMPATIBLE_RESUME_PROTOCOL_VERSIONS = {TRAINING_PROTOCOL_VERSION, "formal_train_v3", "formal_train_v2"}
FORMAL_LGP_PROGRAM_KEY = "formal_best_lgp_program"
FORMAL_AGENT_STATE_KEY = "formal_best_agent_state"

JSON_PATHS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "train", "*.json")))


def get_lgp_dim_params(num_features: int):
    cfg = LGP_DIM_CONFIGS.get(num_features)
    if cfg is None:
        raise ValueError(f"Unsupported LGP_NUM_FEATURES={num_features}, must be 3/7/9/10")
    return cfg["num_features"], cfg["num_registers"], cfg["seq_len"]



def _make_run_dir(base_dir: str, scorer_type: str, ablation_tag: str = "") -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{ablation_tag}" if ablation_tag else ""
    run_dir = os.path.join(base_dir, f"run_{scorer_type}{tag}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir



def _make_initial_lgp_program(device: str, num_features: int) -> torch.Tensor:
    """Return the deterministic LGP cold-start seed used for training initialization.

    This helper belongs to training initialization only. It is not an evaluation
    fallback and it is not the default smoke-test entrypoint.
    """
    if int(num_features) == 10:
        return make_human_prior_program_10d(device=device)
    return make_smoke_test_program(device=device, num_features=num_features)


def _ablation_tag(config: ExperimentConfig) -> str:
    if config.scorer_type == "human_linear":
        return "H"
    if config.scorer_type == "linear":
        raise ValueError(
            "scorer_type='linear' is disabled in V10.2. "
            "The legacy old A-group path is tracked as linear = linear_A = old A-group."
        )
    nf = config.lgp_num_features
    tm = "3m" if config.enable_three_mode else ""
    gs = "gs" if config.enable_greedy_seed else ""
    tb = "tb" if config.enable_tabu else ""
    ta = "ta" if config.enable_target_aware else ""
    return f"lgp{nf}{tm}{gs}{tb}{ta}"


def _extract_covered_pairs_per_sample(env: GpuUAVEnvironment):
    with torch.no_grad():
        visited_idx = env.visited_pairs.nonzero(as_tuple=False)
        if visited_idx.numel() == 0:
            return {sp["id"]: [] for sp in env.sample_points}
        v_idx = visited_idx[:, 0]
        a_idx = visited_idx[:, 1]
        idx_to_view_id  = [vp["id"]  for vp in env.view_points]
        idx_to_angle_id = env.angle_ids
        out = {}
        for s_i, sp in enumerate(env.sample_points):
            mask = env.vis_sample[v_idx, a_idx, s_i]
            sel  = visited_idx[mask]
            out[sp["id"]] = [[idx_to_view_id[vv], idx_to_angle_id[aa]] for vv, aa in sel.tolist()]
        return out


def _compute_advisor_J(env: GpuUAVEnvironment) -> float:
    total_direction_pairs = float(env.static_angle_mask[:, :env.real_angle_count].sum().item())
    map_total_precision   = float(env.surface_weights.sum().item())
    photo_ratio   = float(env.photo_count) / max(1.0, total_direction_pairs)
    precision_gap = 1.0 - float(env.total_score.item()) / max(1e-6, map_total_precision)
    energy_ratio  = float(env.total_energy.item()) / env.tsp_baseline_energy
    return photo_ratio + precision_gap + energy_ratio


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




def _capture_agent_state(agent: PPOAgent):
    state = {}
    if hasattr(agent, "policy"):
        state["policy"] = _freeze_agent_state_value(agent.policy.state_dict())
    if hasattr(agent, "optimizer"):
        try:
            state["optimizer"] = _freeze_agent_state_value(agent.optimizer.state_dict())
        except Exception:
            pass
    return state


def _restore_agent_state(agent: PPOAgent, state: dict):
    if not state:
        return
    if "policy" in state and hasattr(agent, "policy"):
        agent.policy.load_state_dict(state["policy"])
        if hasattr(agent, "policy_old"):
            agent.policy_old.load_state_dict(agent.policy.state_dict())
    if "optimizer" in state and hasattr(agent, "optimizer"):
        try:
            agent.optimizer.load_state_dict(state["optimizer"])
            policy_device = next(agent.policy.parameters()).device
            for param_state in agent.optimizer.state.values():
                _move_optimizer_state_inplace(param_state, policy_device)
        except Exception:
            pass





def run_lgp_smoke_test(config: ExperimentConfig):
    """Developer-only validation tool for the LGP seed program and operators."""
    print("=" * 60)
    print(f"  LGP Smoke Test - nf={config.lgp_num_features}, OUTPUT protection check")
    print("=" * 60)

    device = str(DEVICE)
    nf, nr, sl = get_lgp_dim_params(config.lgp_num_features)
    feature_names = get_feature_names(nf)

    program = _make_initial_lgp_program(device=device, num_features=nf)
    print(f"\n{decode_program_to_str(program, feature_names, nr)}\n")

    scorer = TensorizedLGPScorer(num_registers=nr, num_features=nf, device=device)
    batch_size = 512
    features = torch.rand(batch_size, nf, device=DEVICE)
    scores = scorer.execute(features, program)
    print(f"[Normal input] batch={batch_size}, scores mean={scores.mean().item():.4f}")
    print(f"  any NaN: {torch.isnan(scores).any().item()}  any Inf: {torch.isinf(scores).any().item()}")

    pop = init_lgp_population(
        pop_size=16,
        seq_len=sl,
        seed_program=program,
        num_features=nf,
        num_registers=nr,
        device=device,
    )
    assert pop.shape == (16, sl, 4)
    assert_output_protection(pop, nr)
    print("[OUTPUT protection] initial population check passed")

    mutated = lgp_mutation(pop, 0.3, nf, nr, device=device)
    assert_output_protection(mutated, nr)
    print("[OUTPUT protection] mutation check passed")
    print("=" * 60)
    print("  LGP Smoke Test PASSED")
    print("=" * 60)
    print()


def _comparable_config_dict(config: ExperimentConfig):
    data = experiment_config_to_dict(config).copy()
    data.pop("resume_training", None)
    data.pop("resume_run_dir", None)
    data.pop("resume_fix_legacy_episode_off_by_one", None)
    data.pop("base_results_dir", None)
    data.pop("max_episodes", None)
    data.pop("checkpoint_interval", None)
    return data


def _save_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _save_lgp_generation_snapshot(
    run_dir: str,
    last_completed_episode: int,
    lgp_engine: LGPEvolutionEngine,
    formal_best_agent_state: dict,
    current_agent_state: dict,
):
    if lgp_engine is None:
        return

    generation = int(getattr(lgp_engine, "generation_count", 0))
    if generation <= 0:
        return

    snapshot_root = os.path.join(run_dir, "lgp_generation_snapshots")
    snapshot_dir = os.path.join(
        snapshot_root,
        f"gen_{generation:03d}_ep_{int(last_completed_episode):04d}",
    )
    os.makedirs(snapshot_dir, exist_ok=True)

    feature_names = get_feature_names(lgp_engine.num_features)
    num_registers = lgp_engine.num_registers

    history_best_program = lgp_engine.get_best_program()
    generation_champion_program = getattr(lgp_engine, "last_generation_champion_program", None)
    if generation_champion_program is None:
        generation_champion_program = history_best_program

    history_best_cost = getattr(lgp_engine, "last_generation_history_best_cost", None)
    generation_champion_cost = getattr(lgp_engine, "last_generation_champion_cost", None)

    metadata = {
        "episode": int(last_completed_episode),
        "lgp_generation": generation,
        "history_best_updated": bool(getattr(lgp_engine, "last_history_best_updated", False)),
        "history_best_cost": (
            float(history_best_cost) if history_best_cost is not None else None
        ),
        "generation_champion_cost": (
            float(generation_champion_cost) if generation_champion_cost is not None else None
        ),
        "num_features": int(lgp_engine.num_features),
        "num_registers": int(lgp_engine.num_registers),
        "programs_identical": bool(torch.equal(history_best_program, generation_champion_program)),
    }
    _save_json(os.path.join(snapshot_dir, "metadata.json"), metadata)

    torch.save(history_best_program.cpu(), os.path.join(snapshot_dir, "history_best_program.pth"))
    with open(os.path.join(snapshot_dir, "history_best_program.txt"), "w", encoding="utf-8") as f:
        f.write(decode_program_to_str(history_best_program, feature_names, num_registers))

    torch.save(
        generation_champion_program.cpu(),
        os.path.join(snapshot_dir, "generation_champion_program.pth"),
    )
    with open(
        os.path.join(snapshot_dir, "generation_champion_program.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(decode_program_to_str(generation_champion_program, feature_names, num_registers))

    torch.save(formal_best_agent_state, os.path.join(snapshot_dir, "history_best_agent_state.pth"))
    torch.save(current_agent_state, os.path.join(snapshot_dir, "generation_end_agent_state.pth"))
    print(
        f">>> [LGP SNAPSHOT] Saved generation artifact at gen={generation} "
        f"episode={int(last_completed_episode)} -> {snapshot_dir} <<<"
    )


def _freeze_agent_state_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {
            copy.deepcopy(key): _freeze_agent_state_value(nested)
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [_freeze_agent_state_value(nested) for nested in value]
    if isinstance(value, tuple):
        return tuple(_freeze_agent_state_value(nested) for nested in value)
    if isinstance(value, set):
        return {_freeze_agent_state_value(nested) for nested in value}
    return copy.deepcopy(value)


def _move_optimizer_state_inplace(value, device):
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        for key, nested in value.items():
            value[key] = _move_optimizer_state_inplace(nested, device)
        return value
    if isinstance(value, list):
        for idx, nested in enumerate(value):
            value[idx] = _move_optimizer_state_inplace(nested, device)
        return value
    if isinstance(value, tuple):
        return tuple(_move_optimizer_state_inplace(nested, device) for nested in value)
    return value


def _save_training_checkpoint(
    run_dir,
    last_completed_episode,
    agent,
    best_J_dict,
    history_metrics,
    best_lgp_program,
    best_lgp_agent_state,
    lgp_engine,
    config: ExperimentConfig,
    curriculum_rng: np.random.RandomState,
    *,
    checkpoint_kind: str,
    checkpoint_reason: str,
    is_formal_eval_candidate: bool,
    seen_training_maps,
    full_map_cycle_count: int,
):
    formal_best_lgp_program = None
    if lgp_engine is not None:
        formal_best_lgp_program = lgp_engine.get_best_program()
    elif best_lgp_program is not None:
        formal_best_lgp_program = best_lgp_program

    formal_best_agent_state = _capture_agent_state(agent)
    if formal_best_lgp_program is not None and best_lgp_agent_state is not None:
        formal_best_agent_state = best_lgp_agent_state
    current_agent_state = _capture_agent_state(agent)

    ckpt_data = {
        "episode": int(last_completed_episode) - 1,
        "last_completed_episode": int(last_completed_episode),
        "checkpoint_kind": checkpoint_kind,
        "checkpoint_reason": checkpoint_reason,
        "is_formal_eval_candidate": bool(is_formal_eval_candidate),
        "seen_training_maps": sorted(list(seen_training_maps)),
        "full_map_cycle_count": int(full_map_cycle_count),
        "best_J_dict": best_J_dict,
        "history_metrics": history_metrics,
        FORMAL_LGP_PROGRAM_KEY: (
            formal_best_lgp_program.cpu() if formal_best_lgp_program is not None else None
        ),
        FORMAL_AGENT_STATE_KEY: formal_best_agent_state,
        "lgp_population": lgp_engine.population.cpu() if lgp_engine is not None else None,
        "lgp_active_idx": lgp_engine.active_idx if lgp_engine is not None else 0,
        "lgp_episode_records": lgp_engine.episode_records if lgp_engine is not None else [],
        "lgp_global_best_cost": (
            float(lgp_engine.global_best_cost)
            if (lgp_engine is not None and np.isfinite(lgp_engine.global_best_cost))
            else None
        ),
        "lgp_num_features": config.lgp_num_features,
        "lgp_generation": lgp_engine.generation_count if lgp_engine is not None else 0,
        "ablation_config": experiment_ablation_dict(config),
        "experiment_config": experiment_config_to_dict(config),
        "training_protocol_version": TRAINING_PROTOCOL_VERSION,
        "seed": config.seed,
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "curriculum_rng_state": curriculum_rng.get_state(),
    }
    torch.save(ckpt_data, os.path.join(run_dir, "training_checkpoint.pth"))
    torch.save(current_agent_state, os.path.join(run_dir, "ppo_latest_full.pth"))

    if (
        lgp_engine is not None
        and checkpoint_kind == "formal"
        and checkpoint_reason == "generation_end"
    ):
        _save_lgp_generation_snapshot(
            run_dir=run_dir,
            last_completed_episode=last_completed_episode,
            lgp_engine=lgp_engine,
            formal_best_agent_state=formal_best_agent_state,
            current_agent_state=current_agent_state,
        )


def _load_training_checkpoint(run_dir, agent, lgp_engine, config: ExperimentConfig, curriculum_rng):
    ckpt_path = os.path.join(run_dir, "training_checkpoint.pth")
    agent_state_path = os.path.join(run_dir, "ppo_latest_full.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.exists(agent_state_path):
        legacy_agent_path = os.path.join(run_dir, "ppo_latest.pth")
        if not os.path.exists(legacy_agent_path):
            raise FileNotFoundError(
                f"Missing PPO weights for resume: expected {agent_state_path} or {legacy_agent_path}"
            )

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    checkpoint_protocol = ckpt.get("training_protocol_version")
    if checkpoint_protocol not in COMPATIBLE_RESUME_PROTOCOL_VERSIONS:
        raise ValueError(
            "Incompatible old checkpoint detected. This formal training line must restart from Episode 1."
        )
    if checkpoint_protocol != TRAINING_PROTOCOL_VERSION:
        print(
            f">>> [RESUME MIGRATION] Upgrading legacy protocol {checkpoint_protocol} -> {TRAINING_PROTOCOL_VERSION} on next save <<<"
        )
    saved_config = ckpt.get("experiment_config")
    if saved_config is not None:
        checkpoint_config = experiment_config_from_dict(saved_config, defaults=config)
        if _comparable_config_dict(checkpoint_config) != _comparable_config_dict(config):
            raise ValueError(
                "Resume config mismatch between current ExperimentConfig and checkpoint experiment_config."
            )
    else:
        saved_ablation = ckpt.get("ablation_config", {})
        if saved_ablation and saved_ablation != experiment_ablation_dict(config):
            raise ValueError(
                "Resume config mismatch between current ExperimentConfig and checkpoint ablation_config."
            )

    if "last_completed_episode" in ckpt:
        last_completed_episode = int(ckpt["last_completed_episode"])
    else:
        last_completed_episode = int(ckpt.get("episode", -1)) + 1
        if config.resume_fix_legacy_episode_off_by_one:
            last_completed_episode = max(0, last_completed_episode - 1)
            print(
                f">>> [RESUME FIX] Applied legacy off-by-one correction. last_completed_episode={last_completed_episode} <<<"
            )

    start_episode = last_completed_episode
    best_J_dict = ckpt.get("best_J_dict", {})
    history_metrics = ckpt.get(
        "history_metrics",
        {"scores": [], "energy": [], "photos": [], "success": [], "J": []},
    )
    seen_training_maps = {str(path) for path in ckpt.get("seen_training_maps", [])}
    full_map_cycle_count = int(ckpt.get("full_map_cycle_count", 0))

    best_lgp_program = ckpt.get(FORMAL_LGP_PROGRAM_KEY, None)
    if best_lgp_program is None:
        best_lgp_program = ckpt.get("lgp_best_program")
    if best_lgp_program is None:
        best_lgp_program = ckpt.get("best_lgp_program", None)
    if best_lgp_program is not None:
        best_lgp_program = best_lgp_program.to(DEVICE)

    best_lgp_agent_state = ckpt.get(FORMAL_AGENT_STATE_KEY)

    if lgp_engine is not None:
        saved_population = ckpt.get("lgp_population")
        if saved_population is not None:
            if tuple(saved_population.shape) != tuple(lgp_engine.population.shape):
                raise ValueError(
                    f"Checkpoint lgp_population shape {tuple(saved_population.shape)} "
                    f"does not match current engine {tuple(lgp_engine.population.shape)}."
                )
            lgp_engine.population = saved_population.to(DEVICE)
        lgp_engine.active_idx = int(ckpt.get("lgp_active_idx", 0))
        lgp_engine.episode_records = ckpt.get(
            "lgp_episode_records", [[] for _ in range(lgp_engine.pop_size)]
        )
        lgp_engine.generation_count = int(ckpt.get("lgp_generation", 0))
        lgp_engine.best_program_cache = best_lgp_program.clone() if best_lgp_program is not None else None
        lgp_engine.global_best_program = best_lgp_program.clone() if best_lgp_program is not None else None
        saved_global_best_cost = ckpt.get("lgp_global_best_cost")
        lgp_engine.global_best_cost = (
            float(saved_global_best_cost)
            if saved_global_best_cost is not None
            else float("inf")
        )
        lgp_engine.last_history_best_updated = False
        if lgp_engine.global_best_program is not None and lgp_engine.population.shape[0] > 0:
            lgp_engine.population[0] = lgp_engine.global_best_program.clone()

    if os.path.exists(agent_state_path):
        agent_state = torch.load(agent_state_path, map_location=DEVICE, weights_only=False)
        _restore_agent_state(agent, agent_state)
    else:
        legacy_agent_path = os.path.join(run_dir, "ppo_latest.pth")
        agent.policy.load_state_dict(torch.load(legacy_agent_path, map_location=DEVICE, weights_only=False))
        agent.policy_old.load_state_dict(agent.policy.state_dict())

    if best_lgp_agent_state is None and best_lgp_program is not None:
        best_lgp_agent_state = _capture_agent_state(agent)

    np_rng = ckpt.get("numpy_rng_state")
    if np_rng is not None:
        np.random.set_state(np_rng)
    torch_rng = ckpt.get("torch_rng_state")
    if torch_rng is not None:
        torch.set_rng_state(torch_rng.cpu())
    cuda_rng = ckpt.get("cuda_rng_state")
    if cuda_rng is not None and torch.cuda.is_available():
        try:
            saved_cuda_states = [state.cpu() for state in cuda_rng]
            current_cuda_states = torch.cuda.get_rng_state_all()
            size_mismatch = (
                len(saved_cuda_states) != len(current_cuda_states)
                or any(
                    saved_state.numel() != current_state.numel()
                    for saved_state, current_state in zip(saved_cuda_states, current_cuda_states)
                )
            )
            if size_mismatch:
                print(
                    ">>> [RESUME WARNING] Skipping CUDA RNG restore because the saved RNG state "
                    "does not match the current CUDA generator layout. Training can continue, "
                    "but exact post-resume bitwise reproducibility is not guaranteed. <<<"
                )
            else:
                torch.cuda.set_rng_state_all(saved_cuda_states)
        except RuntimeError as exc:
            print(
                ">>> [RESUME WARNING] Skipping CUDA RNG restore after RuntimeError: "
                f"{exc}. Training can continue, but exact post-resume bitwise reproducibility "
                "is not guaranteed. <<<"
            )
    curriculum_rng_state = ckpt.get("curriculum_rng_state")
    if curriculum_rng_state is not None:
        curriculum_rng.set_state(curriculum_rng_state)

    return (
        start_episode,
        best_J_dict,
        history_metrics,
        best_lgp_program,
        best_lgp_agent_state,
        seen_training_maps,
        full_map_cycle_count,
    )


def run_training(config: ExperimentConfig, json_paths=None):
    config = experiment_config_from_dict(experiment_config_to_dict(config), defaults=config)
    if json_paths is None:
        json_paths = JSON_PATHS
    json_paths = list(json_paths)
    if not json_paths:
        raise ValueError("run_training requires at least one training map.")

    set_global_seed(config.seed)
    scorer_type = config.scorer_type
    nf, nr, _ = get_lgp_dim_params(config.lgp_num_features) if scorer_type == "lgp" else (9, 22, 12)
    feature_names = get_feature_names(nf) if scorer_type == "lgp" else LGP_FEATURE_NAMES

    if config.resume_training:
        if not config.resume_run_dir:
            raise ValueError("resume_training=True requires resume_run_dir to be set.")
        if not os.path.isdir(config.resume_run_dir):
            raise FileNotFoundError(f"Resume run dir not found: {config.resume_run_dir}")
        run_dir = config.resume_run_dir
    else:
        run_dir = _make_run_dir(config.base_results_dir, scorer_type, _ablation_tag(config))

    ablation_cfg_str = (
        f"scorer={config.scorer_type} nf={config.lgp_num_features} "
        f"3mode={config.enable_three_mode} greedy={config.enable_greedy_seed} "
        f"tabu={config.enable_tabu} target_aware={config.enable_target_aware} "
        f"seed={config.seed}"
    )
    print(f"--- [V10.1] {ablation_cfg_str} on {DEVICE} maps={len(json_paths)} ---")

    saved_config_payload = experiment_config_to_dict(config)
    saved_config_payload["ablation_config"] = experiment_ablation_dict(config)

    envs = {}
    for jp in json_paths:
        envs[jp] = GpuUAVEnvironment(jp, device=DEVICE)
        print(
            f"  Map '{jp}': N_views={envs[jp].N_views}, "
            f"N_samples={envs[jp].N_samples}, tsp={envs[jp].tsp_baseline_energy:.2f}"
        )

    agent = PPOAgent(state_dim=20, lr=2e-4, imitation_weight=0.0)
    curriculum_rng = np.random.RandomState(config.seed)

    lgp_program = None
    lgp_engine = None
    if scorer_type == "lgp":
        # Deterministic cold-start seed for training initialization only.
        lgp_program = _make_initial_lgp_program(device=str(DEVICE), num_features=nf)
        lgp_engine = LGPEvolutionEngine(
            pop_size=config.lgp_pop_size,
            num_features=nf,
            evals_per_program=config.lgp_evals_per_program,
            crossover_rate=config.lgp_crossover_rate,
            mutation_rate=config.lgp_mutation_rate,
            elite_ratio=config.lgp_elite_ratio,
            enable_immigration=config.enable_immigration,
            device=DEVICE,
        )
        print(f"\n{decode_program_to_str(lgp_program, feature_names, nr)}\n")

    history_metrics = {"scores": [], "energy": [], "photos": [], "success": [], "J": []}
    final_output_data = {}
    best_J_dict = {}
    best_lgp_program = lgp_program.detach().clone() if lgp_program is not None else None
    best_lgp_agent_state = _capture_agent_state(agent) if lgp_program is not None else None
    start_time = time.time()
    start_episode = 0

    full_map_cycle_count = 0
    seen_training_maps = set()
    if config.resume_training:
        (
            start_episode,
            best_J_dict,
            history_metrics,
            best_lgp_program,
            best_lgp_agent_state,
            seen_training_maps,
            full_map_cycle_count,
        ) = _load_training_checkpoint(
            run_dir=run_dir,
            agent=agent,
            lgp_engine=lgp_engine,
            config=config,
            curriculum_rng=curriculum_rng,
        )
        if scorer_type == "lgp" and best_lgp_program is not None:
            lgp_program = best_lgp_program.clone()
        print(f">>> [RESUME] Resume from Episode {start_episode + 1} <<<\n")

    _save_json(os.path.join(run_dir, "ablation_config.json"), saved_config_payload)

    episode = start_episode - 1
    last_completed_episode = start_episode
    easy_maps = [jp for jp in json_paths if envs[jp].N_samples <= 30]
    hard_maps = [jp for jp in json_paths if envs[jp].N_samples > 30]
    if not easy_maps:
        easy_maps = list(json_paths)
    if not hard_maps:
        hard_maps = list(json_paths)

    print(f"  easy_maps={len(easy_maps)} hard_maps={len(hard_maps)}")

    rounds_per_gen = max(1, config.lgp_pop_size * config.lgp_evals_per_program)
    curriculum_t1 = int(rounds_per_gen * 0.5)
    curriculum_t2 = int(rounds_per_gen * 2.0)

    def _map_stem(path: str) -> str:
        return os.path.splitext(os.path.basename(path))[0]

    def _unique_keep_order(paths):
        out = []
        seen = set()
        for p in paths:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def _sort_maps_by_hardness(paths):
        return sorted(paths, key=lambda p: (-envs[p].N_samples, _map_stem(p)))

    full_audit_maps = []
    if scorer_type == "lgp":
        preferred_hard_stems = tuple(str(stem) for stem in config.post_filter_full_map_stems)
        hard_by_stem = {_map_stem(p): p for p in hard_maps}
        preferred_hard_maps = [
            hard_by_stem[stem]
            for stem in preferred_hard_stems
            if stem in hard_by_stem
        ]

        remaining_hard_maps = [
            p for p in _sort_maps_by_hardness(hard_maps)
            if p not in preferred_hard_maps
        ]

        full_audit_maps = _unique_keep_order(preferred_hard_maps + remaining_hard_maps)[:4]
        if len(full_audit_maps) < 4:
            fill_maps = [
                p for p in _sort_maps_by_hardness(json_paths)
                if p not in full_audit_maps
            ]
            full_audit_maps = _unique_keep_order(full_audit_maps + fill_maps)[:4]

        print(f"  post_filter_full_maps={[_map_stem(p) for p in full_audit_maps]}")

    def _episode_records_to_cost(records, program_tensor):
        if not records:
            return 999999999.0
        episode_costs = [_episode_cost_from_record(record) for record in records]
        mean_cost = sum(episode_costs) / len(episode_costs)
        map_costs = {}
        for record, episode_cost in zip(records, episode_costs):
            map_name = record.get("map", "unknown")
            map_costs.setdefault(map_name, []).append(episode_cost)
        worst_map_cost = max(sum(costs) / len(costs) for costs in map_costs.values()) if map_costs else mean_cost
        cost = 0.4 * mean_cost + 0.6 * worst_map_cost
        if count_dependent_features(program_tensor, config.lgp_num_features, nr) == 2:
            cost += 8.0
        return float(cost)

    if scorer_type == "lgp" and not full_audit_maps:
        raise ValueError("LGP full post-filter audit requires at least one audit map.")

    def _run_post_filter_audit_records(program, map_paths, max_steps):
        records = []
        for audit_map_path in map_paths:
            audit_env = envs[audit_map_path]
            planner = TensorizedGAPlanner(
                audit_env,
                agent.policy,
                horizon=config.planner_horizon,
                pop_size=config.planner_pop_size,
                generations=config.planner_generations,
                scorer_type="lgp",
                lgp_program=program,
                lgp_num_features=config.lgp_num_features,
                enable_three_mode=config.enable_three_mode,
                enable_greedy_seed=config.enable_greedy_seed,
                enable_tabu=config.enable_tabu,
                enable_target_aware=config.enable_target_aware,
            )
            planner.reset_short_tabu()

            state = audit_env.reset()
            hidden_state = agent.get_init_hidden_state(batch_size=1)
            prev_k_sum = int(torch.clamp(audit_env.sample_coverage_counts, max=3).sum().item())
            prev_remaining = int((audit_env.sample_coverage_counts < 3).sum().item())
            stagnation_steps = 0

            for _ in range(max_steps):
                with torch.no_grad():
                    state_tensor = state.clone().detach().unsqueeze(0).unsqueeze(0).to(DEVICE)
                    beta_c_params, beta_m_params, _, hidden_state = agent.policy(state_tensor, hidden_state)
                    beta_c_params = beta_c_params[:, -1, :]
                    beta_m_params = beta_m_params[:, -1, :]
                    p_crossover = float(
                        (beta_c_params[:, 0] / (beta_c_params[:, 0] + beta_c_params[:, 1])).item()
                    )
                    p_mutation = float(
                        (beta_m_params[:, 0] / (beta_m_params[:, 0] + beta_m_params[:, 1])).item()
                    )

                p_crossover = float(np.clip(p_crossover, 0.10, 0.90))
                p_mutation = float(np.clip(p_mutation, 0.18, 0.70))
                best_action_tuple, _ = planner.plan(
                    p_crossover=p_crossover,
                    p_mutation=p_mutation,
                    stagnation_steps=stagnation_steps,
                )

                phase_before_step = audit_env.phase
                next_state, _, done, info = audit_env.step(best_action_tuple)
                curr_k_sum = int(torch.clamp(audit_env.sample_coverage_counts, max=3).sum().item())
                curr_remaining = int((audit_env.sample_coverage_counts < 3).sum().item())
                update = update_stagnation_steps(
                    current_stagnation_steps=stagnation_steps,
                    phase_before_step=phase_before_step,
                    info=info,
                    prev_k_sum=prev_k_sum,
                    curr_k_sum=curr_k_sum,
                    prev_remaining=prev_remaining,
                    curr_remaining=curr_remaining,
                    done=done,
                    at_start=(audit_env.current_view_idx.item() == audit_env.start_view_idx),
                )
                stagnation_steps = update.next_stagnation_steps
                if bool(info.get("valid", True)):
                    prev_k_sum = curr_k_sum
                    prev_remaining = curr_remaining

                tabu_angle_idx = audit_env.angle_id_to_idx.get(best_action_tuple[1], 0)
                planner.update_short_tabu(
                    view_idx=audit_env.current_view_idx.item(),
                    angle_idx=tabu_angle_idx,
                    zero_gain=bool(info.get("zero_gain_photo", False)),
                    dead_return=bool(info.get("dead_return", False)),
                    residual_after=float(info.get("view_residual_gain_after", 0.0)),
                )

                state = next_state
                if done:
                    break

            constraints_met = int((audit_env.sample_coverage_counts >= 3).sum().item())
            success_flag = (
                constraints_met == audit_env.N_samples
                and audit_env.phase == 1
                and (audit_env.current_view_idx.item() == audit_env.start_view_idx)
            )
            safe_photo_count = max(1, int(audit_env.photo_count))
            dead_ratio = float(audit_env.dead_return_count) / float(safe_photo_count)
            rep_ratio = float(audit_env.repeat_pair_count) / float(safe_photo_count)
            zero_ratio = float(audit_env.zero_gain_photo_count) / float(safe_photo_count)
            records.append({
                "J": float(_compute_advisor_J(audit_env)),
                "success": bool(success_flag),
                "constraints_met": int(constraints_met),
                "total_constraints": int(audit_env.N_samples),
                "dead_ret": int(audit_env.dead_return_count),
                "rep_photo": int(audit_env.repeat_pair_count),
                "zero_photo": int(audit_env.zero_gain_photo_count),
                "photo_count": int(audit_env.photo_count),
                "dead_ratio": float(dead_ratio),
                "rep_ratio": float(rep_ratio),
                "zero_ratio": float(zero_ratio),
                "energy_ratio": float(audit_env.total_energy.item()) / audit_env.tsp_baseline_energy,
                "fail": (not success_flag) or (constraints_met < audit_env.N_samples),
                "catastrophic": (
                    dead_ratio > 0.35
                    or rep_ratio > 0.28
                    or zero_ratio > 0.28
                ),
                "map": _map_stem(audit_map_path),
            })
        return records

    def _compute_post_filter_costs(population):
        if scorer_type != "lgp":
            return [float("inf")] * population.shape[0]
        if not full_audit_maps:
            raise ValueError("Full post-filter audit requires at least one audit map.")

        total_programs = population.shape[0]
        full_costs = []
        print(
            f"    [post-filter full] maps={len(full_audit_maps)} "
            f"max_steps={config.max_steps} candidates={total_programs}"
        )
        for program_idx in range(total_programs):
            program = population[program_idx].to(DEVICE)
            records = _run_post_filter_audit_records(
                program=program,
                map_paths=full_audit_maps,
                max_steps=config.max_steps,
            )
            cost = _episode_records_to_cost(records, program)
            full_costs.append(cost)
            print(
                f"    [post-filter full] candidate {program_idx + 1}/{total_programs} done cost={cost:.3f}"
            )

        if not any(np.isfinite(cost) for cost in full_costs):
            raise ValueError("Full post-filter audit did not produce any finite candidate cost.")
        return full_costs

    try:
        for episode in range(start_episode, config.max_episodes):
            if episode < curriculum_t1:
                current_json_path = easy_maps[episode % len(easy_maps)]
            elif episode < curriculum_t2:
                current_json_path = (
                    easy_maps[episode % len(easy_maps)]
                    if curriculum_rng.random() < 0.7
                    else hard_maps[episode % len(hard_maps)]
                )
            else:
                current_json_path = json_paths[episode % len(json_paths)]

            env = envs[current_json_path]
            map_stem = os.path.splitext(os.path.basename(current_json_path))[0]

            planner = TensorizedGAPlanner(
                env,
                agent.policy,
                horizon=config.planner_horizon,
                pop_size=config.planner_pop_size,
                generations=config.planner_generations,
                scorer_type=scorer_type,
                lgp_program=lgp_program,
                lgp_num_features=config.lgp_num_features if scorer_type == "lgp" else 9,
                enable_three_mode=config.enable_three_mode,
                enable_greedy_seed=config.enable_greedy_seed,
                enable_tabu=config.enable_tabu,
                enable_target_aware=config.enable_target_aware,
            )
            planner.reset_short_tabu()

            save_path_data = os.path.join(run_dir, f"flight_history_{map_stem}.json")
            model_save_path = os.path.join(run_dir, "ppo_model.pth")

            state = env.reset()
            hidden_state = agent.get_init_hidden_state(batch_size=1)
            current_traj = []
            success_flag = False

            prev_k_sum = int(torch.clamp(env.sample_coverage_counts, max=3).sum().item())
            prev_remaining = int((env.sample_coverage_counts < 3).sum().item())
            stagnation_steps = 0
            ep_reward = 0.0
            ep_start = time.perf_counter()

            if lgp_engine is not None:
                active_prog = lgp_engine.get_active_program()
                planner.lgp_program = active_prog

            for step in range(config.max_steps):
                action_vector, next_hidden = agent.choose_action(state, hidden_state)
                p_crossover = float(np.clip(action_vector[0], 0.10, 0.90))
                p_mutation = float(np.clip(action_vector[1], 0.18, 0.70))

                best_action_tuple, _ = planner.plan(
                    p_crossover=p_crossover,
                    p_mutation=p_mutation,
                    stagnation_steps=stagnation_steps,
                )

                phase_before_step = env.phase
                next_state, base_reward, done, info = env.step(best_action_tuple)
                curr_k_sum = int(torch.clamp(env.sample_coverage_counts, max=3).sum().item())
                curr_remaining = int((env.sample_coverage_counts < 3).sum().item())

                update = update_stagnation_steps(
                    current_stagnation_steps=stagnation_steps,
                    phase_before_step=phase_before_step,
                    info=info,
                    prev_k_sum=prev_k_sum,
                    curr_k_sum=curr_k_sum,
                    prev_remaining=prev_remaining,
                    curr_remaining=curr_remaining,
                    done=done,
                    at_start=(env.current_view_idx.item() == env.start_view_idx),
                )
                made_progress = update.made_progress
                bad_step = update.bad_step
                stagnation_steps = update.next_stagnation_steps

                reward = float(base_reward)
                if bool(info.get("valid", True)):
                    prev_k_sum = curr_k_sum
                    prev_remaining = curr_remaining
                    if phase_before_step == 1 and done and env.current_view_idx.item() == env.start_view_idx:
                        success_flag = True
                else:
                    done = True

                tabu_angle_idx = env.angle_id_to_idx.get(best_action_tuple[1], 0)
                planner.update_short_tabu(
                    view_idx=env.current_view_idx.item(),
                    angle_idx=tabu_angle_idx,
                    zero_gain=bool(info.get("zero_gain_photo", False)),
                    dead_return=bool(info.get("dead_return", False)),
                    residual_after=float(info.get("view_residual_gain_after", 0.0)),
                )

                curr_coord = env.view_coords[env.current_view_idx].squeeze(0).detach().cpu().numpy()
                actual_view_id = env.view_points[env.current_view_idx.item()]["id"]
                current_traj.append({
                    "x": float(curr_coord[0]),
                    "y": float(curr_coord[1]),
                    "z": float(curr_coord[2]),
                    "view_id": actual_view_id,
                    "angle_id": best_action_tuple[1],
                    "step": step,
                    "energy_cost": float(info["energy_cost"]),
                    "phase": "return" if phase_before_step == 1 else "cover",
                    "mode": planner._plan_mode,
                    "photo_taken": bool(info.get("photo_taken", 0.0) > 0),
                    "repeat_pair": bool(info.get("repeat_pair", False)),
                    "dead_return": bool(info.get("dead_return", False)),
                    "zero_gain_photo": bool(info.get("zero_gain_photo", False)),
                    "hard_gain": float(info.get("hard_gain", 0.0)),
                    "surface_gain": float(info.get("surface_gain", 0.0)),
                    "p_crossover": p_crossover,
                    "p_mutation": p_mutation,
                    "scorer_type": scorer_type,
                    "map": map_stem,
                    "tabu_hits": planner.short_tabu_hits,
                    "greedy_seeds": planner.greedy_seed_count,
                    "target_seeds": planner.target_aware_seed_count,
                })

                agent.memory.elite_actions.append(np.array([p_crossover, p_mutation], dtype=np.float32))
                agent.memory.elite_masks.append(1.0 if (made_progress and not bad_step) else 0.0)
                ep_reward += reward
                agent.memory.rewards.append(reward)
                agent.memory.is_terminals.append(done)

                state = next_state
                hidden_state = next_hidden
                if done:
                    break

            agent.learn()

            ep_elapsed = time.perf_counter() - ep_start
            per_step_ms = ep_elapsed / max(1, env.steps) * 1000
            ep_J = _compute_advisor_J(env)
            constraints_met = int((env.sample_coverage_counts >= 3).sum().item())

            history_metrics["scores"].append(float(env.total_score.item()))
            history_metrics["energy"].append(float(env.total_energy.item()))
            history_metrics["photos"].append(int(env.photo_count))
            history_metrics["success"].append(bool(success_flag))
            history_metrics["J"].append(float(ep_J))

            status_icon = "OK" if success_flag else "FAIL"
            lgp_prog_tag = f"P{lgp_engine.active_idx:02d}" if lgp_engine is not None else "--"
            print(
                f"Episode {episode + 1:03d} [{scorer_type}] [{map_stem}] [{lgp_prog_tag}] {status_icon} | "
                f"constraints: {constraints_met}/{env.N_samples} | "
                f"steps: {env.steps:03d} | photos: {env.photo_count:03d} | "
                f"energy: {env.total_energy.item():.1f} | J: {ep_J:.4f} | "
                f"{per_step_ms:.1f}ms/step | "
                f"dead_ret: {env.dead_return_count} rep: {env.repeat_pair_count} zero: {env.zero_gain_photo_count} | "
                f"mode: {planner._plan_mode} tabu_hits: {planner.short_tabu_hits} "
                f"greedy_seeds: {planner.greedy_seed_count} target_seeds: {planner.target_aware_seed_count}"
            )

            generation_end_reached = False
            if lgp_engine is not None:
                lgp_engine.record_episode(
                    J=ep_J,
                    success=success_flag,
                    constraints_met=constraints_met,
                    total_constraints=env.N_samples,
                    dead_ret=env.dead_return_count,
                    rep_photo=env.repeat_pair_count,
                    zero_photo=env.zero_gain_photo_count,
                    photo_count=env.photo_count,
                    energy_ratio=float(env.total_energy.item()) / env.tsp_baseline_energy,
                    map_name=map_stem,
                )
                generation_end_reached = lgp_engine.should_evolve()
                if generation_end_reached:
                    print(f"--- [LGP] Population Evolved after episode {episode + 1} ---")
                    lgp_engine.evolve(
                        post_filter_cost_fn=_compute_post_filter_costs,
                        raw_top_k=max(1, int(config.post_filter_raw_top_k)),
                    )
                    if lgp_engine.get_best_program() is not None:
                        lgp_program = lgp_engine.get_best_program().clone()
                        best_lgp_program = lgp_program.clone()
                        if getattr(lgp_engine, "last_history_best_updated", False):
                            best_lgp_agent_state = _capture_agent_state(agent)
                        print("  [LGP] Updated lgp_program to history-best champion")
                        print(decode_program_to_str(lgp_program, feature_names, nr))

            coverage_ok = success_flag and constraints_met == env.N_samples
            current_map_best_J = best_J_dict.get(map_stem, float("inf"))
            save_this_round = coverage_ok and (ep_J < current_map_best_J)

            if save_this_round:
                best_J_dict[map_stem] = ep_J
                if lgp_engine is not None:
                    best_lgp_program = lgp_engine.get_best_program()
                elif planner.lgp_program is not None:
                    best_lgp_program = planner.lgp_program.detach().clone()
                else:
                    best_lgp_program = None

                covered_pairs_map = _extract_covered_pairs_per_sample(env)
                sample_details = {}
                for i, sp in enumerate(env.sample_points):
                    s_id = sp["id"]
                    cov_count = int(env.sample_coverage_counts[i].item())
                    surf_indices = env.sample_to_surface_indices[s_id]
                    denom = int(surf_indices.numel())
                    surface_ratio = (
                        f"{(int(env.covered_surfaces[surf_indices].sum().item()) / denom) * 100:.1f}%"
                        if denom > 0 else "0.0%"
                    )
                    sample_details[s_id] = {
                        "covered_by_pairs": covered_pairs_map.get(s_id, []),
                        "sample_constraint_ratio": f"{(min(cov_count, 3) / 3) * 100:.1f}%",
                        "surface_coverage_ratio": surface_ratio,
                    }

                total_direction_pairs = float(env.static_angle_mask[:, :env.real_angle_count].sum().item())
                map_total_precision = float(env.surface_weights.sum().item())
                photo_ratio = float(env.photo_count) / max(1.0, total_direction_pairs)
                precision_gap = 1.0 - float(env.total_score.item()) / max(1e-6, map_total_precision)
                energy_ratio = float(env.total_energy.item()) / env.tsp_baseline_energy

                final_output_data = {
                    "summary": {
                        "episode": episode + 1,
                        "map": current_json_path,
                        "total_energy": float(env.total_energy.item()),
                        "constraints_met": constraints_met,
                        "advisor_J": float(ep_J),
                        "photo_ratio": float(photo_ratio),
                        "precision_gap": float(precision_gap),
                        "energy_ratio": float(energy_ratio),
                        "TSP_BASELINE_ENERGY": env.tsp_baseline_energy,
                    },
                    "ablation_config": experiment_ablation_dict(config),
                    "experiment_config": experiment_config_to_dict(config),
                    "lgp_info": {
                        "scorer_type": scorer_type,
                        "lgp_num_features": config.lgp_num_features,
                        "formal_best_program_tensor": (
                            best_lgp_program.tolist() if best_lgp_program is not None else None
                        ),
                        "formal_best_program_decoded": (
                            decode_program_to_str(best_lgp_program, feature_names, nr)
                            if best_lgp_program is not None else None
                        ),
                    },
                    "sample_details": sample_details,
                    "trajectory": current_traj,
                    "all_view_points": [
                        {"id": v["id"], "x": v["coordinate"]["x"], "y": v["coordinate"]["y"], "z": v["coordinate"]["z"]}
                        for v in env.view_points
                    ],
                    "all_sample_points": [
                        {"id": sp["id"], "x": sp["coordinate"]["x"], "y": sp["coordinate"]["y"], "z": sp["coordinate"]["z"]}
                        for sp in env.sample_points
                    ],
                    "metrics": history_metrics,
                }
                _save_json(save_path_data, final_output_data)
                agent.save_brain(model_save_path)

            ppo_latest_path = os.path.join(run_dir, "ppo_latest.pth")
            agent.save_brain(ppo_latest_path)

            last_completed_episode = episode + 1
            # full-map-cycle is defined by complete coverage of the selected training map set,
            # independent of pop_size / evals_per_program / easy-hard split / generation boundary.
            seen_training_maps.add(current_json_path)
            completed_full_map_cycle = (len(seen_training_maps) == len(json_paths))
            if completed_full_map_cycle:
                full_map_cycle_count += 1
                print(
                    f"\n>>> [MAP CYCLE] Completed full coverage of all {len(json_paths)} training maps (count={full_map_cycle_count}). Metadata updated only; no formal checkpoint is triggered. <<<\n"
                )
                seen_training_maps.clear()

            should_save_checkpoint = False
            checkpoint_kind = "recovery"
            checkpoint_reason = "interval"
            is_formal_eval_candidate = False

            if scorer_type == "lgp":
                if generation_end_reached:
                    should_save_checkpoint = True
                    checkpoint_kind = "formal"
                    checkpoint_reason = "generation_end"
                    is_formal_eval_candidate = True
                elif (
                    last_completed_episode % config.checkpoint_interval == 0
                    or last_completed_episode == config.max_episodes
                ):
                    should_save_checkpoint = True
                    checkpoint_kind = "recovery"
                    checkpoint_reason = (
                        "final_incomplete_generation"
                        if last_completed_episode == config.max_episodes
                        else "interval"
                    )
            else:
                if (
                    last_completed_episode % config.checkpoint_interval == 0
                    or last_completed_episode == config.max_episodes
                ):
                    should_save_checkpoint = True
                    checkpoint_kind = "formal"
                    checkpoint_reason = "final" if last_completed_episode == config.max_episodes else "interval"
                    is_formal_eval_candidate = True

            if should_save_checkpoint:
                _save_training_checkpoint(
                    run_dir=run_dir,
                    last_completed_episode=last_completed_episode,
                    agent=agent,
                    best_J_dict=best_J_dict,
                    history_metrics=history_metrics,
                    best_lgp_program=best_lgp_program,
                    best_lgp_agent_state=best_lgp_agent_state,
                    lgp_engine=lgp_engine,
                    config=config,
                    curriculum_rng=curriculum_rng,
                    checkpoint_kind=checkpoint_kind,
                    checkpoint_reason=checkpoint_reason,
                    is_formal_eval_candidate=is_formal_eval_candidate,
                    seen_training_maps=seen_training_maps,
                    full_map_cycle_count=full_map_cycle_count,
                )
                print(
                    f"\n>>> [{checkpoint_kind.upper()} CHECKPOINT] Saved at Episode {last_completed_episode} "
                    f"(reason={checkpoint_reason}, formal_eval_candidate={is_formal_eval_candidate}) <<<\n"
                )

    except KeyboardInterrupt:
        print("\n\n>>> [INTERRUPTED] Ctrl+C detected. Saving emergency checkpoint... <<<")
        _save_training_checkpoint(
            run_dir=run_dir,
            last_completed_episode=last_completed_episode,
            agent=agent,
            best_J_dict=best_J_dict,
            history_metrics=history_metrics,
            best_lgp_program=best_lgp_program,
            best_lgp_agent_state=best_lgp_agent_state,
            lgp_engine=lgp_engine,
            config=config,
            curriculum_rng=curriculum_rng,
            checkpoint_kind="emergency",
            checkpoint_reason="keyboard_interrupt",
            is_formal_eval_candidate=False,
            seen_training_maps=seen_training_maps,
            full_map_cycle_count=full_map_cycle_count,
        )
        print(f">>> [CHECKPOINT] Emergency checkpoint saved to: {run_dir} <<<\n")
        return history_metrics

    total_time = time.time() - start_time
    print(f"\nTraining finished [{scorer_type}] in {total_time:.2f}s")
    if final_output_data:
        print("Best advisor J per map:")
        for m_name, m_best_j in best_J_dict.items():
            print(f"  [{m_name}]: {m_best_j:.4f}")
        if best_lgp_program is not None:
            print(f"Global Best LGP Program:\n{decode_program_to_str(best_lgp_program, feature_names, nr)}")
    return history_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Formal UAV training entrypoint.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run the developer-only LGP smoke test and exit.",
    )
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    if args.smoke_test:
        if config.scorer_type != "lgp":
            raise ValueError("--smoke-test is only valid when DEFAULT_CONFIG.scorer_type == 'lgp'.")
        run_lgp_smoke_test(config)
    else:
        run_training(config)
