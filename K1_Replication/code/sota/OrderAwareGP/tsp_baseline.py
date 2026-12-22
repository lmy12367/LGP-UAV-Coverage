"""
tsp_baseline.py — Automatic TSP baseline energy computation per map.

Given an energy_matrix and optional valid_view_mask, computes a deterministic
TSP tour cost using Nearest Neighbor + 2-opt improvement.

Result is cached by map identifier (json_path) to avoid recomputation.
"""

import torch
from typing import Optional

# ── Module-level cache: json_path -> baseline_energy ──
BASELINE_CACHE: dict = {}


def compute_tsp_baseline_energy(
    energy_matrix: torch.Tensor,
    valid_view_mask: Optional[torch.Tensor] = None,
    cache_key: Optional[str] = None,
    max_2opt_iters: int = 50,
) -> float:
    """
    Compute a TSP-based baseline energy for the given map.

    Args:
        energy_matrix:   [N_views, N_views] float32 — asymmetric energy costs.
        valid_view_mask: [N_views] bool — which views participate in the tour.
                         If None, all views participate.
        cache_key:       Unique identifier for this map (e.g. json_path).
                         If provided and already cached, returns cached value.
        max_2opt_iters:  Maximum number of 2-opt improvement iterations.

    Returns:
        tsp_baseline_energy: float > 0
    """
    # ── Cache lookup ──
    if cache_key is not None and cache_key in BASELINE_CACHE:
        return BASELINE_CACHE[cache_key]

    # ── Determine valid node set ──
    N = energy_matrix.shape[0]
    if valid_view_mask is not None:
        valid_indices = torch.nonzero(valid_view_mask, as_tuple=False).view(-1).tolist()
    else:
        valid_indices = list(range(N))

    if len(valid_indices) < 2:
        result = 1.0
        if cache_key is not None:
            BASELINE_CACHE[cache_key] = result
        return result

    # ── Move to CPU for deterministic Python-level computation ──
    cost = energy_matrix.detach().cpu()

    # ── Nearest Neighbor heuristic (deterministic, start from node 0 of valid set) ──
    tour = _nearest_neighbor(cost, valid_indices)

    # ── 2-opt improvement ──
    tour = _two_opt(cost, tour, max_iters=max_2opt_iters)

    # ── Compute closed-loop tour cost ──
    total = _tour_cost(cost, tour)

    # ── Safety: baseline must be > 0 ──
    result = max(total, 1.0)

    if cache_key is not None:
        BASELINE_CACHE[cache_key] = result

    return result


def _nearest_neighbor(cost: torch.Tensor, valid_indices: list) -> list:
    """
    Greedy nearest-neighbor TSP construction.
    Deterministic: always starts from valid_indices[0].
    """
    remaining = set(valid_indices)
    start = valid_indices[0]
    tour = [start]
    remaining.remove(start)

    current = start
    while remaining:
        best_next = None
        best_cost = float("inf")
        # Sort remaining for determinism
        for candidate in sorted(remaining):
            c = float(cost[current, candidate].item())
            if c < best_cost:
                best_cost = c
                best_next = candidate
        tour.append(best_next)
        remaining.remove(best_next)
        current = best_next

    return tour


def _tour_cost(cost: torch.Tensor, tour: list) -> float:
    """Compute closed-loop tour cost: sum of edges + return to start."""
    total = 0.0
    for i in range(len(tour) - 1):
        total += float(cost[tour[i], tour[i + 1]].item())
    # Close the loop
    total += float(cost[tour[-1], tour[0]].item())
    return total


def _two_opt(cost: torch.Tensor, tour: list, max_iters: int = 50) -> list:
    """
    2-opt local search improvement. Deterministic.
    Handles asymmetric costs correctly by recomputing segment costs.
    """
    n = len(tour)
    if n < 4:
        return tour

    improved = True
    iteration = 0
    while improved and iteration < max_iters:
        improved = False
        iteration += 1
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue  # Skip full reversal

                # Current edges: (tour[i] -> tour[i+1]) and (tour[j] -> tour[(j+1)%n])
                # After 2-opt reverse of segment [i+1..j]:
                #   New edges: (tour[i] -> tour[j]) and (tour[i+1] -> tour[(j+1)%n])
                #   Plus reversed segment internal edges

                old_cost = _segment_cost(cost, tour, i, j, n)
                new_tour = tour[:i + 1] + tour[i + 1:j + 1][::-1] + tour[j + 1:]
                new_cost = _segment_cost(cost, new_tour, i, j, n)

                if new_cost < old_cost - 1e-9:
                    tour = new_tour
                    improved = True

    return tour


def _segment_cost(cost: torch.Tensor, tour: list, i: int, j: int, n: int) -> float:
    """Cost of edges affected by a 2-opt swap at positions i and j."""
    total = 0.0
    # Edge into the segment
    total += float(cost[tour[i], tour[i + 1]].item())
    # Edges within the segment
    for k in range(i + 1, j):
        total += float(cost[tour[k], tour[k + 1]].item())
    # Edge out of the segment
    total += float(cost[tour[j], tour[(j + 1) % n]].item())
    return total

