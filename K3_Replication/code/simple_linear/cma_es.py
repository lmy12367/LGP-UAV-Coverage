"""Small NumPy implementation of classical full-covariance CMA-ES.

The positive-weight rank-one/rank-mu updates and cumulative step-size adaptation
follow Appendix C of Nikolaus Hansen, *The CMA Evolution Strategy: A Tutorial*,
https://arxiv.org/abs/1604.00772. This is the classical variant, without active
(negative-weight) updates, restarts, boundary handling, or objective evaluation.

Numerical safeguards symmetrize C and floor eigenvalues at 1e-14 of the largest
eigenvalue. Eigendecomposition runs every generation (appropriate for ten
dimensions). State includes the decomposition and RNG, avoiding a fresh
decomposition on restore. Exact continuation assumes the same NumPy/BLAS runtime.
"""

from __future__ import annotations

import copy
import math
import numbers
from collections.abc import Mapping

import numpy as np


def _integer(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _finite_array(value, name: str, shape=None) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError(f"{name} must be real-valued.")
        result = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers.") from exc
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}.")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values.")
    return result


def _positive_float(value, name: str) -> float:
    result = _finite_array(value, name, ())
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return float(result)


class CMAES:
    """Minimize scalar costs using full batches of unmodified candidates.

    ``ask()`` must alternate with ``tell(candidates, costs)``. Candidates must
    retain the values and row order returned by ask; parallel evaluators should
    restore that order before telling. Rejected calls leave the state intact.
    ``mean`` is supplied by the caller; no task-specific prior is embedded here.
    The instance uses its own PCG64 generator, independent of NumPy's global RNG.

    ``state_dict()`` returns detached, JSON-serializable data, including a pending
    batch if checkpointed between ask and tell. ``best_x``/``best_cost`` are None
    until the first completed generation. Treat public state arrays as read-only.
    """

    STATE_VERSION = 1
    EIGENVALUE_RATIO_FLOOR = 1e-14

    def __init__(self, mean, sigma=1.0, population_size=16, seed=42):
        self.mean = _finite_array(mean, "mean")
        if self.mean.ndim != 1 or self.mean.size == 0:
            raise ValueError("mean must be a nonempty one-dimensional vector.")
        self.dimension = self.mean.size
        self.sigma = _positive_float(sigma, "sigma")
        self.population_size = _integer(population_size, "population_size", 2)
        seed = _integer(seed, "seed", 0)
        self._rng = np.random.Generator(np.random.PCG64(seed))

        n = self.dimension
        self.mu = self.population_size // 2
        weights = np.log((self.population_size + 1.0) / 2.0) - np.log(
            np.arange(1, self.mu + 1, dtype=np.float64)
        )
        self.weights = weights / np.sum(weights)
        self.mu_eff = float(1.0 / np.sum(self.weights**2))
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff)
            / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.d_sigma = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0)
            + self.c_sigma
        )
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.C = np.eye(n, dtype=np.float64)
        self.B = np.eye(n, dtype=np.float64)
        self.D = np.ones(n, dtype=np.float64)
        self.p_c = np.zeros(n, dtype=np.float64)
        self.p_sigma = np.zeros(n, dtype=np.float64)
        self.generation = 0
        self.evaluations = 0
        self.best_x = None
        self.best_cost = None
        self._pending_candidates = None
        self._pending_steps = None

    @property
    def awaiting_tell(self) -> bool:
        return self._pending_candidates is not None

    def ask(self) -> np.ndarray:
        """Return one float64 array of shape (population_size, dimension)."""
        if self.awaiting_tell:
            raise RuntimeError("tell() must complete the pending batch before ask().")
        rng_state = copy.deepcopy(self._rng.bit_generator.state)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                z = self._rng.standard_normal((self.population_size, self.dimension))
                steps = z @ (self.B * self.D).T
                candidates = self.mean + self.sigma * steps
            if not np.isfinite(candidates).all() or not np.isfinite(steps).all():
                raise FloatingPointError("The sampling distribution is not representable.")
        except (FloatingPointError, OverflowError):
            self._rng.bit_generator.state = rng_state
            raise
        self._pending_candidates = candidates.copy()
        self._pending_steps = steps
        return candidates

    @classmethod
    def _factor_covariance(cls, covariance):
        covariance = 0.5 * covariance + 0.5 * covariance.T
        if not np.isfinite(covariance).all():
            raise FloatingPointError("Covariance update is not finite.")
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        largest = float(eigenvalues[-1])
        if not math.isfinite(largest) or largest <= 0.0:
            raise FloatingPointError("Covariance update lost positive definiteness.")
        floor = max(np.finfo(np.float64).tiny, largest * cls.EIGENVALUE_RATIO_FLOOR)
        if eigenvalues[0] < floor:
            eigenvalues = np.maximum(eigenvalues, floor)
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            covariance = 0.5 * covariance + 0.5 * covariance.T
        # Check the represented matrix as well as its spectral construction.
        np.linalg.cholesky(covariance)
        return covariance, eigenvectors, np.sqrt(eigenvalues)

    def tell(self, candidates, costs) -> None:
        """Update after evaluating every candidate; smaller finite costs are better."""
        if not self.awaiting_tell:
            raise RuntimeError("ask() must produce a batch before tell().")
        candidates = _finite_array(
            candidates, "candidates", (self.population_size, self.dimension)
        )
        costs = _finite_array(costs, "costs", (self.population_size,))
        if not np.array_equal(candidates, self._pending_candidates):
            raise ValueError("candidates must equal the pending ask() batch in its original order.")

        # Stable sorting makes tied objective values reproducible.
        order = np.argsort(costs, kind="stable")
        selected_steps = self._pending_steps[order[: self.mu]]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            weighted_step = self.weights @ selected_steps
            new_mean = self.mean + self.sigma * weighted_step
            whitened_step = self.B @ ((self.B.T @ weighted_step) / self.D)
            new_p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
                self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
            ) * whitened_step
            path_norm = float(np.linalg.norm(new_p_sigma))
            path_normalizer = math.sqrt(
                -math.expm1(2.0 * (self.generation + 1) * math.log1p(-self.c_sigma))
            )
            h_sigma = float(
                path_norm / path_normalizer / self.chi_n < 1.4 + 2.0 / (self.dimension + 1.0)
            )
            new_p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
                self.c_c * (2.0 - self.c_c) * self.mu_eff
            ) * weighted_step
            rank_mu = (selected_steps.T * self.weights) @ selected_steps
            new_C = (
                (1.0 - self.c_1 - self.c_mu) * self.C
                + self.c_1 * (
                    np.outer(new_p_c, new_p_c)
                    + (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c) * self.C
                )
                + self.c_mu * rank_mu
            )
            new_C, new_B, new_D = self._factor_covariance(new_C)
            new_sigma = math.exp(
                math.log(self.sigma)
                + self.c_sigma / self.d_sigma * (path_norm / self.chi_n - 1.0)
            )
        if not (np.isfinite(new_mean).all() and np.isfinite(new_p_sigma).all()
                and np.isfinite(new_p_c).all() and math.isfinite(new_sigma) and new_sigma > 0.0):
            raise FloatingPointError("CMA-ES update is outside the finite float64 range.")

        # Commit only after every validation and numerical operation succeeds.
        self.mean, self.sigma = new_mean, new_sigma
        self.C, self.B, self.D = new_C, new_B, new_D
        self.p_c, self.p_sigma = new_p_c, new_p_sigma
        self.generation += 1
        self.evaluations += self.population_size
        winner = int(order[0])
        if self.best_cost is None or costs[winner] < self.best_cost:
            self.best_cost = float(costs[winner])
            self.best_x = candidates[winner].copy()
        self._pending_candidates = None
        self._pending_steps = None

    def state_dict(self) -> dict:
        """Return independent JSON-safe state, including any pending batch."""
        return {
            "version": self.STATE_VERSION,
            "algorithm": "classical_full_covariance_cma_es",
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "population_size": self.population_size,
            "C": self.C.tolist(),
            "B": self.B.tolist(),
            "D": self.D.tolist(),
            "p_c": self.p_c.tolist(),
            "p_sigma": self.p_sigma.tolist(),
            "generation": self.generation,
            "evaluations": self.evaluations,
            "best_x": None if self.best_x is None else self.best_x.tolist(),
            "best_cost": self.best_cost,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "pending_candidates": (
                None if self._pending_candidates is None else self._pending_candidates.tolist()
            ),
            "pending_steps": None if self._pending_steps is None else self._pending_steps.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping) -> "CMAES":
        """Restore a complete state without consuming RNG or refactoring C."""
        if not isinstance(state, Mapping):
            raise ValueError("state must be a mapping returned by state_dict().")
        if (state.get("version") != cls.STATE_VERSION
                or state.get("algorithm") != "classical_full_covariance_cma_es"):
            raise ValueError("Unsupported CMA-ES state version or algorithm.")
        try:
            result = cls(state["mean"], state["sigma"], state["population_size"], seed=0)
            n = result.dimension
            for key, shape in (("C", (n, n)), ("B", (n, n)), ("D", (n,)),
                               ("p_c", (n,)), ("p_sigma", (n,))):
                setattr(result, key, _finite_array(state[key], key, shape))
            if not np.all(result.D > 0.0) or not np.allclose(result.C, result.C.T, rtol=0, atol=0):
                raise ValueError("Stored covariance must be symmetric with positive scales.")
            np.linalg.cholesky(result.C)
            if not np.allclose(result.B.T @ result.B, np.eye(n), rtol=1e-10, atol=1e-12):
                raise ValueError("Stored eigenvectors must be orthonormal.")
            reconstructed = (result.B * (result.D**2)) @ result.B.T
            scale = max(float(np.max(np.abs(result.C))), np.finfo(np.float64).tiny)
            if not np.allclose(reconstructed / scale, result.C / scale, rtol=1e-10, atol=1e-12):
                raise ValueError("Stored covariance decomposition is inconsistent.")
            result.generation = _integer(state["generation"], "generation", 0)
            result.evaluations = _integer(state["evaluations"], "evaluations", 0)
            if result.evaluations != result.generation * result.population_size:
                raise ValueError("Stored generation and evaluation counts disagree.")
            if (state["best_x"] is None) != (state["best_cost"] is None):
                raise ValueError("best_x and best_cost must both be present or both be None.")
            if state["best_x"] is not None:
                result.best_x = _finite_array(state["best_x"], "best_x", (n,))
                result.best_cost = float(_finite_array(state["best_cost"], "best_cost", ()))
            if (result.generation == 0) != (result.best_x is None):
                raise ValueError("Stored best solution disagrees with generation count.")
            pending = state["pending_candidates"]
            steps = state["pending_steps"]
            if (pending is None) != (steps is None):
                raise ValueError("Both pending_candidates and pending_steps are required.")
            if pending is not None:
                shape = (result.population_size, n)
                result._pending_candidates = _finite_array(pending, "pending_candidates", shape)
                result._pending_steps = _finite_array(steps, "pending_steps", shape)
                expected = result.mean + result.sigma * result._pending_steps
                if not np.array_equal(expected, result._pending_candidates):
                    raise ValueError("Stored pending samples disagree with mean, sigma, and steps.")
            rng_state = copy.deepcopy(state["rng_state"])
            if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
                raise ValueError("Stored RNG must use PCG64.")
            result._rng.bit_generator.state = rng_state
        except (KeyError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
            raise ValueError("Invalid or incomplete CMA-ES state.") from exc
        return result

