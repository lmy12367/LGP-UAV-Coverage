"""Ordered semantic data, Kemeny distance, and paper Algorithm 1 pruning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .config import ACTION_SET_SEMANTICS, FEATURE_NAMES, method_name, protocol_version
from .tree import Node, clone_tree


@dataclass(frozen=True)
class DecisionPoint:
    features: np.ndarray
    target_order: np.ndarray
    view_indices: np.ndarray
    angle_indices: np.ndarray
    map_name: str
    step: int

    def __post_init__(self) -> None:
        features = np.asarray(self.features, dtype=np.float64)
        target = np.asarray(self.target_order, dtype=np.int64)
        views = np.asarray(self.view_indices, dtype=np.int64)
        angles = np.asarray(self.angle_indices, dtype=np.int64)
        if features.ndim != 2:
            raise ValueError("decision features must be rank 2")
        action_count = features.shape[0]
        if action_count < 2:
            raise ValueError(
                "a recorded decision point must contain at least two actions"
            )
        if features.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"expected {len(FEATURE_NAMES)} features, got {features.shape[1]}"
            )
        if target.shape != (action_count,):
            raise ValueError("target_order length must equal the action count")
        if sorted(target.tolist()) != list(range(action_count)):
            raise ValueError(
                "target_order must be a permutation of local action indices"
            )
        if views.shape != (action_count,) or angles.shape != (action_count,):
            raise ValueError(
                "view_indices and angle_indices must match the action count"
            )
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "target_order", target)
        object.__setattr__(self, "view_indices", views)
        object.__setattr__(self, "angle_indices", angles)


def strict_order_from_scores(
    scores: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Descending order with the paper's random tie breaking."""

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if not np.isfinite(values).all():
        values = np.nan_to_num(values, nan=0.0)
    shuffled = rng.permutation(values.size)
    return shuffled[np.argsort(-values[shuffled], kind="stable")].astype(np.int64)


def first_in_strict_order(scores: np.ndarray, rng: np.random.Generator) -> int:
    """Return the same first action as ``strict_order_from_scores`` in O(n).

    Fitness rollouts need only the selected action, but retain the paper's
    random tie breaking and consume the identical RNG permutation.
    """

    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if values.size == 0:
        raise ValueError("scores cannot be empty")
    if not np.isfinite(values).all():
        values = np.nan_to_num(values, nan=0.0)
    shuffled = rng.permutation(values.size)
    return int(shuffled[int(np.argmax(values[shuffled]))])


def normalized_kemeny_distance(scores: np.ndarray, target_order: np.ndarray) -> float:
    """Normalised Kemeny distance used by O-GSGP (range 0 to 2).

    The target order is strict because target ties are broken during target
    generation.  A predicted tie contributes one unit; a reversal contributes
    two units, matching the paper's sign-matrix definition.
    """

    values = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    order = np.asarray(target_order, dtype=np.int64)
    if values.ndim != 1 or order.shape != values.shape:
        raise ValueError("scores and target_order must be equal-length vectors")
    n = values.size
    if n < 2:
        return 0.0
    if sorted(order.tolist()) != list(range(n)):
        raise ValueError("target_order must be a permutation")

    ranked = values[order]
    left, right = np.triu_indices(n, k=1)
    differences = ranked[left] - ranked[right]
    disagreement = np.count_nonzero(differences == 0.0) + 2 * np.count_nonzero(
        differences < 0.0
    )
    return float(2.0 * disagreement / (n * (n - 1)))


def ordering_signature(scores: np.ndarray) -> bytes:
    values = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    n = values.size
    left, right = np.triu_indices(n, k=1)
    return np.sign(values[left] - values[right]).astype(np.int8).tobytes()


class DecisionDataset:
    def __init__(
        self,
        decisions: Sequence[DecisionPoint],
        metadata: Mapping[str, object] | None = None,
    ):
        if not decisions:
            raise ValueError("decision dataset cannot be empty")
        self.decisions = tuple(decisions)
        self.metadata = dict(metadata or {})
        self.feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
        counts = np.asarray(
            [decision.features.shape[0] for decision in self.decisions],
            dtype=np.int64,
        )
        self._offsets = np.concatenate(
            (np.asarray([0], dtype=np.int64), np.cumsum(counts))
        )
        self._features = np.concatenate(
            [decision.features for decision in self.decisions], axis=0
        )

    def __len__(self) -> int:
        return len(self.decisions)

    def fitness(self, tree: Node, indices: Sequence[int] | None = None) -> float:
        selected = (
            tuple(range(len(self.decisions)))
            if indices is None
            else tuple(int(index) for index in indices)
        )
        if not selected:
            return 0.0

        if indices is None:
            features = self._features
            offsets = self._offsets
        else:
            blocks = [self.decisions[index].features for index in selected]
            counts = np.asarray([block.shape[0] for block in blocks], dtype=np.int64)
            features = np.concatenate(blocks, axis=0)
            offsets = np.concatenate(
                (np.asarray([0], dtype=np.int64), np.cumsum(counts))
            )

        all_scores = tree.evaluate(features, self.feature_index)
        distances = []
        for position, index in enumerate(selected):
            start, end = int(offsets[position]), int(offsets[position + 1])
            decision = self.decisions[index]
            distances.append(
                normalized_kemeny_distance(all_scores[start:end], decision.target_order)
            )
        return float(np.mean(distances)) if distances else 0.0

    def signature(self, tree: Node, indices: Sequence[int]) -> tuple[bytes, ...]:
        selected = tuple(int(index) for index in indices)
        if not selected:
            return ()
        blocks = [self.decisions[index].features for index in selected]
        counts = np.asarray([block.shape[0] for block in blocks], dtype=np.int64)
        offsets = np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(counts)))
        all_scores = tree.evaluate(np.concatenate(blocks, axis=0), self.feature_index)
        return tuple(
            ordering_signature(all_scores[int(offsets[i]) : int(offsets[i + 1])])
            for i in range(len(selected))
        )

    def sample(self, count: int, rng: np.random.Generator) -> "DecisionDataset":
        if count < 1:
            raise ValueError("sample count must be positive")
        if count > len(self.decisions):
            raise ValueError(
                f"requested {count} decision points, but only {len(self.decisions)} are available"
            )
        indices = rng.choice(len(self.decisions), size=count, replace=False)
        metadata = dict(self.metadata)
        metadata["sampled_from"] = len(self.decisions)
        metadata["decision_point_count"] = count
        return DecisionDataset([self.decisions[int(i)] for i in indices], metadata)

    def save(self, path: Path) -> None:
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("decision dataset path must end in .npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        offsets = [0]
        features = []
        orders = []
        views = []
        angles = []
        map_names = []
        steps = []
        for decision in self.decisions:
            features.append(decision.features)
            orders.append(decision.target_order)
            views.append(decision.view_indices)
            angles.append(decision.angle_indices)
            offsets.append(offsets[-1] + decision.features.shape[0])
            map_names.append(decision.map_name)
            steps.append(decision.step)

        metadata = dict(self.metadata)
        required_coverage = int(metadata.get("required_coverage", 3))
        metadata.update(
            {
                "method": method_name(required_coverage),
                "protocol": protocol_version(required_coverage),
                "action_set_semantics": ACTION_SET_SEMANTICS,
                "required_coverage": required_coverage,
                "feature_names": list(FEATURE_NAMES),
                "decision_point_count": len(self.decisions),
            }
        )
        self.metadata.clear()
        self.metadata.update(metadata)
        np.savez_compressed(
            path,
            features=np.concatenate(features, axis=0),
            target_orders=np.concatenate(orders),
            view_indices=np.concatenate(views),
            angle_indices=np.concatenate(angles),
            offsets=np.asarray(offsets, dtype=np.int64),
            map_names=np.asarray(map_names),
            steps=np.asarray(steps, dtype=np.int64),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )

    @staticmethod
    def load(path: Path) -> "DecisionDataset":
        with np.load(Path(path), allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata_json"].item()))
            if tuple(metadata.get("feature_names", ())) != FEATURE_NAMES:
                raise ValueError(
                    "target dataset feature schema does not match this baseline"
                )
            required_coverage = int(metadata.get("required_coverage", 3))
            if (
                metadata.get("protocol")
                != protocol_version(required_coverage)
                or metadata.get("method", method_name(required_coverage))
                != method_name(required_coverage)
            ):
                raise ValueError("target dataset protocol does not match this baseline")
            if metadata.get("action_set_semantics") != ACTION_SET_SEMANTICS:
                raise ValueError("target dataset action-set semantics mismatch")
            features = payload["features"]
            orders = payload["target_orders"]
            views = payload["view_indices"]
            angles = payload["angle_indices"]
            offsets = payload["offsets"]
            map_names = payload["map_names"]
            steps = payload["steps"]

            decisions = []
            for index in range(len(offsets) - 1):
                start, end = int(offsets[index]), int(offsets[index + 1])
                decisions.append(
                    DecisionPoint(
                        features=features[start:end],
                        target_order=orders[start:end],
                        view_indices=views[start:end],
                        angle_indices=angles[start:end],
                        map_name=str(map_names[index]),
                        step=int(steps[index]),
                    )
                )
        return DecisionDataset(decisions, metadata)


def semantic_preserving_prune(
    tree: Node,
    dataset: DecisionDataset,
    rng: np.random.Generator,
    *,
    sample_size: int,
) -> Node:
    """Implement Algorithm 1 from the paper without approximate equality."""

    count = min(sample_size, len(dataset))
    sampled_indices = rng.choice(len(dataset), size=count, replace=False).astype(
        np.int64
    )
    baseline_signature = dataset.signature(tree, sampled_indices)
    current = clone_tree(tree)

    while True:
        candidates = []
        for path in current.iter_paths(nonterminal_only=True):
            subtree = current.subtree(path)
            if subtree.size > 1:
                candidate = current.replace(path, Node.constant(1.0))
                candidates.append(candidate)
        candidates.sort(key=lambda candidate: candidate.size)

        replacement = None
        for candidate in candidates:
            if dataset.signature(candidate, sampled_indices) == baseline_signature:
                replacement = candidate
                break
        if replacement is None:
            return current
        current = clone_tree(replacement)
