"""Expression trees and the exact O-GSGP recombination formulas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Mapping, Sequence, Tuple

import numpy as np

from .config import PAPER_CONSTANTS


FUNCTION_ARITY: Mapping[str, int] = {
    "add": 2,
    "sub": 2,
    "mul": 2,
    "protected_div": 2,
    "max": 2,
    "positive": 1,
    "neg": 1,
    "exp": 1,
}


@dataclass(frozen=True)
class Node:
    """Immutable GP expression tree.

    ``kind`` is one of ``function``, ``terminal``, or ``constant``.
    """

    kind: str
    value: str | float
    children: Tuple["Node", ...] = ()

    def __post_init__(self) -> None:
        if self.kind == "function":
            if self.value not in FUNCTION_ARITY:
                raise ValueError(f"unknown function: {self.value}")
            expected = FUNCTION_ARITY[str(self.value)]
            if len(self.children) != expected:
                raise ValueError(f"{self.value} expects {expected} children")
        elif self.kind in {"terminal", "constant"}:
            if self.children:
                raise ValueError(f"{self.kind} nodes cannot have children")
        else:
            raise ValueError(f"unknown node kind: {self.kind}")

    @staticmethod
    def terminal(name: str) -> "Node":
        return Node("terminal", name)

    @staticmethod
    def constant(value: float) -> "Node":
        return Node("constant", float(value))

    @staticmethod
    def function(name: str, *children: "Node") -> "Node":
        return Node("function", name, tuple(children))

    @property
    def size(self) -> int:
        return 1 + sum(child.size for child in self.children)

    @property
    def depth(self) -> int:
        return (
            1 if not self.children else 1 + max(child.depth for child in self.children)
        )

    def evaluate(
        self, features: np.ndarray, feature_index: Mapping[str, int]
    ) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("features must be a rank-2 array")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return self._evaluate_prevalidated(values, feature_index)

    def _evaluate_prevalidated(
        self, values: np.ndarray, feature_index: Mapping[str, int]
    ) -> np.ndarray:
        """Evaluate a subtree after the root has validated the feature matrix."""

        if self.kind == "terminal":
            try:
                result = values[:, feature_index[str(self.value)]]
            except KeyError as exc:
                raise ValueError(f"unknown terminal: {self.value}") from exc
            return np.asarray(result, dtype=np.float64)
        if self.kind == "constant":
            return np.full(values.shape[0], float(self.value), dtype=np.float64)

        args = [
            child._evaluate_prevalidated(values, feature_index)
            for child in self.children
        ]
        name = str(self.value)
        if name == "add":
            result = args[0] + args[1]
        elif name == "sub":
            result = args[0] - args[1]
        elif name == "mul":
            result = args[0] * args[1]
        elif name == "protected_div":
            result = np.divide(
                args[0],
                args[1],
                out=np.ones_like(args[0]),
                where=args[1] != 0.0,
            )
        elif name == "max":
            result = np.maximum(args[0], args[1])
        elif name == "positive":
            result = np.maximum(args[0], 0.0)
        elif name == "neg":
            result = -args[0]
        elif name == "exp":
            result = np.exp(args[0])
        else:  # pragma: no cover - guarded in __post_init__
            raise ValueError(f"unknown function: {name}")
        if np.isfinite(result).all():
            return result
        return np.nan_to_num(result, copy=False, nan=0.0, posinf=1e100, neginf=-1e100)

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "value": self.value,
            "children": [child.to_dict() for child in self.children],
        }

    @staticmethod
    def from_dict(payload: Mapping[str, object]) -> "Node":
        raw_children = payload.get("children", [])
        if not isinstance(raw_children, list):
            raise ValueError("tree children must be a list")
        children = tuple(Node.from_dict(child) for child in raw_children)
        return Node(str(payload["kind"]), payload["value"], children)  # type: ignore[arg-type]

    def prefix(self) -> str:
        if self.kind == "terminal":
            return str(self.value)
        if self.kind == "constant":
            return format(float(self.value), ".12g")
        return f"{self.value}({','.join(child.prefix() for child in self.children)})"

    def iter_paths(
        self, *, nonterminal_only: bool = False
    ) -> Iterator[Tuple[int, ...]]:
        if not nonterminal_only or self.children:
            yield ()
        for index, child in enumerate(self.children):
            for child_path in child.iter_paths(nonterminal_only=nonterminal_only):
                yield (index,) + child_path

    def subtree(self, path: Sequence[int]) -> "Node":
        node = self
        for index in path:
            node = node.children[index]
        return node

    def replace(self, path: Sequence[int], replacement: "Node") -> "Node":
        if not path:
            return replacement
        index = int(path[0])
        if index < 0 or index >= len(self.children):
            raise IndexError("invalid subtree path")
        children = list(self.children)
        children[index] = children[index].replace(path[1:], replacement)
        return Node(self.kind, self.value, tuple(children))


def clone_tree(tree: Node) -> Node:
    """Recursively copy a tree, matching the source implementation's copies."""

    return Node(
        tree.kind,
        tree.value,
        tuple(clone_tree(child) for child in tree.children),
    )


def _random_terminal(feature_names: Sequence[str], rng: np.random.Generator) -> Node:
    # The random constant is one terminal category, not a separately weighted
    # branch; this keeps leaf sampling consistent with the source GP.
    terminal_index = int(rng.integers(0, len(feature_names) + 1))
    if terminal_index == len(feature_names):
        return Node.constant(float(rng.choice(PAPER_CONSTANTS)))
    return Node.terminal(str(feature_names[terminal_index]))


def random_tree(
    feature_names: Sequence[str],
    rng: np.random.Generator,
    *,
    max_depth: int,
    method: str = "grow",
    current_depth: int = 1,
) -> Node:
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")
    if method not in {"grow", "full"}:
        raise ValueError("method must be 'grow' or 'full'")

    at_limit = current_depth >= max_depth
    # Standard grow samples from the combined primitive/terminal categories.
    terminal_ratio = (len(feature_names) + 1) / (
        len(feature_names) + 1 + len(FUNCTION_ARITY)
    )
    choose_terminal = at_limit or (
        method == "grow" and current_depth > 1 and rng.random() < terminal_ratio
    )
    if choose_terminal:
        return _random_terminal(feature_names, rng)

    name = str(rng.choice(tuple(FUNCTION_ARITY)))
    children = tuple(
        random_tree(
            feature_names,
            rng,
            max_depth=max_depth,
            method=method,
            current_depth=current_depth + 1,
        )
        for _ in range(FUNCTION_ARITY[name])
    )
    return Node.function(name, *children)


def ramped_half_and_half(
    population_size: int,
    feature_names: Sequence[str],
    rng: np.random.Generator,
    *,
    min_depth: int,
    max_depth: int,
) -> list[Node]:
    population: list[Node] = []
    for index in range(population_size):
        depth = min_depth + (index % (max_depth - min_depth + 1))
        method = "full" if (index // (max_depth - min_depth + 1)) % 2 == 0 else "grow"
        population.append(
            random_tree(feature_names, rng, max_depth=depth, method=method)
        )
    rng.shuffle(population)
    return population


def standard_subtree_crossover(
    parent_a: Node,
    parent_b: Node,
    rng: np.random.Generator,
    *,
    max_depth: int,
    max_trials: int = 10,
) -> tuple[Node, Node]:
    paths_a = tuple(parent_a.iter_paths())
    paths_b = tuple(parent_b.iter_paths())
    for _ in range(max_trials):
        path_a = paths_a[int(rng.integers(len(paths_a)))]
        path_b = paths_b[int(rng.integers(len(paths_b)))]
        child_a = parent_a.replace(path_a, parent_b.subtree(path_b))
        child_b = parent_b.replace(path_b, parent_a.subtree(path_a))
        if child_a.depth <= max_depth and child_b.depth <= max_depth:
            return clone_tree(child_a), clone_tree(child_b)
    return clone_tree(parent_a), clone_tree(parent_b)


def standard_subtree_mutation(
    parent: Node,
    feature_names: Sequence[str],
    rng: np.random.Generator,
    *,
    max_depth: int,
    max_trials: int = 10,
    method: str = "full",
) -> Node:
    paths = tuple(parent.iter_paths())
    for _ in range(max_trials):
        path = paths[int(rng.integers(len(paths)))]
        replacement_depth = int(rng.integers(1, max_depth + 1))
        replacement = random_tree(
            feature_names,
            rng,
            max_depth=replacement_depth,
            method=method,
        )
        child = parent.replace(path, replacement)
        if child.depth <= max_depth:
            return clone_tree(child)
    return clone_tree(parent)


def geometric_crossover(
    parent_a: Node, parent_b: Node, beta: float
) -> tuple[Node, Node]:
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be in [0, 1]")
    child_a = Node.function(
        "add",
        Node.function("mul", Node.constant(beta), clone_tree(parent_a)),
        Node.function("mul", Node.constant(1.0 - beta), clone_tree(parent_b)),
    )
    child_b = Node.function(
        "add",
        Node.function("mul", Node.constant(1.0 - beta), clone_tree(parent_a)),
        Node.function("mul", Node.constant(beta), clone_tree(parent_b)),
    )
    return child_a, child_b


def geometric_mutation(
    parent: Node, random_a: Node, random_b: Node, mutation_step: float
) -> Node:
    if mutation_step <= 0:
        raise ValueError("mutation_step must be positive")
    return Node.function(
        "add",
        clone_tree(parent),
        Node.function(
            "mul",
            Node.constant(mutation_step),
            Node.function("sub", clone_tree(random_a), clone_tree(random_b)),
        ),
    )


def paper_crossover(
    parent_a: Node,
    parent_b: Node,
    rng: np.random.Generator,
    *,
    max_depth: int,
    max_trials: int = 10,
) -> tuple[Node, Node]:
    """O-GSGP8 crossover with the paper's standard-subtree fallback."""

    beta = float(rng.uniform(0.0, 1.0))
    children = geometric_crossover(parent_a, parent_b, beta)
    if all(child.depth <= max_depth for child in children):
        return children
    return standard_subtree_crossover(
        parent_a,
        parent_b,
        rng,
        max_depth=max_depth,
        max_trials=max_trials,
    )


def paper_mutation(
    parent: Node,
    feature_names: Sequence[str],
    rng: np.random.Generator,
    *,
    mutation_step: float,
    random_tree_min_depth: int,
    random_tree_max_depth: int,
    max_depth: int,
    max_trials: int = 10,
) -> Node:
    """O-GSGP8 mutation with the paper's standard-subtree fallback."""

    depth_a = int(rng.integers(random_tree_min_depth, random_tree_max_depth + 1))
    depth_b = int(rng.integers(random_tree_min_depth, random_tree_max_depth + 1))
    method_a = "full" if rng.random() < 0.5 else "grow"
    method_b = "full" if rng.random() < 0.5 else "grow"
    random_a = random_tree(feature_names, rng, max_depth=depth_a, method=method_a)
    random_b = random_tree(feature_names, rng, max_depth=depth_b, method=method_b)
    child = geometric_mutation(parent, random_a, random_b, mutation_step)
    if child.depth <= max_depth:
        return child
    return standard_subtree_mutation(
        parent,
        feature_names,
        rng,
        max_depth=max_depth,
        max_trials=max_trials,
    )
