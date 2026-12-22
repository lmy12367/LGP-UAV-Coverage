"""The inspection graph, its legal actions and an independent plan replay."""

from collections import defaultdict
import json
import math

import numpy as np


BUDGET = 600


class Scene:
    def __init__(self, data, energy_ref):
        points = data["view_points"]
        self.ids = [v["id"] for v in points]
        idx = {v: i for i, v in enumerate(self.ids)}
        self.index = idx
        n = len(points)
        starts = [i for i, v in enumerate(points) if v.get("is_mandatory")]
        if len(starts) != 1 or n != len(idx):
            raise ValueError("The scene must have one starting viewpoint and unique viewpoint IDs.")
        self.home = starts[0]
        self.ref = float(energy_ref)
        if not (math.isfinite(self.ref) and self.ref > 0):
            raise ValueError("Invalid reference energy.")
        # Use the same single-precision edge coefficients as the planner.
        xyz = np.array([[v["coordinate"][c] for c in "xyz"] for v in points], dtype=np.float32)
        dx, dy, dz = (xyz[None, :, :] - xyz[:, None, :]).transpose(2, 0, 1)
        self.energy = 0.5*np.sqrt(dx**2 + dz**2) + 5*np.maximum(dy, 0) + 3*np.maximum(-dy, 0)
        adj = np.asarray(data["collision_matrix"]) == 1
        if adj.shape != (n, n):
            raise ValueError("Invalid collision matrix.")
        # Staying for another direction is an action, with zero flight energy.
        np.fill_diagonal(adj, True)
        self.adj = adj
        self.off = 'a' + str(data["metadata"]["num_rotate_directions"] + 1)
        angles = {"a" + str(i+1) for i in range(data["metadata"]["num_rotate_directions"])}

        def pairs(row):
            return frozenset((idx[v], a) for v, a in row["covering_pairs"] if a in angles)

        self.samples = [pairs(s) for s in data["sample_points"]]
        self.groups = defaultdict(float)
        for h in data["hemisphere_points"]:
            w = float(h["weight"])
            if not math.isfinite(w) or w <= 0:
                raise ValueError("Hemisphere weights must be positive.")
            self.groups[pairs(h)] += w
        self.weight = math.fsum(self.groups.values())
        self.pairs = sorted(set().union(*self.samples, *self.groups.keys()))
        self.by_view = defaultdict(list)
        for p in self.pairs:
            self.by_view[p[0]].append(p)
        if not self.samples or not self.pairs or self.weight <= 0:
            raise ValueError("Empty inspection data.")

    @classmethod
    def read(cls, path, energy_ref):
        with path.open(encoding="utf-8-sig") as fp:
            return cls(json.load(fp), energy_ref)

    def replay(self, actions, k, budget=BUDGET):
        """Check raw, uncompressed actions, including repeated photos and phase changes."""
        if not (0 < len(actions) <= budget):
            raise ValueError("Action budget violated.")
        view, used, count, energy = self.home, set(), 0, 0.0
        counts = [0] * len(self.samples)
        hits = defaultdict(list)
        for i, pairs in enumerate(self.samples):
            for p in pairs:
                hits[p].append(i)
        pending = len(counts)
        last_photo = None
        for t, (v, angle) in enumerate(actions, 1):
            if pending == 0 and view == self.home:
                raise ValueError(f"Action after mission ended at step {t-1}.")
            if not self.adj[view, v]:
                raise ValueError(f"Forbidden edge at step {t}.")
            energy += float(self.energy[view, v])
            view = v
            if pending and v in self.by_view:
                p = (v, angle)
                if p not in self.by_view[v]:
                    raise ValueError(f"Missing or invalid capture at step {t}.")
                count += 1
                if p not in used:
                    used.add(p)
                    for i in hits[p]:
                        counts[i] += 1
                        if counts[i] == k:
                            pending -= 1
                    if not pending:
                        last_photo = t
            elif angle != self.off:
                raise ValueError(f"Capture at transit node or after coverage at step {t}.")
        if pending or view != self.home:
            raise ValueError(f"Uncovered samples: {pending}. Final view: {self.ids[view]}.")
        quality = math.fsum(w for group, w in self.groups.items() if not group.isdisjoint(used))
        pr, deficit, er = count / len(self.pairs), 1.0 - quality / self.weight, energy / self.ref
        return dict(J=pr+deficit+er, steps=len(actions), photo_count=count, distinct_photos=len(used),
                    photo_ratio=pr, precision_gap=deficit, energy_ratio=er, total_energy=energy,
                    coverage_step=last_photo, min_observations=min(counts), success=True)

    def segments(self, budget=BUDGET):
        """Keep nondominated (hops, energy) paths between possible photo stops.

        Only transit nodes can be hidden inside an outbound segment. For the
        return leg the camera is off and all intermediate nodes are allowed.
        """
        stops = set(self.by_view) | {self.home}
        n = len(self.ids)
        adj = self.adj.copy()
        np.fill_diagonal(adj, False)
        forward = [np.flatnonzero(row).tolist() for row in adj]
        backward = [np.flatnonzero(row).tolist() for row in adj.T]

        def paths(src, reverse):
            graph = backward if reverse else forward
            cost = self.energy.T if reverse else self.energy
            best = [math.inf] * n
            best[src] = 0.0
            layer = {src: (0.0, (src,))}
            for _ in range(min(budget, n - 1)):
                nxt = {}
                for u, (d, route) in layer.items():
                    for v in graph[u]:
                        value = d + float(cost[u, v])
                        if value < best[v]:
                            best[v] = value
                            nxt[v] = (value, route + (v,))
                if not nxt:
                    break
                for v, (value, route) in nxt.items():
                    if v in stops:
                        yield (route[::-1] if reverse else route), value
                layer = nxt if reverse else {v: rec for v, rec in nxt.items() if v not in stops}
                if not layer:
                    break

        legs = [a for i in sorted(stops) for a in paths(i, False)]
        back = list(paths(self.home, True))
        if self.home in self.by_view:
            back.append(((self.home,), 0.0))
        return legs, back
