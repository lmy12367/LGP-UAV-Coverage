"""Offline COPT MIP for K-coverage with a last required capture and a return leg."""

from collections import defaultdict, deque
import math
import time

import coptpy as cp
from coptpy import COPT

from problem import BUDGET


class Connectivity(cp.CallbackBase):
    """Reject disconnected Euler components at integer candidates."""

    def __init__(self, home, legs, x, visits, inbound):
        super().__init__()
        self.home, self.legs = home, legs
        self.x, self.visits, self.inbound = x, visits, inbound
        self.error = None
        self.cuts = 0

    def callback(self):
        try:
            values = self.getSolution(self.x)
            neighbors = defaultdict(set)
            for i, value in enumerate(values):
                if value > 0.5:
                    route = self.legs[i][0]
                    u, v = route[0], route[-1]
                    neighbors[u].add(v)
                    neighbors[v].add(u)
            unseen = set(neighbors)
            while unseen:
                comp = {unseen.pop()}
                todo = list(comp)
                while todo:
                    new = neighbors[todo.pop()] & unseen
                    unseen.difference_update(new)
                    comp.update(new)
                    todo.extend(new)
                if self.home in comp:
                    continue
                # Any selected node in this component needs an entering arc.
                incoming = cp.quicksum(self.x[i] for v in comp for i in self.inbound[v]
                                       if self.legs[i][0][0] not in comp)
                for v in comp:
                    self.addLazyConstr(incoming >= self.visits[v])
                    self.cuts += 1
        except Exception as exc:
            self.error = exc
            self.interrupt()


def build(model, scene, k, budget):
    legs, returns = scene.segments(budget)
    home = scene.home
    qsum = cp.quicksum
    binary = lambda: model.addVar(vtype=COPT.BINARY)
    count = lambda: model.addVar(lb=0, ub=budget, vtype=COPT.INTEGER)
    x = [count() for _ in legs]
    back = [binary() for _ in returns]
    chosen = {p: binary() for p in scene.pairs}
    views = sorted(scene.by_view)
    visited = {v: binary() for v in views}
    shots = {v: count() for v in views}
    # One pair makes some sample reach K for the first time.
    last = {p: binary() for p in sorted(set().union(*scene.samples))}
    witness = [binary() for _ in scene.samples]
    model.addConstr(qsum(last.values()) == 1)
    model.addConstr(qsum(witness) == 1)
    for p in last:
        model.addConstr(last[p] <= chosen[p])
    for s, pairs in enumerate(scene.samples):
        hits = qsum(chosen[p] for p in sorted(pairs))
        model.addConstr(hits >= k)
        model.addConstr(hits <= k + (len(pairs) - k)*(1 - witness[s]))
        model.addConstr(witness[s] <= qsum(last[p] for p in sorted(pairs)))

    inbound, outbound, home_paths = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, (path, _) in enumerate(legs):
        outbound[path[0]].append(i)
        inbound[path[-1]].append(i)
    for i, (path, _) in enumerate(returns):
        home_paths[path[0]].append(i)
    model.addConstr(qsum(back) == 1)
    moves = qsum((len(path)-1)*var for var, (path, _) in zip(x, legs))
    return_steps = qsum((len(path)-1)*var for var, (path, _) in zip(back, returns))
    stay_steps = []
    for v in sorted(set(views) | {home}):
        incoming = qsum(x[i] for i in inbound[v])
        outgoing = qsum(x[i] for i in outbound[v])
        end = qsum(back[i] for i in home_paths[v])
        model.addConstr(incoming - outgoing == end - int(v == home))
        if v not in shots:  # transit-only start
            continue
        pairs = scene.by_view[v]
        unique = qsum(chosen[p] for p in pairs)
        model.addConstr(qsum(last[p] for p in pairs if p in last) == end)
        if v != home:
            model.addConstr(visited[v] <= incoming)
        for p in pairs:
            model.addConstr(chosen[p] <= visited[v])
        model.addConstr(visited[v] <= unique)
        # Every arrival in the coverage phase at a camera-capable node
        # consumes a photograph. Repeated photographs count toward cost.
        model.addConstr(shots[v] >= incoming)
        model.addConstr(shots[v] >= unique)
        model.addConstr(shots[v] <= budget*visited[v])
        model.addConstr(shots[v] <= incoming + unique)
        # At the final node the last, critical pair cannot be used earlier.
        model.addConstr(shots[v] <= 1 + (budget-1)*(unique-end))
        stay_steps.append(shots[v] - incoming)
    model.addConstr(moves + qsum(stay_steps) + return_steps <= budget)

    # Merge angular elements with identical visibility. The OR is exact
    # even for interrupted solves and nonoptimal integer incumbents.
    terms = []
    for group, weight in scene.groups.items():
        if not group:
            continue
        if len(group) == 1:
            covered = chosen[next(iter(group))]
        else:
            covered = model.addVar(lb=0, ub=1, vtype=COPT.CONTINUOUS)
            model.addConstr(covered <= qsum(chosen[p] for p in sorted(group)))
            for p in sorted(group):
                model.addConstr(covered >= chosen[p])
        terms.append((weight / scene.weight)*covered)
    energy = qsum(var*(cost/scene.ref) for var, (_, cost) in zip(x, legs))
    energy += qsum(var*(cost/scene.ref) for var, (_, cost) in zip(back, returns))
    model.setObjective(1.0 + qsum(shots.values())*(1.0/len(chosen)) - qsum(terms) + energy,
                       COPT.MINIMIZE)
    callback = Connectivity(home, legs, x, visited, inbound)
    model.setCallback(callback, COPT.CBCONTEXT_MIPSOL)
    return legs, returns, x, back, chosen, shots, last, callback


def decode(scene, state):
    legs, returns, x, back, chosen, shots, last, _ = state
    edges = defaultdict(list)
    for variable, (path, _) in zip(x, legs):
        edges[path[0]].extend([path]*int(round(variable.x)))
    # Hierholzer's algorithm for the integer flow from start to final photo.
    stack, reverse = [(scene.home,)], []
    while stack:
        u = stack[-1][-1]
        if edges[u]:
            stack.append(edges[u].pop())
        else:
            reverse.append(stack.pop())
    if any(edges.values()):
        raise ValueError("Disconnected solver solution.")
    walk = [scene.home]
    for leg in reversed(reverse[:-1]):
        if walk[-1] != leg[0]:
            raise ValueError("Invalid Euler trail.")
        walk.extend(leg[1:])
    (home_path,) = [path for var, (path, _) in zip(back, returns) if var.x > 0.5]
    (critical,) = [p for p, var in last.items() if var.x > 0.5]
    if walk[-1] != critical[0] or walk[-1] != home_path[0]:
        raise ValueError("Inconsistent final capture and return.")
    angles = {}
    for v, var in shots.items():
        n = int(round(var.x))
        if not n:
            continue
        extra = n - walk[1:].count(v)
        if v not in walk or extra < 0:
            raise ValueError("Inconsistent photo count.")
        after = len(walk) - walk[::-1].index(v)
        walk[after:after] = [v]*extra
        queue = [p[1] for p in scene.by_view[v] if chosen[p].x > 0.5 and p != critical]
        other_count = n - int(v == critical[0])
        if other_count > len(queue):
            queue.extend([queue[0]]*(other_count-len(queue)))
        if v == critical[0]:
            queue.append(critical[1])
        angles[v] = deque(queue)
    actions = [(v, angles[v].popleft() if v in angles else scene.off) for v in walk[1:]]
    actions.extend((v, scene.off) for v in home_path[1:])
    return actions


def attribute(model, *names):
    for name in names:
        if hasattr(COPT.Attr, name):
            return model.getAttr(getattr(COPT.Attr, name))
    raise RuntimeError(f"COPT attribute not available: {names}")


def solve(env, scene, k, time_limit, budget=BUDGET, logging=False):
    started = time.perf_counter()
    model = env.createModel("UAV_K_coverage")
    try:
        model.setParam(COPT.Param.Logging, int(logging))
        model.setParam(COPT.Param.Threads, 1)
        model.setParam(COPT.Param.TimeLimit, float(time_limit))
        model.setParam(COPT.Param.RelGap, 0.0)
        model.setParam(COPT.Param.AbsGap, 1e-9)
        if hasattr(COPT.Param, "LazyConstraints"):
            model.setParam(COPT.Param.LazyConstraints, 1)
        state = build(model, scene, k, budget)
        begin = time.perf_counter()
        model.solve()
        elapsed = time.perf_counter()-begin
        cb = state[-1]
        if cb.error is not None:
            raise RuntimeError("Connectivity callback failed.") from cb.error
        code = int(attribute(model, "Status", "MipStatus"))
        statuses = ("OPTIMAL", "TIMEOUT", "INFEASIBLE", "UNBOUNDED", "INF_OR_UNB",
                    "INTERRUPTED", "NODELIMIT", "ITERLIMIT", "NUMERICAL", "IMPRECISE", "UNFINISHED")
        status = next((s for s in statuses if getattr(COPT, s, None) == code), str(code))
        if status == "INTERRUPTED":
            raise KeyboardInterrupt
        if status not in {"OPTIMAL", "TIMEOUT", "INFEASIBLE", "NODELIMIT", "ITERLIMIT"}:
            raise RuntimeError(f"Check COPT solve status: {status}")
        has_solution = bool(attribute(model, "HasSol", "HasMipSol"))
        bound = None
        if status != "INFEASIBLE":
            value = float(attribute(model, "ObjBound", "BestBnd"))
            if math.isfinite(value) and abs(value) < 1e19:
                bound = value
        result = dict(status=status, status_code=code, solver="COPT", best_bound=bound,
                      time_limit_sec=time_limit, elapsed_sec=elapsed, build_sec=begin-started,
                      connectivity_cuts=cb.cuts, proven_optimal=False, success=False,
                      J=None, objective=None, mip_gap=None, actions=[])
        if has_solution:
            obj = float(attribute(model, "ObjVal", "BestObj"))
            actions = decode(scene, state)
            metrics = scene.replay(actions, k, budget)
            if abs(metrics["J"]-obj) > 1e-6 or (bound is not None and bound > obj+1e-6):
                raise RuntimeError(f"Model/replay mismatch: J={metrics['J']}, objective={obj}, bound={bound}")
            gap = float(attribute(model, "BestGap"))
            result.update(metrics, objective=obj, mip_gap=gap if 0 <= gap < 1e19 else None,
                          actions=[[scene.ids[v], a] for v, a in actions],
                          proven_optimal=(status == "OPTIMAL" and bound is not None
                                          and abs(obj-bound) <= 1e-7))
        elif status == "OPTIMAL":
            raise RuntimeError("COPT reported optimal without an incumbent.")
        return result
    finally:
        if hasattr(model, "dispose"):
            model.dispose()
