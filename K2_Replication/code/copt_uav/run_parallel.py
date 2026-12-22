"""Run independent COPT instances on specified logical CPUs, one solver thread each."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def initialize(ids, ready):
    global cpu, env, barrier
    cpu = ids.get(timeout=30)
    barrier = ready
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"Failed to bind CPU {cpu}")
    from run import cp
    env = cp.Envr()
    print(f"[worker] pid={os.getpid()} cpu={cpu} solver_threads=1", flush=True)


def probe(data, rows):
    from run import get_scene, solve
    scene = get_scene(data, rows)
    barrier.wait(timeout=90)
    result = solve(env, scene, 2, 0.1)
    return cpu, result["status"]


def one_scene(data, rows, k, seconds, target):
    from run import BUDGET, compare, get_scene, save_json, solve
    scene = get_scene(data, rows)
    name = rows[42]["map"]
    params = dict(map=name, split=rows[42]["split"], k=k, budget=BUDGET, solver="COPT",
                  N_views=len(scene.ids), N_samples=len(scene.samples), time_limit_sec=seconds,
                  energy_ref=scene.ref, valid_pairs=len(scene.pairs), threads=1, rel_gap_target=0.0)
    if target.exists():
        result = json.loads(target.read_text(encoding="utf-8"))
        if any(result.get(key) != value for key, value in params.items()):
            raise ValueError(f"Different settings: {target}")
        if result["success"]:
            actions = [(scene.index[v], a) for v, a in result["actions"]]
            if abs(scene.replay(actions, k)["J"] - result["J"]) > 1e-6:
                raise ValueError(f"Invalid cached plan: {target}")
        compare(result, rows)
        mode = "resume"
    else:
        print(f"[solve] cpu={cpu} K={k} map={name} limit={seconds}s", flush=True)
        result = solve(env, scene, k, seconds)
        result.update(params)
        compare(result, rows)
        save_json(target, result)
        mode = "done"
    result.pop("actions", None)
    return mode, cpu, result


def run_batch(args):
    from run import PROJECT, TIME_LIMIT, read_reference, report
    data = PROJECT / "data" / "test"
    root = args.output or PROJECT / "results" / "copt_uav"
    refs = read_reference()
    order = sorted((m for k, m in refs if k == 2),
                   key=lambda m: (int(refs[2, m][42]["n_views"]), m))
    names = order[:args.limit]
    for name in names:
        path = data / refs[2, name][42]["split"] / (name + ".json")
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("linux"):
            import fcntl
            lock = (root / ".parallel.lock").open("a")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Another parallel run is already active in this directory.")

    ctx = mp.get_context("spawn")
    ids = ctx.Queue()
    for core in args.cpus:
        ids.put(core)
    n = len(args.cpus)
    print(f"[start] cpus={args.cpus} K={args.k} scenes={len(names)} Python={sys.executable}")
    with ProcessPoolExecutor(n, mp_context=ctx, initializer=initialize,
                             initargs=(ids, ctx.Barrier(n))) as pool:
        if args.check:
            jobs = [pool.submit(probe, data, refs[2, order[min(2, args.limit-1)]]) for _ in args.cpus]
            results = [job.result() for job in jobs]
            print(f"[check] OK: {sorted(results)}. TIMEOUT is allowed in this 0.1s probe.")
            return
        for k in dict.fromkeys(args.k):
            seconds = args.time_limit or TIME_LIMIT[k]
            folder = root / f"k{k}_tl{seconds}"
            cases, out = folder / "per_run", folder / f"first_{len(names)}"
            cases.mkdir(parents=True, exist_ok=True)
            out.mkdir(exist_ok=True)
            completed = {}
            jobs = [pool.submit(one_scene, data, refs[k, m], k, seconds, cases / (m + ".json"))
                    for m in names]
            try:
                for job in as_completed(jobs):
                    mode, core, row = job.result()
                    completed[row["map"]] = row
                    summary = report(out, [completed[m] for m in names if m in completed], names)
                    print(f"[{mode}] K={k} {len(completed)}/{len(names)} cpu={core} "
                          f"map={row['map']} {row['status']} J={row['J']} "
                          f"proven={summary['proven_optimal']}", flush=True)
            finally:
                for job in jobs:
                    job.cancel()
            print(f"[complete] K={k} output={out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", nargs="+", type=int, required=True)
    parser.add_argument("--k", nargs="+", type=int, choices=(2,), default=[2])
    parser.add_argument("--limit", type=int, default=26)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--time-limit", type=int)
    parser.add_argument("--check", action="store_true", help="Probe concurrent COPT licenses only.")
    args = parser.parse_args()
    if len(set(args.cpus)) != len(args.cpus) or min(args.cpus) < 0:
        parser.error("Specify distinct, non-negative logical CPU IDs.")
    if not 1 <= args.limit <= 26 or (args.time_limit is not None and args.time_limit < 1):
        parser.error("Invalid scene count or time limit.")
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        if not set(args.cpus) <= allowed:
            parser.error(f"Choose CPUs from the allowed set: {sorted(allowed)}")
    else:
        print("CPU affinity requires Linux. Only the process count will be limited here.")
    run_batch(args)
