"""Paired offline COPT benchmark. Only closed bounds enter the optimality-gap column."""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys

from problem import BUDGET, Scene
from reference import PROJECT, REF, SEEDS

try:
    from solver import cp, solve
except ImportError as exc:
    raise SystemExit(f"Cannot import COPT in {sys.executable}: {exc}. "
                     "Use the environment with the matching coptpy package and license.") from exc


TIME_LIMIT = {3: 1500}
FIELDS = ("map", "split", "k", "N_views", "N_samples", "status", "success", "proven_optimal",
          "J", "best_bound", "mip_gap", "elapsed_sec", "time_limit_sec", "steps", "photo_count",
          "total_energy", "photo_ratio", "precision_gap", "energy_ratio", "full_mean_J",
          "full_vs_incumbent_pct", "full_opt_gap_pct", "full_J42", "full_J43", "full_J44")


def read_reference():
    refs = defaultdict(dict)
    with REF.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["k"]), row["map"])
            seed = int(row["seed"])
            if seed in refs[key]:
                raise ValueError(f"Repeated reference: {key}, seed={seed}")
            refs[key][seed] = row
    if len(refs) != 26 or any(k != 3 for k, _ in refs) or any(sorted(r) != list(SEEDS) for r in refs.values()):
        raise ValueError("Expected all three Full LGP evaluations per map and coverage level.")
    return refs


def get_scene(data, rows):
    row = rows[42]
    path = data / row["split"] / (row["map"] + ".json")
    scene = Scene.read(path, row["energy_ref"])
    if (len(scene.ids) != int(row["n_views"]) or len(scene.samples) != int(row["n_samples"])
            or len(scene.pairs) != int(row["n_pairs"])
            or not math.isclose(scene.weight, float(row["weight"]), rel_tol=1e-7)):
        raise ValueError(f"Unexpected scene geometry/coverage data: {path}")
    return scene


def save_json(path, entry):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def compare(result, rows):
    reference = [float(rows[s]["J"]) for s in SEEDS]
    replay_best = min(float(rows[s]["replay_J"]) for s in SEEDS)
    bound = result["best_bound"]
    if result["status"] == "INFEASIBLE" or (bound is not None and bound > replay_best + 1e-6):
        raise ValueError("COPT bound contradicts an independently replayed Full LGP mission.")
    result.update({f"full_J{s}": cost for s, cost in zip(SEEDS, reference)})
    full = mean(reference)
    value = result["J"]
    diff = 100*(full-value)/value if value is not None and value > 0 else None
    result.update(full_mean_J=full, full_vs_incumbent_pct=diff,
                  full_opt_gap_pct=diff if result["proven_optimal"] else None)


def report(out, records, requested):
    path = out / "all_runs.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)
    common = [r for r in records if r["success"]]
    optimal = [r for r in common if r["proven_optimal"]]

    def average(items, name):
        return mean(r[name] for r in items) if items else None

    summary = {
        "requested": requested, "processed": len(records),
        "common_feasible": len(common), "proven_optimal": len(optimal),
        "no_incumbent": len(records)-len(common),
        "COPT_mean_J_common": average(common, "J"),
        "Full_LGP_mean_J_common": average(common, "full_mean_J"),
        "COPT_mean_J_optimal": average(optimal, "J"),
        "Full_LGP_mean_J_optimal": average(optimal, "full_mean_J"),
        "mean_full_opt_gap_pct": average(optimal, "full_opt_gap_pct"),
        "optimal_maps": [r["map"] for r in optimal],
    }
    save_json(out / "overall.json", summary)
    return summary


def run_level(env, refs, k, names, data, root, limit, logging):
    out = root / f"k{k}_tl{limit}" / f"first_{len(names)}"
    # The first N scenes are nested; extending a batch can reuse the smaller one.
    out.mkdir(exist_ok=True, parents=True)
    per_run = out.parent / "per_run"
    per_run.mkdir(exist_ok=True, parents=True)
    records = []
    print(f"[COPT] K={k} time={limit}s each, 1 thread, output={out}")
    for i, name in enumerate(names, 1):
        rows = refs[k, name]
        scene = get_scene(data, rows)
        identity = dict(map=name, split=rows[42]["split"], k=k, budget=BUDGET, solver="COPT",
                        N_views=len(scene.ids), N_samples=len(scene.samples), time_limit_sec=limit,
                        energy_ref=scene.ref, valid_pairs=len(scene.pairs), threads=1, rel_gap_target=0.0)
        target = per_run / f"{name}.json"
        if target.is_file():
            record = json.loads(target.read_text(encoding="utf-8"))
            if any(record[key] != value for key, value in identity.items()):
                raise ValueError(f"Different settings in {target}. Use a fresh output directory.")
            if record["success"]:
                acts = [(scene.index[v], a) for v, a in record["actions"]]
                if abs(scene.replay(acts, k)["J"] - record["J"]) > 1e-6:
                    raise ValueError(f"Saved plan does not match {target}")
            compare(record, rows)
            print(f"[resume] {i}/{len(names)} {name} {record['status']}")
        else:
            print(f"[solve] {i}/{len(names)} {name} views={len(scene.ids)} samples={len(scene.samples)}")
            record = solve(env, scene, k, limit, logging=logging)
            record.update(identity)
            compare(record, rows)
            save_json(target, record)
            print(f"[done] {name} {record['status']} J={record['J']} bound={record['best_bound']} "
                  f"Full_gap_pct={record['full_opt_gap_pct']} sec={record['elapsed_sec']:.2f}")
        records.append(record)
        summary = report(out, records, names)
    print(f"[summary] {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", nargs="+", type=int, choices=[3], default=[3])
    parser.add_argument("--limit", type=int, default=26, help="First N scenes ordered by viewpoint count and name.")
    parser.add_argument("--time-limit", type=int, help="Override the per-instance solver limit in seconds.")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "test")
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "copt_uav")
    parser.add_argument("--solver-log", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check data, COPT and license. No results written.")
    args = parser.parse_args()
    if not 1 <= args.limit <= 26 or (args.time_limit is not None and args.time_limit < 1):
        parser.error("--limit must be 1..26 and --time-limit must be positive.")
    refs = read_reference()
    names = sorted((name for k, name in refs if k == 3),
                   key=lambda name: (int(refs[3, name][42]["n_views"]), name))[:args.limit]
    for name in names:
        file = args.data / refs[3, name][42]["split"] / f"{name}.json"
        if not file.is_file():
            raise FileNotFoundError(file)
    print(f"[input] Python={sys.executable} scenes={len(names)} K={args.k} data={args.data}")
    env = cp.Envr()
    try:
        if args.check:
            # Enough variables in the third map to identify a size-limited installation.
            check_name = names[min(2, len(names)-1)]
            scene = get_scene(args.data, refs[args.k[0], check_name])
            print(f"[check] interface and license probe on {check_name}, time limit 0.1s")
            result = solve(env, scene, args.k[0], 0.1)
            print(f"[check] OK ({result['status']} is allowed for this short probe). No result written.")
            return
        for k in dict.fromkeys(args.k):
            run_level(env, refs, k, names, args.data, args.output,
                      args.time_limit or TIME_LIMIT[k], args.solver_log)
    finally:
        if hasattr(env, "dispose"):
            env.dispose()


if __name__ == "__main__":
    try:
        main()
    except cp.CoptError as exc:
        if "LICENSE" in str(exc).upper():
            raise SystemExit(f"COPT license error: {exc}. Check the license on the server for "
                             "this coptpy installation and model size.") from exc
        raise
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Completed instances remain saved. Restart with the same command.")
