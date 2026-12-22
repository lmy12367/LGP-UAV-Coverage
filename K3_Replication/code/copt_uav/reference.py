"""Build a paired, read-only Full LGP reference from the archived runs."""

import csv
import json
import math
import sys
from pathlib import Path

from problem import Scene

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REF = HERE / "full_lgp.csv"
SPLITS = {"building": 26}
SEEDS = (42, 43, 44)


def folder(results, split, k):
    if k != 3 or split != "building":
        raise ValueError("This release covers the building subset at K=3.")
    return results / "full" / "per_run"


def build(results):
    rows = []
    for split, n in SPLITS.items():
        paths = sorted((PROJECT / "data" / "test" / split).glob("*.json"))
        if len(paths) != n:
            raise ValueError(f"Expected {n} maps in {split}.")
        for path in paths:
            scene = None
            for k in (3,):
                for idx, seed in enumerate(SEEDS):
                    file = folder(results, split, k) / f"{path.stem}_run{idx:02d}.json"
                    with file.open(encoding="utf-8-sig") as fp:
                        entry = json.load(fp)
                    m = entry["metrics"]
                    if (m["map"] != path.stem or m["eval_seed"] != seed or not m["success"]
                            or m.get("required_coverage", 3) != k):
                        raise ValueError(f"Unexpected run identity or failure: {file}")
                    if scene is None:
                        scene = Scene.read(path, m["tsp_baseline"])
                    acts = [(scene.index[a["view_id"]], a["angle_id"]) for a in entry["trajectory"]]
                    try:
                        replay = scene.replay(acts, k)
                    except ValueError as exc:
                        raise ValueError(f"{file}: {exc}") from exc
                    if (replay["steps"] != m["steps"] or replay["photo_count"] != m["photo_count"]
                            or len(scene.ids) != m["N_views"] or len(scene.samples) != m["N_samples"]
                            or not math.isclose(scene.ref, m["tsp_baseline"], rel_tol=1e-6)
                            or not math.isclose(replay["J"], m["J"], abs_tol=2e-5)):
                        raise ValueError(f"Replay and archived run differ: {file}, {replay}, {m['J']}")
                    rows.append(dict(split=split, map=path.stem, k=k, seed=seed, n_views=len(scene.ids),
                                     n_samples=len(scene.samples), n_pairs=len(scene.pairs),
                                     weight=scene.weight, energy_ref=scene.ref, J=m["J"],
                                     replay_J=replay["J"], photos=replay["photo_count"], steps=replay["steps"]))
    with REF.open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} missions. Max |delta J| = {max(abs(r['J']-r['replay_J']) for r in rows):.3g}")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) == 2 else PROJECT / "results")
