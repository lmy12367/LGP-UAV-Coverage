"""Train PPO from scratch with a zero symbolic score and fixed PTRG ranking.

The authoritative checkpoint contains separate current and selected PPO states.
Only completed mission boundaries are committed; an interrupted audit is rerun
in full from its preceding boundary. No LGP population is constructed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ptrg import runtime as rt


CHECKPOINT_NAME = "training_checkpoint.pth"
SCORER_TYPE = "ptrg_only"
PPO_SOURCE = "trained_from_scratch"


def _plain(value):
    """Canonicalize configuration tuples and JSON lists for comparison."""
    return json.loads(json.dumps(value))


def discover_training_maps(train_dir):
    """Read the original nine-map manifest without constructing environments."""
    directory = Path(train_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Training directory does not exist: {directory}")
    paths = {}
    for path in sorted(directory.rglob("*.json")):
        if path.stem in paths:
            raise ValueError(f"Duplicate training-map stem: {path.stem}")
        paths[path.stem] = path.resolve()
    expected = set(rt.TRAIN_MAP_STEMS)
    if set(paths) != expected:
        raise ValueError(
            "Training requires exactly the original nine maps; "
            f"missing={sorted(expected - set(paths))}, "
            f"unexpected={sorted(set(paths) - expected)}"
        )
    metadata = {}
    for stem in sorted(paths):
        path = paths[stem]
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        source = payload.get("metadata", {})
        n_samples = source.get("num_samples_points")
        n_views = source.get("num_view_points")
        if n_samples is None or n_views is None:
            raise ValueError(f"Missing viewpoint/sample metadata in {path}")
        n_samples, n_views = int(n_samples), int(n_views)
        if n_samples <= 0 or n_views <= 0:
            raise ValueError(f"Nonpositive viewpoint/sample counts in {path}")
        for key, count in (("sample_points", n_samples), ("view_points", n_views)):
            if key in payload and len(payload[key]) != count:
                raise ValueError(f"{key} does not match metadata in {path}")
        stat = path.stat()
        metadata[stem] = {
            "path": str(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "n_samples": n_samples,
            "n_views": n_views,
        }
    return {stem: paths[stem] for stem in sorted(paths)}, metadata


def _capture_agent(agent):
    return rt.cpu_copy({
        "policy": agent.policy.state_dict(),
        "policy_old": agent.policy_old.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
    })


def _load_agent(agent, state):
    agent.policy.load_state_dict(state["policy"], strict=True)
    agent.policy_old.load_state_dict(state["policy_old"], strict=True)
    agent.optimizer.load_state_dict(state["optimizer"])


def _validate_resume(checkpoint, config, metadata):
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Resume requires a PTRG training checkpoint dictionary.")
    identity = {
        "protocol": rt.PROTOCOL, "required_coverage": rt.K,
        "model_type": rt.MODEL_TYPE,
        "scorer_type": SCORER_TYPE,
        "lgp_score_constant": 0.0,
        "ppo_source": PPO_SOURCE,
    }
    for key, expected in identity.items():
        if key not in checkpoint or checkpoint[key] != expected:
            raise ValueError(f"Incompatible checkpoint identity: {key}")
    if _plain(checkpoint.get("config")) != _plain(config.to_dict()):
        raise ValueError("Resume configuration differs from the saved configuration.")
    if checkpoint.get("train_map_stems") != sorted(rt.TRAIN_MAP_STEMS):
        raise ValueError("Resume training-map list differs from the original nine maps.")
    if checkpoint.get("train_map_metadata") != metadata:
        raise ValueError("Resume map paths or metadata have changed.")
    required = {
        "phase", "completed_episodes", "completed_audits", "training_complete",
        "current_agent_state", "formal_best_policy_state", "formal_best_cost",
        "formal_best_episode", "global_rng_state", "curriculum_rng_state",
        "history", "audit_history",
    }
    if required - checkpoint.keys():
        raise ValueError(f"Incomplete checkpoint: {sorted(required - checkpoint.keys())}")
    completed = checkpoint["completed_episodes"]
    audits = checkpoint["completed_audits"]
    if type(completed) is not int or not 0 <= completed <= config.max_episodes:
        raise ValueError("Invalid completed_episodes in checkpoint.")
    if type(audits) is not int or audits < 0:
        raise ValueError("Invalid completed_audits in checkpoint.")
    phase = checkpoint["phase"]
    if phase not in {"train", "audit", "complete"}:
        raise ValueError("Unknown checkpoint phase.")
    expected_audits = completed // config.audit_interval
    if phase == "audit":
        if completed == 0 or completed % config.audit_interval:
            raise ValueError("Audit phase is not at an audit boundary.")
        expected_audits -= 1
    if audits != expected_audits:
        raise ValueError("Checkpoint audit count does not match its phase.")
    complete = phase == "complete"
    if checkpoint["training_complete"] is not complete:
        raise ValueError("Checkpoint completion flags disagree.")
    if complete and completed != config.max_episodes:
        raise ValueError("Completed checkpoint has an incomplete training budget.")
    if phase == "train" and completed == config.max_episodes:
        raise ValueError("Final checkpoint must be awaiting audit or complete.")
    if not isinstance(checkpoint["history"], list) or len(checkpoint["history"]) != completed:
        raise ValueError("Training history length does not match completed episodes.")
    if not isinstance(checkpoint["audit_history"], list) or len(checkpoint["audit_history"]) != audits:
        raise ValueError("Audit history length does not match completed audits.")
    state = checkpoint["current_agent_state"]
    if not isinstance(state, Mapping) or not {"policy", "policy_old", "optimizer"} <= state.keys():
        raise ValueError("Current PPO state must include both policies and optimizer.")
    if audits:
        best_episode = checkpoint["formal_best_episode"]
        if (
            type(best_episode) is not int
            or best_episode <= 0
            or best_episode % config.audit_interval
            or best_episode > audits * config.audit_interval
            or not isinstance(checkpoint["formal_best_policy_state"], Mapping)
            or not math.isfinite(float(checkpoint["formal_best_cost"]))
        ):
            raise ValueError("Invalid selected PPO state or selection metadata.")
    elif checkpoint["formal_best_policy_state"] is not None or checkpoint["formal_best_episode"] is not None:
        raise ValueError("A checkpoint without audits cannot contain a selected PPO.")


def _choose_training_map(episode_index, stems, metadata, curriculum_rng):
    easy = [stem for stem in stems if metadata[stem]["n_samples"] <= 30] or stems
    hard = [stem for stem in stems if metadata[stem]["n_samples"] > 30] or stems
    # Preserve Full's 16 * 5 based curriculum without creating a program pool.
    if episode_index < 40:
        return easy[episode_index % len(easy)]
    if episode_index < 160:
        group = easy if curriculum_rng.random() < 0.7 else hard
        return group[episode_index % len(group)]
    return stems[episode_index % len(stems)]


def _audit_policy(agent, config, paths, env_factory, episode_runner):
    records = []
    policy_mode = agent.policy.training
    old_policy_mode = agent.policy_old.training
    try:
        with rt.isolated_evaluation():
            agent.policy.eval()
            agent.policy_old.eval()
            for index, stem in enumerate(config.audit_map_stems):
                rt.set_eval_seed(config.audit_seed + index)
                # Dedicated environments keep every training environment untouched.
                audit_env = env_factory(str(paths[stem]))
                record, _ = episode_runner(
                    audit_env, agent, config, training=False, capture_trajectory=False
                )
                records.append(dict(record, map=stem))
                del audit_env
                print(
                    f"[ptrg audit task] map={stem} seed={config.audit_seed + index} "
                    f"success={record.get('success')} J={record.get('J')}",
                    flush=True,
                )
    finally:
        agent.policy.train(policy_mode)
        agent.policy_old.train(old_policy_mode)
    cost = float(rt.aggregate_cost(records))
    if not math.isfinite(cost):
        raise ValueError("Audit returned a nonfinite aggregate cost; checkpoint remains pending audit.")
    return records, cost


def run_training(
    config,
    train_dir,
    output_dir,
    resume=False,
    dry_run=False,
    *,
    env_factory=None,
    agent_factory=None,
    episode_runner=None,
):
    """Run task-boundary training; injectable factories permit small CPU tests.

    Factories accept ``env_factory(json_path)`` and ``agent_factory()``. The
    runner follows runtime.run_episode and owns the post-mission PPO update.
    A dry run performs only configuration, manifest, and checkpoint inspection.
    """
    config = rt.PTRGConfig.from_dict(config.to_dict())
    paths, metadata = discover_training_maps(train_dir)
    stems = sorted(paths)
    if len(set(config.audit_map_stems)) != len(config.audit_map_stems) or any(
        stem not in paths for stem in config.audit_map_stems
    ):
        raise ValueError("Audit maps must be distinct members of the training-map set.")
    output = Path(output_dir).expanduser().resolve()
    checkpoint_path = output / CHECKPOINT_NAME
    checkpoint = None
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing resume checkpoint: {checkpoint_path}")
        checkpoint = rt.load_torch(checkpoint_path)
        _validate_resume(checkpoint, config, metadata)
        if checkpoint["training_complete"] and not dry_run:
            raise ValueError("Training is already complete; refusing further training.")
    elif output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"New training requires an empty output directory: {output}")
    report = {
        "dry_run": bool(dry_run),
        "will_train": not dry_run,
        "protocol": rt.PROTOCOL, "required_coverage": rt.K,
        "model_type": rt.MODEL_TYPE,
        "scorer_type": SCORER_TYPE,
        "lgp_score_constant": 0.0,
        "ppo_source": PPO_SOURCE,
        "config": _plain(config.to_dict()),
        "train_map_stems": stems,
        "train_map_metadata": metadata,
        "output_dir": str(output),
        "resume": bool(resume),
        "phase": checkpoint["phase"] if checkpoint else "train",
        "completed_episodes": checkpoint["completed_episodes"] if checkpoint else 0,
        "completed_audits": checkpoint["completed_audits"] if checkpoint else 0,
        "regular_tasks": config.max_episodes,
        "audit_tasks": (config.max_episodes // config.audit_interval) * len(config.audit_map_stems),
    }
    if dry_run:
        print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
        return report

    env_factory = env_factory or (lambda path: rt.GpuUAVEnvironment(path, device=rt.DEVICE))
    agent_factory = agent_factory or rt.make_agent
    episode_runner = episode_runner or rt.run_episode
    rt.seed_all(config.seed)
    envs = {stem: env_factory(str(paths[stem])) for stem in stems}
    agent = agent_factory()
    curriculum_rng = np.random.RandomState(config.seed)
    if checkpoint is None:
        checkpoint = {
            key: report[key] for key in (
                "protocol", "required_coverage", "model_type", "scorer_type", "lgp_score_constant",
                "ppo_source", "config", "train_map_stems", "train_map_metadata",
            )
        }
        checkpoint.update({
            "phase": "train",
            "completed_episodes": 0,
            "completed_audits": 0,
            "training_complete": False,
            "formal_best_policy_state": None,
            "formal_best_cost": float("inf"),
            "formal_best_episode": None,
            "history": [],
            "audit_history": [],
        })
    else:
        _load_agent(agent, checkpoint["current_agent_state"])
        curriculum_rng.set_state(checkpoint["curriculum_rng_state"])
        rt.restore_rng(checkpoint["global_rng_state"])

    output.mkdir(parents=True, exist_ok=True)

    def commit():
        checkpoint["current_agent_state"] = _capture_agent(agent)
        checkpoint["global_rng_state"] = rt.capture_rng()
        checkpoint["curriculum_rng_state"] = curriculum_rng.get_state()
        # One atomic file commits current PPO, selected PPO, progress, and RNG.
        rt.atomic_checkpoint(checkpoint_path, checkpoint)

    if not resume:
        rt.atomic_json(output / "training_config.json", report)
        commit()
    print(
        f"[ptrg train] seed={config.seed} phase={checkpoint['phase']} "
        f"completed={checkpoint['completed_episodes']}/{config.max_episodes}",
        flush=True,
    )
    while checkpoint["phase"] != "complete":
        if checkpoint["phase"] == "audit":
            episode = checkpoint["completed_episodes"]
            records, cost = _audit_policy(
                agent, config, paths, env_factory, episode_runner
            )
            selected = cost < float(checkpoint["formal_best_cost"])
            if selected:
                checkpoint["formal_best_policy_state"] = rt.cpu_copy(agent.policy.state_dict())
                checkpoint["formal_best_cost"] = cost
                checkpoint["formal_best_episode"] = episode
            checkpoint["audit_history"].append({
                "episode": episode,
                "cost": cost,
                "selected": selected,
                "map_seeds": {
                    stem: config.audit_seed + index
                    for index, stem in enumerate(config.audit_map_stems)
                },
                "records": records,
            })
            checkpoint["completed_audits"] += 1
            checkpoint["training_complete"] = episode == config.max_episodes
            checkpoint["phase"] = "complete" if checkpoint["training_complete"] else "train"
            commit()
            print(
                f"[ptrg audit] episode={episode} cost={cost:.6g} "
                f"selected={selected} best_episode={checkpoint['formal_best_episode']}",
                flush=True,
            )
            continue

        episode_index = checkpoint["completed_episodes"]
        stem = _choose_training_map(episode_index, stems, metadata, curriculum_rng)
        started = time.perf_counter()
        record, _ = episode_runner(
            envs[stem], agent, config, training=True, capture_trajectory=False
        )
        episode = episode_index + 1
        checkpoint["history"].append({
            "episode": episode,
            "map": stem,
            "record": dict(record),
            "elapsed_seconds": time.perf_counter() - started,
            "resource_usage": rt.resource_usage(),
        })
        checkpoint["completed_episodes"] = episode
        checkpoint["phase"] = "audit" if episode % config.audit_interval == 0 else "train"
        commit()
        print(
            f"[ptrg train] episode={episode}/{config.max_episodes} map={stem} "
            f"success={record.get('success')} J={record.get('J')} "
            f"phase={checkpoint['phase']}",
            flush=True,
        )

    print(
        f"[ptrg complete] episodes={checkpoint['completed_episodes']} "
        f"audits={checkpoint['completed_audits']} "
        f"best_episode={checkpoint['formal_best_episode']} checkpoint={checkpoint_path}",
        flush=True,
    )
    return checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-dir", type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "train",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return run_training(
        rt.PTRGConfig(seed=args.seed), args.train_dir, args.output_dir,
        resume=args.resume, dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
