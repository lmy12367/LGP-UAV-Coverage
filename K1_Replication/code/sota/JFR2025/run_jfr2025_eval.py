"""Command-line entry point for JFR K1 with two-step local lookahead escape."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sota.JFR2025.evaluation import run_evaluation  # noqa: E402
from sota.JFR2025.jfr2025_baseline import ALGORITHM_VERSION, PlannerConfig  # noqa: E402


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate JFR with the two-step local lookahead adaptation, an explicit K and isolated outputs.")
    parser.add_argument("--required-coverage", "--k", dest="required_coverage", type=int, choices=(1,), required=True)
    parser.add_argument("--test-dir", type=Path, default=CODE_DIR.parent / "data" / "test")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-runs", type=_positive_int, default=3)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--max-steps", type=_positive_int, default=600)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--max-maps", type=_positive_int, default=None, help="Evaluate only the first N relative map paths, for a scoped check.")
    parser.add_argument("--resume", action="store_true", help="Resume only results with the same algorithm, K, configuration and map metadata.")
    parser.add_argument("--resume-existing", type=int, choices=(0, 1), default=None, help="Numeric alias for --resume.")
    parser.add_argument("--c1", type=float, default=1.0)
    parser.add_argument("--c2", type=float, default=0.5)
    parser.add_argument("--local-stall-guard", type=int, choices=(0, 1), default=1,
                        help="Master switch for one- and two-step local stall recovery (default: 1).")
    parser.add_argument("--two-step-escape", type=int, choices=(0, 1), default=1,
                        help="Enable two-step local lookahead when local stall recovery is enabled (default: 1).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)
    config = PlannerConfig(
        required_coverage=args.required_coverage,
        c1=args.c1, c2=args.c2,
        enable_local_stall_guard=bool(args.local_stall_guard),
        enable_two_step_escape=bool(args.two_step_escape),
    )
    last_seed = args.eval_seed + args.num_runs - 1
    output_root = CODE_DIR.parent / "results" / "JFR2025_two_step_escape_v5"
    if not config.enable_local_stall_guard:
        output_root = output_root / "guard_off"
    elif not config.enable_two_step_escape:
        output_root = output_root / "one_step_only"
    output_dir = args.output_dir or output_root / f"cover{args.required_coverage}_seed{args.eval_seed}_to{last_seed}"
    resume = bool(args.resume) if args.resume_existing is None else bool(args.resume_existing)
    print(f"[JFR2025] algorithm={ALGORITHM_VERSION} K={args.required_coverage} local_stall_guard={int(config.enable_local_stall_guard)} two_step_escape={int(config.enable_two_step_escape)} output={output_dir}", flush=True)
    run_evaluation(
        test_dir=args.test_dir, output_dir=output_dir, planner_config=config,
        num_runs=args.num_runs, eval_seed=args.eval_seed, max_steps=args.max_steps,
        device=args.device, resume=resume, max_maps=args.max_maps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
