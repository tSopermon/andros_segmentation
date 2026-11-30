"""Run one training job, or several self-training rounds with a refreshed Teacher.

Each run executes inside its own folder, so logs/, outputs/ and checkpoints/ never
overwrite another run. In round mode, the best Student of a round (by validation
mIoU, as saved by train.py) is the Teacher of the next round.

Examples:
    python scripts/run_self_training_rounds.py --base-config cfg.yaml --out runs/baseline
    python scripts/run_self_training_rounds.py --base-config student.yaml --out runs/refreshed \
        --teacher round1/UNetPlusPlus_best.pth --first-round 2 --last-round 3
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def run_one(config: dict, run_dir: Path, max_epochs=None):
    """Train and evaluate one model with `run_dir` as the working directory."""
    if (run_dir / "checkpoints").exists():
        raise SystemExit(f"{run_dir} already holds a run; choose a new folder.")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(config, CHECKPOINT_DIR=str(run_dir / "checkpoints"))
    if max_epochs is not None:
        config.update(MAX_EPOCHS=max_epochs, MIN_EPOCHS=1)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    # Environment variables override config keys, so drop any that would.
    env = {k: v for k, v in os.environ.items() if k not in config}
    env["MPLBACKEND"] = "Agg"
    for script in ("train.py", "evaluate.py"):
        with open(run_dir / f"{Path(script).stem}_console.log", "w") as console:
            subprocess.run([sys.executable, str(REPO / script), "--config", str(config_path)],
                           cwd=run_dir, env=env, check=True, stdin=subprocess.DEVNULL,
                           stdout=console, stderr=subprocess.STDOUT)
    print(f"finished {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Teacher of the first round (enables round mode)")
    parser.add_argument("--first-round", type=int, default=2)
    parser.add_argument("--last-round", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, help="shorten runs for a smoke test")
    args = parser.parse_args()

    base = yaml.safe_load(args.base_config.read_text())
    out = args.out.resolve()
    if args.teacher is None:
        run_one(base, out, args.max_epochs)
        return
    teacher = args.teacher.resolve()
    model_name = base["STANDARD_MODELS"][0]
    for round_idx in range(args.first_round, args.last_round + 1):
        if not teacher.is_file():
            raise SystemExit(f"Teacher checkpoint not found: {teacher}")
        run_dir = out / f"round{round_idx}"
        config = dict(base, SELF_TRAINING=True, TRANSFER_LEARNING=True, TEACHER_CHECKPOINT=str(teacher))
        run_one(config, run_dir, args.max_epochs)
        teacher = run_dir / "checkpoints" / f"{model_name}_best.pth"


if __name__ == "__main__":
    main()
