from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if SRC_PATH.exists():
    sys.path.insert(0, str(SRC_PATH))

from cartpole_reinforce.training import TrainingConfig, train_agent
from cartpole_reinforce.visualization import plot_training_curve


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a REINFORCE agent on CartPole.")
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducibility.")
    parser.add_argument("--reward-threshold", type=float, default=475.0, help="Stop if moving average exceeds this value.")
    parser.add_argument("--log-interval", type=int, default=50, help="Episode interval for logging progress.")
    parser.add_argument("--render", action="store_true", help="Render the environment during training (slower).")
    parser.add_argument("--save-stats", type=Path, help="Optional path to save training statistics as JSON.")
    parser.add_argument("--plot", action="store_true", help="Display a training curve plot at the end.")
    return parser.parse_args()


def _maybe_save_stats(path: Path, stats: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)


def _maybe_plot(stats: Dict[str, Any]) -> None:
    plot_training_curve(stats)


def main() -> None:
    args = _parse_arguments()
    config = TrainingConfig(
        episodes=args.episodes,
        seed=args.seed,
        reward_threshold=args.reward_threshold,
        log_interval=args.log_interval,
        render=args.render,
    )
    stats = train_agent(config)

    if args.save_stats:
        _maybe_save_stats(args.save_stats, stats)

    if args.plot:
        _maybe_plot(stats)


if __name__ == "__main__":
    main()
