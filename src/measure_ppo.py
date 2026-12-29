"""Measure saved PPO models with the shared evaluation, one CSV row per model and attacker."""

import argparse
import csv
from pathlib import Path

import torch
from stable_baselines3 import PPO

from src.evaluate import ModelAgent, evaluate
from src.train_ppo import parameter_counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+", help="Saved models, e.g. models/ppo-s-seed0.zip")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/ppo-measurements.csv"))
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.max_steps < 1 or args.seed < 0 or args.warmup < 0:
        parser.error("--episodes and --max-steps must be positive, --seed and --warmup non-negative")

    torch.set_num_threads(1)
    rows = []
    for path in args.models:
        model = PPO.load(path, device="cpu")
        counts = parameter_counts(model)
        for attacker in ("b_line", "meander"):
            row = {
                "agent": path.stem,
                **evaluate(lambda env, seed: ModelAgent(model), attacker,
                           args.max_steps, args.episodes, args.seed, args.warmup),
                **counts,
                # float32 weights only, without the Python and PyTorch runtime
                "weights_total_kib": counts["parameters_total"] * 4 / 1024,
                "weights_inference_kib": counts["parameters_inference"] * 4 / 1024,
            }
            rows.append(row)
            print(f"{path.stem} / {attacker}: reward {row['reward_mean']:.2f} "
                  f"(SD {row['reward_std']:.2f}), success {row['defense_success_rate']:.1%}, "
                  f"latency median {row['decision_latency_median_ms']:.4f} ms, "
                  f"p95 {row['decision_latency_p95_ms']:.4f} ms")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved to {args.output}")


if __name__ == "__main__":
    main()
