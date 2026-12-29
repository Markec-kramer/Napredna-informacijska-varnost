"""Random search over PPO hyperparameters, scored on validation seeds only."""

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch

from src.evaluate import ModelAgent, evaluate
from src.train_ppo import load_config, train

VALIDATION_SEED = 500
SEARCH_SPACE = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "n_steps": [128, 256, 512],
    "batch_size": [64, 128, 256],
    "n_epochs": [5, 10],
    "gamma": [0.95, 0.99],
    "gae_lambda": [0.9, 0.95],
    "clip_range": [0.1, 0.2, 0.3],
    "ent_coef": [0.0, 0.003, 0.01],
}


def candidates(base, trials, seed):
    """Trial 0 is the current config. The rest are reproducible random draws."""
    rng = np.random.default_rng(seed)
    yield dict(base)
    for _ in range(trials - 1):
        yield {**base, **{name: rng.choice(values).item() for name, values in SEARCH_SPACE.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=10, help="Use the same number for DQN")
    parser.add_argument("--steps", type=int, help="Training steps per trial, default from the config")
    parser.add_argument("--episodes", type=int, default=20, help="Validation episodes per trial")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the search and for training")
    parser.add_argument("--output", type=Path, help="Default: results/<name>-tuning.csv")
    args = parser.parse_args(argv)
    if args.trials < 1 or args.episodes < 1:
        parser.error("--trials and --episodes must be positive")
    if VALIDATION_SEED + args.episodes >= 1000:
        parser.error("--episodes would reach the test seeds, which start at 1000")

    base = load_config(args.config)
    if args.steps:
        base["total_steps"] = args.steps
    output = args.output or Path("results") / f"{base['name']}-tuning.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    rows = []
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for trial, ppo in enumerate(candidates(base["ppo"], args.trials, args.seed)):
            config = {**copy.deepcopy(base), "ppo": ppo}
            model, seconds = train(config, args.seed)
            # Only the attacker seen in training, so that the unseen one stays a fair test.
            scores = evaluate(
                lambda env, seed: ModelAgent(model),
                "b_line", base["max_steps"], args.episodes, VALIDATION_SEED, warmup=0,
            )
            row = {
                "trial": trial,
                **ppo,
                "steps": model.num_timesteps,
                "training_seconds": round(seconds, 1),
                "validation_reward_mean": scores["reward_mean"],
                "validation_reward_std": scores["reward_std"],
                "validation_success_rate": scores["defense_success_rate"],
            }
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()  # keep finished trials if the search is interrupted
            rows.append(row)
            print(f"Trial {trial}: reward {scores['reward_mean']:.2f}, "
                  f"success {scores['defense_success_rate']:.0%}, {seconds:.0f} s", flush=True)

    best = max(rows, key=lambda row: row["validation_reward_mean"])
    print(f"\nBest is trial {best['trial']}. Copy into {args.config}:\nppo:")
    for name in base["ppo"]:
        print(f"  {name}: {best[name]}")


if __name__ == "__main__":
    main()
