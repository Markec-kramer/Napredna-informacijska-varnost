"""Compare defenders using identical simulation configurations and episode seeds."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def evaluate(agent_factory, attacker, max_steps, episodes, seed, warmup):
    from src.env import make_env

    env = make_env(attacker=attacker, max_steps=max_steps)
    rewards, successes, latencies = [], [], []
    try:
        if warmup:
            warmup_seed = seed + episodes
            observation, _ = env.reset(seed=warmup_seed)
            agent = agent_factory(env, warmup_seed)
            for _ in range(warmup):
                agent.predict(observation)

        for episode_seed in range(seed, seed + episodes):
            observation, _ = env.reset(seed=episode_seed)
            agent = agent_factory(env, episode_seed)
            reward_total = 0.0
            impacted = False
            for _ in range(max_steps):
                started = perf_counter_ns()
                action = agent.predict(observation)
                latencies.append((perf_counter_ns() - started) / 1_000_000)

                observation, reward, terminated, truncated, info = env.step(action)
                reward_total += float(reward)
                impacted |= bool(info["impact"])
                if terminated or truncated:
                    break

            rewards.append(reward_total)
            successes.append(not impacted)
    finally:
        env.close()

    return {
        "attacker": attacker,
        "episodes": episodes,
        "first_seed": seed,
        "max_steps": max_steps,
        "warmup_calls": warmup,
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "defense_success_rate": float(np.mean(successes)),
        "decision_latency_median_ms": float(np.median(latencies)),
        "decision_latency_p95_ms": float(np.percentile(latencies, 95)),
        "decisions": len(latencies),
    }


class ModelAgent:
    def __init__(self, model):
        self.model = model

    def predict(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action.item())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--attacker", choices=("both", "b_line", "meander"), default="both")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation.csv"))
    parser.add_argument("--dqn", type=Path, help="Optional saved SB3 DQN model")
    parser.add_argument("--ppo", type=Path, help="Optional saved SB3 PPO model")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes and --max-steps must be positive")
    if args.seed < 0 or args.warmup < 0:
        parser.error("--seed and --warmup must be non-negative")

    from src.agents import RandomAgent, RuleAgent

    agents = {"random": RandomAgent, "rule": RuleAgent}
    if args.dqn or args.ppo:
        import torch
        from stable_baselines3 import DQN, PPO

        torch.set_num_threads(1)
        if args.dqn:
            dqn = DQN.load(args.dqn, device="cpu")
            agents["DQN-S"] = lambda env, seed: ModelAgent(dqn)
        if args.ppo:
            ppo = PPO.load(args.ppo, device="cpu")
            agents["PPO-S"] = lambda env, seed: ModelAgent(ppo)

    attackers = ("b_line", "meander") if args.attacker == "both" else (args.attacker,)
    rows = []
    for attacker in attackers:
        for name, factory in agents.items():
            row = {
                "agent": name,
                **evaluate(factory, attacker, args.max_steps, args.episodes, args.seed, args.warmup),
            }
            rows.append(row)
            print(
                f"{name} / {attacker}: reward {row['reward_mean']:.2f} "
                f"(SD {row['reward_std']:.2f}), "
                f"success {row['defense_success_rate']:.1%}, "
                f"latency median {row['decision_latency_median_ms']:.4f} ms, "
                f"p95 {row['decision_latency_p95_ms']:.4f} ms"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved to {args.output}")


if __name__ == "__main__":
    main()
