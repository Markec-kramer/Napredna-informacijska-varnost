"""Train one PPO defender from a config file and save it for src.evaluate."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.logger import CSVOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

CYBORG = "cyborg"


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _make_training_env(env_name, max_steps):
    if env_name != CYBORG:
        return Monitor(gym.make(env_name))
    from src.env import make_env

    # The project trains only against B_lineAgent. RedMeanderAgent stays unseen until testing.
    return Monitor(make_env(attacker="b_line", max_steps=max_steps))


def training_seed(seed):
    """First environment seed of a run, far from validation (500+) and test (1000+) seeds."""
    return 10_000 * (seed + 1)


def parameter_counts(model):
    """All policy parameters, and those used to choose an action (without the critic)."""
    policy = model.policy
    total = sum(p.numel() for p in policy.parameters())
    actor = sum(
        p.numel()
        for module in (policy.mlp_extractor.policy_net, policy.action_net)
        for p in module.parameters()
    )
    return {"parameters_total": total, "parameters_inference": actor}


def train(config, seed, env_name=CYBORG, log_path=None):
    """Return the trained model and the training time in seconds."""
    # CybORG draws from Python's global random module, so parallel copies need own processes.
    vec_class = SubprocVecEnv if env_name == CYBORG and config["n_envs"] > 1 else DummyVecEnv
    make = partial(_make_training_env, env_name, config["max_steps"])
    env = vec_class([make] * config["n_envs"])
    try:
        if config["normalize_reward"]:
            env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=config["ppo"]["gamma"])
        model = PPO(
            "MlpPolicy",
            env,
            policy_kwargs={
                "net_arch": dict(pi=config["net_arch"], vf=config["net_arch"]),
                "activation_fn": torch.nn.ReLU,
            },
            seed=seed,
            device="cpu",
            **config["ppo"],
        )
        env.seed(training_seed(seed))  # replaces the seeds PPO set from `seed`
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            model.set_logger(Logger(None, [CSVOutputFormat(str(log_path))]))
        started = perf_counter()
        model.learn(config["total_steps"])
        return model, perf_counter() - started
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, help="Override total_steps from the config")
    parser.add_argument("--env", default=CYBORG, help="'cyborg' or a Gymnasium id, e.g. CartPole-v1")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch threads for training")
    parser.add_argument("--output", type=Path, help="Default: models/<name>-seed<seed>.zip")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.threads < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--seed must be non-negative, --steps and --threads positive")

    config = load_config(args.config)
    if args.steps:
        config["total_steps"] = args.steps
    suffix = "" if args.env == CYBORG else f"-{args.env}"
    output = args.output or Path("models") / f"{config['name']}{suffix}-seed{args.seed}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    model, seconds = train(config, args.seed, args.env, output.with_suffix(".csv"))
    model.save(output)
    PPO.load(output, device="cpu")  # fail now rather than during evaluation

    details = {
        "config": config,
        "env": args.env,
        "seed": args.seed,
        "steps_done": model.num_timesteps,
        "training_seconds": round(seconds, 1),
        **parameter_counts(model),
    }
    output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    recent = [episode["r"] for episode in model.ep_info_buffer]
    if recent:
        print(f"Mean training reward, last {len(recent)} episodes: {sum(recent) / len(recent):.2f}")
    print(f"Saved {output} after {model.num_timesteps} steps in {seconds:.0f} s")


if __name__ == "__main__":
    main()
