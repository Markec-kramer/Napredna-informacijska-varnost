import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from stable_baselines3 import PPO

from src import measure_ppo, train_ppo, tune_ppo
from src.evaluate import main as evaluate_main

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def tiny_config(tmp_path):
    config = train_ppo.load_config(CONFIGS / "ppo-s.yaml")
    config.update(total_steps=32, max_steps=5, n_envs=2)
    config["ppo"].update(n_steps=16, batch_size=16, n_epochs=1)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_configs_differ_only_in_size():
    small, large = (train_ppo.load_config(CONFIGS / f"ppo-{size}.yaml") for size in "sl")
    assert (small.pop("name"), large.pop("name")) == ("ppo-s", "ppo-l")
    assert (small.pop("net_arch"), large.pop("net_arch")) == ([64, 64], [256, 256])
    # Hyperparameters may diverge after tuning, the training budget may not.
    assert set(small.pop("ppo")) == set(large.pop("ppo"))
    assert small == large


def test_train_save_and_evaluate(tiny_config, tmp_path):
    model_path = tmp_path / "ppo-s.zip"
    train_ppo.main(["--config", str(tiny_config), "--output", str(model_path)])

    details = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert details["steps_done"] == 32
    # 52 inputs, two layers of 64, 145 actions. The critic ends in one value.
    actor = (52 * 64 + 64) + (64 * 64 + 64) + (64 * 145 + 145)
    critic = (52 * 64 + 64) + (64 * 64 + 64) + (64 + 1)
    assert details["parameters_inference"] == actor
    assert details["parameters_total"] == actor + critic
    assert read_csv(model_path.with_suffix(".csv"))

    common = ["--episodes", "1", "--max-steps", "3"]
    shared, own = tmp_path / "shared.csv", tmp_path / "own.csv"
    evaluate_main([*common, "--ppo", str(model_path), "--output", str(shared)])
    measure_ppo.main([*common, str(model_path), "--output", str(own)])
    shared_ppo = [row for row in read_csv(shared) if row["agent"] == "PPO-S"]
    assert [row["reward_mean"] for row in shared_ppo] == [row["reward_mean"] for row in read_csv(own)]


def test_training_is_reproducible(tiny_config, tmp_path):
    paths = [tmp_path / name for name in ("a.zip", "b.zip", "c.zip")]
    for path, seed in zip(paths, ("3", "3", "4")):
        train_ppo.main(["--config", str(tiny_config), "--seed", seed, "--output", str(path)])
    a, b, c = (PPO.load(path, device="cpu").policy.action_net.weight.detach().numpy() for path in paths)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_cartpole_learns(tmp_path):
    model_path = tmp_path / "cartpole.zip"
    train_ppo.main(["--config", str(CONFIGS / "ppo-s.yaml"), "--env", "CartPole-v1",
                    "--steps", "20000", "--output", str(model_path)])
    curve = [float(row["rollout/ep_rew_mean"]) for row in read_csv(model_path.with_suffix(".csv"))]
    assert curve[-1] > 2 * curve[0]


def test_tuning_csv(tiny_config, tmp_path):
    output = tmp_path / "tuning.csv"
    tune_ppo.main(["--config", str(tiny_config), "--trials", "2", "--steps", "32",
                   "--episodes", "1", "--output", str(output)])
    rows = read_csv(output)
    assert [row["trial"] for row in rows] == ["0", "1"]
    assert float(rows[0]["learning_rate"]) == 0.0003


def test_tuning_continues_and_rejects_other_settings(tiny_config, tmp_path):
    output = tmp_path / "tuning.csv"
    common = ["--config", str(tiny_config), "--steps", "32", "--output", str(output)]
    tune_ppo.main([*common, "--episodes", "1", "--trials", "1"])
    first = read_csv(output)
    tune_ppo.main([*common, "--episodes", "1", "--trials", "2"])
    rows = read_csv(output)
    assert [row["trial"] for row in rows] == ["0", "1"]
    assert rows[0] == first[0]  # kept, not run again
    assert {row["gamma"] for row in rows} == {"0.99"}  # shared with DQN, not searched

    with pytest.raises(SystemExit, match="other settings"):
        tune_ppo.main([*common, "--episodes", "2", "--trials", "2"])
    assert read_csv(output) == rows
