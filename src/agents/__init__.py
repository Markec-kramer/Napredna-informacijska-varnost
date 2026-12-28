"""Baseline defenders. Create after env.reset()."""
import numpy as np


class RandomAgent:
    def __init__(self, env, seed):
        self.rng = np.random.default_rng(seed)
        self.n = env.action_space.n

    def predict(self, obs):
        return int(self.rng.integers(self.n))


class RuleAgent:
    def __init__(self, env, seed=None):
        self.hosts = env.hosts
        self.actions = env.actions

    def predict(self, obs):
        rows = obs.reshape(-1, 4)
        for host, (_, _, unknown, access) in zip(self.hosts, rows):
            if access or unknown:
                return self.actions["Restore" if unknown else "Remove", host]
        for host, (activity, _, _, _) in zip(self.hosts, rows):
            if activity:
                return self.actions["Analyse", host]
        return self.actions["Monitor", None]
