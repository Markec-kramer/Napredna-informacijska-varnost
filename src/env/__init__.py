"""Gymnasium interface for the Blue defender in CAGE Challenge 2."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import CybORG
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from CybORG.Shared.Actions.AbstractActions.Impact import Impact
from CybORG.Shared.Enums import TrinaryEnum

SCENARIO = Path(CybORG.__file__).parent / "Shared/Scenarios/Scenario2.yaml"
ATTACKERS = {"b_line": B_lineAgent, "meander": RedMeanderAgent}


class BlueEnv(gym.Env):
    def __init__(self, attacker="b_line", max_steps=100):
        if attacker not in ATTACKERS or max_steps < 1:
            raise ValueError("Invalid attacker or episode length")
        self.max_steps = max_steps
        self.sim = CybORG.CybORG(str(SCENARIO), "sim", agents={"Red": ATTACKERS[attacker]})
        self.blue = ChallengeWrapper(agent_name="Blue", env=self.sim)
        self.action_space = gym.spaces.Discrete(int(self.blue.action_space.n))
        self.observation_space = gym.spaces.Box(
            0, 1, shape=self.blue.observation_space.shape, dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.set_seed(int(seed))
        self.steps = 0
        obs = self.blue.reset()
        # BlueTableWrapper encodes rows in insertion order, before display sorting.
        self.hosts = tuple(self.blue.env.env.env.info)
        self.actions = {
            (type(a).__name__, getattr(a, "hostname", None)): i
            for i, a in enumerate(self.blue.env.env.possible_actions)
        }
        return obs.astype(np.float32), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid Blue action: {action}")
        obs, reward, done, _ = self.blue.step(int(action))
        self.steps += 1
        red = self.sim.get_last_action("Red")
        impact = (
            isinstance(red, Impact)
            and red.hostname == "Op_Server0"
            and self.sim.get_observation("Red")["success"] == TrinaryEnum.TRUE
        )
        return (obs.astype(np.float32), float(reward), bool(done),
                self.steps >= self.max_steps, {"impact": impact})


def make_env(attacker="b_line", max_steps=100):
    return BlueEnv(attacker, max_steps)

