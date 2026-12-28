import pytest
from stable_baselines3.common.env_checker import check_env

from src.agents import RandomAgent, RuleAgent
from src.env import make_env


@pytest.mark.parametrize("attacker", ["b_line", "meander"])
def test_gymnasium(attacker):
    env = make_env(attacker, max_steps=3)
    check_env(env)
    for agent_type in (RandomAgent, RuleAgent):
        obs, _ = env.reset(seed=42)
        agent = agent_type(env, 42)
        for step in range(3):
            obs, _, _, truncated, info = env.step(agent.predict(obs))
            assert truncated == (step == 2)
            assert isinstance(info["impact"], bool)
    env.close()


def test_undefended_server():
    env = make_env()
    env.reset(seed=42)
    monitor = env.actions["Monitor", None]
    assert any(env.step(monitor)[4]["impact"] for _ in range(100))
    env.close()
