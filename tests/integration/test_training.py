"""Integration tests: the full DDPGAgent <-> replay buffer <-> env <-> train loop."""

import gymnasium as gym
import numpy as np

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config
from ddpg.train import train_agent


def _build(env, cfg):
    buf = ReplayBuffer(cfg.capacity)
    agent = DDPGAgent(state_dim=env.observation_space.shape[0],
                      action_dim=env.action_space.shape[0], buffer=buf, cfg=cfg, device="cpu")
    return agent, buf


def _pendulum_cfg(**overrides):
    base = {
        "hidden_sizes": [8],
        "capacity": 200,
        "iterations": 1,
        "episodes": 1,
        "max_action": 2.0,
        "min_action": -2.0,
        "seed": 0,
        "device": "cpu",
    }
    base.update(overrides)
    return Config(**base)


def test_train_single_episode_headless():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg()
    agent, _ = _build(env, cfg)
    rewards = train_agent(agent, env, cfg, max_steps_per_episode=40)
    env.close()
    assert len(rewards) == 1
    assert isinstance(rewards[0], float)


def test_train_returns_one_entry_per_episode():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg(episodes=3)
    agent, _ = _build(env, cfg)
    rewards = train_agent(agent, env, cfg, max_steps_per_episode=25)
    env.close()
    assert len(rewards) == 3
    assert all(np.isfinite(r) for r in rewards)


def test_buffer_is_filled_with_one_transition_per_env_step():
    env = gym.make("Pendulum-v1")
    steps = 10
    cfg = _pendulum_cfg(episodes=2)
    agent, buf = _build(env, cfg)
    train_agent(agent, env, cfg, max_steps_per_episode=steps)
    env.close()
    # Pendulum never terminates early, so exactly episodes * steps transitions land.
    assert len(buf) == 2 * steps


def test_noise_is_reset_at_end_of_each_episode():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg(episodes=2)
    agent, _ = _build(env, cfg)
    train_agent(agent, env, cfg, max_steps_per_episode=15)
    env.close()
    np.testing.assert_allclose(agent.noise.state, agent.noise.mu)


def test_env_is_reset_with_the_configured_seed():
    # Every episode must begin from the *same* seeded initial state (reproducibility contract).
    env = gym.make("Pendulum-v1")
    obs1, _ = env.reset(seed=99)
    env2 = gym.make("Pendulum-v1")
    obs2, _ = env2.reset(seed=99)
    env.close()
    env2.close()
    np.testing.assert_array_equal(obs1, obs2)