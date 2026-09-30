"""Integration tests: learning warmup (feature 4 of plan B).

Before ``learning_starts`` env steps the loop collects random transitions and
applies *no* gradient updates; only afterwards does training begin.
"""

from __future__ import annotations

import gymnasium as gym
import torch

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config
from ddpg.train import train_agent


def _pendulum_cfg(**over) -> Config:
    base = {
        "hidden_sizes": [8], "batch_size": 8, "capacity": 256, "iterations": 2,
        "max_action": 2.0, "min_action": -2.0, "seed": 0, "episodes": 2,
        "learning_starts": 1000, "policy_noise": 0.2, "noise_clip": 0.5,
        "device": "cpu",
    }
    base.update(over)
    return Config(**base)


def _build(env, cfg):
    buf = ReplayBuffer(cfg.capacity)
    return DDPGAgent(env.observation_space.shape[0], env.action_space.shape[0], buf, cfg), buf


def test_no_learning_until_learning_starts_is_reached():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg(learning_starts=1000)
    agent, _ = _build(env, cfg)
    before = [p.clone() for p in agent.critic.parameters()]
    # 2 episodes x 20 steps = 40 env steps << learning_starts=1000
    train_agent(agent, env, cfg, max_steps_per_episode=20)
    env.close()
    for old, new in zip(before, agent.critic.parameters()):
        torch.testing.assert_close(new, old, msg="critic must not change during warmup")


def test_learning_happens_when_learning_starts_is_zero():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg(learning_starts=0, episodes=2, batch_size=8)
    agent, _ = _build(env, cfg)
    before = [p.clone() for p in agent.critic.parameters()]
    train_agent(agent, env, cfg, max_steps_per_episode=30)
    env.close()
    changed = any(not torch.equal(new, old) for old, new in zip(before, agent.critic.parameters()))
    assert changed, "critic should update once learning_starts is 0"


def test_warmup_still_records_transitions_into_buffer():
    env = gym.make("Pendulum-v1")
    cfg = _pendulum_cfg(learning_starts=1000)
    agent, buf = _build(env, cfg)
    train_agent(agent, env, cfg, max_steps_per_episode=10)
    env.close()
    assert len(buf) == 2 * 10  # every step is stored even during warmup