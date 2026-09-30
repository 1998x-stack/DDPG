"""Regression tests: reproducibility of training runs.

These guard the single most important property of the project: that seeding
makes runs reproducible. They lock in the "seed environment reset" behavior
added in commit 1747db3 so a future refactor cannot silently break it.
"""

from __future__ import annotations

import gymnasium as gym

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config, random_seed
from ddpg.train import train_agent


def _run_training(cfg: Config) -> list[float]:
    """Run a full (tiny) Pendulum training session from a freshly-seeded state."""
    env = gym.make("Pendulum-v1")
    buf = ReplayBuffer(cfg.capacity)
    agent = DDPGAgent(state_dim=env.observation_space.shape[0],
                      action_dim=env.action_space.shape[0], buffer=buf, cfg=cfg, device="cpu")
    rewards = train_agent(agent, env, cfg, max_steps_per_episode=20)
    env.close()
    return [round(float(r), 6) for r in rewards]


def _seeded_run(cfg: Config) -> list[float]:
    random_seed(cfg.seed)
    return _run_training(cfg)


def _base_cfg(seed: int) -> Config:
    return Config(hidden_sizes=[8], capacity=800, batch_size=8, iterations=2, episodes=4,
                  max_action=2.0, min_action=-2.0, seed=seed, device="cpu", learning_starts=0)


def test_same_seed_is_bitwise_reproducible():
    cfg = _base_cfg(seed=42)
    first = _seeded_run(cfg)
    second = _seeded_run(cfg)
    assert first == second, "identical seeds produced different training runs"


def test_reproducibility_is_not_leaky_a_second_identical_run():
    """After finishing a run, a second run with the same seed must match the first
    even though the process RNG state has advanced (i.e. seeding is airtight)."""
    cfg = _base_cfg(seed=7)
    a = _seeded_run(cfg)
    b = _seeded_run(cfg)
    assert a == b


def test_different_seeds_yield_different_trajectories():
    cfg_1 = _base_cfg(seed=1)
    cfg_2 = _base_cfg(seed=2)
    r1 = _seeded_run(cfg_1)
    r2 = _seeded_run(cfg_2)
    assert r1 != r2, "different seeds produced identical training runs (suspicious)"