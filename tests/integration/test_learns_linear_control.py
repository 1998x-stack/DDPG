"""Integration tests: verify the learning machinery actually improves over random.

Unlike shape/API tests, these assert that gradient descent moves the networks:
  * the critic converges to a known analytical Q value on a constant-reward task;
  * the full pipeline learns to drive a 1-D double-integrator-like state to zero.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config, random_seed
from ddpg.train import train_agent


def _agent(state_dim: int, action_dim: int, cfg: Config) -> DDPGAgent:
    return DDPGAgent(state_dim=state_dim, action_dim=action_dim,
                     buffer=ReplayBuffer(cfg.capacity), cfg=cfg, device="cpu")


def test_critic_converges_on_constant_done_reward():
    """With repeated done transitions of reward 1.0 the target is exactly 1.0,
    so the critic must converge Q(state, action) -> 1 regardless of bootstrapping."""
    cfg = Config(hidden_sizes=[16], capacity=512, batch_size=32, iterations=40, episodes=1,
                 max_action=1.0, min_action=-1.0, actor_lr=1e-3, critic_lr=1e-3, tau=1e-2,
                 seed=0, device="cpu")
    agent = _agent(2, 1, cfg)

    s = np.array([0.0, 0.0], dtype=np.float32)
    a = np.array([0.5], dtype=np.float32)
    for _ in range(256):  # the same terminal transition, many times
        agent.buffer.push(s, a, 1.0, s, True)

    for _ in range(25):
        agent.step_iter()

    q = agent.critic(torch.as_tensor(s).unsqueeze(0).float(),
                     torch.as_tensor(a).unsqueeze(0).float())
    assert float(q.item()) == pytest.approx(1.0, abs=0.05)


class LinearControlEnv:
    """Deterministic 1-D 'push the state toward zero' task.

    next_state = state + 0.1 * action,  action in [-1, 1]
    reward     = -(state^2) - 0.01 * (action^2)
    """

    observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def __init__(self, start_state: float = 5.0) -> None:
        self.start_state = start_state

    def reset(self, *, seed=None, options=None):
        self.state = np.array([self.start_state], dtype=np.float32)
        return self.state.copy(), {}

    def step(self, action):
        a = float(np.clip(action, -1.0, 1.0)[0])
        r = -(self.state[0] ** 2) - 0.01 * a**2
        self.state = self.state + 0.1 * a
        return self.state.copy(), float(r), False, False, {}


def _greedy_total_reward(agent: DDPGAgent, env, steps: int = 60) -> float:
    """Evaluate the deterministic policy (no exploration noise) over `steps`."""
    total = 0.0
    obs, _ = env.reset()
    for _ in range(steps):
        with torch.no_grad():
            s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
            act = agent.actor(s).cpu().numpy().flatten()
        obs, r, _, _, _ = env.step(act)
        total += float(r)
    return total


def test_agent_learns_to_regulate_state():
    """The end-to-end agent must learn a *better* greedy policy than its random
    initialization on a trivial quadratic-control task."""
    random_seed(1337)  # hermetic: independent of global RNG state / test order
    env = LinearControlEnv(start_state=5.0)
    cfg = Config(hidden_sizes=[16], capacity=2000, batch_size=64, iterations=5, episodes=1,
                 max_action=1.0, min_action=-1.0, actor_lr=1e-3, critic_lr=1e-3, tau=1e-2,
                 seed=0, device="cpu")
    agent = _agent(1, 1, cfg)

    random_rewards = _greedy_total_reward(agent, env, steps=40)

    rng = np.random.default_rng(0)
    for _ in range(20):  # episodes
        obs, _ = env.reset()
        for step in range(40):
            if step < 10:  # brief random warmup keeps early exploration diverse
                act = rng.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
            else:
                act = agent.select_action(obs)
            next_obs, r, term, trunc, _ = env.step(act)
            agent.buffer.push(obs, act, float(r), next_obs, bool(term or trunc))
            agent.step_iter()
            obs = next_obs
        agent.noise.reset()

    trained_rewards = _greedy_total_reward(agent, env, steps=40)

    # Untrained policy leaves the state parked near 5.0 (-25/step); a learned
    # policy parks it near 0. The gap must be large and unambiguous.
    assert trained_rewards > random_rewards + 100.0, (random_rewards, trained_rewards)


def test_seed_fix_train_smoke_regression_guard():
    """A quick duplicate of the README smoke run shape (3 episodes) that must not crash."""
    import gymnasium as gym

    env = gym.make("Pendulum-v1")
    cfg = Config(hidden_sizes=[8], capacity=512, batch_size=32, iterations=2, episodes=3,
                 max_action=2.0, min_action=-2.0, seed=42, device="cpu")
    agent = _agent(env.observation_space.shape[0], env.action_space.shape[0], cfg)
    rewards = train_agent(agent, env, cfg, max_steps_per_episode=50)
    env.close()
    assert len(rewards) == 3