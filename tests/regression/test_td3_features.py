"""Regression tests: TD3-style maturity features.

These lock in exact behavior of the algorithm upgrade:
  * twin critics taking the min-Q target (removes overestimation bias)
  * target policy smoothing (regularizes the Q function)
  * delayed policy updates (actor + targets updated every `policy_frequency`)
"""

from __future__ import annotations

import numpy as np
import torch

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config


def _cfg(**over):
    base = {
        "hidden_sizes": [8], "batch_size": 4, "capacity": 256, "iterations": 1,
        "max_action": 1.0, "min_action": -1.0, "gamma": 0.99, "tau": 0.05,
        "actor_lr": 1e-3, "critic_lr": 1e-3, "policy_frequency": 2,
        "policy_noise": 0.2, "noise_clip": 0.5, "learning_starts": 0,
        "seed": 0, "device": "cpu",
    }
    base.update(over)
    return Config(**base)


def _agent(cfg: Config) -> DDPGAgent:
    return DDPGAgent(3, 1, ReplayBuffer(cfg.capacity), cfg)


def _fill(agent: DDPGAgent, n: int = 64) -> None:
    rng = np.random.default_rng(0)
    for _ in range(n):
        s = rng.normal(size=3).astype(np.float32)
        a = rng.uniform(-1, 1, size=1).astype(np.float32)
        ns = rng.normal(size=3).astype(np.float32)
        agent.buffer.push(s, a, 0.5, ns, False)


def test_agent_has_two_independently_initialized_critics():
    agent = _agent(_cfg())
    assert agent.critic is not agent.critic2
    p1 = torch.cat([p.detach().flatten() for p in agent.critic.parameters()])
    p2 = torch.cat([p.detach().flatten() for p in agent.critic2.parameters()])
    assert not torch.equal(p1, p2), "two critics must not share initialization"


def test_target_uses_min_of_twin_critics():
    agent = _agent(_cfg(policy_noise=0.0, noise_clip=0.0))
    _fill(agent)
    _, _, rewards, next_states, dones = agent.buffer.sample(4)
    expected = rewards.unsqueeze(-1) + (1 - dones.unsqueeze(-1)) * agent.cfg.gamma * torch.min(
        agent.critic_target(next_states, agent.actor_target(next_states)),
        agent.critic2_target(next_states, agent.actor_target(next_states)),
    )
    computed = agent._td_target(next_states, rewards, dones)
    torch.testing.assert_close(computed, expected)


def test_target_smoothing_disabled_when_policy_noise_zero():
    agent = _agent(_cfg(policy_noise=0.0, noise_clip=0.0))
    next_states = torch.randn(5, 3)
    torch.testing.assert_close(agent._target_next_action(next_states), agent.actor_target(next_states))


def test_target_smoothing_adds_noise_and_stays_in_bounds():
    agent = _agent(_cfg(policy_noise=0.5, noise_clip=0.2))
    next_states = torch.randn(5, 3)
    smoothed = agent._target_next_action(next_states)
    raw = agent.actor_target(next_states)
    assert not torch.allclose(smoothed, raw), "smoothing must perturb the target action"
    assert float(smoothed.min()) >= -1.0 - 1e-6
    assert float(smoothed.max()) <= 1.0 + 1e-6


def test_delayed_update_skips_actor_and_targets_on_off_policy_step():
    agent = _agent(_cfg(policy_frequency=2, iterations=1))
    _fill(agent)
    actor_target_before = [p.clone() for p in agent.actor_target.parameters()]
    critic_target_before = [p.clone() for p in agent.critic_target.parameters()]
    agent.step_iter()  # policy counter -> 1; 1 % 2 != 0 -> actor/targets frozen
    for old, new in zip(actor_target_before, agent.actor_target.parameters()):
        torch.testing.assert_close(new, old)
    for old, new in zip(critic_target_before, agent.critic_target.parameters()):
        torch.testing.assert_close(new, old)


def test_policy_frequency_one_updates_actor_every_step():
    agent = _agent(_cfg(policy_frequency=1, iterations=1))
    _fill(agent)
    before = [p.clone() for p in agent.actor_target.parameters()]
    agent.step_iter()  # counter -> 1; 1 % 1 == 0 -> actor updated
    assert not all(torch.equal(t, old) for t, old in zip(agent.actor_target.parameters(), before))


def test_critic2_also_converges_on_constant_reward():
    agent = _agent(_cfg(hidden_sizes=[16], batch_size=16, iterations=20, tau=0.1))
    s = np.zeros(3, dtype=np.float32)
    a = np.array([0.5], dtype=np.float32)
    for _ in range(128):
        agent.buffer.push(s, a, 1.0, s, True)
    for _ in range(40):  # 800 gradient steps
        agent.step_iter()
    q2 = agent.critic2(torch.as_tensor(s).unsqueeze(0).float(),
                       torch.as_tensor(a).unsqueeze(0).float())
    assert abs(float(q2.item()) - 1.0) < 0.1