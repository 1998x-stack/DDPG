"""Regression tests: action/bound and dtype contracts of the agent.

These pin the guarantees the rest of the system relies on — actions always
land inside the environment's Box, PyTorch tensors keep float32, shapes stay
stable across calls.
"""

from __future__ import annotations

import numpy as np
import torch

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config


def _agent(state_dim=3, action_dim=1, low=-2.0, high=2.0, hidden=(16, 16)) -> DDPGAgent:
    cfg = Config(hidden_sizes=list(hidden), batch_size=4, capacity=64, iterations=1,
                 max_action=high, min_action=low, device="cpu")
    return DDPGAgent(state_dim, action_dim, ReplayBuffer(64), cfg)


def test_select_action_always_within_bounds_many_states():
    agent = _agent()
    for _ in range(300):
        state = np.random.randn(3).astype(np.float32)
        act = agent.select_action(state)
        assert -2.0 <= float(act[0]) <= 2.0


def test_select_action_bounds_used_for_asymmetric_box():
    agent = _agent(low=-1.0, high=3.0)
    acts = [float(agent.select_action(np.zeros(3, dtype=np.float32))[0]) for _ in range(200)]
    assert min(acts) >= -1.0 - 1e-6
    assert max(acts) <= 3.0 + 1e-6


def test_select_action_shape_stable():
    agent = _agent(action_dim=2)
    a = agent.select_action(np.zeros(3, dtype=np.float32))
    assert a.shape == (2,)


def test_select_action_is_float32():
    agent = _agent()
    a = agent.select_action(np.zeros(3, dtype=np.float32))
    assert a.dtype == np.float32


def test_actor_and_critic_emit_float32():
    agent = _agent()
    s = torch.zeros(1, 3)
    assert agent.actor(s).dtype == torch.float32
    assert agent.critic(s, torch.zeros(1, 1)).dtype == torch.float32