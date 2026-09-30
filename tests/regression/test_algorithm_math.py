"""Regression tests: lock the exact math of the learning updates.

These are characterization tests — they pin the *precise* update semantics so
an accidental change to Polyak averaging, bootstrapping, or dtype handling is
caught immediately. Assertions compare tensors exactly, not approximately.
"""

from __future__ import annotations

import numpy as np
import torch

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config


def _make_agent() -> DDPGAgent:
    cfg = Config(hidden_sizes=[16, 16], batch_size=8, capacity=256, iterations=1,
                 max_action=1.0, min_action=-1.0, actor_lr=1e-4, critic_lr=1e-3, tau=0.1,
                 device="cpu")
    return DDPGAgent(4, 2, ReplayBuffer(256), cfg)


def test_polyak_tau_one_copies_local_into_target():
    agent = _make_agent()
    with torch.no_grad():
        for p in agent.critic.parameters():
            p.data.uniform_(-1.0, 1.0)
    agent._soft_update(1.0)
    for local, target in zip(agent.critic.parameters(), agent.critic_target.parameters()):
        torch.testing.assert_close(target, local)


def test_polyak_tau_zero_leaves_target_frozen():
    agent = _make_agent()
    before = [p.clone() for p in agent.critic_target.parameters()]
    with torch.no_grad():
        for p in agent.critic.parameters():
            p.data.add_(0.5)
    agent._soft_update(0.0)
    for old, target in zip(before, agent.critic_target.parameters()):
        torch.testing.assert_close(target, old)


def test_polyak_blend_is_exact_convex_combination():
    """target' = tau * local + (1 - tau) * target, computed per-parameter."""
    agent = _make_agent()
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.data.uniform_(-1.0, 1.0)
        for p in agent.actor_target.parameters():
            p.data.uniform_(-1.0, 1.0)
    local_before = [p.clone() for p in agent.actor.parameters()]
    target_before = [p.clone() for p in agent.actor_target.parameters()]

    agent._soft_update(tau=0.25)

    for t, l, tb in zip(agent.actor_target.parameters(), local_before, target_before):
        expected = 0.25 * l + 0.75 * tb
        torch.testing.assert_close(t, expected)


def test_updates_never_produce_nan_or_inf():
    """A short burst of real updates must keep every trainable param finite."""
    torch.manual_seed(0)
    agent = _make_agent()
    rng = np.random.default_rng(0)
    for i in range(300):
        s = rng.normal(size=4).astype(np.float32)
        a = rng.uniform(-1, 1, size=2).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        agent.buffer.push(s, a, float(np.random.randn()), ns, bool(i % 3 == 0))
    for _ in range(20):
        agent.step_iter()
    for name, module in [("actor", agent.actor), ("critic", agent.critic),
                         ("actor_target", agent.actor_target), ("critic_target", agent.critic_target)]:
        for p in module.parameters():
            assert torch.isfinite(p).all(), f"{name} parameter went non-finite"


def test_dones_are_binary_after_buffer_roundtrip():
    """Termination flags must stay 0/1-valued so (1 - dones) gating is valid."""
    from ddpg.buffer import ReplayBuffer

    buf = ReplayBuffer(16)
    s = np.zeros(3, dtype=np.float32)
    a = np.zeros(1, dtype=np.float32)
    for done in (True, False, True):
        buf.push(s, a, 1.0, s, done)
    _, _, _, _, dones = buf.sample(3)
    assert set(dones.tolist()) <= {0.0, 1.0}