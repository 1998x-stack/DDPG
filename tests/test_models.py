import torch

from ddpg.models import Actor, Critic


def test_actor_shapes():
    actor = Actor(state_dim=3, action_dim=2, hidden_sizes=[16, 16], max_action=1.0, min_action=-1.0)
    a = actor(torch.randn(5, 3))
    assert a.shape == (5, 2)
    assert a.min() >= -1.0 - 1e-6 and a.max() <= 1.0 + 1e-6


def test_actor_no_bounds():
    actor = Actor(state_dim=2, action_dim=1, hidden_sizes=[8], max_action=None, min_action=None)
    a = actor(torch.randn(3, 2))
    assert a.shape == (3, 1)


def test_critic_shapes():
    critic = Critic(state_dim=3, action_dim=2, hidden_sizes=[16])
    q = critic(torch.randn(5, 3), torch.randn(5, 2))
    assert q.shape == (5, 1)