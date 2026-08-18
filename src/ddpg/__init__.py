"""DDPG: Deep Deterministic Policy Gradient — productized package."""

from ddpg.buffer import ReplayBuffer
from ddpg.models import Actor, Critic

__all__ = ["ReplayBuffer", "Actor", "Critic"]