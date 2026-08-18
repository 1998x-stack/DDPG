from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class Actor(nn.Module):
    """Deterministic policy net mapping state -> continuous action, scaled to [min, max]."""

    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: Sequence[int],
                 max_action: float | None, min_action: float | None) -> None:
        """Build the network: hidden ReLU layers then a linear output of width action_dim."""
        super().__init__()
        self.max_action = max_action
        self.min_action = min_action
        layers = []
        prev = state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map a batch of states to actions, tanh-scaled to [min, max] when bounds are set."""
        out = self.net(state)
        if self.max_action is not None and self.min_action is not None:
            # tanh squashes to [-1, 1]; rescale to [min, max]
            half = (self.max_action - self.min_action) / 2
            mid = (self.max_action + self.min_action) / 2
            out = torch.tanh(out) * half + mid
        return out  # [N, action_dim]


class Critic(nn.Module):
    """Q-function mapping (state, action) -> scalar advantage estimate."""

    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: Sequence[int]) -> None:
        """Build a ReLU network operating on the concatenation of state and action."""
        super().__init__()
        layers = []
        prev = state_dim + action_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return a scalar Q estimate given the concatenated state and action."""
        return self.net(torch.cat([state, action], dim=1))
