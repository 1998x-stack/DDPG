from __future__ import annotations

import random
from collections import deque
from typing import Any, Deque

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-capacity replay buffer of (state, action, reward, next_state, done) transitions."""

    def __init__(self, capacity: int) -> None:
        """Initialize the buffer with a fixed maximum capacity."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buffer: Deque[tuple[Any, Any, float, Any, bool]] = deque(maxlen=capacity)

    def push(self, state: Any, action: Any, reward: float, next_state: Any, done: bool) -> None:
        """Store a transition, converting inputs to float32 tensors."""
        s = np.asarray(state, dtype=np.float32)
        a = np.asarray(action, dtype=np.float32)
        ns = np.asarray(next_state, dtype=np.float32)
        self._buffer.append((s, a, float(reward), ns, bool(done)))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a random batch of `batch_size` transitions as stacked float32 tensors."""
        if batch_size > len(self._buffer):
            raise ValueError(f"Cannot sample {batch_size} from buffer of size {len(self._buffer)}")
        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.as_tensor(np.stack(states), dtype=torch.float32),
            torch.as_tensor(np.stack(actions), dtype=torch.float32),
            torch.as_tensor(np.asarray(rewards, dtype=np.float32)),
            torch.as_tensor(np.stack(next_states), dtype=torch.float32),
            torch.as_tensor(np.asarray(dones, dtype=np.float32)),
        )

    def __len__(self) -> int:
        """Return the number of transitions currently stored."""
        return len(self._buffer)
