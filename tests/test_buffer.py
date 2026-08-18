import numpy as np
import pytest
import torch

from ddpg.buffer import ReplayBuffer


def test_push_and_len():
    buf = ReplayBuffer(10)
    assert len(buf) == 0
    buf.push(np.zeros(3, dtype=np.float32), np.array([0.5], dtype=np.float32), 0.1,
             np.ones(3, dtype=np.float32), False)
    assert len(buf) == 1


def test_capacity_eviction():
    buf = ReplayBuffer(3)
    for i in range(5):
        buf.push(np.array([i, i, i], dtype=np.float32), np.array([0.1 * i], dtype=np.float32),
                 float(i), np.array([i + 1, i + 1, i + 1], dtype=np.float32), False)
    assert len(buf) == 3


def test_sample_shapes_and_dtypes():
    buf = ReplayBuffer(100)
    for i in range(10):
        buf.push(np.array([i, i + 1, i + 2], dtype=np.float32), np.array([0.25 * i], dtype=np.float32),
                 float(i), np.array([i + 1, i + 2, i + 3], dtype=np.float32), False)
    s, a, r, ns, d = buf.sample(4)
    assert s.shape == (4, 3) and s.dtype == torch.float32
    assert a.shape == (4, 1) and a.dtype == torch.float32
    assert r.shape == (4,) and r.dtype == torch.float32
    assert ns.shape == (4, 3)
    assert d.shape == (4,) and d.dtype == torch.float32


def test_sample_too_large_raises():
    buf = ReplayBuffer(2)
    buf.push(np.zeros(3), np.zeros(1), 0.0, np.zeros(3), False)
    with pytest.raises(ValueError):
        buf.sample(5)