import numpy as np

from ddpg.agent import DDPGAgent, OrnsteinNoise
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config


def test_ou_noise_reset_and_shape():
    n = OrnsteinNoise(3)
    n.reset()
    v1 = n.noise()
    assert v1.shape == (3,)
    n.reset()
    assert not np.allclose(n.noise(), v1)  # stochastic


def test_select_action_shape_and_range():
    cfg = Config(hidden_sizes=[16], batch_size=4, capacity=100, iterations=1,
                 max_action=2.0, min_action=-2.0)
    buf = ReplayBuffer(100)
    agent = DDPGAgent(3, 1, buf, cfg, device="cpu")
    a = agent.select_action(np.zeros(3, dtype=np.float32))
    assert a.shape == (1,) and -2.0 <= a[0] <= 2.0


def test_step_iter_updates_and_returns_loss():
    cfg = Config(hidden_sizes=[8], batch_size=4, capacity=100, iterations=3)
    buf = ReplayBuffer(100)
    agent = DDPGAgent(3, 1, buf, cfg, device="cpu")
    s = np.random.randn(3).astype(np.float32)
    a = np.array([0.1], dtype=np.float32)
    for _ in range(8):
        s2 = np.random.randn(3).astype(np.float32)
        buf.push(s, a, 1.0, s2, False)
    loss = agent.step_iter()
    assert loss >= 0.0 and isinstance(loss, float)


def test_train_returns_zero_when_buffer_small():
    cfg = Config(hidden_sizes=[8], batch_size=16, iterations=1)
    buf = ReplayBuffer(50)
    agent = DDPGAgent(3, 1, buf, cfg, device="cpu")
    assert agent.step_iter() == 0.0