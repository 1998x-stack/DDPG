"""Unit tests for the Ornstein-Uhlenbeck exploration noise process."""

import numpy as np

from ddpg.agent import OrnsteinNoise


def test_initial_state_is_the_mean():
    n = OrnsteinNoise(size=4, mu=0.5)
    assert n.state.shape == (4,)
    np.testing.assert_allclose(n.state, 0.5)


def test_zero_theta_zero_sigma_is_stationary():
    # No mean reversion, no diffusion: the process must not move at all.
    n = OrnsteinNoise(size=2, mu=1.0, theta=0.0, sigma=0.0)
    n.reset()
    np.testing.assert_allclose(n.noise(), 1.0)
    np.testing.assert_allclose(n.noise(), 1.0)


def test_mean_reverting_process_stays_near_its_mean():
    # With strong mean reversion (theta=1) samples hover around mu=0.
    n = OrnsteinNoise(size=1, mu=0.0, theta=1.0, sigma=0.1)
    n.reset()
    samples = [float(n.noise()[0]) for _ in range(200)]
    assert abs(float(np.mean(samples))) < 0.1


def test_shapes_are_consistent():
    for size in (1, 5, 16):
        n = OrnsteinNoise(size)
        assert n.noise().shape == (size,)


def test_reset_returns_state_to_mean():
    n = OrnsteinNoise(size=3, sigma=0.3)
    n.reset()
    for _ in range(10):
        n.noise()
    n.reset()
    np.testing.assert_allclose(n.state, n.mu)