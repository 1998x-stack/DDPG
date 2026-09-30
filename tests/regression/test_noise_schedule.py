"""Regression tests: exploration-noise annealing schedule (feature 5 of plan B).

The OU noise sigma decays linearly from ``noise_std`` to ``noise_std_final``
across training episodes, so the policy can settle once the critic is accurate.
"""

from __future__ import annotations

import pytest

from ddpg.config import Config
from ddpg.train import noise_sigma_schedule


def test_schedule_starts_at_initial_and_ends_at_final():
    cfg = Config(noise_std=0.2, noise_std_final=0.02, episodes=10)
    assert noise_sigma_schedule(cfg, 0) == pytest.approx(0.2)
    assert noise_sigma_schedule(cfg, 9) == pytest.approx(0.02)


def test_schedule_is_monotonically_decreasing():
    cfg = Config(noise_std=0.3, noise_std_final=0.0, episodes=5)
    vals = [noise_sigma_schedule(cfg, e) for e in range(cfg.episodes)]
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))


def test_schedule_with_single_episode_avoids_division_by_zero():
    cfg = Config(noise_std=0.2, noise_std_final=0.05, episodes=1)
    assert noise_sigma_schedule(cfg, 0) == pytest.approx(0.2)


def test_schedule_midpoint_is_between_endpoints():
    cfg = Config(noise_std=0.2, noise_std_final=0.0, episodes=3)
    # episodes 0,1,2 -> t = 0, 0.5, 1
    assert noise_sigma_schedule(cfg, 1) == pytest.approx(0.1)