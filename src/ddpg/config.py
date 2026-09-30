"""CleanRL-style configuration for the DDPG agent.

This module is deliberately side-effect free at import time: importing
``ddpg.config`` performs no file reads, no disk access, and no environment
initialization. All configuration is expressed as dataclass field defaults or
constructed explicitly via :meth:`Config.parse_args`.
"""

from __future__ import annotations

import argparse
import dataclasses
import random

import numpy as np
import torch

DEFAULT_HIDDEN_SIZES: list[int] = [64, 64]
"""Default hidden layer sizes shared by the dataclass and argparse."""


@dataclasses.dataclass
class Config:
    """Hyperparameters and settings for DDPG training.

    Attribute defaults describe a minimal continuous-control run on
    ``Pendulum-v1``. Fields that depend on the environment (``max_action`` and
    ``min_action``) are filled at runtime from the action space after the
    environment is created.
    """

    env_name: str = "Pendulum-v1"
    """Gymnasium environment identifier (e.g. ``Pendulum-v1``)."""
    hidden_sizes: list[int] = dataclasses.field(default_factory=lambda: list(DEFAULT_HIDDEN_SIZES))
    """Hidden layer sizes for the actor and critic networks."""
    capacity: int = 100000
    """Replay buffer capacity."""
    batch_size: int = 128
    """Minibatch size sampled from the replay buffer."""
    gamma: float = 0.99
    """Discount factor for future rewards."""
    actor_lr: float = 1e-4
    """Learning rate for the actor network."""
    critic_lr: float = 1e-3
    """Learning rate for the critic network."""
    tau: float = 1e-3
    """Soft-target update coefficient."""
    iterations: int = 100
    """Number of gradient steps per episode."""
    episodes: int = 200
    """Number of training episodes."""
    seed: int = 42
    """Random seed for reproducibility."""
    device: str = "cpu"
    """Device string (``cpu``, ``cuda``, ``mps``, ...)."""
    print_interval: int = 10
    """Frequency (in episodes) at which training progress is printed."""
    learning_starts: int = 1000
    """Number of env steps to collect random transitions (warmup) before learning."""
    policy_frequency: int = 2
    """Gradient steps between actor/target-network updates (delayed policy updates)."""
    policy_noise: float = 0.2
    """Std of Gaussian noise added to target actions (TD3 target-policy smoothing)."""
    noise_clip: float = 0.5
    """Clip bound for target-policy smoothing noise, as a fraction of the action range."""
    noise_std: float = 0.2
    """Initial exploration noise std for the OU process."""
    noise_std_final: float = 0.02
    """Exploration noise std at the end of training (annealed linearly)."""
    max_action: float | None = None
    """Maximum action magnitude; filled at runtime from the action space."""
    min_action: float | None = None
    """Minimum action magnitude; filled at runtime from the action space."""

    def suffix(self) -> str:
        """Build a short, unique identifier string for logs and figures.

        The suffix encodes the environment name prefix, the seed, and the batch
        size (plus ``g``/``tau`` when they deviate from the defaults), mirroring
        the grep-able naming convention used by DQN and CleanRL.
        """
        suf = self.env_name.split("/")[-1].split("-")[0]
        suf += f"_seed{self.seed}"
        suf += f"_bs{self.batch_size}"
        if self.gamma != 0.99:
            suf += f"_g{self.gamma}"
        if self.tau != 1e-3:
            suf += f"_tau{self.tau}"
        return suf

    @classmethod
    def parse_args(cls, argv: list[str] | None = None) -> Config:
        """Parse command-line arguments into a :class:`Config` instance.

        Accepts an optional ``argv`` list (defaulting to ``sys.argv[1:]``) and
        returns a new ``Config`` with any explicitly provided values overriding
        the dataclass defaults.
        """
        parser = argparse.ArgumentParser(description="DDPG Configuration")

        parser.add_argument("--env-name", type=str, default=cls.env_name, help="Gymnasium environment identifier")
        parser.add_argument("--hidden-sizes", nargs="+", type=int, default=DEFAULT_HIDDEN_SIZES, help="Hidden layer sizes")
        parser.add_argument("--capacity", type=int, default=cls.capacity, help="Replay buffer capacity")
        parser.add_argument("--batch-size", type=int, default=cls.batch_size, help="Batch size")
        parser.add_argument("--gamma", type=float, default=cls.gamma, help="Discount factor")
        parser.add_argument("--actor-lr", type=float, default=cls.actor_lr, help="Actor learning rate")
        parser.add_argument("--critic-lr", type=float, default=cls.critic_lr, help="Critic learning rate")
        parser.add_argument("--tau", type=float, default=cls.tau, help="Soft-target update coefficient")
        parser.add_argument("--iterations", type=int, default=cls.iterations, help="Gradient steps per episode")
        parser.add_argument("--episodes", type=int, default=cls.episodes, help="Number of episodes")
        parser.add_argument("--seed", type=int, default=cls.seed, help="Random seed")
        parser.add_argument("--device", type=str, default=cls.device, help="Torch device")
        parser.add_argument("--print-interval", type=int, default=cls.print_interval, help="Print progress every N episodes")
        parser.add_argument("--learning-starts", type=int, default=cls.learning_starts, help="Env steps of random warmup before learning")
        parser.add_argument("--policy-frequency", type=int, default=cls.policy_frequency, help="Gradient steps between actor/target updates")
        parser.add_argument("--policy-noise", type=float, default=cls.policy_noise, help="Target-policy smoothing noise std")
        parser.add_argument("--noise-clip", type=float, default=cls.noise_clip, help="Target-policy smoothing noise clip")
        parser.add_argument("--noise-std", type=float, default=cls.noise_std, help="Initial exploration noise std")
        parser.add_argument("--noise-std-final", type=float, default=cls.noise_std_final, help="Final (annealed) exploration noise std")

        args = parser.parse_args(argv)
        return cls(**vars(args))


def random_seed(seed: int) -> None:
    """Seed all relevant random-number generators for reproducibility.

    Args:
        seed: The integer seed applied to Python, NumPy, and PyTorch (including
            CUDA) RNGs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
