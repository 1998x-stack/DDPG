from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as Fn

from ddpg.buffer import ReplayBuffer
from ddpg.config import Config
from ddpg.models import Actor, Critic


class OrnsteinNoise:
    """Ornstein-Uhlenbeck process generating temporally-correlated exploration noise."""

    def __init__(self, size: int, mu: float = 0.0, theta: float = 0.15, sigma: float = 0.2) -> None:
        """Initialize the OU process parameters and reset the state to the mean."""
        self.size = size
        self.mu = (mu * np.ones(size)).astype(np.float32)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self) -> None:
        """Reset the noise state to the mean."""
        self.state = np.copy(self.mu)

    def noise(self) -> np.ndarray:
        """Return the next noise sample (kept float32 to match env actions)."""
        x = self.state
        dx = (self.theta * (self.mu - x) + self.sigma * np.random.randn(self.size)).astype(np.float32)
        self.state = x + dx
        return self.state


class DDPGAgent:
    """Deep Deterministic Policy Gradient agent with actor/critic target networks."""

    def __init__(self, state_dim: int, action_dim: int, buffer: ReplayBuffer, cfg: Config, device: str = "cpu") -> None:
        """Build actor/critic nets (+ twin critic), target clones, optimizers, and OU-noise.

        Implements the TD3-style maturity upgrades over plain DDPG: a second
        critic whose min-Q target removes overestimation bias, target-policy
        smoothing, and delayed policy updates.
        """
        self.device = device
        self.cfg = cfg
        self.actor = Actor(state_dim, action_dim, cfg.hidden_sizes, cfg.max_action, cfg.min_action).to(device)
        self.critic = Critic(state_dim, action_dim, cfg.hidden_sizes).to(device)
        self.critic2 = Critic(state_dim, action_dim, cfg.hidden_sizes).to(device)
        self.actor_target = Actor(state_dim, action_dim, cfg.hidden_sizes, cfg.max_action, cfg.min_action).to(device)
        self.critic_target = Critic(state_dim, action_dim, cfg.hidden_sizes).to(device)
        self.critic2_target = Critic(state_dim, action_dim, cfg.hidden_sizes).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.critic_optim2 = torch.optim.Adam(self.critic2.parameters(), lr=cfg.critic_lr)
        self.buffer = buffer
        self.noise = OrnsteinNoise(action_dim, sigma=cfg.noise_std)
        if cfg.max_action is not None and cfg.min_action is not None:
            self.bounds = (cfg.min_action, cfg.max_action)  # scalars or arrays
        else:
            self.bounds = None
        self._step = 0  # persistent gradient-step counter for delayed policy updates

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Return a clipped, noise-perturbed continuous action for `state`."""
        s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            act = self.actor(s).cpu().numpy().flatten()
        act = act + self.noise.noise()
        if self.bounds is not None:
            act = np.clip(act, self.bounds[0], self.bounds[1])
        return act

    def _sample(self) -> tuple:
        """Draw a random minibatch of transitions from the replay buffer."""
        return self.buffer.sample(self.cfg.batch_size)

    def _target_next_action(self, next_states: torch.Tensor) -> torch.Tensor:
        """Deterministic target action with TD3 target-policy smoothing applied.

        Adds clipped Gaussian noise (scaled by half the action range) to the
        target actor's output, then clamps into the action bounds. With
        ``policy_noise=0`` this reduces to the plain actor target.
        """
        with torch.no_grad():
            actions = self.actor_target(next_states)
            if self.cfg.policy_noise > 0:
                if self.bounds is not None:
                    lo, hi = float(self.bounds[0]), float(self.bounds[1])
                    scale = (hi - lo) / 2.0
                else:
                    lo, hi, scale = -1.0, 1.0, 1.0
                noise = (torch.randn_like(actions) * self.cfg.policy_noise).clamp(-self.cfg.noise_clip, self.cfg.noise_clip)
                actions = (actions + scale * noise).clamp(lo, hi)
            return actions

    def _td_target(self, next_states: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Bellman target using the min of the two critic targets (twin-critic, TD3).

        ``rewards``/``dones`` are ``(batch,)`` tensors and are expanded to
        ``(batch, 1)`` internally.
        """
        with torch.no_grad():
            next_actions = self._target_next_action(next_states)
            q1 = self.critic_target(next_states, next_actions)
            q2 = self.critic2_target(next_states, next_actions)
            target = torch.min(q1, q2)
            rewards = rewards.unsqueeze(-1)
            dones = dones.unsqueeze(-1)
            return rewards + (1 - dones) * self.cfg.gamma * target

    def step_iter(self) -> float:
        """Run `cfg.iterations` actor-critic updates and return the last critic loss (0.0 if small buffer).

        Each iteration trains the twin critics against the min-Q target, then
        updates the actor and both target networks every `cfg.policy_frequency`
        iterations (delayed policy updates).
        """
        if len(self.buffer) < self.cfg.batch_size:
            return 0.0
        n_loss_val = 0.0
        for _ in range(self.cfg.iterations):
            states, actions, rewards, next_states, dones = self._sample()
            states = states.to(self.device); actions = actions.to(self.device)
            rewards = rewards.to(self.device)
            next_states = next_states.to(self.device)
            dones = dones.to(self.device)

            target_q = self._td_target(next_states, rewards, dones)

            current_q1 = self.critic(states, actions)
            critic_loss1 = Fn.mse_loss(current_q1, target_q)
            self.critic_optim.zero_grad()
            critic_loss1.backward()
            self.critic_optim.step()

            current_q2 = self.critic2(states, actions)
            critic_loss2 = Fn.mse_loss(current_q2, target_q)
            self.critic_optim2.zero_grad()
            critic_loss2.backward()
            self.critic_optim2.step()

            self._step += 1
            if self._step % self.cfg.policy_frequency == 0:
                actor_loss = -self.critic(states, self.actor(states)).mean()
                self.actor_optim.zero_grad()
                actor_loss.backward()
                self.actor_optim.step()
                self._soft_update(self.cfg.tau)
            n_loss_val = float(critic_loss1.item())
        return n_loss_val

    def _soft_update(self, tau: float) -> None:
        """Polyak-averaged target-network update for actor and both critics."""
        for src, dst in ((self.actor, self.actor_target),
                         (self.critic, self.critic_target),
                         (self.critic2, self.critic2_target)):
            for p, tp in zip(src.parameters(), dst.parameters()):
                tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
