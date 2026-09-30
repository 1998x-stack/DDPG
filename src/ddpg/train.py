from __future__ import annotations

from typing import Any

import numpy as np
import torch
from loguru import logger

from ddpg.agent import DDPGAgent
from ddpg.config import Config


def noise_sigma_schedule(cfg: Config, episode: int) -> float:
    """Linearly anneal the exploration-noise std from ``cfg.noise_std`` to ``cfg.noise_std_final``.

    Episode 0 runs at full exploration; the final episode runs at the floor,
    letting the policy settle once training is mature.
    """
    t = episode / max(1, cfg.episodes - 1)
    return cfg.noise_std_final + (cfg.noise_std - cfg.noise_std_final) * (1.0 - t)


def train_agent(agent: DDPGAgent, env: Any, cfg: Config, max_steps_per_episode: int | None = None) -> list[float]:
    """Run `cfg.episodes` episodes in `env`; return per-episode total rewards.

    Before ``cfg.learning_starts`` env steps, actions are drawn uniformly at
    random from the action space (warmup) and no gradient updates are applied.
    """
    rewards: list[float] = []
    total_steps = 0
    # Seed the action space so warmup randomness is reproducible across runs
    # (env.reset(seed=...) does NOT seed action_space.sample()).
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(cfg.seed)
    for ep in range(cfg.episodes):
        agent.noise.sigma = noise_sigma_schedule(cfg, ep)
        try:
            obs, _ = env.reset(seed=cfg.seed)
        except TypeError:  # env type doesn't expose a seed kwarg
            obs, _ = env.reset()
        total = 0.0
        done = False
        steps = 0
        loss = 0.0
        while not done:
            if total_steps >= cfg.learning_starts:
                action = agent.select_action(obs)
            else:
                action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.buffer.push(obs, action, float(reward), next_obs, terminated or truncated)
            if total_steps >= cfg.learning_starts and len(agent.buffer) >= cfg.batch_size:
                loss = agent.step_iter()
            obs = next_obs
            total += float(reward)
            steps += 1
            total_steps += 1
            if terminated or truncated or (max_steps_per_episode and steps >= max_steps_per_episode):
                done = True
        agent.noise.reset()
        rewards.append(total)
        if ep % cfg.print_interval == 0:
            logger.info(f"Episode {ep}: reward={total:.2f} loss={loss:.4f}")
    return rewards


def evaluate_policy(agent: DDPGAgent, env: Any, episodes: int = 10, max_steps: int | None = None) -> float:
    """Return the mean return of the *deterministic* policy (no exploration noise).

    Uses the actor alone, so the reported number reflects true learned ability
    rather than returns polluted by exploration noise.
    """
    totals: list[float] = []
    with torch.no_grad():
        for _ in range(episodes):
            try:
                obs, _ = env.reset(seed=0)
            except TypeError:
                obs, _ = env.reset()
            total = 0.0
            for _ in range(max_steps if max_steps else 10_000):
                s = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(agent.device)
                act = agent.actor(s).cpu().numpy().flatten()
                obs, reward, terminated, truncated, _ = env.step(act)
                total += float(reward)
                if terminated or truncated:
                    break
            totals.append(total)
    return float(np.mean(totals))