from __future__ import annotations

from typing import Any

from loguru import logger

from ddpg.agent import DDPGAgent
from ddpg.config import Config


def train_agent(agent: DDPGAgent, env: Any, cfg: Config, max_steps_per_episode: int | None = None) -> list[float]:
    """Run `cfg.episodes` episodes in `env`; return per-episode total rewards."""
    rewards: list[float] = []
    for ep in range(cfg.episodes):
        try:
            obs, _ = env.reset(seed=cfg.seed)
        except TypeError:  # env type doesn't expose a seed kwarg
            obs, _ = env.reset()
        total = 0.0
        done = False
        steps = 0
        loss = 0.0
        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.buffer.push(obs, action, float(reward), next_obs, terminated or truncated)
            loss = agent.step_iter()
            obs = next_obs
            total += float(reward)
            steps += 1
            if terminated or truncated or (max_steps_per_episode and steps >= max_steps_per_episode):
                done = True
        agent.noise.reset()
        rewards.append(total)
        if ep % cfg.print_interval == 0:
            logger.info(f"Episode {ep}: reward={total:.2f} loss={loss:.4f}")
    return rewards