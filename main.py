from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
from loguru import logger

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config, random_seed
from ddpg.train import evaluate_policy, train_agent
from ddpg.visualizer import plot_rewards


def main() -> None:
    """Parse config, build env/agent, train, and save reward+figure artifacts."""
    cfg = Config.parse_args()
    random_seed(cfg.seed)
    Path("logs").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    logger.add(f"logs/{cfg.suffix()}.log", rotation="10 MB", retention="7 days")

    env = gym.make(cfg.env_name)
    obs_dim = env.observation_space.shape[0]
    action_space = env.action_space
    assert isinstance(action_space, gym.spaces.Box), "Only continuous action spaces are supported"
    act_dim = action_space.shape[0]
    cfg.max_action = float(action_space.high[0])
    cfg.min_action = float(action_space.low[0])

    buffer = ReplayBuffer(cfg.capacity)
    agent = DDPGAgent(state_dim=obs_dim, action_dim=act_dim, buffer=buffer, cfg=cfg, device=cfg.device)

    rewards = train_agent(agent, env, cfg)
    eval_mean = evaluate_policy(agent, env, episodes=10)
    logger.info(f"Final deterministic evaluation (no exploration noise) over 10 episodes: {eval_mean:.2f}")
    env.close()

    tag = cfg.suffix()
    with open(f"data/{tag}_rewards.json", "w") as f:
        json.dump({cfg.env_name: rewards}, f, indent=4)
    plot_rewards(rewards, out_path=f"figures/{tag}.png", smooth=1)
    logger.info(f"Saved results to data/{tag}_rewards.json and figures/{tag}.png")


if __name__ == "__main__":
    main()