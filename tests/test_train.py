import gymnasium as gym

from ddpg.agent import DDPGAgent
from ddpg.buffer import ReplayBuffer
from ddpg.config import Config
from ddpg.train import train_agent


def test_train_single_episode_headless():
    env = gym.make("Pendulum-v1")
    cfg = Config(hidden_sizes=[8], batch_size=16, capacity=100, iterations=1, episodes=1,
                 max_action=2.0, min_action=-2.0, seed=0)
    buf = ReplayBuffer(100)
    agent = DDPGAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.shape[0],
                      buffer=buf, cfg=cfg)
    rewards = train_agent(agent, env, cfg, max_steps_per_episode=40)
    env.close()
    assert len(rewards) == 1 and isinstance(rewards[0], float)