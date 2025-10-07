from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import gym
import numpy as np
import torch

from .agent import AgentHyperparameters, REINFORCEAgent


@dataclass
class TrainingConfig:
    """Configuration for training a REINFORCE agent."""

    env_id: str = "CartPole-v1"
    episodes: int = 500
    seed: int | None = 42
    log_interval: int = 50
    reward_threshold: float | None = 475.0
    render: bool = False
    agent_hyperparameters: AgentHyperparameters = field(default_factory=AgentHyperparameters)


def _set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_agent(
    config: TrainingConfig,
    progress_callback: Callable[[int, float, float], None] | None = None,
) -> Dict[str, List[float]]:
    """Train a REINFORCE agent and return training statistics."""
    env = gym.make(config.env_id)

    if config.seed is not None:
        _set_global_seeds(config.seed)
        env.action_space.seed(config.seed)

    agent = REINFORCEAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hyperparameters=config.agent_hyperparameters,
    )

    episode_returns: List[float] = []
    episode_losses: List[float] = []
    moving_averages: List[float] = []

    for episode in range(1, config.episodes + 1):
        if episode == 1:
            state, _ = env.reset(seed=config.seed)
        else:
            state, _ = env.reset()

        done = False
        episode_return = 0.0

        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)

            agent.store_reward(reward)
            episode_return += reward

            if config.render:
                env.render()

            done = terminated or truncated
            if not done:
                state = next_state

        loss = agent.update_policy()
        episode_losses.append(loss)
        episode_returns.append(episode_return)

        window = episode_returns[-100:]
        moving_average = float(np.mean(window))
        moving_averages.append(moving_average)

        if progress_callback is not None:
            progress_callback(episode, episode_return, moving_average)
        elif config.log_interval and episode % config.log_interval == 0:
            print(
                f"Episode {episode:4d} | "
                f"Return: {episode_return:6.1f} | "
                f"Moving Average (100): {moving_average:6.1f}"
            )

        if config.reward_threshold and moving_average >= config.reward_threshold:
            break

    env.close()

    return {
        "returns": episode_returns,
        "losses": episode_losses,
        "moving_average": moving_averages,
    }
