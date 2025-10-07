from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """Simple feed-forward policy network for discrete action spaces."""

    def __init__(self, state_dim: int, action_dim: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return action probabilities for the provided state."""
        logits = self.layers(state)
        return torch.softmax(logits, dim=-1)


@dataclass
class AgentHyperparameters:
    learning_rate: float = 1e-2
    gamma: float = 0.99
    hidden_size: int = 128
    max_gradient_norm: float | None = None


class REINFORCEAgent:
    """Implementation of the REINFORCE policy gradient algorithm."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hyperparameters: AgentHyperparameters | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        params = hyperparameters or AgentHyperparameters()
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        self.policy = PolicyNetwork(state_dim, action_dim, params.hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=params.learning_rate)
        self.gamma = params.gamma
        self.max_gradient_norm = params.max_gradient_norm

        self._reward_memory: List[float] = []
        self._log_prob_memory: List[torch.Tensor] = []

    def select_action(self, state: Sequence[float]) -> int:
        """Sample an action from the current policy given an environment state."""
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        action_probs = self.policy(state_tensor)
        distribution = Categorical(action_probs)
        action = distribution.sample()
        self._log_prob_memory.append(distribution.log_prob(action))
        return action.item()

    def store_reward(self, reward: float) -> None:
        self._reward_memory.append(reward)

    def _compute_discounted_returns(self) -> torch.Tensor:
        discounted_returns: List[float] = []
        cumulative = 0.0
        for reward in reversed(self._reward_memory):
            cumulative = reward + self.gamma * cumulative
            discounted_returns.insert(0, cumulative)

        returns = torch.tensor(discounted_returns, dtype=torch.float32, device=self.device)
        if returns.numel() > 1:
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-9)
        return returns

    def update_policy(self) -> float:
        """Update the policy network using collected trajectory data."""
        returns = self._compute_discounted_returns()
        losses = torch.stack([-log_prob * ret for log_prob, ret in zip(self._log_prob_memory, returns)])
        loss = losses.sum()

        self.optimizer.zero_grad()
        loss.backward()

        if self.max_gradient_norm is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_gradient_norm)

        self.optimizer.step()

        self._reward_memory.clear()
        self._log_prob_memory.clear()

        return loss.item()

