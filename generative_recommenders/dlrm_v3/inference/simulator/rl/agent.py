"""
agent.py -- PPO ActorCritic agent for GR partition control.

Architecture: shared MLP backbone -> actor head (logits) + critic head (value).
All training hyperparameters are defined here and imported by train.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Shared-backbone actor-critic network.

    Parameters
    ----------
    obs_dim : int
        Dimensionality of the observation vector (default 8).
    act_dim : int
        Number of discrete actions (default 11).
    hidden : int
        Width of the first hidden layer (default 128).
    """

    def __init__(self, obs_dim: int = 8, act_dim: int = 11, hidden: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 64),      nn.ReLU(),
        )
        self.actor  = nn.Linear(64, act_dim)
        self.critic = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        h      = self.shared(x)
        logits = self.actor(h)
        value  = self.critic(h).squeeze(-1)
        return logits, value

    def get_action(self, obs: torch.Tensor):
        """Sample an action and return (action, log_prob, value)."""
        logits, value = self.forward(obs)
        dist          = Categorical(logits=logits)
        action        = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """Return log_probs, values, entropy for a batch."""
        logits, values = self.forward(obs)
        dist           = Categorical(logits=logits)
        log_probs      = dist.log_prob(actions)
        entropy        = dist.entropy()
        return log_probs, values, entropy


# ---------------------------------------------------------------------------
# PPO hyperparameters
# ---------------------------------------------------------------------------

LR           = 3e-4
GAMMA        = 0.99
GAE_LAMBDA   = 0.95
CLIP_EPS     = 0.2
ENTROPY_COEF = 0.01
VALUE_COEF   = 0.5
N_EPOCHS     = 4
BATCH_SIZE   = 32
N_EPISODES   = 10
MAX_GRAD_NORM = 0.5
