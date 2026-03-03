"""
train.py -- PPO training loop for the GR partition agent.

Trains one ActorCritic model per (dataset, scenario) pair.
Logs per-episode metrics to rl/logs/{dataset}_{scenario}_train.csv.
Saves best checkpoint to rl/checkpoints/{dataset}_{scenario}_best.pt.
"""

from __future__ import annotations

import csv
import os
import pathlib
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys, pathlib
_SIM_DIR = pathlib.Path(__file__).parent.parent
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

from .agent import (
    ActorCritic,
    BATCH_SIZE,
    CLIP_EPS,
    ENTROPY_COEF,
    GAMMA,
    GAE_LAMBDA,
    LR,
    MAX_GRAD_NORM,
    N_EPOCHS,
    N_EPISODES,
    VALUE_COEF,
)
from .env import GRPartitionEnv

SIMULATOR_DIR  = pathlib.Path(__file__).parent.parent
CHECKPOINTS_DIR = SIMULATOR_DIR / "rl" / "checkpoints"
LOGS_DIR        = SIMULATOR_DIR / "rl" / "logs"


# ---------------------------------------------------------------------------
# GAE computation
# ---------------------------------------------------------------------------

def compute_gae(
    rollout: list,
    gamma: float = GAMMA,
    lam: float   = GAE_LAMBDA,
) -> torch.Tensor:
    """
    Compute Generalised Advantage Estimates from a completed rollout.

    rollout : list of (obs, action, log_prob, reward, value, done)
    Returns advantages as a 1D float tensor, same length as rollout.
    """
    n         = len(rollout)
    adv       = torch.zeros(n)
    gae       = 0.0
    next_val  = 0.0  # terminal state has value 0

    for t in reversed(range(n)):
        _, _, _, reward, value, done = rollout[t]
        delta  = reward + gamma * next_val * (1.0 - float(done)) - float(value)
        gae    = delta + gamma * lam * (1.0 - float(done)) * gae
        adv[t] = gae
        next_val = float(value)

    return adv


# ---------------------------------------------------------------------------
# PPO loss
# ---------------------------------------------------------------------------

def ppo_loss(
    agent: ActorCritic,
    obs_b:     torch.Tensor,
    act_b:     torch.Tensor,
    logp_old:  torch.Tensor,
    ret_b:     torch.Tensor,
    adv_b:     torch.Tensor,
) -> torch.Tensor:
    """Compute clipped PPO loss for one mini-batch."""
    log_probs, values, entropy = agent.evaluate(obs_b, act_b)
    ratio      = torch.exp(log_probs - logp_old)
    adv_norm   = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

    surr1      = ratio * adv_norm
    surr2      = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_norm
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss  = VALUE_COEF * nn.functional.mse_loss(values, ret_b)
    entropy_loss = -ENTROPY_COEF * entropy.mean()

    return policy_loss + value_loss + entropy_loss


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train(
    dataset:      str,
    scenario:     str,
    p99_norm:     float,
    n_episodes:   int   = N_EPISODES,
    device_str:   str   = "cpu",
    hot_user_pct: float = 0.10,
):
    """
    Train a PPO agent for a single (dataset, scenario) pair.

    Parameters
    ----------
    dataset, scenario : str
        Identify the trace to use.
    p99_norm : float
        Mean p99 latency of the split55 baseline, used for reward normalisation.
    n_episodes : int
        Number of training episodes.
    device_str : str
        Torch device string ('cpu', 'cuda', etc.)
    hot_user_pct : float
        Fraction of hot users — passed to env for KV analytical model.
    """
    device = torch.device(device_str)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    env        = GRPartitionEnv(dataset, scenario, p99_norm, hot_user_pct=hot_user_pct)
    agent      = ActorCritic().to(device)
    optimizer  = torch.optim.Adam(agent.parameters(), lr=LR)

    ckpt_path  = CHECKPOINTS_DIR / f"{dataset}_{scenario}_best.pt"
    log_path   = LOGS_DIR        / f"{dataset}_{scenario}_train.csv"

    best_reward = -float("inf")

    # Write CSV header (overwrite on fresh training run).
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "ep_reward", "ep_mean_p99",
            "mean_kv_hit", "mean_emb_hit",
            "final_ratio", "ratio_std",
        ])

    for episode in range(n_episodes):
        obs, _  = env.reset()
        done    = False
        rollout = []   # (obs, action, log_prob, reward, value, done)
        infos   = []

        while not done:
            obs_t   = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, logp, value = agent.get_action(obs_t)
            next_obs, reward, terminated, truncated, info = env.step(action.item())
            done = terminated or truncated
            rollout.append((obs, action, logp, reward, value, done))
            infos.append(info)
            obs = next_obs

        # --- GAE ---
        advantages = compute_gae(rollout)
        returns    = advantages + torch.tensor(
            [float(v) for *_, _, v, _ in rollout], dtype=torch.float32
        )

        # --- PPO update ---
        obs_arr  = torch.tensor(
            np.array([r[0] for r in rollout]), dtype=torch.float32, device=device
        )
        act_arr  = torch.stack([r[1] for r in rollout]).to(device)
        logp_arr = torch.stack([r[2] for r in rollout]).detach().to(device)
        ret_arr  = returns.to(device)
        adv_arr  = advantages.to(device)

        n = len(rollout)
        for _ in range(N_EPOCHS):
            idx = torch.randperm(n)
            for start in range(0, n, BATCH_SIZE):
                b = idx[start : start + BATCH_SIZE]
                loss = ppo_loss(
                    agent,
                    obs_arr[b], act_arr[b], logp_arr[b],
                    ret_arr[b], adv_arr[b],
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # --- Metrics ---
        ep_reward     = sum(r[3] for r in rollout)
        ep_mean_p99   = float(np.mean([i["p99_latency_ms"]      for i in infos]))
        mean_kv_hit   = float(np.mean([i["kv_hit_rate"]         for i in infos]))
        mean_emb_hit  = float(np.mean([i["emb_hit_rate"]        for i in infos]))
        ratios        = [i["emb_partition_ratio"]                for i in infos]
        final_ratio   = float(ratios[-1])
        ratio_std     = float(np.std(ratios))

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                episode, ep_reward, ep_mean_p99,
                mean_kv_hit, mean_emb_hit,
                final_ratio, ratio_std,
            ])

        if ep_reward > best_reward:
            best_reward = ep_reward
            torch.save(agent.state_dict(), ckpt_path)

        if (episode + 1) % 50 == 0:
            print(
                f"[{dataset}/{scenario}] ep={episode+1:4d}  "
                f"reward={ep_reward:+.3f}  p99={ep_mean_p99:.1f}ms  "
                f"ratio={final_ratio:.2f}  best={best_reward:+.3f}"
            )

    print(f"[{dataset}/{scenario}] Training complete. Best reward={best_reward:+.3f}")
    return agent, best_reward
