"""
env.py -- Gymnasium environment for GR partition ratio control.

The agent observes an 8-dimensional feature vector summarising the previous
window's performance and adjusts the embedding/KV cache split ratio at the
start of each 30-second window.

Scheduling: both this RL agent and the split55 baseline use identical
Mooncake min-TTFT scheduling (route to GPU with cached KV state; fallback to
consistent hash by user_id).  The only experimental variable is the partition
ratio (fixed 55 % for baseline vs PPO-controlled here).

Observation space (Box [0, 2]^8):
  [0] kv_hit_rate         -- fraction of KV lookups hitting cache
  [1] emb_hit_rate        -- fraction of embedding lookups hitting cache
  [2] hot_user_ratio      -- fraction of requests from hot users
  [3] mean_seq_len / 15k  -- normalised sequence length
  [4] HTOD BW utilisation -- total_emb_bytes / (30s * 32 GB/s), clipped at 1
  [5] p99_latency / norm  -- normalised p99 latency, clipped at 2
  [6] traffic_growth      -- n_req(t) / n_req(t-1), clipped at 2; feedforward
                             burst detector (normal ≈ 1.0, burst onset > 1.2)
  [7] hot_user_delta      -- Δhot_user_ratio shifted to [0,1]; feedforward
                             trend signal (rising ≈ 0.5+, falling < 0.5)

Action space (Discrete 11):
  Delta applied to emb_ratio: [-0.10, -0.08, ..., 0.0, ..., +0.08, +0.10]

Reward:
  r_lat   = -(delta_p99) / p99_norm              (latency improvement vs split55)
  r_kv    =  0.3 * delta_kv_hit_rate
  r_emb   =  0.3 * delta_emb_hit_rate
  r_stab  = -0.1 * |action_delta|                (stability penalty)
  r_spike = -0.3 * max(0, p99/p99_norm - 1.2)    (absolute spike penalty, burst guard)
"""

from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium.spaces import Box, Discrete

import sys, pathlib
_SIM_DIR = pathlib.Path(__file__).parent.parent
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

from simulator.memory_model   import make_memory_models, mode_to_scheduling
from simulator.node_simulator import load_window, simulate_window

ACTION_DELTAS = [-0.04, -0.02, -0.01, 0.00, 0.01, 0.02, 0.04]


class GRPartitionEnv(gymnasium.Env):
    """
    Single-episode environment covering all 240 windows of a (dataset, scenario).

    Parameters
    ----------
    dataset : str
    scenario : str
        e.g. 'flash_event_hot10'
    p99_baseline_ms : float
        Mean p99 latency of split55 baseline; used for reward normalisation.
    hot_user_pct : float
        Fraction of users that are "hot" — controls KV analytical hit-rate model.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset:        str,
        scenario:       str,
        p99_baseline_ms: float,
        hot_user_pct:   float = 0.10,
    ):
        super().__init__()
        self.dataset      = dataset
        self.scenario     = scenario
        self.p99_norm     = max(p99_baseline_ms, 1.0)
        self.hot_user_pct = hot_user_pct

        self.observation_space = Box(
            low=0.0, high=2.0, shape=(8,), dtype=np.float32
        )
        self.action_space = Discrete(len(ACTION_DELTAS))

        self.w               = 0
        self.ratio           = 0.50
        self.models          = {}
        self.prev            = None
        self._prev_n_req     = 0.0
        self._prev_hot_ratio = 0.0

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def _ensure_cache(self):
        """Pre-load all 240 windows into memory (done once per lifetime)."""
        key = (self.dataset, self.scenario)
        if not hasattr(GRPartitionEnv, "_window_cache"):
            GRPartitionEnv._window_cache = {}
        if key not in GRPartitionEnv._window_cache:
            print(f"  [env] pre-loading {self.dataset}/{self.scenario} windows...", flush=True)
            GRPartitionEnv._window_cache[key] = [
                load_window(self.dataset, self.scenario, w) for w in range(240)
            ]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._ensure_cache()
        self.w               = 0
        self.ratio           = 0.50
        self.models          = make_memory_models(
            self.ratio,
            hot_user_pct=self.hot_user_pct,
            scheduling=mode_to_scheduling("rl"),   # gr_aware
        )
        self.prev            = None
        self._prev_n_req     = 0.0
        self._prev_hot_ratio = 0.0
        return self._obs(), {}

    def step(self, action: int):
        delta            = ACTION_DELTAS[int(action)]
        self.ratio       = float(np.clip(self.ratio + delta, 0.20, 0.80))
        for mm in self.models.values():
            mm.hot_user_pct = self.hot_user_pct
            mm.scheduling   = mode_to_scheduling("rl")   # gr_aware
            mm.update_partition(self.ratio)

        window_df = GRPartitionEnv._window_cache[(self.dataset, self.scenario)][self.w]
        metrics   = simulate_window(window_df, self.models, "rl")

        reward = 0.0
        if self.prev is not None:
            r_lat   = -(metrics["p99_latency_ms"] - self.prev["p99_latency_ms"])
            r_lat  /= self.p99_norm
            r_kv    =  0.3 * (metrics["kv_hit_rate"]  - self.prev["kv_hit_rate"])
            r_emb   =  0.3 * (metrics["emb_hit_rate"] - self.prev["emb_hit_rate"])
            r_stab  = -0.1 * abs(delta)
            # Absolute spike penalty: fires whenever p99 exceeds 1.2× baseline,
            # giving extra incentive to pre-emptively lower emb_ratio before burst.
            r_spike = -0.3 * max(0.0, metrics["p99_latency_ms"] / self.p99_norm - 1.2)
            reward  = float(r_lat + r_kv + r_emb + r_stab + r_spike)

        metrics["action"]      = int(action)
        metrics["delta"]       = float(delta)
        metrics["reward"]      = reward

        # Save lag-1 values for feedforward features before overwriting self.prev.
        self._prev_n_req     = float(self.prev["n_requests"])    if self.prev else 0.0
        self._prev_hot_ratio = float(self.prev["hot_user_ratio"]) if self.prev else 0.0

        self.prev  = metrics
        self.w    += 1
        terminated = self.w >= 240
        return self._obs(), reward, terminated, False, metrics

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        if self.prev is None:
            return np.zeros(8, dtype=np.float32)
        htod_util = min(
            self.prev["htod_bytes_total"] / (30.0 * 32e9), 1.0
        )
        # Feedforward burst-detection features.
        traffic_growth = min(
            float(self.prev["n_requests"]) / max(self._prev_n_req, 1.0),
            2.0,
        )
        hot_user_delta = float(np.clip(
            self.prev["hot_user_ratio"] - self._prev_hot_ratio + 0.5,
            0.0, 1.0,
        ))
        return np.array(
            [
                self.prev["kv_hit_rate"],
                self.prev["emb_hit_rate"],
                self.prev["hot_user_ratio"],
                self.prev["mean_seq_len"] / 15_000.0,
                htod_util,
                min(self.prev["p99_latency_ms"] / self.p99_norm, 2.0),
                traffic_growth,
                hot_user_delta,
            ],
            dtype=np.float32,
        )
