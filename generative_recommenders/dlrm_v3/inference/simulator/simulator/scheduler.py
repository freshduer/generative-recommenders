"""
scheduler.py — Request-to-GPU assignment strategies.

Four assignment modes:

  Mooncake (cpu_emb / split55 — B1 / B2):
    All requests routed by user_id % N_GPU (consistent hash).
    B1 and B2 share identical scheduling so the only experimental
    variable between them is whether an EMB GPU cache exists.

  GR-aware (split55_gr / rl — B2.5 / B3):
    Hot users:  route by user_id hash → KV cache locality.
                Same user always hits the same GPU; KV state stays warm.
    Cold users: route by item_0 hash → EMB cache locality.
                Users accessing the same popular items share the same
                GPU's EMB cache; cold users do NOT evict hot users' KV.
    NOTE: item_0 column must be present in the trace for cold routing.
          Falls back to user_id hash if item_0 is absent (new trace format).

  User-Aware (user_aware — B4):
    Every request scored across all GPUs:
      score(n) = α·h_kv + β·h_emb − γ·load(n)
    Bloom-filter residency tracking per GPU (KV and EMB independently).
    Soft-affinity fallback: if best node is overloaded (> τ), route to
    the least-loaded node instead.

Ablation story:
  B1  vs B2   — isolates EMB cache effect    (same Mooncake scheduling)
  B2  vs B2.5 — isolates scheduling effect   (same emb_ratio=0.55)
  B2.5 vs B3  — isolates dynamic partition   (same GR-aware scheduling)
  B2.5 vs B4  — isolates user-aware scoring  (same fixed emb_ratio=0.55)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

N_GPU = 32

# ---------------------------------------------------------------------------
# HBM constants used by UserAwareScheduler (mirrors memory_model.py)
# ---------------------------------------------------------------------------
FREE_HBM_GB        = 480.0      # per logical GPU  (8 × 60 GB)
DEFAULT_EMB_RATIO  = 0.55       # mirrors INITIAL_RATIOS in run_baselines.py
KV_BYTES_PER_TOKEN = 5 * (128 + 128) * 2   # 2,560 — from memory_model.py


def assign_requests(
    window_df,
    mode: str,
    memory_models: dict | None = None,
    scheduler: "UserAwareScheduler | None" = None,
) -> dict[int, list[int]]:
    """
    Assign each request row to a GPU.

    Parameters
    ----------
    window_df : pd.DataFrame
        Single-window request DataFrame.
        New trace: must contain user_id, is_hot.
        Old trace: additionally contains item_0 (used by gr_aware cold routing).
    mode : str
        'cpu_emb' / 'split55'        → Mooncake (consistent hash by user_id).
        'split55_gr' / 'rl'          → GR-aware (hot by user, cold by item_0).
        'user_aware'                 → User-Aware scorer (Algorithm 1).
    memory_models : dict | None
        Unused (kept for API compatibility).
    scheduler : UserAwareScheduler | None
        Required when mode == 'user_aware'.

    Returns
    -------
    dict mapping gpu_id → list of integer positional indices into window_df.
    """
    assignments: dict[int, list[int]] = defaultdict(list)

    if mode == "user_aware":
        if scheduler is None:
            raise ValueError("mode='user_aware' requires a UserAwareScheduler instance")
        return scheduler.assign(window_df)
    elif mode in ("cpu_emb", "split55"):
        _assign_mooncake(window_df, assignments)
    else:  # split55_gr, rl
        _assign_gr_aware(window_df, assignments)

    return dict(assignments)


# ---------------------------------------------------------------------------
# Mooncake scheduler (B1 + B2)
# ---------------------------------------------------------------------------

def _assign_mooncake(window_df, assignments) -> None:
    """
    Consistent-hash routing by user_id — O(N_requests).

    Every request from the same user lands on the same GPU, building KV
    cache locality over time.  Both B1 (cpu_emb) and B2 (split55) use this
    so the scheduling variable is held fixed between them.
    """
    user_ids = window_df["user_id"].to_numpy(dtype=np.int64)
    for pos, uid in enumerate(user_ids.tolist()):
        assignments[int(uid) % N_GPU].append(pos)


# ---------------------------------------------------------------------------
# GR-aware scheduler (B2.5 + B3)
# ---------------------------------------------------------------------------

def _assign_gr_aware(window_df, assignments) -> None:
    """
    GR-aware (Generative-Recommender-aware) scheduling — O(N_requests).

    Hot users:  routed by user_id hash.
      - Same user always hits the same GPU.
      - KV attention state accumulates on one GPU → high KV hit rate.

    Cold users: routed by item_0 hash (old trace) or user_id hash (new trace).
      - When item_0 is available: users accessing the same popular items land
        on the same GPU, sharing EMB cache entries.
      - When item_0 is absent (new trace format): fall back to user_id hash.
    """
    user_ids = window_df["user_id"].to_numpy(dtype=np.int64)
    is_hot   = window_df["is_hot"].to_numpy(dtype=bool)

    if "item_0" in window_df.columns:
        item0   = window_df["item_0"].to_numpy(dtype=np.int64)
        gpu_ids = np.where(is_hot, user_ids % N_GPU, item0 % N_GPU)
    else:
        # New trace format: no item columns — route all by user_id hash.
        # Hot users still get KV locality; cold users also get user-level
        # locality rather than item-level (slight degradation acceptable).
        gpu_ids = user_ids % N_GPU

    for pos, gid in enumerate(gpu_ids.tolist()):
        assignments[int(gid)].append(pos)


# ---------------------------------------------------------------------------
# Residency filter — simulates a Bloom filter with LRU eviction
# ---------------------------------------------------------------------------

class ResidencyFilter:
    """
    Per-GPU residency tracker for user KV and EMB data.

    Simulates a Bloom filter with a bounded capacity via LRU eviction:
      - False positives are modelled by fp_rate (default 3 %).
      - No false negatives (if a user is in the filter, they ARE resident).

    Separate LRU sets for KV and EMB allow independent eviction driven by
    their respective HBM capacities.

    Parameters
    ----------
    kv_capacity_bytes : float
        HBM bytes available for KV cache on this GPU.
    emb_capacity_bytes : float
        HBM bytes available for EMB cache on this GPU.
    avg_kv_bytes_per_user : float
        Expected KV footprint per user (= mean_kv_seq_len × KV_BYTES_PER_TOKEN).
    avg_emb_bytes_per_user : float
        Expected EMB footprint per user (= mean_seq_len × n_tables × dim × 2).
    fp_rate : float
        Bloom-filter false-positive rate for residency probes.  Set to 0.0
        for simulation (no FP noise); real deployments use ~0.01–0.03.
        NOTE: FP > 0 in assign() can route users to GPUs where their data is
        NOT resident, causing actual cache misses — keep 0.0 for clean results.
    """

    def __init__(
        self,
        kv_capacity_bytes:     float,
        emb_capacity_bytes:    float,
        avg_kv_bytes_per_user: float,
        avg_emb_bytes_per_user: float,
        fp_rate:               float = 0.0,
    ):
        self.fp_rate = fp_rate

        self._kv_max_users  = max(1, int(kv_capacity_bytes  / max(avg_kv_bytes_per_user,  1.0)))
        self._emb_max_users = max(1, int(emb_capacity_bytes / max(avg_emb_bytes_per_user, 1.0)))

        # user_id → insertion clock (used for LRU eviction = evict lowest clock)
        self._kv_lru:  dict[int, int] = {}
        self._emb_lru: dict[int, int] = {}
        self._clock = 0

    # ------------------------------------------------------------------
    # Probe (read)
    # ------------------------------------------------------------------

    def probe_kv(self, uid: int) -> bool:
        """Return True if user's KV is (likely) resident on this GPU."""
        if uid in self._kv_lru:
            return True
        return self.fp_rate > 0.0 and np.random.random() < self.fp_rate

    def probe_emb(self, uid: int) -> bool:
        """Return True if user's EMB is (likely) resident on this GPU."""
        if uid in self._emb_lru:
            return True
        return self.fp_rate > 0.0 and np.random.random() < self.fp_rate

    # ------------------------------------------------------------------
    # Update (write, called after request is processed on this GPU)
    # ------------------------------------------------------------------

    def update_kv(self, uid: int) -> None:
        """Mark user's KV as resident; evict LRU entry if at capacity."""
        if uid not in self._kv_lru:
            if len(self._kv_lru) >= self._kv_max_users:
                # Evict the entry with the smallest clock value (oldest).
                lru_uid = min(self._kv_lru, key=self._kv_lru.__getitem__)
                del self._kv_lru[lru_uid]
        self._kv_lru[uid] = self._clock
        self._clock += 1

    def update_emb(self, uid: int) -> None:
        """Mark user's EMB as resident; evict LRU entry if at capacity."""
        if uid not in self._emb_lru:
            if len(self._emb_lru) >= self._emb_max_users:
                lru_uid = min(self._emb_lru, key=self._emb_lru.__getitem__)
                del self._emb_lru[lru_uid]
        self._emb_lru[uid] = self._clock
        self._clock += 1

    def update(self, uid: int) -> None:
        """Update both KV and EMB residency for the given user."""
        self.update_kv(uid)
        self.update_emb(uid)


# ---------------------------------------------------------------------------
# User-Aware Scheduler — Algorithm 1 (B4)
# ---------------------------------------------------------------------------

class UserAwareScheduler:
    """
    User-Aware GR Request Scheduler (Algorithm 1 in the paper).

    For each incoming request with user ID u, scores every GPU:

        score(n) = α·h_kv(n,u) + β·h_emb(n,u) − γ·load(n)

    where h_kv, h_emb ∈ {0,1} are residency indicators from per-GPU Bloom
    filters, and load(n) is the fraction of the expected per-GPU request
    budget already consumed in this window.

    Soft-affinity fallback: if the highest-scoring GPU's load exceeds
    threshold τ, the scheduler routes to the least-loaded GPU instead.

    After dispatch, the affinity table and residency filters are updated
    asynchronously (simulated by in-place update at assignment time).

    Parameters
    ----------
    n_gpu : int
        Number of logical GPUs.
    alpha : float
        Weight for KV cache hit indicator.  Default calibrated from
        measured KV-recompute cost at seq=14k (≈ 4.3 ms benefit).
    beta : float
        Weight for EMB cache hit indicator.  Default from HTOD transfer
        cost at seq=14k (≈ 3.6 ms benefit).
    gamma : float
        Weight for normalised load penalty.
    tau : float
        Load threshold (fraction of expected-per-GPU budget) above which
        the soft-affinity fallback triggers.
    emb_ratio : float
        Fraction of free HBM dedicated to EMB cache (determines filter
        capacities).  Should match the value used in MemoryModel.
    avg_seq_len : float
        Representative hot-user sequence length used to estimate per-user
        KV and EMB footprints.
    n_emb_tables : int
        Number of embedding tables.
    emb_dim : int
        Embedding dimension.
    fp_rate : float
        Bloom-filter false-positive rate.
    """

    def __init__(
        self,
        n_gpu:         int   = N_GPU,
        alpha:         float = 5.0,
        beta:          float = 3.0,
        gamma:         float = 2.0,
        tau:           float = 1.2,
        emb_ratio:     float = DEFAULT_EMB_RATIO,
        avg_seq_len:   float = 14_000.0,
        n_emb_tables:  int   = 8,
        emb_dim:       int   = 512,
        fp_rate:       float = 0.0,
    ):
        self.n_gpu  = n_gpu
        self.alpha  = alpha
        self.beta   = beta
        self.gamma  = gamma
        self.tau    = tau

        # Per-user footprint estimates (bytes)
        avg_kv_bytes  = avg_seq_len * KV_BYTES_PER_TOKEN
        avg_emb_bytes = avg_seq_len * n_emb_tables * emb_dim * 2

        # HBM capacities per logical GPU
        free_hbm = FREE_HBM_GB * 1e9
        kv_cap   = free_hbm * (1.0 - emb_ratio)
        emb_cap  = free_hbm * emb_ratio

        # Per-GPU residency filters
        self.filters: dict[int, ResidencyFilter] = {
            g: ResidencyFilter(
                kv_capacity_bytes      = kv_cap,
                emb_capacity_bytes     = emb_cap,
                avg_kv_bytes_per_user  = avg_kv_bytes,
                avg_emb_bytes_per_user = avg_emb_bytes,
                fp_rate                = fp_rate,
            )
            for g in range(n_gpu)
        }

        # Affinity table: user_id → (gpu_id, global timestamp)
        self._affinity: dict[int, tuple[int, int]] = {}
        self._ts = 0

        # Per-window load counters (reset each window)
        self._load = np.zeros(n_gpu, dtype=np.int32)

    # ------------------------------------------------------------------
    # Per-window reset (call before processing each new window)
    # ------------------------------------------------------------------

    def reset_window(self) -> None:
        """Reset intra-window load counters.  Call before each window."""
        self._load[:] = 0

    # ------------------------------------------------------------------
    # Assignment (Algorithm 1)
    # ------------------------------------------------------------------

    def assign(self, window_df) -> dict[int, list[int]]:
        """
        Assign all requests in window_df to GPUs.

        Returns dict gpu_id → list[int positional index into window_df].
        """
        user_ids = window_df["user_id"].to_numpy(dtype=np.int64)
        n_req    = len(user_ids)
        expected = max(n_req / self.n_gpu, 1.0)  # expected requests per GPU

        # Pre-compute static scores: α·h_kv + β·h_emb for all (request, GPU)
        # This is O(n_req × n_gpu) but avoids Python loop overhead for the
        # residency part; load component is added sequentially below.
        kv_scores  = np.zeros((n_req, self.n_gpu), dtype=np.float32)
        emb_scores = np.zeros((n_req, self.n_gpu), dtype=np.float32)

        for g in range(self.n_gpu):
            filt = self.filters[g]
            kv_res  = np.array([filt.probe_kv(int(uid))  for uid in user_ids], dtype=np.float32)
            emb_res = np.array([filt.probe_emb(int(uid)) for uid in user_ids], dtype=np.float32)
            kv_scores[:, g]  = self.alpha * kv_res
            emb_scores[:, g] = self.beta  * emb_res

        static_scores = kv_scores + emb_scores   # (n_req, n_gpu)

        # Sequential assignment — load changes as we assign
        assignments: dict[int, list[int]] = defaultdict(list)

        for pos in range(n_req):
            uid = int(user_ids[pos])

            # Dynamic score = static + load penalty
            load_norm  = self._load.astype(np.float32) / expected
            scores     = static_scores[pos] - self.gamma * load_norm
            best_g     = int(np.argmax(scores))

            # Soft-affinity fallback: overloaded best → least-loaded
            if self._load[best_g] > self.tau * expected:
                best_g = int(np.argmin(self._load))

            assignments[best_g].append(pos)
            self._load[best_g] += 1

            # Update affinity table and residency filters (async-simulated)
            self._affinity[uid] = (best_g, self._ts)
            self._ts += 1
            # Note: residency filter update happens AFTER the request is
            # processed (in node_simulator._sim_gpu_ua), not at dispatch time.
            # This mirrors real systems where cache state is updated post-serve.

        return dict(assignments)
