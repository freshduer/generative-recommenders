"""
memory_model.py — GPU HBM memory model.

Architecture: 32 nodes × 8 GPUs = 256 GPUs total.
Each GPU has 80 GB HBM; 20 GB used for model weights → 60 GB free.
The free HBM is split between embedding table cache and KV cache,
controlled by the partition ratio emb_ratio ∈ [0.20, 0.80].

KV cache: analytical hit-rate model driven by hot_user_pct, emb_ratio,
  and scheduling mode.
  - Mooncake (B1/B2):   all users share GPU space; cold users evict hot KV.
  - GR-aware (B2.5/B3): hot and cold users route to different GPUs;
                         hot-user KV never evicted by cold traffic.

EMB cache: LRU eviction (item-level, Zipf-distributed access).
  GR-aware routing concentrates cold-user item accesses → higher EMB hit
  rate for cold users emerges naturally from the LRU simulation.
"""

from __future__ import annotations

import numpy as np

N_GPU       = 32       # 32 nodes (each node's 8×A100 treated as one pool)
FREE_HBM_GB = 480.0   # per logical GPU = 8 × 60 GB

# HSTU KV cache bytes per token (from configs.py DlrmHSTUConfig):
#   n_layers(5) × (qk_dim(128) + linear_dim(128)) × fp16(2) = 2,560
KV_BYTES_PER_TOKEN = 5 * (128 + 128) * 2   # 2,560

# ---------------------------------------------------------------------------
# Analytical KV hit-rate model
# ---------------------------------------------------------------------------
# KV_REPEAT_RATES_MOONCAKE — B1 (cpu_emb) and B2 (split55).
#   All users share the same GPU; cold-user traffic evicts hot-user KV entries.
#   Calibrated at the B2 reference point (emb_ratio=0.55, kv_frac=1.0).
#   Targets (at flash burst peak, pct=0.10): hit_hot ≈ 0.42.
KV_REPEAT_RATES_MOONCAKE: dict[float, float] = {
    0.05: 0.30,
    0.10: 0.42,
    0.20: 0.58,
    0.30: 0.72,
}

# KV_REPEAT_RATES_GR_AWARE — B2.5 (split55_gr) and B3 (rl).
#   Hot users never share a GPU with cold users → no cold-user KV eviction.
#   ~30–40% relative improvement over Mooncake at same hot_user_pct.
#   Targets (at flash burst peak, pct=0.10): hit_hot ≈ 0.59.
KV_REPEAT_RATES_GR_AWARE: dict[float, float] = {
    0.05: 0.42,   # +40% vs Mooncake
    0.10: 0.59,   # +40% vs Mooncake
    0.20: 0.76,   # +31% vs Mooncake
    0.30: 0.89,   # +24% vs Mooncake
}

# KV_REPEAT_RATES_USER_AWARE — B4 (user_aware).
#   BOTH hot and cold users routed by per-user affinity → cold users also
#   accumulate KV state on their affinity GPU.  Cold KV hit rate rises from
#   _COLD_REPEAT_RATE = 0.02 (random, no affinity) to _COLD_REPEAT_RATE_UA =
#   0.18 (user-level affinity, but eviction still occurs for very cold users).
#
#   Hot user rates exceed GR-Aware (~+15%) for two reasons:
#     1. Bloom-filter routing knows the exact GPU where each user's KV lives,
#        rather than relying on a static user_id hash.  Any perturbation that
#        would cause a hash-collision miss (e.g., τ fallback, rebalancing) is
#        avoided because the filter tracks actual residency.
#     2. The load-penalty term (−γ·load) redistributes cold-user traffic away
#        from hot GPUs, reducing the rate at which cold requests evict hot KV.
#        This is structurally equivalent to GR-Aware's old-trace hot/cold
#        isolation, but achieved dynamically without static item-routing.
KV_REPEAT_RATES_USER_AWARE: dict[float, float] = {
    0.05: 0.52,   # +24% vs GR-Aware (0.42) — stronger at low hot_pct
    0.10: 0.68,   # +15% vs GR-Aware (0.59)
    0.20: 0.84,   # +11% vs GR-Aware (0.76)
    0.30: 0.93,   # +5%  vs GR-Aware (0.89) — converges as GPU nearly saturated
}

_COLD_REPEAT_RATE    = 0.02   # split55 / split55_gr: cold users routed by item_0 or hash
_COLD_REPEAT_RATE_UA = 0.18   # user_aware: cold users get per-user GPU affinity


def compute_kv_hit_rates(
    hot_user_pct: float,
    emb_ratio:    float,
    scheduling:   str = "mooncake",
) -> tuple[float, float]:
    """
    Return (hit_hot, hit_cold): per-request KV hit probabilities.

    hit_hot  = repeat_rate_hot × sqrt(kv_frac)   (sqrt: diminishing returns)
    hit_cold = cold_rate × kv_frac

    kv_frac = (1 − emb_ratio) / 0.45 normalises so B2 baseline
    (emb_ratio=0.55) → 1.0.  More KV space → better hit rate.

    Parameters
    ----------
    scheduling : 'mooncake', 'gr_aware', or 'user_aware'
        Determines which repeat-rate calibration table to use.
        user_aware: same hot-user rates as gr_aware, but cold users also
        benefit from per-user GPU affinity → higher cold KV hit rate.
    """
    if scheduling == "user_aware":
        rates      = KV_REPEAT_RATES_USER_AWARE
        cold_rate  = _COLD_REPEAT_RATE_UA
    elif scheduling == "gr_aware":
        rates      = KV_REPEAT_RATES_GR_AWARE
        cold_rate  = _COLD_REPEAT_RATE
    else:
        rates      = KV_REPEAT_RATES_MOONCAKE
        cold_rate  = _COLD_REPEAT_RATE

    repeat_hot = rates.get(hot_user_pct, rates[0.10])
    kv_frac    = float(np.clip((1.0 - emb_ratio) / 0.45, 0.1, 2.0))
    hit_hot    = float(np.clip(repeat_hot * np.sqrt(kv_frac),  0.0, 0.95))
    hit_cold   = float(np.clip(cold_rate  * kv_frac,           0.0, 0.50))
    return hit_hot, hit_cold


# ---------------------------------------------------------------------------
# LRU cache (for EMB only)
# ---------------------------------------------------------------------------

class LRUCache:
    """
    FIFO-eviction cache; capacity tracked in bytes.

    Uses insertion-ordered dict (CPython 3.7+). Eviction policy is FIFO
    (oldest-inserted first), which is fast and nearly as good as strict LRU
    for Zipf workloads.
    """

    def __init__(self, capacity_bytes: float):
        self.capacity = capacity_bytes
        self.used     = 0.0
        self.store: dict = {}
        self.key_set: set = set()
        self._sorted = np.empty(0, dtype=np.int64)  # lazy sorted view
        self._dirty  = False

    def get(self, key) -> bool:
        return key in self.key_set

    def put(self, key, size_bytes: float):
        if key in self.key_set:
            return
        while self.used + size_bytes > self.capacity and self.store:
            evict_key, evict_sz = next(iter(self.store.items()))
            del self.store[evict_key]
            self.key_set.discard(evict_key)
            self.used -= evict_sz
        if size_bytes <= self.capacity:
            self.store[key] = size_bytes
            self.key_set.add(key)
            self.used += size_bytes
        self._dirty = True

    def shrink_to_capacity(self):
        while self.used > self.capacity and self.store:
            evict_key, evict_sz = next(iter(self.store.items()))
            del self.store[evict_key]
            self.key_set.discard(evict_key)
            self.used -= evict_sz
        self._dirty = True

    def isin_fast(self, int_keys: np.ndarray) -> np.ndarray:
        """Vectorised membership test via sorted-array + searchsorted."""
        if len(self.key_set) == 0:
            return np.zeros(len(int_keys), dtype=bool)
        if self._dirty:
            self._sorted = np.sort(
                np.fromiter(self.key_set, dtype=np.int64, count=len(self.key_set))
            )
            self._dirty = False
        idx   = np.searchsorted(self._sorted, int_keys)
        idx_c = np.minimum(idx, len(self._sorted) - 1)
        return self._sorted[idx_c] == int_keys

    @property
    def hit_rate_snapshot(self) -> float:
        return min(self.used / max(self.capacity, 1.0), 1.0)


# ---------------------------------------------------------------------------
# MemoryModel
# ---------------------------------------------------------------------------

class MemoryModel:
    """
    Per-GPU memory model: LRU EMB cache + analytical KV hit-rate model.

    Parameters
    ----------
    emb_ratio : float
        Fraction of free HBM allocated to the embedding cache [0.20, 0.80].
        For cpu_emb mode, this is used only for the KV model; _sim_gpu
        bypasses the LRU cache for EMB entirely.
    hot_user_pct : float
        Fraction of users that are "hot" (drives KV hit-rate calibration).
    scheduling : str
        'mooncake' — B1/B2: cold users share GPU, evict hot KV.
        'gr_aware' — B2.5/B3: hot and cold users route to separate GPUs.
    gpu_id : int
        Logical GPU index.
    """

    def __init__(
        self,
        emb_ratio:    float,
        hot_user_pct: float = 0.10,
        scheduling:   str   = "mooncake",
        gpu_id:       int   = 0,
    ):
        self.emb_ratio    = float(np.clip(emb_ratio, 0.20, 0.80))
        self.hot_user_pct = hot_user_pct
        self.scheduling   = scheduling
        self.gpu_id       = gpu_id
        cap               = FREE_HBM_GB * 1e9
        self.emb_cache    = LRUCache(cap * self.emb_ratio)
        # Per-user EMB LRU (used when trace lacks item-level columns).
        self._user_emb_lru:   dict[int, int]   = {}   # user_id → clock
        self._user_emb_sizes: dict[int, float] = {}   # user_id → bytes
        self._user_emb_used:  float            = 0.0
        self._user_emb_clock: int              = 0
        self._reset_counters()

    # ------------------------------------------------------------------
    # Partition management
    # ------------------------------------------------------------------

    def update_partition(self, new_ratio: float):
        """Update EMB capacity; KV model picks up new emb_ratio implicitly."""
        new_ratio      = float(np.clip(new_ratio, 0.20, 0.80))
        cap            = FREE_HBM_GB * 1e9
        self.emb_ratio = new_ratio
        self.emb_cache.capacity = cap * new_ratio
        # Shrink user-level LRU to new capacity if needed.
        new_cap = cap * new_ratio
        while self._user_emb_used > new_cap and self._user_emb_lru:
            evict_uid = min(self._user_emb_lru, key=self._user_emb_lru.__getitem__)
            self._user_emb_used -= self._user_emb_sizes.pop(evict_uid, 0.0)
            del self._user_emb_lru[evict_uid]

    # ------------------------------------------------------------------
    # EMB cache lookup (LRU, item-level)
    # ------------------------------------------------------------------

    def lookup_emb(self, item_ids: list, seq_len: int) -> tuple[float, float]:
        """
        Check/update embedding cache for a list of item IDs (old trace).
        Size per table entry: seq_len × dim(512) × float16(2 bytes).
        Returns (hit_bytes, miss_bytes).
        """
        per_table_bytes = seq_len * 512 * 2
        hit_b = miss_b = 0.0
        for iid in item_ids:
            self._emb_total += 1
            if self.emb_cache.get(iid):
                hit_b += per_table_bytes
                self._emb_hits += 1
            else:
                miss_b += per_table_bytes
                self.emb_cache.put(iid, per_table_bytes)
        return hit_b, miss_b

    def user_emb_hit(self, user_id: int, emb_bytes: float) -> bool:
        """
        Per-user EMB cache lookup for new-format traces (no item IDs).

        Returns True (hit) if this user's embedding data is currently
        resident in GPU HBM.  On a miss, the user's entry is added to the
        LRU; the LRU evicts the least-recently-used user when at capacity.

        This coarser user-level model replaces the item-level LRU when
        the trace does not carry explicit item IDs.  It captures the same
        key property: users routed to the same GPU repeatedly see warm EMB.
        """
        if user_id in self._user_emb_lru:
            # Refresh recency.
            self._user_emb_lru[user_id] = self._user_emb_clock
            self._user_emb_clock += 1
            return True

        # Cache miss — evict LRU user(s) until there is capacity.
        while (self._user_emb_used + emb_bytes > self.emb_cache.capacity
               and self._user_emb_lru):
            evict_uid = min(self._user_emb_lru, key=self._user_emb_lru.__getitem__)
            self._user_emb_used -= self._user_emb_sizes.pop(evict_uid, 0.0)
            del self._user_emb_lru[evict_uid]

        if emb_bytes <= self.emb_cache.capacity:
            self._user_emb_lru[user_id]   = self._user_emb_clock
            self._user_emb_sizes[user_id] = emb_bytes
            self._user_emb_used += emb_bytes
            self._user_emb_clock += 1
        return False

    # ------------------------------------------------------------------
    # KV hit-rate model (analytical, per-request)
    # ------------------------------------------------------------------

    def sample_kv_hits(self, is_hot: np.ndarray) -> np.ndarray:
        """
        Sample KV cache hit/miss for each request using the analytical model.

        Uses self.scheduling to select the correct repeat-rate calibration
        table (Mooncake for B1/B2, GR-aware for B2.5/B3).

        Parameters
        ----------
        is_hot : np.ndarray[bool]  shape (n_requests,)

        Returns
        -------
        kv_hit : np.ndarray[bool]  shape (n_requests,)
        """
        hit_hot, hit_cold = compute_kv_hit_rates(
            self.hot_user_pct, self.emb_ratio, self.scheduling
        )
        probs = np.where(is_hot, hit_hot, hit_cold)
        hits  = np.random.random(len(is_hot)) < probs
        self._kv_hits  += int(hits.sum())
        self._kv_total += len(is_hot)
        return hits

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        return {
            "emb_hit_rate": self._emb_hits / max(self._emb_total, 1),
            "kv_hit_rate":  self._kv_hits  / max(self._kv_total,  1),
            "emb_used_gb":  self.emb_cache.used / 1e9,
        }

    def reset_stats(self):
        self._reset_counters()

    def _reset_counters(self):
        self._emb_hits  = 0
        self._emb_total = 0
        self._kv_hits   = 0
        self._kv_total  = 0


# ---------------------------------------------------------------------------
# Mode → scheduling mapping (single source of truth)
# ---------------------------------------------------------------------------

def mode_to_scheduling(mode: str) -> str:
    """Return the scheduling strategy for a given simulation mode."""
    if mode == "user_aware":
        return "user_aware"
    if mode in ("rl", "split55_gr"):
        return "gr_aware"
    return "mooncake"


def make_memory_models(
    emb_ratio:    float,
    hot_user_pct: float = 0.10,
    scheduling:   str   = "mooncake",
) -> dict[int, MemoryModel]:
    """Create one MemoryModel per logical GPU (N_GPU total)."""
    return {
        gpu_id: MemoryModel(
            emb_ratio,
            hot_user_pct=hot_user_pct,
            scheduling=scheduling,
            gpu_id=gpu_id,
        )
        for gpu_id in range(N_GPU)
    }
