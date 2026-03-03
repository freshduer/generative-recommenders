"""
node_simulator.py -- Per-window simulation engine (vectorised, fast).

Supports two trace formats:
  Old trace: contains item_0..item_7 columns → item-level LRU for EMB cache.
  New trace: contains emb_unique_items_est, emb_hot_ratio_est → user-level
             residency model for EMB cache (no item IDs needed).

EMB cache simulation by mode:
  cpu_emb    — all embeddings fetched from CPU; no GPU cache.
  split55    — per-user LRU on GPU; misses fetched + prefetch penalty.
               Old trace: item-level LRU.  New trace: user-level LRU.
  split55_gr — same as split55 but GR-aware routing concentrates users.
  user_aware — per-user EMB residency from UserAwareScheduler bloom filters;
               KV residency also from bloom filters (replaces analytical model).
  rl         — demand-driven; only misses fetched (old trace, item LRU).

KV latency:
  All modes except user_aware: analytical hit-rate model (MemoryModel).
  user_aware: per-user KV residency from scheduler.filters[gpu].probe_kv().

Bandwidth contention:
  PCIe 4.0 ×16 = 32 GB/s.  Contention fires only when demand > 70 % of link.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from .latency_model import (
    ATTN_RECOMP_COEFF,
    HTOD_BW_GBPS,
    HTOD_CONTENTION_FACTOR,
    T_ATTN_HIT_PER_1K,
    T_DECODE,
    T_OVERHEAD,
)
from .memory_model  import MemoryModel, make_memory_models
from .scheduler     import assign_requests

SIMULATOR_DIR = pathlib.Path(__file__).parent.parent
TRACES_DIR    = SIMULATOR_DIR / "data" / "traces"
WINDOW_SEC    = 30.0

# Old-trace item columns (8 tables, 1 sample each)
_ITEM_COLS_OLD = [f"item_{i}" for i in range(8)]


# ---------------------------------------------------------------------------
# Window loader
# ---------------------------------------------------------------------------

def load_window(dataset: str, scenario: str, window_idx: int) -> pd.DataFrame:
    path = TRACES_DIR / dataset / scenario / f"window_{window_idx:03d}.parquet"
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_item_cols(df: pd.DataFrame) -> bool:
    """True if this is an old-format trace (item_0..item_7 present)."""
    return "item_0" in df.columns


def _bw_gbps(total_miss_bytes: float) -> float:
    """Effective PCIe bandwidth in GB/s (applies contention if saturated)."""
    demand = total_miss_bytes / WINDOW_SEC / 1e9
    if demand > HTOD_BW_GBPS * 0.70:
        return HTOD_BW_GBPS * HTOD_CONTENTION_FACTOR
    return HTOD_BW_GBPS


# ---------------------------------------------------------------------------
# Per-GPU simulation — old trace (item-level LRU)
# ---------------------------------------------------------------------------

def _sim_gpu_old(
    pos:        np.ndarray,
    item_mat:   np.ndarray,    # (N_window, n_item_cols) item IDs
    seq_arr:    np.ndarray,
    kv_seq_arr: np.ndarray,
    is_hot:     np.ndarray,
    emb_tot:    np.ndarray,
    mm:         MemoryModel,
    mode:       str,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one GPU's batch for old-format traces (has item IDs)."""
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)

    kv_hit = mm.sample_kv_hits(is_hot[pos])

    if mode == "cpu_emb":
        emb_miss_b        = emb_tot[pos].copy()
        emb_hit_b         = np.zeros(n, dtype=np.float64)
        bytes_to_transfer = emb_miss_b
    else:
        gi_items  = item_mat[pos]
        per_tbl_v = (seq_arr[pos] * 512 * 2).astype(np.float64)

        flat_ids = gi_items.ravel()
        hit_flat = mm.emb_cache.isin_fast(flat_ids)
        hit_mat  = hit_flat.reshape(n, gi_items.shape[1])

        emb_hit_b  = hit_mat.sum(axis=1)    * per_tbl_v
        emb_miss_b = (~hit_mat).sum(axis=1) * per_tbl_v

        mm._emb_hits  += int(hit_flat.sum())
        mm._emb_total += int(n * gi_items.shape[1])

        missed_items = flat_ids[~hit_flat]
        miss_bytes   = np.repeat(per_tbl_v, gi_items.shape[1])[~hit_flat]
        seen = set()
        for iid, sz in zip(missed_items.tolist(), miss_bytes.tolist()):
            if iid not in seen and iid not in mm.emb_cache.key_set:
                mm.emb_cache.put(iid, sz)
                seen.add(iid)

        bytes_to_transfer = emb_miss_b

    bpms = _bw_gbps(float(bytes_to_transfer.sum())) * 1e9 / 1000.0

    if mode == "cpu_emb":
        t_emb = emb_miss_b / bpms
    elif mode == "split55":
        t_emb  = emb_miss_b / bpms
        total_b = emb_hit_b + emb_miss_b
        nonzero = total_b > 0
        avg_seq = np.where(nonzero, total_b / (8 * 512 * 2), 1.0)
        pf_acc  = np.maximum(0.40, 1.0 - 0.15 * np.log(np.maximum(avg_seq / 512, 1.0)))
        t_emb  += emb_hit_b * (1.0 - pf_acc) / bpms
    else:
        t_emb = emb_miss_b / bpms

    k_tokens = kv_seq_arr[pos].astype(np.float64) / 1000.0
    t_kv = np.where(
        kv_hit,
        k_tokens * T_ATTN_HIT_PER_1K,
        ATTN_RECOMP_COEFF * k_tokens * k_tokens,
    )

    return t_emb + t_kv + T_DECODE + T_OVERHEAD, kv_hit


# ---------------------------------------------------------------------------
# Per-GPU simulation — new trace, standard modes (split55 / split55_gr)
#   Uses per-user LRU (user_id level) on MemoryModel for EMB residency.
# ---------------------------------------------------------------------------

def _sim_gpu_new(
    pos:        np.ndarray,
    user_ids:   np.ndarray,    # (N_window,) int64
    seq_arr:    np.ndarray,
    kv_seq_arr: np.ndarray,
    is_hot:     np.ndarray,
    emb_tot:    np.ndarray,
    mm:         MemoryModel,
    mode:       str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one GPU's batch for new-format traces (no item IDs).

    EMB hit is determined at the user level: a user's embedding data is
    considered 'warm' if they were previously processed on this GPU and
    their entry is still within the user-level LRU capacity.
    """
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)

    kv_hit = mm.sample_kv_hits(is_hot[pos])

    if mode == "cpu_emb":
        # All embeddings from CPU; no GPU cache involved.
        t_emb = emb_tot[pos] / (_bw_gbps(float(emb_tot[pos].sum())) * 1e9 / 1000.0)
        k_tokens = kv_seq_arr[pos].astype(np.float64) / 1000.0
        t_kv = np.where(
            kv_hit,
            k_tokens * T_ATTN_HIT_PER_1K,
            ATTN_RECOMP_COEFF * k_tokens * k_tokens,
        )
        return t_emb + t_kv + T_DECODE + T_OVERHEAD, kv_hit

    # User-level EMB residency check via MemoryModel's user LRU.
    emb_hit_mask  = np.zeros(n, dtype=bool)
    emb_hit_b     = np.zeros(n, dtype=np.float64)
    emb_miss_b    = np.zeros(n, dtype=np.float64)

    for i, p in enumerate(pos.tolist()):
        uid      = int(user_ids[p])
        eb       = float(emb_tot[p])
        if mm.user_emb_hit(uid, eb):
            emb_hit_b[i] = eb
            emb_hit_mask[i] = True
        else:
            emb_miss_b[i] = eb

    mm._emb_hits  += int(emb_hit_mask.sum())
    mm._emb_total += n

    bytes_to_transfer = emb_miss_b
    bpms = _bw_gbps(float(bytes_to_transfer.sum())) * 1e9 / 1000.0

    if mode == "split55":
        t_emb  = emb_miss_b / bpms
        # Prefetch penalty for cached entries (same formula as old trace).
        avg_seq = np.where(
            emb_hit_b + emb_miss_b > 0,
            (emb_hit_b + emb_miss_b) / (8 * 512 * 2),
            1.0,
        )
        pf_acc = np.maximum(0.40, 1.0 - 0.15 * np.log(np.maximum(avg_seq / 512, 1.0)))
        t_emb += emb_hit_b * (1.0 - pf_acc) / bpms
    else:
        # split55_gr and others: demand-driven, no prefetch waste.
        t_emb = emb_miss_b / bpms

    k_tokens = kv_seq_arr[pos].astype(np.float64) / 1000.0
    t_kv = np.where(
        kv_hit,
        k_tokens * T_ATTN_HIT_PER_1K,
        ATTN_RECOMP_COEFF * k_tokens * k_tokens,
    )

    return t_emb + t_kv + T_DECODE + T_OVERHEAD, kv_hit


# ---------------------------------------------------------------------------
# Per-GPU simulation — user_aware mode (new trace only)
#   Both KV and EMB residency come from the scheduler's bloom filters.
# ---------------------------------------------------------------------------

def _sim_gpu_ua(
    pos:        np.ndarray,
    user_ids:   np.ndarray,
    seq_arr:    np.ndarray,
    kv_seq_arr: np.ndarray,
    is_hot:     np.ndarray,
    emb_tot:    np.ndarray,
    mm:         MemoryModel,
    scheduler,              # UserAwareScheduler
    gpu_id:     int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one GPU's batch for user_aware mode.

    KV  hit  = mm.sample_kv_hits(is_hot[pos])
               (analytical model with user_aware scheduling rates — same framework
               as split55/split55_gr but with improved cold-user KV hit rate)
    EMB hit  = mm.user_emb_hit(uid, eb)
               (byte-exact LRU — identical model to split55/split55_gr)

    The ResidencyFilter is used for ROUTING DECISIONS ONLY (in assign()).
    After each request is processed, we update the filter so future windows
    get accurate scores.  KV/EMB counts come from MemoryModel, not the filter.
    """
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)

    filt = scheduler.filters[gpu_id]

    # KV hit via analytical model (user_aware scheduling = better cold KV hit).
    kv_hit_arr = mm.sample_kv_hits(is_hot[pos])

    emb_hit_b   = np.zeros(n, dtype=np.float64)
    emb_miss_b  = np.zeros(n, dtype=np.float64)

    for i, p in enumerate(pos.tolist()):
        uid = int(user_ids[p])
        eb  = float(emb_tot[p])

        # EMB residency from MemoryModel's byte-exact LRU (same as split55).
        if mm.user_emb_hit(uid, eb):
            emb_hit_b[i] = eb
            mm._emb_hits += 1
        else:
            emb_miss_b[i] = eb
        mm._emb_total += 1

        # Update bloom filter for routing decisions in future windows.
        filt.update_kv(uid)
        filt.update_emb(uid)

    bpms  = _bw_gbps(float(emb_miss_b.sum())) * 1e9 / 1000.0
    t_emb = emb_miss_b / bpms

    k_tokens = kv_seq_arr[pos].astype(np.float64) / 1000.0
    t_kv = np.where(
        kv_hit_arr,
        k_tokens * T_ATTN_HIT_PER_1K,
        ATTN_RECOMP_COEFF * k_tokens * k_tokens,
    )

    return t_emb + t_kv + T_DECODE + T_OVERHEAD, kv_hit_arr


# ---------------------------------------------------------------------------
# Core simulation function
# ---------------------------------------------------------------------------

def simulate_window(
    window_df:     pd.DataFrame,
    memory_models: dict,
    mode:          str,
    scheduler=None,     # UserAwareScheduler | None
) -> dict:
    """Simulate all requests in one window across all logical GPUs.

    Parameters
    ----------
    window_df : pd.DataFrame
        Single window of requests.  Supports both old (item_0..7) and new
        (emb_unique_items_est) trace formats.
    memory_models : dict[int, MemoryModel]
        Per-GPU memory models (carry LRU state across windows).
    mode : str
        'cpu_emb', 'split55', 'split55_gr', 'user_aware', 'rl'.
    scheduler : UserAwareScheduler | None
        Required for mode='user_aware'.  Ignored otherwise.
    """
    old_trace = _has_item_cols(window_df)
    assignments = assign_requests(window_df, mode,
                                  memory_models=memory_models,
                                  scheduler=scheduler)

    df_r = window_df.reset_index(drop=True)

    # Common arrays
    user_id_arr  = df_r["user_id"].to_numpy(dtype=np.int64)
    seq_arr      = df_r["seq_len"].to_numpy(dtype=np.int64)
    kv_seq_arr   = df_r["kv_seq_len"].to_numpy(dtype=np.int64)
    is_hot_arr   = df_r["is_hot"].to_numpy(dtype=bool)
    emb_tot_arr  = df_r["emb_bytes_total"].to_numpy(dtype=np.float64)

    # Old-trace item matrix (None for new traces)
    if old_trace:
        present_cols = [c for c in _ITEM_COLS_OLD if c in df_r.columns]
        item_mat = df_r[present_cols].to_numpy(dtype=np.int64) if present_cols else None
    else:
        item_mat = None

    all_lats   = []
    all_kv_hit = []

    for gpu_id, pos_list in assignments.items():
        pos = np.asarray(pos_list, dtype=np.int64)
        mm  = memory_models[gpu_id]

        if mode == "user_aware":
            lats, kv_hit = _sim_gpu_ua(
                pos, user_id_arr, seq_arr, kv_seq_arr,
                is_hot_arr, emb_tot_arr, mm, scheduler, gpu_id,
            )
        elif old_trace and item_mat is not None:
            lats, kv_hit = _sim_gpu_old(
                pos, item_mat, seq_arr, kv_seq_arr,
                is_hot_arr, emb_tot_arr, mm, mode,
            )
        else:
            lats, kv_hit = _sim_gpu_new(
                pos, user_id_arr, seq_arr, kv_seq_arr,
                is_hot_arr, emb_tot_arr, mm, mode,
            )

        if len(lats):
            all_lats.append(lats)
            all_kv_hit.append(kv_hit)

    lat    = np.concatenate(all_lats)   if all_lats   else np.zeros(1)
    kv_arr = np.concatenate(all_kv_hit) if all_kv_hit else np.zeros(1, dtype=bool)

    # Aggregate EMB/KV counters across all GPUs.
    total_emb_hits = total_emb_req = 0
    total_kv_hits  = total_kv_req  = 0
    for mm in memory_models.values():
        total_emb_hits += mm._emb_hits
        total_emb_req  += mm._emb_total
        total_kv_hits  += mm._kv_hits
        total_kv_req   += mm._kv_total
        mm.reset_stats()

    return {
        "window_id":           int(df_r["window_id"].iloc[0]),
        "n_requests":          int(len(lat)),
        "p50_latency_ms":      float(np.percentile(lat, 50)),
        "p99_latency_ms":      float(np.percentile(lat, 99)),
        "p999_latency_ms":     float(np.percentile(lat, 99.9)),
        "kv_hit_rate":         float(kv_arr.mean()),
        "emb_hit_rate":        total_emb_hits / max(total_emb_req, 1),
        "emb_partition_ratio": memory_models[0].emb_ratio,
        "hot_user_ratio":      float(df_r["is_hot"].mean()),
        "mean_seq_len":        float(df_r["seq_len"].mean()),
        "mean_kv_seq_len":     float(df_r["kv_seq_len"].mean()),
        "htod_bytes_total":    float(df_r["emb_bytes_total"].sum()),
    }
