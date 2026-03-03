"""
node_simulator.py -- Per-window simulation engine (vectorised, fast).

EMB cache: LRU per-GPU, item-level (carries state across windows).
KV cache:  Analytical hit-rate model driven by hot_user_pct, emb_ratio,
           and scheduling mode (stored in MemoryModel).
           No per-user LRU — hit probability sampled per request.

EMB latency formula by mode:
  cpu_emb    — all embeddings fetched from CPU, no GPU cache.
  split55    — only misses fetched; hit entries still incur prefetch penalty
               (prefetch accuracy degrades with long seq_len).
  split55_gr — demand-driven: only misses fetched, no prefetch waste.
  rl         — demand-driven: only misses fetched, no prefetch waste.

KV latency uses kv_seq_len (512–8192 tokens), NOT the EMB seq_len.

Bandwidth contention:
  PCIe 4.0 ×16 = 32 GB/s.  At realistic request rates (60–240 req/s per GPU)
  the peak HTOD demand is 6–24 GB/s, well below saturation.  Contention fires
  only when bandwidth demand exceeds 70% of link capacity.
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
WINDOW_SEC    = 30.0   # seconds per window (mirrors synthesize_trace.py)

ITEM_COLS = [f"item_{i}" for i in range(8)]


# ---------------------------------------------------------------------------
# Window loader
# ---------------------------------------------------------------------------

def load_window(dataset: str, scenario: str, window_idx: int) -> pd.DataFrame:
    path = TRACES_DIR / dataset / scenario / f"window_{window_idx:03d}.parquet"
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Vectorised per-GPU simulation
# ---------------------------------------------------------------------------

def _sim_gpu(
    pos:        np.ndarray,    # positional indices into window arrays
    item_mat:   np.ndarray,    # (N_window, 8) item IDs
    seq_arr:    np.ndarray,    # (N_window,) int64 — EMB seq_len
    kv_seq_arr: np.ndarray,    # (N_window,) int64 — KV seq_len  (FIX: was using seq_arr)
    is_hot:     np.ndarray,    # (N_window,) bool
    emb_tot:    np.ndarray,    # (N_window,) float64
    mm:         MemoryModel,
    mode:       str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one GPU's batch.  Returns (latencies_ms, kv_hit_arr).
    """
    n = len(pos)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=bool)

    # ---------------------------------------------------------------- KV hits (analytical)
    kv_hit = mm.sample_kv_hits(is_hot[pos])

    # ---------------------------------------------------------------- EMB cache
    if mode == "cpu_emb":
        # B1: no GPU EMB cache — all embeddings fetched from CPU.
        emb_miss_b = emb_tot[pos].copy()
        emb_hit_b  = np.zeros(n, dtype=np.float64)
        bytes_to_transfer = emb_miss_b  # all bytes cross PCIe

    else:
        # B2 / B2.5 / B3: GPU EMB LRU cache — only misses cross PCIe.
        gi_items  = item_mat[pos]                                   # (n, 8)
        per_tbl_v = (seq_arr[pos] * 512 * 2).astype(np.float64)    # (n,)

        flat_ids = gi_items.ravel()                                 # (n*8,) int64
        hit_flat = mm.emb_cache.isin_fast(flat_ids)
        hit_mat  = hit_flat.reshape(n, 8)

        emb_hit_b  = hit_mat.sum(axis=1)    * per_tbl_v
        emb_miss_b = (~hit_mat).sum(axis=1) * per_tbl_v

        mm._emb_hits  += int(hit_flat.sum())
        mm._emb_total += int(n * 8)

        # Populate cache with missed items (preserves cross-window warm state).
        missed_items = flat_ids[~hit_flat]
        miss_bytes   = np.repeat(per_tbl_v, 8)[~hit_flat]
        cached_keys  = mm.emb_cache.key_set
        seen = set()
        for iid, sz in zip(missed_items.tolist(), miss_bytes.tolist()):
            if iid not in seen and iid not in cached_keys:
                mm.emb_cache.put(iid, sz)
                seen.add(iid)

        bytes_to_transfer = emb_miss_b   # for bandwidth utilisation estimate

    # ---------------------------------------------------------------- Bandwidth contention
    # Use bandwidth-utilisation model (Little's law proxy):
    #   demand_gbps = total_bytes_to_transfer / WINDOW_SEC / 1e9
    # Contention fires only when demand > 70% of PCIe capacity.
    # At realistic rates (cpu_emb burst: ~5 GB/s = 16%), this never fires.
    bw_demand_gbps = float(bytes_to_transfer.sum()) / WINDOW_SEC / 1e9
    bw = HTOD_BW_GBPS * (HTOD_CONTENTION_FACTOR if bw_demand_gbps > HTOD_BW_GBPS * 0.70 else 1.0)
    bpms = bw * 1e9 / 1000.0   # bytes per ms

    # ---------------------------------------------------------------- EMB latency
    if mode == "cpu_emb":
        t_emb = emb_miss_b / bpms

    elif mode == "split55":
        # B2: misses transferred + prefetch penalty on cached hits.
        # Prefetch accuracy degrades with long sequences (more irrelevant entries).
        t_emb   = emb_miss_b / bpms
        total_b = emb_hit_b + emb_miss_b
        nonzero = total_b > 0
        avg_seq = np.where(nonzero, total_b / (8 * 512 * 2), 1.0)
        pf_acc  = np.maximum(0.40, 1.0 - 0.15 * np.log(np.maximum(avg_seq / 512, 1.0)))
        t_emb  += emb_hit_b * (1.0 - pf_acc) / bpms

    else:
        # B2.5 (split55_gr) + B3 (rl): demand-driven, zero prefetch waste.
        t_emb = emb_miss_b / bpms

    # ---------------------------------------------------------------- KV attention latency
    # FIX: use kv_seq_arr (512–8192 tokens), NOT seq_arr (10k–15k tokens).
    k_tokens = kv_seq_arr[pos].astype(np.float64) / 1000.0
    t_kv = np.where(
        kv_hit,
        k_tokens * T_ATTN_HIT_PER_1K,              # O(seq)  — incremental
        ATTN_RECOMP_COEFF * k_tokens * k_tokens,   # O(seq²) — full recompute
    )

    return t_emb + t_kv + T_DECODE + T_OVERHEAD, kv_hit


# ---------------------------------------------------------------------------
# Core simulation function
# ---------------------------------------------------------------------------

def simulate_window(
    window_df:     pd.DataFrame,
    memory_models: dict,
    mode:          str,
) -> dict:
    """Simulate all requests in one window across all logical GPUs."""
    assignments = assign_requests(window_df, mode, memory_models)

    df_r         = window_df.reset_index(drop=True)
    item_mat     = df_r[ITEM_COLS].to_numpy()
    seq_arr      = df_r["seq_len"].to_numpy(dtype=np.int64)
    kv_seq_arr   = df_r["kv_seq_len"].to_numpy(dtype=np.int64)   # FIX: extract separately
    is_hot_arr   = df_r["is_hot"].to_numpy(dtype=bool)
    emb_tot_arr  = df_r["emb_bytes_total"].to_numpy(dtype=np.float64)

    all_lats   = []
    all_kv_hit = []
    for gpu_id, pos_list in assignments.items():
        pos  = np.asarray(pos_list, dtype=np.int64)
        lats, kv_hit = _sim_gpu(
            pos, item_mat, seq_arr, kv_seq_arr, is_hot_arr,
            emb_tot_arr, memory_models[gpu_id], mode,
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
        "mean_kv_seq_len":     float(df_r["kv_seq_len"].mean()),   # FIX: was using seq_len
        "htod_bytes_total":    float(df_r["emb_bytes_total"].sum()),
    }
