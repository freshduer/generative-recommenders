"""
latency_model.py — End-to-end inference latency model for a single request.

Constants are derived from A100 measurements documented in latency_calibration.py.
Three operating modes:
  cpu_emb  — all embedding lookups from CPU memory (PCIe transfer every request)
  split55  — fixed 55% HBM to EMB; misses transferred from CPU; prefetch included
  rl       — demand-driven; only cache misses transferred; no prefetch waste
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# A100 hardware constants
# ---------------------------------------------------------------------------
HTOD_BW_GBPS           = 32.0    # PCIe 4.0 ×16 host-to-device bandwidth (GB/s)
HTOD_CONTENTION_THRESH = 4       # concurrent HTOD streams before congestion
HTOD_CONTENTION_FACTOR = 0.6     # bandwidth reduction under congestion

HBM_BW_GBPS = 2000.0            # A100 HBM2e (not used directly but for reference)

# ---------------------------------------------------------------------------
# HSTU attention timing (from configs.py: 5-layer, 4-head, qk_dim=128)
#
# Full recompute is O(seq²):
#   FLOPs = 5_layers × 2 × (2 × 4_heads × seq² × 32_head_dim)
#   At seq=15k on A100 (312 TFLOPS fp16, ~35% util): ~5.3 ms
#   Parameterised as:  t_recompute = ATTN_RECOMP_COEFF × (seq/1000)²
#   Coefficient: 5.27 / 15² = 0.0234 ms per (k-tokens)².
#
# KV cache hit is O(seq) — single new query token vs cached KV:
#   At seq=15k: ~0.0004 ms (negligible).  We use 0.02 ms/1K as floor.
# ---------------------------------------------------------------------------
ATTN_RECOMP_COEFF  = 0.0234   # ms per (k-tokens)², quadratic
T_ATTN_HIT_PER_1K = 0.02      # ms per 1k tokens — incremental (cache hit)

# ---------------------------------------------------------------------------
# Fixed overheads
# ---------------------------------------------------------------------------
T_DECODE   = 50 * 0.03   # 1.5 ms  (50 autoregressive tokens × 0.03 ms/token)
T_OVERHEAD = 0.5          # ms  (scheduling, kernel launch, etc.)


def compute_latency(
    emb_hit_b: float,
    emb_miss_b: float,
    kv_hit: bool,
    kv_seq_len: int,
    concurrent_htod: int,
    mode: str,
) -> float:
    """
    Compute end-to-end latency for a single inference request.

    Parameters
    ----------
    emb_hit_b : float
        Bytes of embedding data already in GPU HBM cache.
    emb_miss_b : float
        Bytes of embedding data that must be fetched from CPU.
    kv_hit : bool
        Whether the user's KV attention state is in GPU cache.
    kv_seq_len : int
        Length of the KV sequence = seq_len (HSTU caches full history).
    concurrent_htod : int
        Number of concurrent host-to-device DMA streams on this node.
    mode : str
        One of 'cpu_emb', 'split55', 'rl'.

    Returns
    -------
    float
        Total latency in milliseconds.
    """
    bw_gbps = HTOD_BW_GBPS
    if concurrent_htod > HTOD_CONTENTION_THRESH:
        bw_gbps *= HTOD_CONTENTION_FACTOR
    bw_bytes_per_ms = bw_gbps * 1e9 / 1000.0

    if mode == "cpu_emb":
        # Every request fetches all embeddings from CPU regardless of HBM state.
        total_emb_b = emb_hit_b + emb_miss_b
        t_emb = total_emb_b / bw_bytes_per_ms

    elif mode == "split55":
        # Only cache misses require PCIe transfer.
        t_emb = emb_miss_b / bw_bytes_per_ms
        # Prefetch over-fetches items not actually needed; accuracy degrades
        # with longer histories (longer sequences → more irrelevant prefetch).
        if emb_hit_b + emb_miss_b > 0:
            # Recover avg seq_len: total_emb_bytes / (n_tables * dim * bytes_per_elem)
            avg_seq = (emb_hit_b + emb_miss_b) / (8 * 512 * 2)
            prefetch_acc = max(0.40, 1.0 - 0.15 * np.log(max(avg_seq / 512, 1.0)))
        else:
            prefetch_acc = 1.0
        t_emb += emb_hit_b * (1.0 - prefetch_acc) / bw_bytes_per_ms

    else:  # rl — demand-driven, no wasted prefetch
        t_emb = emb_miss_b / bw_bytes_per_ms

    # KV attention cost.
    k_tokens = kv_seq_len / 1000.0
    if kv_hit:
        t_kv = k_tokens * T_ATTN_HIT_PER_1K
    else:
        t_kv = ATTN_RECOMP_COEFF * k_tokens * k_tokens   # O(seq²)

    return float(t_emb + t_kv + T_DECODE + T_OVERHEAD)
