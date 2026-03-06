"""
End-to-End Latency Model
========================

Composes KV cache and embedding lookup into a single request latency model.

This module is independent of the partition/simulator script. It depends only on:
  - KVCacheModel (KV hit/recompute latency)
  - EmbeddingModel (embedding lookup latency)

Responsibilities:
  - Combine KV hit/recompute latency by KV hit rate
  - Combine embedding hit/miss latency by embedding hit rate
  - Optionally weight KV latency by hot-request share (workload mix)
  - Expose request_latency(seq_len, kv_hit_rate, emb_hit_rate, ...) for use by
    experiment runners (e.g. partition_analysis)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embedding_model import EmbeddingModel
    from kv_cache_model import KVCacheModel


class LatencyModel:
    """End-to-end request latency model composed from KV and embedding models.

    Computes latency as:
      - KV:  kv_hit_rate * hit_latency(seq_len) + (1 - kv_hit_rate) * recompute_latency(seq_len)
      - EMB: lookup_latency (hit) + (1 - emb_hit_rate) * full_miss_latency (e.g. PCIe)
      - Total: emb_latency + hot_req_share * kv_latency  (hot_req_share for workload mix)
    """

    def __init__(
        self,
        kv_model: "KVCacheModel",
        embedding_model: "EmbeddingModel",
        emb_num_indices: int,
        emb_full_miss_latency_ms: float,
    ):
        """Initialize the latency model.

        Args:
            kv_model: KV cache size and latency model (hit/recompute).
            embedding_model: Embedding table and lookup latency model.
            emb_num_indices: Number of embedding indices per request (for lookup_latency).
            emb_full_miss_latency_ms: Latency (ms) when embedding is fully missed (e.g. PCIe transfer).
        """
        self.kv_model = kv_model
        self.embedding_model = embedding_model
        self.emb_num_indices = emb_num_indices
        self.emb_full_miss_latency_ms = emb_full_miss_latency_ms

    def request_latency(
        self,
        seq_len: float,
        kv_hit_rate: float,
        emb_hit_rate: float,
        hot_req_share: float = 1.0,
    ) -> float:
        """Compute end-to-end request latency (ms).

        Args:
            seq_len: Sequence length (tokens).
            kv_hit_rate: Fraction of requests that hit KV cache (0–1).
            emb_hit_rate: Fraction of requests that hit embedding cache (0–1).
            hot_req_share: Fraction of requests from hot users; KV cost is weighted by this (default 1.0).

        Returns:
            Total latency in milliseconds.
        """
        components = self.request_latency_components(
            seq_len, kv_hit_rate, emb_hit_rate, hot_req_share
        )
        return components["lat"]

    def request_latency_components(
        self,
        seq_len: float,
        kv_hit_rate: float,
        emb_hit_rate: float,
        hot_req_share: float = 1.0,
    ) -> dict:
        """Compute end-to-end latency and its components (for analysis/plotting).

        Args:
            seq_len: Sequence length (tokens).
            kv_hit_rate: KV cache hit rate (0–1).
            emb_hit_rate: Embedding cache hit rate (0–1).
            hot_req_share: Hot-request share for KV weighting (default 1.0).

        Returns:
            Dict with keys: lat, lat_emb, lat_kv_weighted, emb_hit, kv_hit.
        """
        kv_hit = self.kv_model.hit_latency(seq_len)
        kv_recomp = self.kv_model.recompute_latency(seq_len)

        emb_lookup_hit = self.embedding_model.lookup_latency(self.emb_num_indices)

        kv_latency = (
            kv_hit_rate * kv_hit + (1.0 - kv_hit_rate) * kv_recomp
        )
        emb_latency = (
            emb_lookup_hit + (1.0 - emb_hit_rate) * self.emb_full_miss_latency_ms
        )

        lat_kv_weighted = hot_req_share * kv_latency
        lat = emb_latency + lat_kv_weighted

        return {
            "lat": lat,
            "lat_emb": emb_latency,
            "lat_kv_weighted": lat_kv_weighted,
            "emb_hit": emb_hit_rate,
            "kv_hit": kv_hit_rate,
        }
