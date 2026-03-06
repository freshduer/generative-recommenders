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
      - EMB: lookup_latency (hit) + (1 - emb_hit_rate) * full_miss_latency (PCIe)
      - Total: emb_latency + hot_req_share * kv_latency  (hot_req_share for workload mix)

    num_indices per request = seq_len * n_emb_tables (computed dynamically per call).
    This allows seq_len to be driven from a trace at runtime without changing the model.
    """

    def __init__(
        self,
        kv_model: "KVCacheModel",
        embedding_model: "EmbeddingModel",
        n_emb_tables: int,
        pcie_bw_gibps: float,
    ):
        """Initialize the latency model.

        Args:
            kv_model: KV cache size and latency model (hit/recompute).
            embedding_model: Embedding table and lookup latency model.
            n_emb_tables: Number of embedding tables; num_indices = seq_len * n_emb_tables.
            pcie_bw_gibps: PCIe bandwidth (GiB/s) used for full-miss transfer latency.
        """
        self.kv_model = kv_model
        self.embedding_model = embedding_model
        self.n_emb_tables = n_emb_tables
        self.pcie_bw_gibps = pcie_bw_gibps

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
        num_indices = int(seq_len) * self.n_emb_tables

        kv_hit = self.kv_model.hit_latency(seq_len)
        kv_recomp = self.kv_model.recompute_latency(seq_len)

        emb_lookup_hit = self.embedding_model.lookup_latency(num_indices)
        emb_full_miss_ms = (
            self.embedding_model.lookup_size(num_indices)
            / (self.pcie_bw_gibps * 1024**3)
            * 1000.0
        )

        kv_latency = (
            kv_hit_rate * kv_hit + (1.0 - kv_hit_rate) * kv_recomp
        )
        emb_latency = (
            emb_lookup_hit + (1.0 - emb_hit_rate) * emb_full_miss_ms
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
