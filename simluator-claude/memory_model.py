"""
GPU Memory Allocation Model
===========================
Responsibility: GPU memory budgeting and partition logic only (no latency).

Models GPU memory partition between:

    - KV cache
    - Embedding tables

Used by the simulator to analyze the trade-off between:

    KV hit rate
    Embedding hit rate

under limited GPU memory capacity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kv_cache_model import KVCacheModel


class MemoryModel:
    """GPU memory budget and partition between KV cache and embedding tables."""

    def __init__(
        self,
        gpu_total_gb: float,
        model_overhead_gb: float,
    ):
        """Initialize memory model.

        Args:
            gpu_total_gb: Total GPU memory in GB.
            model_overhead_gb: Memory reserved for model weights and other overhead (GB).
        """
        self.gpu_total_gb = gpu_total_gb
        self.model_overhead_gb = model_overhead_gb
        self.available_gb = gpu_total_gb - model_overhead_gb

    def partition(self, alpha: float) -> tuple[float, float]:
        """Split available GPU memory between embedding and KV cache.

        Args:
            alpha: Fraction of available memory allocated to embedding tables
                   (0 <= alpha <= 1). The remainder (1 - alpha) goes to KV cache.

        Returns:
            (embedding_memory_gb, kv_memory_gb).
        """
        emb = self.available_gb * alpha
        kv = self.available_gb * (1.0 - alpha)
        return (emb, kv)

    def kv_capacity(
        self,
        kv_model: "KVCacheModel",
        seq_len: float,
        alpha: float,
    ) -> float:
        """Number of users whose KV caches fit in the KV memory budget.

        Args:
            kv_model: KV cache size model (e.g. KVCacheModel).
            seq_len: Sequence length (tokens) per user.
            alpha: Embedding memory fraction; (1 - alpha) * available_gb is KV budget.

        Returns:
            Number of users that fit (float; may be fractional).
        """
        _, kv_memory_gb = self.partition(alpha)
        kv_per_user_gb = kv_model.size(seq_len) / (1024**3)
        if kv_per_user_gb <= 0:
            return 0.0
        return kv_memory_gb / kv_per_user_gb

    def embedding_capacity(
        self,
        table_size_gb: float,
        alpha: float,
    ) -> float:
        """Fraction of the embedding table that fits in the embedding memory budget.

        Args:
            table_size_gb: Full embedding table size in GB.
            alpha: Embedding memory fraction; alpha * available_gb is embedding budget.

        Returns:
            Coverage fraction in [0, inf). Values > 1 mean the table fits entirely.
        """
        embedding_memory_gb, _ = self.partition(alpha)
        if table_size_gb <= 0:
            return 0.0
        return embedding_memory_gb / table_size_gb


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
def _example():
    memory = MemoryModel(
        gpu_total_gb=80,
        model_overhead_gb=20,
    )
    emb_gb, kv_gb = memory.partition(alpha=0.3)
    print("MemoryModel example (alpha=0.3):")
    print(f"  available: {memory.available_gb:.1f} GB")
    print(f"  embedding: {emb_gb:.1f} GB")
    print(f"  kv:        {kv_gb:.1f} GB")


if __name__ == "__main__":
    _example()
