"""
KV Cache Modeling Module
========================
Responsibility: KV cache size + KV latency formulas only (hit and recompute).
Sequence-length aware KV cache size and latency model for reuse by:
  - partition_analysis (latency/memory simulator)
  - scheduler
  - memory simulator

Size: num_layers * num_heads * seq_len * head_dim * 2 (K+V) * dtype_bytes.
Latency: linear scaling with seq_len from empirical reference points.
"""

from typing import Any

# Reference sequence length and measured latencies (empirical profiling)
SEQ_REF = 14_000
LAT_KV_HIT_REF = 2.0       # ms at SEQ_REF
LAT_KV_RECOMP_REF = 10.0   # ms at SEQ_REF


def compute_kv_cache_size(seq_len: float, config: dict[str, Any]) -> int:
    """KV cache size in bytes.

    Formula:
        num_layers * num_heads * seq_len * head_dim * 2 (K+V) * dtype_bytes

    Args:
        seq_len:  Sequence length (tokens).
        config:   Dict with num_layers, num_heads, head_dim, dtype_bytes.

    Returns:
        Size in bytes.
    """
    n_layers = config["num_layers"]
    n_heads = config["num_heads"]
    head_dim = config["head_dim"]
    dtype_bytes = config.get("dtype_bytes", 2)
    return int(
        n_layers * n_heads * seq_len * head_dim * 2 * dtype_bytes
    )


def kv_hit_latency(seq_len: float) -> float:
    """KV cache hit latency (ms). Scales linearly with seq_len."""
    return LAT_KV_HIT_REF * (seq_len / SEQ_REF)


def kv_recompute_latency(seq_len: float) -> float:
    """KV recompute latency (ms). Scales linearly with seq_len."""
    return LAT_KV_RECOMP_REF * (seq_len / SEQ_REF)


class KVCacheModel:
    """Sequence-length aware KV cache size and latency model.

    Independent of any simulator; can be used by scheduler, memory simulator,
    and latency simulator.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype_bytes: int = 2,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype_bytes = dtype_bytes

    def size(self, seq_len: float) -> int:
        """KV cache size in bytes for the given sequence length."""
        return (
            self.num_layers
            * self.num_heads
            * int(seq_len)
            * self.head_dim
            * 2
            * self.dtype_bytes
        )

    def hit_latency(self, seq_len: float) -> float:
        """KV cache hit latency (ms). Linear in seq_len."""
        return LAT_KV_HIT_REF * (seq_len / SEQ_REF)

    def recompute_latency(self, seq_len: float) -> float:
        """KV recompute latency (ms). Linear in seq_len."""
        return LAT_KV_RECOMP_REF * (seq_len / SEQ_REF)

    def to_config(self) -> dict[str, Any]:
        """Config dict for compute_kv_cache_size(seq_len, config)."""
        return {
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "dtype_bytes": self.dtype_bytes,
        }


def _unit_test():
    """Quick check at seq_len=14000: size ~86 MB (or ~41 MB for head_dim=64), hit ~2.0 ms."""
    kv_model = KVCacheModel(
        num_layers=6,
        num_heads=4,
        head_dim=64,
        dtype_bytes=2,
    )
    seq_len = 14_000
    size_mb = kv_model.size(seq_len) / (1024**2)
    hit_ms = kv_model.hit_latency(seq_len)
    recomp_ms = kv_model.recompute_latency(seq_len)
    print("KVCacheModel unit test (seq_len=14000):")
    print(f"  size:    {size_mb:.2f} MB")
    print(f"  hit:     {hit_ms:.2f} ms")
    print(f"  recomp:  {recomp_ms:.2f} ms")
    # Consistency with compute_kv_cache_size
    config = kv_model.to_config()
    assert compute_kv_cache_size(seq_len, config) == kv_model.size(seq_len)
    assert abs(kv_hit_latency(seq_len) - hit_ms) < 1e-9
    assert abs(kv_recompute_latency(seq_len) - recomp_ms) < 1e-9
    print("  (consistency checks passed)")


if __name__ == "__main__":
    _unit_test()
