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

_SEQ_REF = 14_000
_LAT_KV_HIT_REF = 2.0       # ms at _SEQ_REF
_LAT_KV_RECOMP_REF = 10.0   # ms at _SEQ_REF


class KVCacheModel:
    """Sequence-length aware KV cache size and latency model.

    Independent of any simulator; can be used by scheduler, memory simulator,
    and latency simulator.
    """

    seq_ref: int = _SEQ_REF  # reference sequence length for latency calibration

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
        return _LAT_KV_HIT_REF * (seq_len / _SEQ_REF)

    def recompute_latency(self, seq_len: float) -> float:
        """KV recompute latency (ms). Linear in seq_len."""
        return _LAT_KV_RECOMP_REF * (seq_len / _SEQ_REF)

    def to_config(self) -> dict[str, Any]:
        """Config dict compatible with legacy callers."""
        return {
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "dtype_bytes": self.dtype_bytes,
        }


def _unit_test():
    """Quick check at seq_len=14000: size ~41 MB, hit ~2.0 ms, recomp ~10.0 ms."""
    kv = KVCacheModel(num_layers=6, num_heads=4, head_dim=64, dtype_bytes=2)
    seq = kv.seq_ref
    print("KVCacheModel unit test (seq_len=14000):")
    print(f"  size:    {kv.size(seq) / (1024**2):.2f} MB")
    print(f"  hit:     {kv.hit_latency(seq):.2f} ms")
    print(f"  recomp:  {kv.recompute_latency(seq):.2f} ms")


if __name__ == "__main__":
    _unit_test()

