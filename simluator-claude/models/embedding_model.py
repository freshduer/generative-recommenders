"""
Embedding Table Modeling Module
===============================
Responsibility: Embedding table size + lookup latency only.

Latency is modeled using a GPU memory bandwidth model:

    latency = bytes_read / gpu_bandwidth

Used by:
  - latency_model (composed into LatencyModel)
  - partition_analysis (via LatencyModel)
"""

# A100 HBM bandwidth in bytes/s; overridden by calibration in _build_models
GPU_MEMORY_BW = 1.6e12


class EmbeddingModel:
    """Embedding table size and lookup latency model.

    Independent of any simulator; composed into LatencyModel for end-to-end use.
    """

    def __init__(
        self,
        embedding_dim: int,
        dtype_bytes: int = 2,
        gpu_bandwidth: float = GPU_MEMORY_BW,
    ):
        self.embedding_dim = embedding_dim
        self.dtype_bytes = dtype_bytes
        self.gpu_bandwidth = gpu_bandwidth

    def table_size(self, num_embeddings: int) -> int:
        """Total embedding table size in bytes."""
        return num_embeddings * self.embedding_dim * self.dtype_bytes

    def lookup_size(self, num_indices: int) -> int:
        """Bytes read from memory during one lookup (num_indices rows)."""
        return num_indices * self.embedding_dim * self.dtype_bytes

    def lookup_latency(self, num_indices: int) -> float:
        """Lookup latency (ms) for num_indices rows, from bandwidth model."""
        return (self.lookup_size(num_indices) / self.gpu_bandwidth) * 1000.0


def _unit_test():
    model = EmbeddingModel(embedding_dim=512, dtype_bytes=2)
    num_embeddings = 100_000_000
    num_indices = 200
    print("EmbeddingModel unit test:")
    print(f"  table size:     {model.table_size(num_embeddings) / (1024**2):.2f} MB")
    print(f"  lookup size:    {model.lookup_size(num_indices) / 1024:.2f} KB")
    print(f"  lookup latency: {model.lookup_latency(num_indices):.4f} ms")


if __name__ == "__main__":
    _unit_test()

