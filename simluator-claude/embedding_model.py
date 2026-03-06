"""
Embedding Table Modeling Module
===============================
Responsibility: Embedding table size + lookup latency only.

Models embedding table memory footprint and lookup latency.

Used by:
  - partition_analysis
  - scheduler
  - memory simulator
  - latency simulator

Key models:
  - embedding table size
  - embedding lookup size
  - embedding lookup latency

Latency is modeled using a **GPU memory bandwidth model**:

    latency = bytes_read / GPU_bandwidth
"""

# GPU memory bandwidth (bytes per second). Example: A100 HBM.
GPU_MEMORY_BW = 1.6e12  # bytes per second (A100 HBM bandwidth)


def compute_embedding_table_size(
    num_embeddings: int,
    embedding_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Embedding table size in bytes.

    Formula:
        num_embeddings * embedding_dim * dtype_bytes

    Args:
        num_embeddings:  Number of rows in the table.
        embedding_dim:   Size of each embedding vector.
        dtype_bytes:     Bytes per element (e.g. 2 for fp16).

    Returns:
        Size in bytes.
    """
    return num_embeddings * embedding_dim * dtype_bytes


def compute_embedding_lookup_size(
    num_indices: int,
    embedding_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Bytes read from memory during one embedding lookup.

    Formula:
        num_indices * embedding_dim * dtype_bytes

    Args:
        num_indices:     Number of indices looked up (e.g. batch * sparse features).
        embedding_dim:   Size of each embedding vector.
        dtype_bytes:     Bytes per element.

    Returns:
        Bytes read from memory.
    """
    return num_indices * embedding_dim * dtype_bytes


def embedding_lookup_latency(bytes_read: int, gpu_bandwidth: float = GPU_MEMORY_BW) -> float:
    """Embedding lookup latency (ms) from memory bandwidth.

    Formula:
        latency_ms = (bytes_read / gpu_bandwidth) * 1000

    Args:
        bytes_read:      Bytes read from GPU memory.
        gpu_bandwidth:   GPU memory bandwidth in bytes per second.

    Returns:
        Latency in milliseconds.
    """
    return (bytes_read / gpu_bandwidth) * 1000.0


class EmbeddingModel:
    """Embedding table size and lookup latency model.

    Independent of any simulator; can be used by scheduler, memory simulator,
    and latency simulator.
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
        return compute_embedding_table_size(
            num_embeddings, self.embedding_dim, self.dtype_bytes
        )

    def lookup_size(self, num_indices: int) -> int:
        """Bytes read during one lookup (num_indices rows)."""
        return compute_embedding_lookup_size(
            num_indices, self.embedding_dim, self.dtype_bytes
        )

    def lookup_latency(self, num_indices: int) -> float:
        """Lookup latency (ms) for num_indices, from bandwidth model."""
        bytes_read = self.lookup_size(num_indices)
        return embedding_lookup_latency(bytes_read, self.gpu_bandwidth)


# Example usage:
#
#   embedding_model = EmbeddingModel(
#       embedding_dim=128,
#   )
#
#   table_bytes = embedding_model.table_size(100_000_000)
#   lookup_bytes = embedding_model.lookup_size(200)
#   lat_ms = embedding_model.lookup_latency(200)


def _unit_test():
    """Quick check: table size, lookup size, lookup latency."""
    model = EmbeddingModel(
        embedding_dim=512,
        dtype_bytes=2,
    )

    num_embeddings = 100_000_000
    num_indices = 200

    table_mb = model.table_size(num_embeddings) / (1024**2)
    lookup_kb = model.lookup_size(num_indices) / 1024
    latency_ms = model.lookup_latency(num_indices)

    print("EmbeddingModel unit test:")
    print(f"  table size:   {table_mb:.2f} MB")
    print(f"  lookup size:  {lookup_kb:.2f} KB")
    print(f"  lookup latency: {latency_ms:.4f} ms")

    # Consistency with standalone functions
    assert model.table_size(num_embeddings) == compute_embedding_table_size(
        num_embeddings, 512, 2
    )
    assert model.lookup_size(num_indices) == compute_embedding_lookup_size(
        num_indices, 512, 2
    )
    assert abs(
        model.lookup_latency(num_indices)
        - embedding_lookup_latency(model.lookup_size(num_indices))
    ) < 1e-9
    print("  (consistency checks passed)")


if __name__ == "__main__":
    _unit_test()
