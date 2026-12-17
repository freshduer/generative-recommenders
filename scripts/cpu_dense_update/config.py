"""Shared shapes and isolation knobs for CPU Green-KV rebuild."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class ModelConfig:
    layers: int = 5
    heads: int = 4
    head_dim: int = 128
    embedding_dim: int = 512
    max_len: int = 8192
    min_len: int = 16
    max_attn_len: int = 0
    contextual_seq_len: int = 0
    target_aware: bool = True
    page_tokens: int = 64

    @property
    def kv_bytes_per_token(self) -> int:
        # K and V, every layer, bf16 on the GPU slot.
        return self.layers * 2 * self.heads * self.head_dim * 2

    @property
    def width(self) -> int:
        """Token-major packed width: layers * 2 * heads * head_dim."""
        return self.layers * 2 * self.heads * self.head_dim

    @property
    def attn_alpha(self) -> float:
        return 1.0 / (self.head_dim**0.5)

    def clip(self, length: int) -> int:
        return int(min(self.max_len, max(self.min_len, int(length))))


@dataclass
class IsolationConfig:
    """Invariants that keep CPU rebuild off the GPU serve path.

    1. Serve stream never launches Green prefill.
    2. Serve stream never cudaStreamWaitEvent / synchronize the copy stream.
    3. H2D writes freshly allocated Green pages; live pointers flip only after
       Event.query() and only at an iteration boundary.
    4. A request that races a copy is served on Blue (SWR), never blocks.
    5. PCIe is rate-limited per switch so DMA does not starve serving H2D.
    6. CPU workers pin to the GPU-local NUMA node, leaving reserved serve cores.
    """

    cpu_threads: int = 16
    pin_numa_node: Optional[int] = None  # None = infer from the target GPU
    reserve_serve_cores: int = 4
    pcie_gbps: float = 12.0
    copy_bytes_per_ms: float = 8.0 * 1024**2  # ~8 MiB/ms ≈ 8 GB/s budget
    copy_chunk_bytes: int = 2 * 1024 * 1024
    host_queue_users: int = 256
    ring_slots: int = 32
    shadow_slots: int = 32  # alias of ring_slots, kept for older callers
    serve_batch: int = 8
    copy_chunk_users: int = 1
    sched_idle: bool = True
    rdt_l3_ways: Optional[int] = 4
    rdt_mba_pct: Optional[int] = 60


@dataclass
class PriorityConfig:
    """Tier + value density: score = E[req before retire] * dQ / measured_ms."""

    tau_s: float = 1800.0
    horizon_s: float = 3600.0
    cost_kind: str = "measured"  # attn | tokens | measured
    t_max_s: float = 3600.0
    dQ: float = 1.0
    boost_on_blue_hit: float = 4.0


@dataclass
class ControllerConfig:
    """Window-P99 AIMD over worker count and copy rate."""

    slo_ms: float = 20.0
    aimd_high: float = 0.8
    window_s: float = 1.0
    max_workers: int = 8
    min_workers: int = 1
    copy_min_gbps: float = 1.0
    copy_max_gbps: float = 12.0
    add_workers: int = 1
    dec_factor: float = 0.5


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    isolation: IsolationConfig = field(default_factory=IsolationConfig)
    priority: PriorityConfig = field(default_factory=PriorityConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    slo_ms: float = 20.0
    seed: int = 0
    device: str = "cuda:0"
    blue_retire_frac: float = 0.05
    last_layer_kv_only: bool = True
    hbm_pages: int = 8192
    host_pages: int = 16384
