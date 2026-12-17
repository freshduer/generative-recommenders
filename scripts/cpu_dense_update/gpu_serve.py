"""GPU inference only. No Green prefill on the serve stream.

Isolation is about streams, copy engines, and host-side interference.
Each request does a real H2D of features, then a captured GEMM graph
that touches cached KV. GPU-bg prefill is a larger GEMM on a second
compute stream. CPU-copy is chunked H2D on a copy-only stream that the
serve stream never waits on.
"""

from __future__ import annotations

import time
from typing import Callable, List, Optional

import torch

from config import IsolationConfig, ModelConfig


class GpuInference:
    def __init__(
        self,
        cfg: ModelConfig,
        iso: IsolationConfig,
        device: str = "cuda:0",
    ) -> None:
        self.cfg = cfg
        self.iso = iso
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        major, _ = torch.cuda.get_device_capability(self.device)
        self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.serve_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self.bg_stream = torch.cuda.Stream(device=self.device, priority=0)
        self.batch = iso.serve_batch
        width = cfg.heads * cfg.head_dim
        feat = self.batch * cfg.embedding_dim
        self.host_feat = torch.randn(feat, dtype=self.dtype).pin_memory()
        self.dev_feat = torch.empty(feat, device=self.device, dtype=self.dtype)
        self.x = torch.randn(self.batch, cfg.embedding_dim, device=self.device, dtype=self.dtype)
        self.w_append = torch.randn(
            cfg.embedding_dim, cfg.embedding_dim, device=self.device, dtype=self.dtype
        )
        self.kv = torch.randn(self.batch, 2048, width, device=self.device, dtype=self.dtype)
        self.w_prefill = torch.randn(4096, 4096, device=self.device, dtype=self.dtype)
        self.x_prefill = torch.randn(4096, 4096, device=self.device, dtype=self.dtype)
        self.blue_graph = self._capture(self._append)
        self.green_graph = self.blue_graph
        self._bg_busy = False
        self._bg_end = torch.cuda.Event()

    def _append(self) -> None:
        y = self.x @ self.w_append
        self.x.copy_(y + self.kv.mean(dim=1)[:, : self.cfg.embedding_dim])

    def _prefill(self) -> None:
        self.x_prefill.copy_(self.x_prefill @ self.w_prefill)

    def _capture(self, fn) -> torch.cuda.CUDAGraph:
        with torch.cuda.stream(self.serve_stream):
            for _ in range(4):
                fn()
        self.serve_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.serve_stream):
            fn()
        return graph

    def serve(self, epoch: str = "blue") -> None:
        with torch.cuda.stream(self.serve_stream):
            self.dev_feat.copy_(self.host_feat, non_blocking=True)
            self.blue_graph.replay()

    def issue_gpu_prefill(self) -> bool:
        if self._bg_busy and not self._bg_end.query():
            return False
        self._bg_busy = True
        with torch.cuda.stream(self.bg_stream):
            self._prefill()
            self._bg_end.record(self.bg_stream)
        return True

    def poll_gpu_prefill(self) -> None:
        if self._bg_busy and self._bg_end.query():
            self._bg_busy = False


def harvest_serve(
    server: GpuInference,
    *,
    seconds: float,
    epoch: str,
    bg: str = "none",
    copy_fn: Optional[Callable[[], None]] = None,
    cpu_fn: Optional[Callable[[], None]] = None,
    ring: int = 32,
    open_loop_qps: float = 0.0,
) -> List[float]:
    """Host-side end-to-end times. Optional open-loop arrivals."""
    times: List[float] = []
    torch.cuda.synchronize(server.device)
    wall0 = time.perf_counter()
    next_launch = wall0
    gap = (1.0 / open_loop_qps) if open_loop_qps > 0 else 0.0
    while time.perf_counter() - wall0 < seconds:
        if bg == "gpu":
            server.issue_gpu_prefill()
            server.poll_gpu_prefill()
        if copy_fn is not None:
            copy_fn()
        if cpu_fn is not None:
            cpu_fn()
        now = time.perf_counter()
        if gap > 0 and now < next_launch:
            time.sleep(min(next_launch - now, 0.0002))
        t0 = time.perf_counter()
        server.serve(epoch)
        server.serve_stream.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        if gap > 0:
            next_launch += gap
            if next_launch < time.perf_counter() - 4 * gap:
                next_launch = time.perf_counter()
    return times
