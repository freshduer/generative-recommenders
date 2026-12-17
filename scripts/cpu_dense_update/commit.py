"""Generation-flip H2D: CPU writes a pinned ring; GPU serve never waits.

Fixes versus the first draft:
  * pin_memory() is actually called (`is_pinned()` is a method).
  * Each in-flight user owns dedicated Green pages; a 2-slot shadow no
    longer overwrites live KV after flip.
  * Blob layout is token-major [T, width], matching the page arena.
  * A full ring applies back-pressure to CPU workers instead of dropping
    the highest-priority finished jobs.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

import torch

from config import IsolationConfig, ModelConfig
from cpu_kernels.pack import as_token_major, kv_nbytes, page_count
from kv_pages import BlockTable, UserRecord, VersionTag


def _is_pinned(tensor: torch.Tensor) -> bool:
    fn = getattr(tensor, "is_pinned", None)
    if callable(fn):
        try:
            return bool(fn())
        except RuntimeError:
            return False
    return bool(fn)


@dataclass
class CommitJob:
    user: int
    epoch: int
    length: int
    slot: int
    snapshot_len: int
    version: VersionTag
    enq_s: float = field(default_factory=time.perf_counter)


@dataclass
class InFlight:
    job: CommitJob
    event: object
    pages: List[int]
    bytes: int


class PinnedRing:
    """Preallocated host slots. acquire() blocks when the ring is full."""

    def __init__(
        self,
        n_slots: int,
        max_len: int,
        width: int,
        dtype: torch.dtype,
        pin: bool,
    ) -> None:
        self.n_slots = int(n_slots)
        self.max_len = int(max_len)
        self.width = int(width)
        self.dtype = dtype
        buf = torch.empty(self.n_slots, self.max_len, self.width, dtype=dtype)
        if pin:
            try:
                buf = buf.pin_memory()
            except RuntimeError:
                pass
        self.data = buf
        self._free: List[int] = list(range(self.n_slots))
        self._cv = threading.Condition()

    def free_count(self) -> int:
        with self._cv:
            return len(self._free)

    def acquire(self, timeout: Optional[float] = None) -> Optional[int]:
        with self._cv:
            if not self._free:
                self._cv.wait(timeout=timeout)
            if not self._free:
                return None
            return self._free.pop()

    def release(self, slot: int) -> None:
        with self._cv:
            self._free.append(int(slot))
            self._cv.notify()

    def view(self, slot: int, length: int) -> torch.Tensor:
        return self.data[int(slot), : int(length)]


class AsyncCommitter:
    """Copy-only CUDA stream + per-switch PCIe budget. Serve never joins."""

    def __init__(
        self,
        device: torch.device,
        model: ModelConfig,
        isolation: IsolationConfig,
        store,
        n_users: int = 4096,
        max_len: Optional[int] = None,
        pages: Optional[BlockTable] = None,
    ) -> None:
        self.device = device
        self.model = model
        self.iso = isolation
        self.store = store
        self.pages = pages
        self.max_len = int(max_len or model.max_len)
        dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.dtype = dtype
        pin = device.type == "cuda"
        slots = int(isolation.ring_slots or isolation.shadow_slots or 32)
        self.ring = PinnedRing(slots, self.max_len, model.width, dtype, pin=pin)
        self._queue: Deque[CommitJob] = deque()
        self._lock = threading.Lock()
        self._inflight: List[InFlight] = []
        self._bytes_window = 0.0
        self._window_t = time.perf_counter()
        self.copy_gbps = isolation.pcie_gbps
        self.submitted = 0
        self.published = 0
        self.dropped = 0  # kept at 0; we back-pressure instead
        self.bytes_copied = 0
        self.copy_stream: Optional[torch.cuda.Stream] = None
        if device.type == "cuda":
            try:
                self.copy_stream = torch.cuda.Stream(device=device, priority=0)
            except Exception:
                self.copy_stream = torch.cuda.Stream(device=device)

    def rebind_ring(self) -> None:
        """Reallocate after NUMA pin so first-touch is GPU-local."""
        pin = self.device.type == "cuda"
        self.ring = PinnedRing(
            self.ring.n_slots, self.max_len, self.model.width, self.dtype, pin=pin
        )

    def pending(self) -> int:
        with self._lock:
            return len(self._queue) + len(self._inflight)

    def backpressured(self) -> bool:
        return self.ring.free_count() == 0

    def acquire_slot(self, timeout: Optional[float] = 0.05) -> Optional[int]:
        return self.ring.acquire(timeout=timeout)

    def release_slot(self, slot: int) -> None:
        self.ring.release(slot)

    def slot_view(self, slot: int, length: int) -> torch.Tensor:
        return self.ring.view(slot, length)

    def submit(
        self,
        user: int,
        epoch: int,
        length: int,
        host_blob=None,
        slot: Optional[int] = None,
        snapshot_len: Optional[int] = None,
        version: Optional[VersionTag] = None,
    ) -> bool:
        """Accept either a pre-acquired slot or a host blob (copied into a slot)."""
        snap = int(snapshot_len if snapshot_len is not None else length)
        tag = version or VersionTag(int(epoch), 0, int(epoch))
        if slot is None:
            if host_blob is None:
                raise ValueError("submit needs a slot or a host blob")
            slot = self.ring.acquire(timeout=1.0)
            if slot is None:
                return False
            packed = as_token_major(host_blob)[: int(length)]
            if packed.dtype != self.dtype:
                packed = packed.to(dtype=self.dtype)
            if packed.device.type != "cpu":
                packed = packed.cpu()
            if self.device.type == "cuda" and not _is_pinned(packed):
                packed = packed.contiguous()
            self.ring.view(slot, length).copy_(packed)
        job = CommitJob(int(user), int(epoch), int(length), int(slot), snap, tag)
        with self._lock:
            self._queue.append(job)
            self.submitted += 1
        return True

    def _budget_ok(self, nbytes: int) -> bool:
        now = time.perf_counter()
        elapsed_ms = max((now - self._window_t) * 1000.0, 1e-3)
        budget = max(self.copy_gbps, 0.1) * 1e9 / 1000.0
        self._bytes_window = max(0.0, self._bytes_window - elapsed_ms * budget)
        self._window_t = now
        chunk = max(int(self.iso.copy_chunk_bytes), 1)
        return self._bytes_window + min(nbytes, chunk) <= budget * 8.0

    def poll(self) -> int:
        flipped = 0
        still: List[InFlight] = []
        for item in self._inflight:
            done = True
            if item.event is not None:
                done = bool(item.event.query())
            if done:
                self._publish(item)
                self.ring.release(item.job.slot)
                self.published += 1
                self.bytes_copied += item.bytes
                flipped += 1
            else:
                still.append(item)
        self._inflight = still

        if self.copy_stream is None or self.pages is None or self.device.type != "cuda":
            with self._lock:
                while self._queue:
                    job = self._queue.popleft()
                    self._publish_host(job)
                    self.ring.release(job.slot)
                    self.published += 1
                    flipped += 1
            return flipped

        while True:
            with self._lock:
                if not self._queue:
                    break
                job = self._queue[0]
            nbytes = kv_nbytes(job.length, self.model.layers, self.model.heads, self.model.head_dim, elem=2)
            if not self._budget_ok(nbytes):
                break
            pages = self.pages.alloc_pages(job.length, "gpu")
            if pages is None:
                break
            with self._lock:
                self._queue.popleft()
            self._issue(job, pages, nbytes)
        return flipped

    def _publish(self, item: InFlight) -> None:
        job = item.job
        rec = UserRecord(
            user=job.user,
            epoch=job.epoch,
            snapshot_len=job.snapshot_len,
            live_len=job.snapshot_len,
            tier="gpu",
            pages=item.pages,
            version=job.version,
        )
        if self.pages is not None:
            self.pages.submit_flip(rec)
        elif hasattr(self.store, "publish"):
            self.store.publish(job.user, job.epoch, job.length, 0)

    def _publish_host(self, job: CommitJob) -> None:
        if self.pages is None:
            if hasattr(self.store, "publish"):
                self.store.publish(job.user, job.epoch, job.length, 0)
            return
        pages = self.pages.alloc_pages(job.length, "host")
        if pages is None:
            rec = UserRecord(
                user=job.user,
                epoch=job.epoch,
                snapshot_len=job.snapshot_len,
                live_len=job.snapshot_len,
                tier="host",
                pages=[],
                version=job.version,
            )
            self.pages.submit_flip(rec)
            return
        self.pages.write_host(pages, self.ring.view(job.slot, job.length), job.length)
        rec = UserRecord(
            user=job.user,
            epoch=job.epoch,
            snapshot_len=job.snapshot_len,
            live_len=job.snapshot_len,
            tier="host",
            pages=pages,
            version=job.version,
        )
        self.pages.submit_flip(rec)

    def _issue(self, job: CommitJob, pages: List[int], nbytes: int) -> None:
        assert self.copy_stream is not None and self.pages is not None
        page = self.model.page_tokens
        src_full = self.ring.view(job.slot, job.length)
        if src_full.dtype != self.pages.dtype:
            # Already allocated as self.dtype; keep a typed view.
            pass
        if not _is_pinned(src_full) and self.device.type == "cuda":
            # Ring is created pinned; a stray pageable view would serialize.
            src_full = src_full.contiguous()
        event = torch.cuda.Event()
        chunk = max(int(self.iso.copy_chunk_bytes), page * self.model.width * 2)
        copied = 0
        with torch.cuda.stream(self.copy_stream):
            for index, page_id in enumerate(pages):
                lo = index * page
                hi = min(lo + page, job.length)
                src = src_full[lo:hi]
                dst = self.pages.hbm.view(page_id)
                take = hi - lo
                dst[:take].copy_(src, non_blocking=True)
                if take < page:
                    dst[take:].zero_()
                copied += take * self.model.width * src.element_size()
                if copied >= chunk:
                    copied = 0
            event.record(self.copy_stream)
        self._bytes_window += nbytes
        self._inflight.append(InFlight(job=job, event=event, pages=pages, bytes=nbytes))

    def drain(self, timeout_s: float = 2.0) -> None:
        deadline = time.perf_counter() + timeout_s
        while (self.pending() > 0) and time.perf_counter() < deadline:
            self.poll()
            time.sleep(0.001)
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
            self.poll()
        if self.pages is not None:
            self.pages.apply_flips()
