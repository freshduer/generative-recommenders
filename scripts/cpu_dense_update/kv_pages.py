"""Paged Blue/Green KV, iteration-boundary flip, epoch reclaim, catch-up."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set

import torch

from config import ModelConfig
from cpu_kernels.pack import as_token_major, page_count


@dataclass
class VersionTag:
    theta_epoch: int
    emb_version: int
    adapter_epoch: int


@dataclass
class UserRecord:
    user: int
    epoch: int
    snapshot_len: int
    live_len: int
    tier: str  # "gpu" | "host"
    pages: List[int]
    version: VersionTag
    length: int = 0  # alias of snapshot_len for older callers

    def __post_init__(self) -> None:
        if self.length <= 0:
            self.length = int(self.snapshot_len)


@dataclass
class FlipRequest:
    record: UserRecord


class PagePool:
    """Fixed page arena on HBM or host DRAM."""

    def __init__(
        self,
        n_pages: int,
        page_tokens: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.n_pages = int(n_pages)
        self.page_tokens = int(page_tokens)
        self.width = int(width)
        self.device = device
        self.dtype = dtype
        self.data = torch.empty(
            self.n_pages, self.page_tokens, self.width, device=device, dtype=dtype
        )
        self._free: List[int] = list(range(self.n_pages))
        self._lock = threading.Lock()
        self.watermark = max(self.n_pages // 8, 4)

    def free_count(self) -> int:
        with self._lock:
            return len(self._free)

    def below_watermark(self) -> bool:
        return self.free_count() < self.watermark

    def alloc(self, n: int) -> Optional[List[int]]:
        need = int(n)
        if need <= 0:
            return []
        with self._lock:
            if len(self._free) < need:
                return None
            out = [self._free.pop() for _ in range(need)]
        return out

    def release(self, pages: List[int]) -> None:
        if not pages:
            return
        with self._lock:
            self._free.extend(int(p) for p in pages)

    def view(self, page_id: int) -> torch.Tensor:
        return self.data[int(page_id)]


class BlockTable:
    """ready_epoch[u] is the last fully published Green epoch.

    Copy completion only enqueues a flip. The serve thread applies flips
    at an iteration boundary so in-flight Blue kernels keep a stable table.
    """

    def __init__(
        self,
        model: ModelConfig,
        device: torch.device,
        dtype: torch.dtype,
        hbm_pages: int = 8192,
        host_pages: int = 16384,
    ) -> None:
        self.model = model
        self.device = device
        self.dtype = dtype
        width = model.width
        self.hbm = PagePool(hbm_pages, model.page_tokens, width, device, dtype)
        host_dev = torch.device("cpu")
        self.host = PagePool(host_pages, model.page_tokens, width, host_dev, torch.float32)
        self.ready_epoch: Dict[int, int] = {}
        self.green: Dict[int, UserRecord] = {}
        self.blue: Dict[int, UserRecord] = {}
        self.tier_of: Dict[int, str] = {}
        self._pending: Deque[FlipRequest] = deque()
        self._zombies: List[UserRecord] = []
        self._inflight = 0
        self._lock = threading.Lock()
        self.flipped = 0
        self.reclaimed = 0
        self.misses = 0
        self.catchup_tokens = 0
        self.retired = False
        self.blue_dropped: Set[int] = set()

    def published(self, user: int, epoch: int) -> bool:
        return self.ready_epoch.get(int(user), -1) >= int(epoch)

    def route(self, user: int, epoch: int) -> str:
        if self.published(user, epoch):
            return "green"
        if self.retired:
            return "miss"
        return "blue"

    def mark_tier(self, user: int, tier: str) -> None:
        self.tier_of[int(user)] = tier

    def tier(self, user: int) -> str:
        return self.tier_of.get(int(user), "host")

    def record(self, user: int, path: str) -> Optional[UserRecord]:
        uid = int(user)
        if path == "green":
            return self.green.get(uid)
        return self.blue.get(uid)

    def alloc_pages(self, length: int, tier: str) -> Optional[List[int]]:
        n = page_count(length, self.model.page_tokens)
        pool = self.hbm if tier == "gpu" else self.host
        return pool.alloc(n)

    def write_host(self, pages: List[int], blob: torch.Tensor, length: int) -> None:
        packed = as_token_major(blob)[: int(length)]
        page = self.model.page_tokens
        for index, page_id in enumerate(pages):
            lo = index * page
            hi = min(lo + page, int(length))
            dst = self.host.view(page_id)
            take = hi - lo
            dst[:take].copy_(packed[lo:hi].to(dtype=dst.dtype))
            if take < page:
                dst[take:].zero_()

    def write_gpu_page(self, page_id: int, src: torch.Tensor) -> torch.Tensor:
        dst = self.hbm.view(int(page_id))
        return dst

    def submit_flip(self, record: UserRecord) -> None:
        with self._lock:
            self._pending.append(FlipRequest(record=record))

    def pending_flips(self) -> int:
        with self._lock:
            return len(self._pending)

    def batch_begin(self) -> None:
        with self._lock:
            self._inflight += 1

    def batch_end(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._reclaim_zombies_locked()

    def apply_flips(self) -> int:
        """Serve-thread only. Swap block-table pointers; do not wait on DMA."""
        with self._lock:
            n = 0
            while self._pending:
                rec = self._pending.popleft().record
                uid = int(rec.user)
                old = self.green.get(uid)
                if old is None:
                    old = self.blue.pop(uid, None)
                else:
                    self.green.pop(uid, None)
                self.green[uid] = rec
                self.ready_epoch[uid] = int(rec.epoch)
                self.tier_of[uid] = rec.tier
                if old is not None:
                    self._zombies.append(old)
                self.flipped += 1
                n += 1
            if self._inflight == 0:
                self._reclaim_zombies_locked()
            return n

    def catchup(self, user: int, new_len: int) -> int:
        rec = self.green.get(int(user))
        if rec is None:
            return 0
        extra = max(0, int(new_len) - int(rec.live_len))
        rec.live_len = max(rec.live_len, int(new_len))
        self.catchup_tokens += extra
        return extra

    def drop_blue(self) -> int:
        """Blue epoch retired. Remaining Blue users become misses."""
        with self._lock:
            self.retired = True
            n = 0
            for uid, rec in list(self.blue.items()):
                self.blue_dropped.add(uid)
                self._zombies.append(rec)
                n += 1
            self.blue.clear()
            if self._inflight == 0:
                self._reclaim_zombies_locked()
            return n

    def note_blue(self, user: int, length: int, epoch: int) -> None:
        uid = int(user)
        if uid in self.blue or uid in self.green:
            return
        self.blue[uid] = UserRecord(
            user=uid,
            epoch=int(epoch) - 1,
            snapshot_len=int(length),
            live_len=int(length),
            tier=self.tier(uid),
            pages=[],
            version=VersionTag(theta_epoch=int(epoch) - 1, emb_version=0, adapter_epoch=int(epoch) - 1),
        )

    def _reclaim_zombies_locked(self) -> None:
        for rec in self._zombies:
            pool = self.hbm if rec.tier == "gpu" else self.host
            pool.release(rec.pages)
            self.reclaimed += 1
        self._zombies.clear()


# Thin alias so older imports keep working.
class GenerationStore:
    def __init__(self, table: Optional[BlockTable] = None) -> None:
        self.table = table
        self.ready_epoch: Dict[int, int] = {} if table is None else table.ready_epoch

    def published(self, user: int, epoch: int) -> bool:
        if self.table is not None:
            return self.table.published(user, epoch)
        return self.ready_epoch.get(int(user), -1) >= int(epoch)

    def route(self, user: int, epoch: int) -> str:
        if self.table is not None:
            return self.table.route(user, epoch)
        return "green" if self.published(user, epoch) else "blue"

    def publish(self, user: int, epoch: int, length: int, slot: int) -> None:
        uid = int(user)
        if self.table is not None:
            rec = UserRecord(
                user=uid,
                epoch=int(epoch),
                snapshot_len=int(length),
                live_len=int(length),
                tier="gpu",
                pages=[],
                version=VersionTag(int(epoch), 0, int(epoch)),
            )
            self.table.submit_flip(rec)
            self.table.apply_flips()
            return
        self.ready_epoch[uid] = int(epoch)
