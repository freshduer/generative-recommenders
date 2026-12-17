"""CPU Green-KV rebuild that cannot stall GPU inference.

Timeline after dense publish of θ_{e+1}:

  GPU serve  : Blue append / Green append if already published. Never prefill.
  CPU workers: pop Queue A (GPU-resident) then Queue B (host-tier), run tiled
               HSTU, write the NUMA-local pinned ring.
  Copy stream: chunked H2D into freshly allocated Green pages.
  Serve thread: apply_flips() at the iteration boundary.

A request that arrives mid-copy is served on Blue. That is the QoS contract.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from commit import AsyncCommitter
from config import PipelineConfig
from controller import AimdController
from cpu_kernels.prefill import CpuHstuStack, set_cpu_threads
from embedding import HostEmbedding
from kv_pages import BlockTable, VersionTag
from priority import TieredQueue, ewma_rate
from topology import apply_rdt, pin_workers_local, set_sched_idle


@dataclass
class UserState:
    length: int
    rate: float = 0.0
    last_seen: float = -1.0
    tokens: Optional[torch.Tensor] = None
    item_ids: Optional[torch.Tensor] = None
    tier: str = "host"


@dataclass
class PipelineStats:
    rebuilt: int = 0
    published: int = 0
    blue_hits: int = 0
    green_hits: int = 0
    miss_hits: int = 0
    cpu_ms: float = 0.0
    queue_left: int = 0
    catchup_tokens: int = 0
    retired: bool = False


class CpuDensePipeline:
    def __init__(
        self,
        cfg: Optional[PipelineConfig] = None,
        stack: Optional[CpuHstuStack] = None,
        device: Optional[str] = None,
        embedding: Optional[HostEmbedding] = None,
    ) -> None:
        self.cfg = cfg or PipelineConfig()
        self.model = self.cfg.model
        self.iso = self.cfg.isolation
        self.users: Dict[int, UserState] = {}
        self.epoch = 0
        self.emb_snapshot = 0
        self.publish_t = -1.0
        self.deadline = 0.0
        dev_s = device or self.cfg.device
        self.device = torch.device(
            dev_s if torch.cuda.is_available() and str(dev_s).startswith("cuda") else "cpu"
        )
        dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.pages = BlockTable(
            self.model,
            self.device,
            dtype,
            hbm_pages=self.cfg.hbm_pages,
            host_pages=self.cfg.host_pages,
        )
        self.store = self.pages
        self.committer = AsyncCommitter(
            self.device, self.model, self.iso, self.pages, pages=self.pages
        )
        self.queue = TieredQueue(self.model, self.cfg.priority)
        self.stack = stack or CpuHstuStack.random(self.model, seed=2)
        self.embedding = embedding
        self.controller = AimdController(self.cfg.controller)
        self.stats = PipelineStats()
        self._stop = threading.Event()
        self._workers = []
        self._pinned = []
        self._serving = False
        self._gpu_capacity = max(self.cfg.hbm_pages // 4, 8)
        self._gpu_resident: set = set()

    def observe(self, user: int, length: int, now: float, tier: Optional[str] = None) -> None:
        state = self.users.get(int(user))
        if state is None:
            state = UserState(length=int(length))
            self.users[int(user)] = state
        state.rate = ewma_rate(state.rate, state.last_seen, now, self.cfg.priority.tau_s)
        state.last_seen = float(now)
        state.length = int(self.model.clip(length))
        if tier is not None:
            state.tier = tier
            self.pages.mark_tier(int(user), tier)

    def _assign_tiers(self) -> None:
        ranked = sorted(
            self.users.items(),
            key=lambda kv: (-kv[1].rate, kv[0]),
        )
        self._gpu_resident.clear()
        for user, state in ranked[: self._gpu_capacity]:
            state.tier = "gpu"
            self._gpu_resident.add(int(user))
            self.pages.mark_tier(int(user), "gpu")
        for user, state in ranked[self._gpu_capacity :]:
            state.tier = "host"
            self.pages.mark_tier(int(user), "host")

    def publish(self, now: float) -> int:
        """Start a new dense epoch. Rank remaining Blue users and enqueue."""
        self.epoch += 1
        self.publish_t = float(now)
        self.deadline = float(now) + self.cfg.priority.t_max_s
        self.pages.retired = False
        if self.embedding is not None:
            self.emb_snapshot = int(self.embedding.version)
        self._assign_tiers()
        self.queue = TieredQueue(self.model, self.cfg.priority)
        n = 0
        for user, state in self.users.items():
            if self.pages.published(user, self.epoch):
                continue
            self.pages.note_blue(user, state.length, self.epoch)
            self.queue.push(
                user,
                state.length,
                state.rate,
                state.last_seen,
                now,
                tier=state.tier,
                deadline=self.deadline,
            )
            n += 1
        return n

    def route(self, user: int) -> str:
        return self.pages.route(int(user), self.epoch)

    def serve_request(self, user: int, length: int, now: float) -> str:
        """GPU-side routing. Never waits for CPU or copy."""
        self.observe(user, length, now)
        self.pages.apply_flips()
        path = self.route(user)
        if path == "green":
            extra = self.pages.catchup(user, length)
            self.stats.green_hits += 1
            self.stats.catchup_tokens += extra
        elif path == "miss":
            self.stats.miss_hits += 1
        else:
            self.stats.blue_hits += 1
            if not self.pages.published(user, self.epoch):
                state = self.users[int(user)]
                self.queue.push(
                    user,
                    state.length,
                    state.rate,
                    state.last_seen,
                    now,
                    tier=state.tier,
                    deadline=self.deadline,
                    boost=self.cfg.priority.boost_on_blue_hit,
                )
        self.controller.observe(0.0)
        self._maybe_retire(now)
        return path

    def _maybe_retire(self, now: float) -> None:
        if self.stats.retired or self.epoch <= 0:
            return
        total = self.stats.blue_hits + self.stats.green_hits + self.stats.miss_hits
        blue_frac = self.stats.blue_hits / max(total, 1)
        overdue = now >= self.deadline
        if overdue or (total > 32 and blue_frac < self.cfg.blue_retire_frac):
            self.pages.drop_blue()
            self.stats.retired = True

    def _tokens_for(self, state: UserState) -> torch.Tensor:
        if state.item_ids is not None and self.embedding is not None:
            return self.embedding.lookup(state.item_ids[: state.length])
        if state.tokens is None or state.tokens.shape[0] != state.length:
            state.tokens = torch.randn(state.length, self.model.embedding_dim)
        return state.tokens

    def rebuild_one(self, prefer: str = "auto") -> Optional[Tuple[int, int, float]]:
        back = self.committer.backpressured()
        item = self.queue.pop(copy_backpressured=back)
        if item is None:
            return None
        user, length, score, tier = item
        state = self.users.get(user)
        if state is None:
            return None
        tokens = self._tokens_for(state)
        slot = None
        if tier == "gpu":
            slot = self.committer.acquire_slot(timeout=0.05)
            if slot is None:
                # Copy ring full: fall through to host write if possible, else requeue.
                self.queue.push(
                    user, length, state.rate, state.last_seen, time.time(),
                    tier="host", deadline=self.deadline,
                )
                return None
        t0 = time.perf_counter()
        if slot is not None:
            dest = self.committer.slot_view(slot, length)
            self.stack.prefill_into(
                tokens,
                [length],
                dest,
                prefer=prefer,
                last_layer_kv_only=self.cfg.last_layer_kv_only,
            )
        else:
            _, blob = self.stack.prefill_blob(
                tokens,
                [length],
                prefer=prefer,
                last_layer_kv_only=self.cfg.last_layer_kv_only,
            )
            dest = blob
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        tag = VersionTag(self.epoch, self.emb_snapshot, self.epoch)
        if tier == "gpu" and slot is not None:
            self.committer.submit(
                user, self.epoch, length, slot=slot, snapshot_len=length, version=tag
            )
        else:
            pages = self.pages.alloc_pages(length, "host")
            if pages is not None:
                self.pages.write_host(pages, dest, length)
            from kv_pages import UserRecord

            self.pages.submit_flip(
                UserRecord(
                    user=user,
                    epoch=self.epoch,
                    snapshot_len=length,
                    live_len=length,
                    tier="host",
                    pages=pages or [],
                    version=tag,
                )
            )
            if slot is not None:
                self.committer.release_slot(slot)
        self.stats.rebuilt += 1
        self.stats.cpu_ms += cpu_ms
        self.committer.poll()
        if not self._serving:
            self.pages.apply_flips()
        self.stats.published = self.committer.published + self.pages.flipped
        self.stats.queue_left = len(self.queue)
        return user, length, score

    def step(self, n: int = 1, prefer: str = "auto") -> int:
        done = 0
        for _ in range(n):
            if self.rebuild_one(prefer=prefer) is None:
                break
            done += 1
        self.committer.poll()
        if not self._serving:
            self.pages.apply_flips()
        self.stats.published = self.committer.published + self.pages.flipped
        return done

    def start_workers(self, n_workers: int = 1) -> None:
        if self._workers:
            return
        set_cpu_threads(self.iso.cpu_threads)
        device_index = self.device.index if self.device.type == "cuda" else 0
        self._pinned = pin_workers_local(
            device_index or 0,
            self.iso.cpu_threads,
            reserve_serve=self.iso.reserve_serve_cores,
            numa_override=self.iso.pin_numa_node,
        )
        apply_rdt(
            l3_ways=self.iso.rdt_l3_ways,
            mba_pct=self.iso.rdt_mba_pct,
            cpus=self._pinned,
        )
        self.committer.rebind_ring()
        self._stop.clear()

        def loop() -> None:
            if self._pinned:
                pin_workers_local(
                    device_index or 0,
                    self.iso.cpu_threads,
                    reserve_serve=self.iso.reserve_serve_cores,
                    numa_override=self.iso.pin_numa_node,
                )
            if self.iso.sched_idle:
                set_sched_idle()
            while not self._stop.is_set():
                if self.rebuild_one() is None:
                    self.committer.poll()
                    self._stop.wait(0.002)
                    continue
                self.committer.poll()

        for i in range(max(int(n_workers), 1)):
            thread = threading.Thread(target=loop, name=f"cpu-dense-rebuild-{i}", daemon=True)
            thread.start()
            self._workers.append(thread)

    def stop_workers(self) -> None:
        self._stop.set()
        for thread in self._workers:
            thread.join(timeout=2.0)
        self._workers = []
        self.committer.drain(timeout_s=2.0)
        self.pages.apply_flips()
        self.stats.published = self.committer.published + self.pages.flipped

    def snapshot(self) -> dict:
        return {
            "epoch": self.epoch,
            "queued": len(self.queue),
            "rebuilt": self.stats.rebuilt,
            "published": self.pages.flipped,
            "pending_copy": self.committer.pending(),
            "blue_hits": self.stats.blue_hits,
            "green_hits": self.stats.green_hits,
            "miss_hits": self.stats.miss_hits,
            "cpu_ms": self.stats.cpu_ms,
            "pinned_cpus": self._pinned,
            "device": str(self.device),
            "retired": self.stats.retired,
            "catchup_tokens": self.stats.catchup_tokens,
        }
