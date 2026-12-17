"""Tiered high-value ranking for CPU Green-KV rebuild.

Dense publish invalidates every KV. CPU throughput cannot rebuild the
catalog in one hour, so the queue is an admission list:

    value(u) = E[requests of u before Blue retire] * dQ(u)
    cost(u)  = measured_cpu_ms(L_u)
    score(u) = value(u) / cost(u)

Queue A is GPU-resident users (they occupy HBM and will be requested
soon). Queue B is host-tier. Workers prefer A unless the copy ring is
back-pressured, then they run B so the CPU stays work-conserving.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import ModelConfig, PriorityConfig

HERE = os.path.abspath(os.path.dirname(__file__))
MEASURED_PATH = os.path.join(HERE, "measured_cost.json")

_MEASURED: Optional[dict] = None


def load_measured_cost(path: Optional[str] = None) -> dict:
    global _MEASURED
    if _MEASURED is not None and path is None:
        return _MEASURED
    loc = path or MEASURED_PATH
    if os.path.isfile(loc):
        with open(loc) as handle:
            payload = json.load(handle)
    else:
        # 16-thread, 5-layer, L=1024 ≈ 100 ms on this box (fp32 tiled).
        payload = {
            "threads": 16,
            "layers": 5,
            "a": 2.0,
            "b": 0.02,
            "c": 7.5e-5,
        }
    if path is None:
        _MEASURED = payload
    return payload


def reset_measured_cache() -> None:
    global _MEASURED
    _MEASURED = None


def p_hit(rate: float, last_seen: float, now: float, tau_s: float) -> float:
    if rate <= 0.0:
        return 0.0
    age = max(0.0, float(now) - float(last_seen))
    return float(rate) * math.exp(-age / max(tau_s, 1e-6))


def cpu_prefill_cost(length: int, model: ModelConfig, kind: str = "measured") -> float:
    """Relative or measured CPU work in milliseconds."""
    length = max(int(length), 1)
    tokens = float(length)
    if kind == "tokens":
        return tokens
    if kind == "measured":
        fit = load_measured_cost()
        scale = float(model.layers) / max(float(fit.get("layers", model.layers)), 1.0)
        a = float(fit.get("a", 2.0))
        b = float(fit.get("b", 0.02))
        c = float(fit.get("c", 7.5e-5))
        return scale * (a + b * tokens + c * tokens * tokens)
    gemm = tokens * float(model.embedding_dim) * 4.0
    attn = tokens * tokens * float(model.heads) * float(model.head_dim)
    return float(model.layers) * (gemm + attn)


def expected_requests(rate: float, last_seen: float, now: float, deadline: float, tau_s: float) -> float:
    remaining = max(0.0, float(deadline) - float(now))
    if remaining <= 0.0:
        return 0.0
    return p_hit(rate, last_seen, now, tau_s) * remaining


def score_user(
    rate: float,
    last_seen: float,
    now: float,
    length: int,
    cfg: PriorityConfig,
    model: ModelConfig,
    dQ: float = 1.0,
    deadline: Optional[float] = None,
) -> float:
    retire = float(now + cfg.t_max_s if deadline is None else deadline)
    value = expected_requests(rate, last_seen, now, retire, cfg.tau_s) * float(dQ)
    if value <= 1e-9:
        return 0.0
    cost = cpu_prefill_cost(length, model, cfg.cost_kind)
    return value / max(cost, 1e-12)


@dataclass(order=True)
class _HeapItem:
    neg_score: float
    seq: int
    user: int = field(compare=False)
    length: int = field(compare=False)
    tier: str = field(compare=False, default="gpu")


class HighValueQueue:
    """Max-heap over score(u). Stale heap entries are skipped on pop."""

    def __init__(self, model: ModelConfig, cfg: Optional[PriorityConfig] = None) -> None:
        self.model = model
        self.cfg = cfg or PriorityConfig()
        self._heap: List[_HeapItem] = []
        self._seq = 0
        self._live: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._live)

    def __bool__(self) -> bool:
        return bool(self._live)

    def push(
        self,
        user: int,
        length: int,
        rate: float,
        last_seen: float,
        now: float,
        tier: str = "gpu",
        dQ: Optional[float] = None,
        deadline: Optional[float] = None,
        boost: float = 1.0,
    ) -> float:
        value = score_user(
            rate,
            last_seen,
            now,
            length,
            self.cfg,
            self.model,
            dQ=float(self.cfg.dQ if dQ is None else dQ),
            deadline=deadline,
        ) * float(boost)
        if value <= 0.0:
            return 0.0
        self._seq += 1
        self._live[int(user)] = self._seq
        heapq.heappush(
            self._heap,
            _HeapItem(-value, self._seq, int(user), int(length), str(tier)),
        )
        return value

    def push_score(self, user: int, length: int, value: float, tier: str = "gpu") -> None:
        self._seq += 1
        self._live[int(user)] = self._seq
        heapq.heappush(
            self._heap,
            _HeapItem(-float(value), self._seq, int(user), int(length), str(tier)),
        )

    def pop(self) -> Optional[Tuple[int, int, float]]:
        item = self._pop_item()
        if item is None:
            return None
        return item.user, item.length, -item.neg_score

    def _pop_item(self) -> Optional[_HeapItem]:
        while self._heap:
            item = heapq.heappop(self._heap)
            if self._live.get(item.user) != item.seq:
                continue
            self._live.pop(item.user, None)
            return item
        return None

    def discard(self, user: int) -> None:
        self._live.pop(int(user), None)

    def drain(self, n: int) -> List[Tuple[int, int, float]]:
        out: List[Tuple[int, int, float]] = []
        for _ in range(n):
            item = self.pop()
            if item is None:
                break
            out.append(item)
        return out


class TieredQueue:
    """Queue A = GPU-resident, Queue B = host-tier. Work-conserving pop."""

    def __init__(self, model: ModelConfig, cfg: Optional[PriorityConfig] = None) -> None:
        self.gpu = HighValueQueue(model, cfg)
        self.host = HighValueQueue(model, cfg)

    def __len__(self) -> int:
        return len(self.gpu) + len(self.host)

    def push(self, *args, tier: str = "gpu", **kwargs) -> float:
        target = self.gpu if tier == "gpu" else self.host
        return target.push(*args, tier=tier, **kwargs)

    def push_score(self, user: int, length: int, value: float, tier: str = "gpu") -> None:
        target = self.gpu if tier == "gpu" else self.host
        target.push_score(user, length, value, tier=tier)

    def discard(self, user: int) -> None:
        self.gpu.discard(user)
        self.host.discard(user)

    def pop(self, copy_backpressured: bool = False) -> Optional[Tuple[int, int, float, str]]:
        if not copy_backpressured:
            item = self.gpu._pop_item()
            if item is not None:
                return item.user, item.length, -item.neg_score, "gpu"
        item = self.host._pop_item()
        if item is not None:
            return item.user, item.length, -item.neg_score, "host"
        if copy_backpressured:
            item = self.gpu._pop_item()
            if item is not None:
                return item.user, item.length, -item.neg_score, "gpu"
        return None


def rank_users(
    users: Sequence[int],
    lengths: Sequence[int],
    rates: Sequence[float],
    last_seen: Sequence[float],
    now: float,
    model: ModelConfig,
    cfg: Optional[PriorityConfig] = None,
) -> List[Tuple[int, int, float]]:
    cfg = cfg or PriorityConfig()
    ranked = [
        (
            int(user),
            int(length),
            score_user(float(rate), float(seen), now, int(length), cfg, model),
        )
        for user, length, rate, seen in zip(users, lengths, rates, last_seen)
    ]
    ranked.sort(key=lambda row: (-row[2], row[0]))
    return ranked


def ewma_rate(
    prev: float,
    last_seen: float,
    now: float,
    tau_s: float,
) -> float:
    if last_seen < 0.0:
        return 1.0 / tau_s
    gap = max(now - last_seen, 1e-3)
    decayed = prev * math.exp(-gap / max(tau_s, 1e-6))
    return decayed + 1.0 / tau_s


def next_hour_value(
    users: Iterable[int],
    arrivals_user: Sequence[int],
    arrivals_t: Sequence[float],
    t0: float,
    horizon_s: float,
) -> Dict[int, int]:
    want = set(int(u) for u in users)
    counts: Dict[int, int] = {u: 0 for u in want}
    t1 = t0 + horizon_s
    for user, time in zip(arrivals_user, arrivals_t):
        if time < t0 or time >= t1:
            continue
        uid = int(user)
        if uid in counts:
            counts[uid] += 1
    return counts
