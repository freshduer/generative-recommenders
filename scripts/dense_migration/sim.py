#!/usr/bin/env python3
"""Event-driven continuous-batching simulator for hourly dense migration.

One GPU serves an open-loop request trace. Whenever the GPU is free it
forms one iteration from every queued request (FCFS, capped by request
count and prefill tokens) plus whatever migration work the policy adds.
Iteration time comes from the measured additive cost model; requests
complete when their iteration does. There is no analytic queueing formula,
smoothing, or injected noise.

Versioning: at most two dense epochs are live. A user's KV is tagged with
the epoch that produced it. A request is served by
  * the current epoch if its KV is current           ("green" append),
  * the previous epoch if its KV is one epoch old    ("blue" append, stale),
  * otherwise a full prefill on the current epoch    ("miss").
At each publish, KV two or more epochs old is dropped, so a Blue user not
migrated before the next publish becomes a miss.

The KV pool is an LRU over bytes. In-flight partial Green KV of users being
chunk-migrated (a handful at any time) is not charged to the pool.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from costmodel import CostModel
from trace import Trace

KIND_GREEN, KIND_BLUE, KIND_MISS, KIND_UPGRADE = 0, 1, 2, 3


@dataclass(frozen=True)
class Policy:
    name: str
    keep_blue: bool = True
    background: str = "none"      # none | fixed | budget
    idle_fill: bool = False
    upgrade_on_path: bool = False
    order: str = "score"          # random | score | oracle
    aimd: bool = False
    fixed_finish_s: float = 600.0  # fixed-rate: nominal time to rebuild every Blue user


POLICIES: Dict[str, Policy] = {
    "invalidate": Policy("invalidate", keep_blue=False),
    "fixed": Policy("fixed", background="fixed", idle_fill=True, order="random"),
    "idle": Policy("idle", idle_fill=True, order="score"),
    "ours": Policy("ours", background="budget", idle_fill=True, upgrade_on_path=True, order="score", aimd=True),
    "ours_oracle": Policy("ours_oracle", background="budget", idle_fill=True, upgrade_on_path=True, order="oracle", aimd=True),
    "ours_noprio": Policy("ours_noprio", background="budget", idle_fill=True, upgrade_on_path=True, order="random", aimd=True),
    "ours_noaimd": Policy("ours_noaimd", background="budget", idle_fill=True, upgrade_on_path=True, order="score", aimd=False),
    "ours_noupgrade": Policy("ours_noupgrade", background="budget", idle_fill=True, upgrade_on_path=False, order="score", aimd=True),
}


@dataclass
class SimConfig:
    slo_ms: float = 30.0
    max_batch: int = 256
    max_prefill_tokens: int = 65536
    chunk: int = 256
    idle_cap_ms: float = 2.0
    t_max_ms: float = 10.0
    t_step_ms: float = 0.5
    aimd_window_s: float = 1.0
    aimd_high: float = 0.6        # back off when window p99 > aimd_high * SLO
    aimd_start_ms: Optional[float] = None  # None -> t_max/2; 0 is correct near SLO
    score_tau_s: float = 1800.0
    pool_bytes: float = float("inf")
    publish_s: List[float] = field(default_factory=list)
    seed: int = 0
    # Pack a fixed number of Green prefills into selected serving batches.
    pack_n: int = 0
    pack_len: int = 0
    pack_max_len_lo: float = 0.0
    pack_max_len_hi: float = float("inf")
    pack_rate: float = float("inf")  # max pack events per second; inf = every batch


@dataclass
class SimResult:
    arrival: np.ndarray
    latency_ms: np.ndarray
    kind: np.ndarray
    epoch: np.ndarray
    publish_s: List[float]
    publish_log: List[Dict[str, float]]
    controller: List[tuple]
    busy_ms: float
    horizon_s: float
    stats: Dict[str, float]
    # per-request split of latency: queue wait, then the iteration it ran in,
    # whose GPU time is divided into append / prefill / chunk sub-batches
    wait_ms: Optional[np.ndarray] = None
    exec_append_ms: Optional[np.ndarray] = None
    exec_prefill_ms: Optional[np.ndarray] = None
    exec_chunk_ms: Optional[np.ndarray] = None
    batch_size: Optional[np.ndarray] = None
    batch_id: Optional[np.ndarray] = None


def warm_lru(trace: Trace, cost: CostModel, pool_bytes: float, t_end: float) -> tuple:
    """Walk requests before t_end through the byte LRU; no GPU time."""
    clip = cost.clip
    bpt = float(cost.kv_bytes_per_token)
    pool: "OrderedDict[int, list]" = OrderedDict()
    used = 0.0
    for t, user, length in zip(trace.t, trace.user, trace.length):
        if t >= t_end:
            break
        tokens = clip(int(length))
        old = pool.pop(user, None)
        if old is not None:
            used -= old[1] * bpt
        pool[user] = [0, tokens]
        used += tokens * bpt
        while used > pool_bytes and pool:
            _, evicted = pool.popitem(last=False)
            used -= evicted[1] * bpt
    return pool, used


def simulate(
    trace: Trace,
    cost: CostModel,
    policy: Policy,
    cfg: SimConfig,
    t_end: Optional[float] = None,
    initial_pool: Optional["OrderedDict[int, list]"] = None,
    initial_pool_used: Optional[float] = None,
) -> SimResult:
    rng = random.Random(cfg.seed)
    clip = cost.clip
    bpt = float(cost.kv_bytes_per_token)
    ca = cost._coef["append"]
    cp = cost._coef["prefill"]
    cc = cost._coef["chunk"]
    C = int(cfg.chunk)

    arrivals = trace.t
    users = trace.user.tolist()
    lengths = [clip(v) for v in trace.length.tolist()]
    n_req = len(users)
    t_end = float(arrivals[-1]) + 1.0 if t_end is None else float(t_end)
    latency = np.full(n_req, np.nan, dtype=np.float32)
    kind_out = np.full(n_req, -1, dtype=np.int8)
    epoch_out = np.full(n_req, -1, dtype=np.int16)
    wait_out = np.full(n_req, np.nan, dtype=np.float32)
    app_out = np.zeros(n_req, dtype=np.float32)
    pf_out = np.zeros(n_req, dtype=np.float32)
    ch_out = np.zeros(n_req, dtype=np.float32)
    bs_out = np.zeros(n_req, dtype=np.int16)
    bid_out = np.full(n_req, -1, dtype=np.int32)
    batch_seq = 0

    if initial_pool is None:
        pool: "OrderedDict[int, list]" = OrderedDict()
        pool_used = 0.0
    else:
        pool = OrderedDict((user, entry[:]) for user, entry in initial_pool.items())
        pool_used = float(initial_pool_used if initial_pool_used is not None else sum(e[1] for e in pool.values()) * float(cost.kv_bytes_per_token))
    epoch = 0
    publishes = sorted(cfg.publish_s)
    next_pub = 0

    # migration state for the current epoch
    heap: List[tuple] = []
    seq = 0
    progress: Dict[int, int] = {}
    fixed_rate = 0.0
    credit = 0.0
    publish_log: List[Dict[str, float]] = []
    cur_log: Optional[Dict[str, float]] = None

    # per-user recency/frequency estimate for the priority score
    last_seen: Dict[int, float] = {}
    rate: Dict[int, float] = {}
    tau = cfg.score_tau_s

    # AIMD controller
    if policy.aimd:
        t_target = cfg.t_max_ms / 2.0 if cfg.aimd_start_ms is None else float(cfg.aimd_start_ms)
    else:
        t_target = cfg.t_max_ms
    win_lat: List[float] = []
    win_end = cfg.aimd_window_s
    controller: List[tuple] = []

    queue: deque = deque()
    nxt = 0
    now = 0.0
    busy = 0.0
    pack_credit = 1.0 if math.isfinite(cfg.pack_rate) else float("inf")

    def pool_put(user: int, ep: int, tokens: int) -> None:
        nonlocal pool_used
        old = pool.pop(user, None)
        if old is not None:
            pool_used -= old[1] * bpt
        pool[user] = [ep, tokens]
        pool_used += tokens * bpt
        while pool_used > cfg.pool_bytes and pool:
            _, ev = pool.popitem(last=False)
            pool_used -= ev[1] * bpt

    def prefill_cost(length: int) -> float:
        return (
            cp["const"] + cp["n"] + cp["tokens"] * length + cp["sum_len_sq"] * length * length
            + cp["n_x_max_len"] * length
            + cp.get("max_len", 0.0) * length
            + cp.get("max_len_sq", 0.0) * length * length
        )

    def do_publish(at: float) -> None:
        nonlocal epoch, heap, seq, progress, fixed_rate, credit, cur_log, pool_used
        epoch += 1
        progress = {}
        heap = []
        credit = 0.0
        if not policy.keep_blue:
            n_blue = 0
            pool.clear()
            pool_used = 0.0
        else:
            stale = [u for u, e in pool.items() if e[0] < epoch - 1]
            for u in stale:
                pool_used -= pool.pop(u)[1] * bpt
            blue = [(u, e[1]) for u, e in pool.items() if e[0] == epoch - 1]
            n_blue = len(blue)
            if policy.order == "random":
                rng.shuffle(blue)
                heap = [(i, i, u) for i, (u, _) in enumerate(blue)]
            elif policy.order == "oracle":
                first: Dict[int, float] = {}
                j = nxt
                horizon = at + 3600.0
                while j < n_req and arrivals[j] < horizon:
                    first.setdefault(users[j], float(arrivals[j]))
                    j += 1
                heap = [(first.get(u, horizon + 1.0), i, u) for i, (u, _) in enumerate(blue)]
            else:
                heap = []
                for i, (u, tokens) in enumerate(blue):
                    r = rate.get(u, 0.0) * math.exp(-(at - last_seen.get(u, at)) / tau)
                    heap.append((-r / prefill_cost(tokens), i, u))
            heapq.heapify(heap)
            seq = len(heap)
            fixed_rate = n_blue / policy.fixed_finish_s
        cur_log = {
            "publish_s": at,
            "epoch": epoch,
            "n_blue": n_blue,
            "migrated": 0,
            "migrated_tokens": 0,
            "upgraded_on_path": 0,
        }
        publish_log.append(cur_log)

    def pop_candidate() -> Optional[int]:
        while heap:
            _, _, u = heapq.heappop(heap)
            entry = pool.get(u)
            if entry is not None and entry[0] == epoch - 1:
                return u
        return None

    def bg_unit(u: int) -> tuple:
        """(is_chunk, prefix, length) for the next piece of user u's Green prefill."""
        tokens = pool[u][1]
        if tokens <= C:
            return (False, 0, tokens)
        done = progress.get(u, 0)
        prefix = min(done, tokens - C) if done > 0 else 0
        if done == 0:
            return (False, 0, C)  # first chunk is a plain prefill of C tokens
        return (True, prefix, tokens)

    while True:
        if nxt >= n_req and not queue and not heap:
            # nothing left but possibly publishes; stop at trace end
            break
        # publishes due before the next decision point
        while next_pub < len(publishes) and publishes[next_pub] <= now:
            do_publish(publishes[next_pub])
            next_pub += 1
        while nxt < n_req and arrivals[nxt] <= now:
            queue.append(nxt)
            nxt += 1
        if now >= t_end:
            break

        # ---------------- foreground packing ----------------
        nb = sb = mb = 0           # blue append: n, sum tokens, max
        ng = sg = mg = 0           # green append
        npf = spf = sqpf = mpf = 0  # green prefill (misses, upgrades, short background)
        nch = sch = mch = 0         # chunk sub-batch: n, sum prefix, max prefix
        batch: List[tuple] = []     # (req, kind)
        bg_done: List[tuple] = []   # (user, finished, new_progress)

        def iter_ms() -> float:
            total = 0.0
            if nb:
                total += ca["const"] + ca["n"] * nb + ca["cached_tokens"] * sb + ca["n_x_max_len"] * nb * mb
            if ng:
                total += ca["const"] + ca["n"] * ng + ca["cached_tokens"] * sg + ca["n_x_max_len"] * ng * mg
            if npf:
                total += (
                    cp["const"] + cp["n"] * npf + cp["tokens"] * spf + cp["sum_len_sq"] * sqpf
                    + cp["n_x_max_len"] * npf * mpf
                    + cp.get("max_len", 0.0) * mpf
                    + cp.get("max_len_sq", 0.0) * mpf * mpf
                )
            if nch:
                total += (
                    cc["const"] + cc["n"] * nch + cc["tokens"] * nch * C + cc["cached_tokens"] * sch
                    + cc["chunk_x_cached"] * C * (sch + nch * C) + cc["n_x_max_len"] * nch * (mch + C)
                )
            return total

        while queue and len(batch) < cfg.max_batch:
            r = queue[0]
            u = users[r]
            L = lengths[r]
            entry = pool.get(u)
            if entry is not None and entry[0] == epoch:
                ng += 1; sg += entry[1]; mg = max(mg, entry[1])
                batch.append((r, KIND_GREEN))
            elif entry is not None and policy.keep_blue and entry[0] == epoch - 1:
                upgrade = False
                if policy.upgrade_on_path and spf + L <= cfg.max_prefill_tokens:
                    npf += 1; spf += L; sqpf += L * L; old_m = mpf; mpf = max(mpf, L)
                    if iter_ms() <= t_target:
                        upgrade = True
                    else:
                        npf -= 1; spf -= L; sqpf -= L * L; mpf = old_m
                if upgrade:
                    batch.append((r, KIND_UPGRADE))
                else:
                    nb += 1; sb += entry[1]; mb = max(mb, entry[1])
                    batch.append((r, KIND_BLUE))
                    if policy.background != "none" or policy.idle_fill:
                        heapq.heappush(heap, (-1e30 + now, seq, u)); seq += 1
            else:
                if batch and spf + L > cfg.max_prefill_tokens:
                    break
                npf += 1; spf += L; sqpf += L * L; mpf = max(mpf, L)
                batch.append((r, KIND_MISS))
            queue.popleft()

        fg_max = float(max(mb, mg, mpf, 0))
        if cfg.pack_n > 0 and cfg.pack_len > 0 and batch:
            if cfg.pack_max_len_lo <= fg_max < cfg.pack_max_len_hi:
                if pack_credit >= 1.0:
                    packed = int(cfg.pack_len)
                    for _ in range(int(cfg.pack_n)):
                        npf += 1
                        spf += packed
                        sqpf += packed * packed
                        mpf = max(mpf, packed)
                    if math.isfinite(cfg.pack_rate):
                        pack_credit -= 1.0

        # ---------------- background packing ----------------
        foreground = bool(batch)
        if foreground:
            if policy.background == "budget":
                limit = t_target
            elif policy.background == "fixed":
                limit = None
            else:
                limit = -1.0
        else:
            limit = min(t_target, cfg.idle_cap_ms) if policy.idle_fill else -1.0
            if policy.background == "fixed":
                limit = cfg.idle_cap_ms

        if limit is not None and limit < 0:
            pass
        elif heap:
            take_fixed = None
            if policy.background == "fixed":
                take_fixed = int(credit)
            taken = 0
            in_iter = set()
            stash: List[tuple] = []
            while heap:
                if take_fixed is not None and taken >= take_fixed:
                    break
                u = pop_candidate()
                if u is None:
                    break
                if u in in_iter:
                    stash.append(u)
                    continue
                is_chunk, prefix, tokens = bg_unit(u)
                if is_chunk:
                    nch += 1; sch += prefix; old_m = mch; mch = max(mch, prefix)
                else:
                    npf += 1; spf += tokens; sqpf += tokens * tokens; old_m = mpf; mpf = max(mpf, tokens)
                if limit is not None and iter_ms() > limit and (foreground or taken > 0):
                    if is_chunk:
                        nch -= 1; sch -= prefix; mch = old_m
                    else:
                        npf -= 1; spf -= tokens; sqpf -= tokens * tokens; mpf = old_m
                    stash.append(u)
                    break
                in_iter.add(u)
                full = pool[u][1]
                if full <= C:
                    bg_done.append((u, True, full))
                else:
                    done = progress.get(u, 0) + C
                    bg_done.append((u, done >= full, done))
                    if done < full:
                        stash.append(u)
                taken += 1
            for u in stash:
                heapq.heappush(heap, (-1e29, seq, u)); seq += 1
            if policy.background == "fixed":
                credit -= taken

        step = iter_ms()
        if step <= 0.0:
            # idle: jump to the next arrival, publish, or fixed-rate credit
            nxt_t = arrivals[nxt] if nxt < n_req else t_end
            if next_pub < len(publishes):
                nxt_t = min(nxt_t, publishes[next_pub])
            if policy.background == "fixed" and heap and fixed_rate > 0:
                nxt_t = min(nxt_t, now + max(1.0 - credit, 0.0) / fixed_rate)
                credit += (nxt_t - now) * fixed_rate
            nxt_now = max(float(nxt_t), now + 1e-6)
            if math.isfinite(cfg.pack_rate):
                pack_credit += (nxt_now - now) * cfg.pack_rate
            now = nxt_now
            continue

        part_app = 0.0
        if nb:
            part_app += ca["const"] + ca["n"] * nb + ca["cached_tokens"] * sb + ca["n_x_max_len"] * nb * mb
        if ng:
            part_app += ca["const"] + ca["n"] * ng + ca["cached_tokens"] * sg + ca["n_x_max_len"] * ng * mg
        part_ch = 0.0
        if nch:
            part_ch = (
                cc["const"] + cc["n"] * nch + cc["tokens"] * nch * C + cc["cached_tokens"] * sch
                + cc["chunk_x_cached"] * C * (sch + nch * C) + cc["n_x_max_len"] * nch * (mch + C)
            )
        part_pf = max(0.0, step - part_app - part_ch)
        start = now
        now += step / 1000.0
        busy += step
        if math.isfinite(cfg.pack_rate):
            pack_credit += (step / 1000.0) * cfg.pack_rate
        if policy.background == "fixed":
            credit += step / 1000.0 * fixed_rate

        for r, kind in sorted(batch, key=lambda row: 0 if row[1] in (KIND_GREEN, KIND_BLUE) else 1):
            u = users[r]
            L = lengths[r]
            lat = (now - arrivals[r]) * 1000.0
            latency[r] = lat
            wait_out[r] = (start - arrivals[r]) * 1000.0
            app_out[r] = part_app
            pf_out[r] = part_pf
            ch_out[r] = part_ch
            bs_out[r] = len(batch)
            bid_out[r] = batch_seq
            kind_out[r] = kind
            if kind == KIND_BLUE:
                epoch_out[r] = epoch - 1
                if u in pool:
                    pool[u][1] = L
                    pool.move_to_end(u)
                else:
                    pool_put(u, epoch - 1, L)
            else:
                epoch_out[r] = epoch
                if kind == KIND_GREEN:
                    if u in pool:
                        pool[u][1] = L
                        pool.move_to_end(u)
                    else:
                        pool_put(u, epoch, L)
                else:
                    if kind == KIND_UPGRADE and cur_log is not None:
                        cur_log["upgraded_on_path"] += 1
                        cur_log["migrated_tokens"] += L
                    progress.pop(u, None)
                    pool_put(u, epoch, L)
            prev = last_seen.get(u)
            rate[u] = (rate.get(u, 0.0) * math.exp(-(arrivals[r] - prev) / tau) if prev is not None else 0.0) + 1.0
            last_seen[u] = float(arrivals[r])
            win_lat.append(lat)
        for u, finished, done in bg_done:
            entry = pool.get(u)
            if entry is None or entry[0] != epoch - 1:
                progress.pop(u, None)
                continue
            if finished:
                progress.pop(u, None)
                if cur_log is not None:
                    cur_log["migrated"] += 1
                    cur_log["migrated_tokens"] += entry[1]
                entry[0] = epoch
            else:
                progress[u] = done
        if batch:
            batch_seq += 1

        if now >= win_end:
            if policy.aimd:
                if win_lat:
                    p99 = float(np.percentile(win_lat, 99))
                    if p99 > cfg.aimd_high * cfg.slo_ms:
                        t_target = max(0.0, t_target * 0.5)
                    else:
                        t_target = min(cfg.t_max_ms, t_target + cfg.t_step_ms)
                else:
                    t_target = min(cfg.t_max_ms, t_target + cfg.t_step_ms)
            controller.append((now, t_target, len(heap)))
            win_lat = []
            win_end = now + cfg.aimd_window_s

    done = ~np.isnan(latency)
    stats = {
        "n_requests": int(n_req),
        "n_completed": int(done.sum()),
        "p99_ms": float(np.percentile(latency[done], 99)) if done.any() else float("nan"),
        "violation": float(np.mean(latency[done] > cfg.slo_ms)) if done.any() else float("nan"),
        "hit_rate": float(np.mean(kind_out[done] != KIND_MISS)) if done.any() else float("nan"),
        "stale_share": float(np.mean(kind_out[done] == KIND_BLUE)) if done.any() else float("nan"),
        "utilization": busy / 1000.0 / max(now - float(arrivals[0]), 1e-9),
        "pool_gb": float(cfg.pool_bytes) / 1e9,
        "green_share": float(np.mean(kind_out[done] == KIND_GREEN) + np.mean(kind_out[done] == KIND_UPGRADE)) if done.any() else float("nan"),
    }
    return SimResult(
        arrival=arrivals,
        latency_ms=latency,
        kind=kind_out,
        epoch=epoch_out,
        publish_s=publishes,
        publish_log=publish_log,
        controller=controller,
        busy_ms=busy,
        horizon_s=now,
        stats=stats,
        wait_ms=wait_out,
        exec_append_ms=app_out,
        exec_prefill_ms=pf_out,
        exec_chunk_ms=ch_out,
        batch_size=bs_out,
        batch_id=bid_out,
    )


def lru_hit_rate(
    users: np.ndarray,
    lengths: np.ndarray,
    pool_bytes: float,
    bytes_per_token: float,
) -> float:
    """Single-epoch hit rate of a byte-capacity LRU on a request sample."""
    pool: "OrderedDict[int, int]" = OrderedDict()
    used = 0.0
    hits = 0
    for u, length in zip(users.tolist(), lengths.tolist()):
        old = pool.pop(u, None)
        hits += old is not None
        if old is not None:
            used -= old * bytes_per_token
        pool[u] = int(length)
        used += int(length) * bytes_per_token
        while used > pool_bytes and pool:
            _, ev = pool.popitem(last=False)
            used -= ev * bytes_per_token
    return hits / max(int(users.size), 1)


def calibrate_pool(trace: Trace, cost: CostModel, target_hit: float, start_s: float, sample: int = 80_000) -> tuple:
    mask = trace.t >= start_s
    users = trace.user[mask]
    lengths = np.asarray([cost.clip(int(v)) for v in trace.length[mask].tolist()], dtype=np.int32)
    if users.size > sample:
        idx = np.linspace(0, users.size - 1, sample).astype(np.int64)
        users, lengths = users[idx], lengths[idx]
    bpt = float(cost.kv_bytes_per_token)
    lo, hi = 1e6, 1e12
    for _ in range(24):
        mid = math.sqrt(lo * hi)
        if lru_hit_rate(users, lengths, mid, bpt) < target_hit:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.03:
            break
    pool = math.sqrt(lo * hi)
    return pool, lru_hit_rate(users, lengths, pool, bpt)


def with_publishes(cfg: SimConfig, trace: Trace, hours: List[int]) -> SimConfig:
    return replace(cfg, publish_s=[trace.day_start_s + 3600.0 * h for h in hours])


def window_stats(result: SimResult, start_s: float, end_s: float, slo_ms: float) -> Dict[str, float]:
    mask = (result.arrival >= start_s) & (result.arrival < end_s) & ~np.isnan(result.latency_ms)
    if not mask.any():
        return {"n": 0.0, "p99_ms": float("nan"), "violation": float("nan"), "stale": float("nan"), "miss": float("nan")}
    lat = result.latency_ms[mask]
    kind = result.kind[mask]
    return {
        "n": float(mask.sum()),
        "p99_ms": float(np.percentile(lat, 99)),
        "p50_ms": float(np.percentile(lat, 50)),
        "violation": float(np.mean(lat > slo_ms)),
        "stale": float(np.mean(kind == KIND_BLUE)),
        "miss": float(np.mean(kind == KIND_MISS)),
        "green": float(np.mean((kind == KIND_GREEN) | (kind == KIND_UPGRADE))),
    }


def t_cover(result: SimResult, publish_s: float, horizon_s: float, target: float) -> Optional[float]:
    mask = (result.arrival >= publish_s) & (result.arrival < publish_s + horizon_s) & ~np.isnan(result.latency_ms)
    if not mask.any():
        return None
    t = result.arrival[mask] - publish_s
    green = ((result.kind[mask] == KIND_GREEN) | (result.kind[mask] == KIND_UPGRADE)).astype(np.float64)
    order = np.argsort(t)
    share = np.cumsum(green[order]) / np.arange(1, green.size + 1)
    hit = np.flatnonzero(share >= target)
    if hit.size == 0:
        return None
    return float(t[order][int(hit[0])] / 60.0)
