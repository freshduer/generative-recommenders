#!/usr/bin/env python3
"""Simulate dense-switch KV policies on the KuaiRand-27K spike trace.

Online kernel times come from dense-kv-spike/benchmark.json. Background
warming throughput comes from this folder's benchmark.json when present,
otherwise from the cropped L=8192 batched measurement. Dense publishes
once per hour so leftover drain can finish and append latency can fall
back to the idle kernel before the next cutover.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SPIKE_DIR = os.path.join(HERE, "..", "dense-kv-spike")
SPIKE_BENCH = os.path.join(SPIKE_DIR, "benchmark.json")
LOCAL_BENCH = os.path.join(HERE, "benchmark.json")
PROD_SERVING = os.path.join(HERE, "prod_serving.json")
CROPPED = os.path.join(SPIKE_DIR, "..", "mot_kv_latency_cropped.json")

WINDOW_MIN = 180
BIN_MIN = 1
FIRST_PUBLISH_MIN = 30
UPDATE_PERIOD_MIN = 60
LOOKBACK_MIN = 60
PREWARM_SEC = 10.0
STAGGER_SHARDS = 15
DRAIN_GPU_FRAC = 0.10


def _load_spike_build():
    path = os.path.join(SPIKE_DIR, "build_data.py")
    spec = importlib.util.spec_from_file_location("spike_kv_build", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_kuairand_events() -> Tuple[np.ndarray, Dict[str, str]]:
    spike = _load_spike_build()
    events = spike.load_kuairand_events(spike.KUAIRAND_CSV, spike.KUAIRAND_CACHE)
    return events, {
        "dataset": "kuairand-27k",
        "source": os.path.relpath(spike.KUAIRAND_CSV, REPO),
        "cache": os.path.relpath(spike.KUAIRAND_CACHE, REPO),
    }


def last_seen_before(events: np.ndarray, start_ms: int) -> Dict[int, int]:
    cut = int(np.searchsorted(events[:, 2], start_ms, side="left"))
    if cut == 0:
        return {}
    uid = events[:cut, 0]
    ts = events[:cut, 2]
    rev_uid = uid[::-1]
    uniq, index = np.unique(rev_uid, return_index=True)
    rev_ts = ts[::-1]
    return {int(user): int(rev_ts[pos]) for user, pos in zip(uniq, index)}


def busiest_window(events: np.ndarray) -> Tuple[np.ndarray, int]:
    timestamps = events[:, 2]
    first_ms = int(timestamps.min())
    minute = ((timestamps - first_ms) // 60_000).astype(np.int64)
    counts = np.bincount(minute)
    if len(counts) < WINDOW_MIN:
        raise RuntimeError("traffic trace is shorter than the requested window")
    rolling = np.convolve(counts, np.ones(WINDOW_MIN, dtype=np.int64), mode="valid")
    start_min = int(np.argmax(rolling))
    start_ms = first_ms + start_min * 60_000
    stop_ms = start_ms + WINDOW_MIN * 60_000
    selected = events[(timestamps >= start_ms) & (timestamps < stop_ms)]
    return selected, start_ms


def wilson_interval(cold: int, total: int) -> Tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.96
    p = cold / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def publish_schedule() -> np.ndarray:
    return np.arange(
        FIRST_PUBLISH_MIN,
        WINDOW_MIN,
        UPDATE_PERIOD_MIN,
        dtype=np.float64,
    )


def load_costs() -> Dict[str, float]:
    if not os.path.isfile(SPIKE_BENCH):
        raise FileNotFoundError("run dense-kv-spike/benchmark.py first")
    with open(SPIKE_BENCH) as handle:
        online = json.load(handle)
    full_ms = float(online["full_prefill_ms"])
    append_ms = float(online["kv_append_ms"])
    warm_ms = full_ms
    crop_full = None
    crop_append = None
    warm_source = "online batch-1 full prefill"

    if os.path.isfile(LOCAL_BENCH):
        with open(LOCAL_BENCH) as handle:
            local = json.load(handle)
        chosen = (local.get("warming") or {}).get("chosen") or {}
        if chosen.get("ms_per_user"):
            warm_ms = float(chosen["ms_per_user"])
            warm_source = (
                f"batched prefill batch={chosen.get('batch_size')} "
                f"({warm_ms:.3f} ms/user)"
            )
        crop = local.get("crop") or {}
        if crop.get("full_prefill_ms"):
            crop_full = float(crop["full_prefill_ms"])
            crop_append = float(crop.get("kv_append_ms") or append_ms)
    elif os.path.isfile(CROPPED):
        with open(CROPPED) as handle:
            cropped = json.load(handle)
        for row in cropped.get("rows") or []:
            if int(row.get("sequence_length", 0)) != 8192:
                continue
            batch = float(row.get("batch_size") or 1)
            warm_ms = float(row["full_ms"]) / batch
            warm_source = f"cropped L=8192 batch={int(batch)} ({warm_ms:.3f} ms/user)"
            break

    append_busy_ms = append_ms
    busy_source = "no same-GPU measurement; append left unchanged"
    if os.path.isfile(PROD_SERVING):
        with open(PROD_SERVING) as handle:
            prod = json.load(handle)
        phases = prod.get("phases") or {}
        idle = phases.get("baseline_append") or {}
        busy = phases.get("swr_append_plus_warmup") or {}
        idle_mean = float(idle.get("mean_request_ms") or 0.0)
        busy_mean = float(busy.get("mean_request_ms") or 0.0)
        if idle_mean > 0.0 and busy_mean > 0.0:
            scale = busy_mean / idle_mean
            append_busy_ms = append_ms * scale
            busy_source = (
                f"same-GPU concurrent prefill scales append by {scale:.2f}x "
                f"(prod mean {idle_mean:.3f}→{busy_mean:.3f} ms)"
            )

    return {
        "full_ms": full_ms,
        "append_ms": append_ms,
        "append_busy_ms": append_busy_ms,
        "busy_source": busy_source,
        "warm_ms": warm_ms,
        "warm_source": warm_source,
        "crop_full_ms": crop_full,
        "crop_append_ms": crop_append,
        "online": online,
    }


@dataclass
class Policy:
    key: str
    label: str
    mode: str
    prewarm_sec: float = 0.0
    leftover: str = "lazy"
    drain_gpu_frac: float = 0.0
    lookback_min: Optional[int] = LOOKBACK_MIN
    full_ms: Optional[float] = None
    append_ms: Optional[float] = None


def recency_users(
    last_seen: Dict[int, int],
    now_ms: int,
    lookback_min: Optional[int] = LOOKBACK_MIN,
) -> List[int]:
    if lookback_min is None:
        users = list(last_seen)
    else:
        cutoff = now_ms - lookback_min * 60_000
        users = [uid for uid, seen in last_seen.items() if seen >= cutoff]
    users.sort(key=lambda uid: last_seen[uid], reverse=True)
    return users


def pack_bins(
    request_counts: np.ndarray,
    cold_counts: np.ndarray,
    stale_counts: np.ndarray,
    full_ms: float,
    append_ms: float,
    latency_sum: Optional[np.ndarray] = None,
    hit_latency_sum: Optional[np.ndarray] = None,
    hit_counts: Optional[np.ndarray] = None,
) -> Dict[str, List[float]]:
    fraction = np.divide(
        cold_counts,
        request_counts,
        out=np.zeros_like(cold_counts, dtype=np.float64),
        where=request_counts > 0,
    )
    stale_frac = np.divide(
        stale_counts,
        request_counts,
        out=np.zeros_like(stale_counts, dtype=np.float64),
        where=request_counts > 0,
    )
    lower = np.zeros(WINDOW_MIN, dtype=np.float64)
    upper = np.zeros(WINDOW_MIN, dtype=np.float64)
    for index, (cold, total) in enumerate(zip(cold_counts, request_counts)):
        lower[index], upper[index] = wilson_interval(int(cold), int(total))
    if latency_sum is None:
        mean = append_ms + fraction * (full_ms - append_ms)
        append_bin = np.full(WINDOW_MIN, append_ms, dtype=np.float64)
    else:
        mean = np.divide(
            latency_sum,
            request_counts,
            out=np.zeros(WINDOW_MIN, dtype=np.float64),
            where=request_counts > 0,
        )
        append_bin = np.full(WINDOW_MIN, append_ms, dtype=np.float64)
        if hit_latency_sum is not None and hit_counts is not None:
            np.divide(
                hit_latency_sum,
                hit_counts,
                out=append_bin,
                where=hit_counts > 0,
            )
    delta = full_ms - append_bin
    if hit_latency_sum is None or hit_counts is None:
        hit = append_bin.copy()
    else:
        hit = np.divide(
            hit_latency_sum,
            hit_counts,
            out=np.full(WINDOW_MIN, append_ms, dtype=np.float64),
            where=hit_counts > 0,
        )
    return {
        "cold_request_count": cold_counts.tolist(),
        "cold_request_fraction": fraction.tolist(),
        "stale_request_count": stale_counts.tolist(),
        "stale_request_fraction": stale_frac.tolist(),
        "mean_latency_ms": mean.tolist(),
        "hit_latency_ms": hit.tolist(),
        "latency_ci_low_ms": (append_bin + lower * delta).tolist(),
        "latency_ci_high_ms": (append_bin + upper * delta).tolist(),
        "request_count": request_counts.tolist(),
        "hit_request_count": (
            hit_counts.tolist()
            if hit_counts is not None
            else (request_counts - cold_counts).tolist()
        ),
        "time_min": (np.arange(WINDOW_MIN) + 0.5).tolist(),
    }


def summarize(
    packed: Dict[str, List[float]],
    *,
    full_ms: float,
    append_ms: float,
    warm_ms: float,
    background_warmed: int,
    prewarmed: int,
    recency_at_publish: Sequence[int],
    publish_times: Sequence[float],
) -> Dict[str, float]:
    requests = np.asarray(packed["request_count"], dtype=np.float64)
    latency = np.asarray(packed["mean_latency_ms"], dtype=np.float64)
    stale = np.asarray(packed["stale_request_fraction"], dtype=np.float64)
    cold = np.asarray(packed["cold_request_count"], dtype=np.float64)
    total = float(requests.sum())
    weighted = float(np.dot(latency, requests) / max(total, 1.0))
    peak_i = int(np.argmax(latency))
    after = FIRST_PUBLISH_MIN
    peak_after = float(np.max(latency[after:])) if after < len(latency) else float(np.max(latency))
    cutover_idx = [min(int(minute), WINDOW_MIN - 1) for minute in publish_times]
    cutover_ms = [float(latency[index]) for index in cutover_idx]
    return {
        "request_weighted_ms": weighted,
        "peak_bin_ms": float(latency[peak_i]),
        "peak_bin_min": float(packed["time_min"][peak_i]),
        "peak_after_first_publish_ms": peak_after,
        "cutover_latency_ms": cutover_ms,
        "cutover_peak_ms": float(max(cutover_ms)) if cutover_ms else peak_after,
        "cutover_mean_ms": float(sum(cutover_ms) / len(cutover_ms)) if cutover_ms else weighted,
        "mean_stale_fraction": float(np.dot(stale, requests) / max(total, 1.0)),
        "online_full_prefills": float(cold.sum()),
        "background_warmed_users": int(background_warmed),
        "prewarmed_users_per_publish": int(prewarmed),
        "prewarm_gpu_sec": float(prewarmed) * warm_ms / 1000.0,
        "recency_users_at_first_publish": int(recency_at_publish[0] if recency_at_publish else 0),
        "full_prefill_ms": full_ms,
        "kv_append_ms": append_ms,
    }


def simulate_stagger(
    events: np.ndarray,
    start_ms: int,
    full_ms: float,
    append_ms: float,
    warm_users0: Iterable[int],
    publish_times: np.ndarray,
    n_shards: int = STAGGER_SHARDS,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    request_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    cold_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    stale_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    user_epoch = {int(uid): 0 for uid in warm_users0}
    shard_dt = UPDATE_PERIOD_MIN / n_shards

    for uid_raw, _item, timestamp_raw in events:
        elapsed_min = (int(timestamp_raw) - start_ms) / 60_000.0
        uid = int(uid_raw)
        k = int(np.searchsorted(publish_times, elapsed_min, side="right"))
        if k == 0:
            needed = 0
        else:
            last_p = float(publish_times[k - 1])
            delay = (uid % n_shards) * shard_dt
            needed = k if elapsed_min >= last_p + delay else k - 1
        bin_index = min(int(elapsed_min // BIN_MIN), WINDOW_MIN - 1)
        request_counts[bin_index] += 1
        has = user_epoch.get(uid)
        if has != needed:
            cold_counts[bin_index] += 1
            user_epoch[uid] = needed
        elif k > needed:
            stale_counts[bin_index] += 1

    packed = pack_bins(request_counts, cold_counts, stale_counts, full_ms, append_ms)
    packed["publish_times_min"] = publish_times.tolist()
    summary = summarize(
        packed,
        full_ms=full_ms,
        append_ms=append_ms,
        warm_ms=full_ms,
        background_warmed=0,
        prewarmed=0,
        recency_at_publish=(),
        publish_times=publish_times,
    )
    summary["stagger_shards"] = n_shards
    return packed, summary


def simulate_cutover(
    events: np.ndarray,
    start_ms: int,
    last_seen0: Dict[int, int],
    warm_users0: Iterable[int],
    publish_times: np.ndarray,
    *,
    full_ms: float,
    append_ms: float,
    append_busy_ms: float,
    warm_ms: float,
    prewarm_sec: float,
    leftover: str,
    drain_gpu_frac: float,
    invalidate: bool,
    lookback_min: Optional[int] = LOOKBACK_MIN,
    metric_publish_times: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    request_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    cold_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    stale_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    latency_sum = np.zeros(WINDOW_MIN, dtype=np.float64)
    hit_latency_sum = np.zeros(WINDOW_MIN, dtype=np.float64)
    hit_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    last_seen = dict(last_seen0)
    has_kv = set(int(uid) for uid in warm_users0)
    fresh = set(has_kv)
    pending: List[int] = []
    pending_set = set()
    credit_ms = 0.0
    prev_ms = start_ms
    pub_idx = 0
    background_warmed = 0
    prewarmed_counts: List[int] = []
    recency_counts: List[int] = []

    publish_ms_list = [
        start_ms + int(round(minute * 60_000)) for minute in publish_times
    ]
    prewarm_ms = prewarm_sec * 1000.0

    def drain(until_ms: int) -> None:
        nonlocal credit_ms, background_warmed
        if drain_gpu_frac <= 0 or not pending:
            return
        credit_ms += max(0, until_ms - prev_ms) * drain_gpu_frac
        while pending and credit_ms >= warm_ms:
            uid = pending.pop(0)
            pending_set.discard(uid)
            has_kv.add(uid)
            fresh.add(uid)
            credit_ms -= warm_ms
            background_warmed += 1

    def enqueue(users: Sequence[int]) -> None:
        for uid in users:
            if uid in fresh or uid in pending_set:
                continue
            pending.append(uid)
            pending_set.add(uid)

    def do_publish(publish_ms: int) -> None:
        nonlocal credit_ms, fresh, has_kv, pending, pending_set
        recent = recency_users(last_seen, publish_ms, lookback_min=lookback_min)
        recency_counts.append(len(recent))
        k = int(prewarm_sec * 1000.0 / max(warm_ms, 1e-9)) if prewarm_sec > 0 else 0
        prewarmed = recent[:k]
        prewarmed_counts.append(len(prewarmed))
        if not invalidate:
            enqueue(recent)
            return
        former = set(has_kv)
        fresh = set(prewarmed)
        if leftover == "swr":
            has_kv = former | set(prewarmed)
        else:
            has_kv = set(prewarmed)
        pending = []
        pending_set = set()
        credit_ms = 0.0
        ordered = [uid for uid in recent if uid not in fresh]
        seen = set(ordered)
        rest = [uid for uid in former if uid not in seen and uid not in fresh]
        rest.sort(key=lambda item: last_seen.get(item, 0), reverse=True)
        ordered.extend(rest)
        enqueue(ordered)

    def gpu_occupancy(now_ms: int) -> float:
        # Prewarm is a burst on the same GPU just before cutover.
        for publish_ms in publish_ms_list:
            if publish_ms - prewarm_ms <= now_ms < publish_ms:
                return 1.0
        # Leftover drain keeps a concurrent prefill stream busy for
        # drain_gpu_frac of wall-clock while the queue is nonempty.
        if pending and drain_gpu_frac > 0:
            return float(drain_gpu_frac)
        return 0.0

    def append_latency(now_ms: int) -> float:
        weight = gpu_occupancy(now_ms)
        return append_ms + weight * (append_busy_ms - append_ms)

    for uid_raw, _item, timestamp_raw in events:
        now_ms = int(timestamp_raw)
        uid = int(uid_raw)
        while pub_idx < len(publish_ms_list) and publish_ms_list[pub_idx] <= now_ms:
            drain(publish_ms_list[pub_idx])
            prev_ms = publish_ms_list[pub_idx]
            do_publish(publish_ms_list[pub_idx])
            pub_idx += 1
        drain(now_ms)
        prev_ms = now_ms

        elapsed_min = (now_ms - start_ms) / 60_000.0
        bin_index = min(int(elapsed_min // BIN_MIN), WINDOW_MIN - 1)
        request_counts[bin_index] += 1
        cold = False
        if uid in fresh:
            pass
        elif leftover == "swr" and uid in has_kv:
            stale_counts[bin_index] += 1
        else:
            cold = True
            cold_counts[bin_index] += 1
            has_kv.add(uid)
            fresh.add(uid)
            if uid in pending_set:
                pending = [other for other in pending if other != uid]
                pending_set.discard(uid)
        last_seen[uid] = now_ms

        if cold:
            latency = full_ms
        else:
            latency = append_latency(now_ms)
            hit_latency_sum[bin_index] += latency
            hit_counts[bin_index] += 1
        latency_sum[bin_index] += latency

    packed = pack_bins(
        request_counts,
        cold_counts,
        stale_counts,
        full_ms,
        append_ms,
        latency_sum=latency_sum,
        hit_latency_sum=hit_latency_sum,
        hit_counts=hit_counts,
    )
    packed["publish_times_min"] = publish_times.tolist()
    metric_times = (
        metric_publish_times if metric_publish_times is not None else publish_times
    )
    summary = summarize(
        packed,
        full_ms=full_ms,
        append_ms=append_ms,
        warm_ms=warm_ms,
        background_warmed=background_warmed,
        prewarmed=prewarmed_counts[0] if prewarmed_counts else 0,
        recency_at_publish=recency_counts,
        publish_times=metric_times,
    )
    hit = np.asarray(packed["hit_latency_ms"], dtype=np.float64)
    hit_n = np.asarray(packed["hit_request_count"], dtype=np.float64)
    summary["hit_weighted_ms"] = float(np.dot(hit, hit_n) / max(float(hit_n.sum()), 1.0))
    summary["append_busy_ms"] = append_busy_ms
    summary["prewarm_sec"] = prewarm_sec
    summary["drain_gpu_frac"] = drain_gpu_frac
    summary["recency_users_per_publish"] = recency_counts
    summary["prewarmed_per_publish"] = prewarmed_counts
    return packed, summary


def policies_for(costs: Dict[str, float]) -> List[Policy]:
    return [
        Policy("naive", "Naive invalidate", "cutover"),
        Policy(
            "prewarm10s_swr",
            "Prewarm + SWR",
            "cutover",
            prewarm_sec=PREWARM_SEC,
            leftover="swr",
            drain_gpu_frac=DRAIN_GPU_FRAC,
        ),
        Policy("no_update", "No dense update", "none"),
    ]


def run_policy(
    policy: Policy,
    *,
    events: np.ndarray,
    start_ms: int,
    last_seen0: Dict[int, int],
    warm_users0: set[int],
    publish_times: np.ndarray,
    costs: Dict[str, float],
) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
    full_ms = float(policy.full_ms if policy.full_ms is not None else costs["full_ms"])
    append_ms = float(
        policy.append_ms if policy.append_ms is not None else costs["append_ms"]
    )
    append_busy_ms = float(costs.get("append_busy_ms") or append_ms)
    if policy.mode == "stagger":
        return simulate_stagger(
            events,
            start_ms,
            full_ms,
            append_ms,
            warm_users0,
            publish_times,
        )
    if policy.mode == "none":
        return simulate_cutover(
            events,
            start_ms,
            last_seen0,
            warm_users0,
            np.asarray([], dtype=np.float64),
            full_ms=full_ms,
            append_ms=append_ms,
            append_busy_ms=append_busy_ms,
            warm_ms=float(costs["warm_ms"]),
            prewarm_sec=0.0,
            leftover="lazy",
            drain_gpu_frac=0.0,
            invalidate=False,
            lookback_min=policy.lookback_min,
            metric_publish_times=publish_times,
        )
    return simulate_cutover(
        events,
        start_ms,
        last_seen0,
        warm_users0,
        publish_times,
        full_ms=full_ms,
        append_ms=append_ms,
        append_busy_ms=append_busy_ms,
        warm_ms=float(costs["warm_ms"]),
        prewarm_sec=policy.prewarm_sec,
        leftover=policy.leftover,
        drain_gpu_frac=policy.drain_gpu_frac,
        invalidate=True,
        lookback_min=policy.lookback_min,
        metric_publish_times=publish_times,
    )


def main() -> str:
    costs = load_costs()
    events, traffic_meta = load_kuairand_events()
    selected, start_ms = busiest_window(events)
    last_seen0 = last_seen_before(events, start_ms)
    warm_users0 = set(last_seen0)
    publish_times = publish_schedule()

    series = {}
    summaries = {}
    for policy in policies_for(costs):
        timeline, summary = run_policy(
            policy,
            events=selected,
            start_ms=start_ms,
            last_seen0=last_seen0,
            warm_users0=warm_users0,
            publish_times=publish_times,
            costs=costs,
        )
        series[policy.key] = {
            "label": policy.label,
            "mode": policy.mode,
            "timeline": timeline,
        }
        summaries[policy.key] = summary
        print(
            f"{policy.key:16s}  cutover={summary['cutover_mean_ms']:.2f} ms  "
            f"peak@cut={summary['cutover_peak_ms']:.2f} ms  "
            f"mean={summary['request_weighted_ms']:.2f} ms  "
            f"hit={summary.get('hit_weighted_ms', 0):.3f} ms  "
            f"cold={summary['online_full_prefills']:.0f}  "
            f"stale={summary['mean_stale_fraction']:.3f}  "
            f"prewarm={summary.get('prewarm_gpu_sec', 0):.1f}s  "
            f"bg_warm={summary['background_warmed_users']}",
            flush=True,
        )

    payload = {
        "unit": "ms per request",
        "sequence_length": int(costs["online"]["sequence_length"]),
        "update_period_min": UPDATE_PERIOD_MIN,
        "first_publish_min": FIRST_PUBLISH_MIN,
        "bin_width_min": BIN_MIN,
        "window_min": WINDOW_MIN,
        "lookback_min": LOOKBACK_MIN,
        "prewarm_sec": PREWARM_SEC,
        "stagger_shards": STAGGER_SHARDS,
        "drain_gpu_frac": DRAIN_GPU_FRAC,
        "full_prefill_ms": costs["full_ms"],
        "kv_append_ms": costs["append_ms"],
        "kv_append_busy_ms": costs["append_busy_ms"],
        "append_busy_source": costs["busy_source"],
        "warm_ms_per_user": costs["warm_ms"],
        "warm_source": costs["warm_source"],
        "crop_full_prefill_ms": costs["crop_full_ms"],
        "benchmark": costs["online"],
        "traffic": {
            **traffic_meta,
            "selection": f"busiest contiguous {WINDOW_MIN}-minute online window",
            "window_start_ms": start_ms,
            "events": int(len(selected)),
            "unique_users": int(len({int(uid) for uid in selected[:, 0]})),
            "pre_window_warm_users": int(len(warm_users0)),
        },
        "series": series,
        "summaries": summaries,
        "method": (
            "KuaiRand-27K arrivals (same busiest 3h window as dense-kv-spike). "
            "Request latency mixes KV-append and first-seen full prefill. Naive "
            "clears every KV at each hourly dense publish. Prewarm+SWR keeps leftover "
            "users on the previous dense at append latency, but same-GPU warming "
            "scales that append by the measured concurrent-prefill factor during the "
            "10s prewarm burst and at 10% occupancy while the leftover drain queue is "
            "nonempty. After the queue drains, append returns to the idle kernel until "
            "the next hour. No-update never warms, so it keeps the idle append kernel."
        ),
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
