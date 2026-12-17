#!/usr/bin/env python3
"""Trace-driven recency-KV prewarm coverage sweep on three datasets.

User coverage is the fraction of 60-min recency users whose green KV is
ready at cutover. Traffic coverage is the fraction of next-hour requests
whose user was in that prewarmed set. Naive invalidate is a separate series.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MITIGATION = os.path.join(HERE, "..", "dense-kv-mitigation")
SPIKE = os.path.join(HERE, "..", "dense-kv-spike")
SPIKE_KUAIRAND_CACHE = os.path.join(SPIKE, "kuairand27k_events.npz")
BENCH_PATH = os.path.join(HERE, "prewarm_bench.json")

COVERAGES = (0.0, 0.10, 0.25, 0.50, 0.75, 1.00)
PUBLISH_HORIZON_MIN = 60

DATASETS = (
    {
        "key": "kuairand27k",
        "label": "KuaiRand-27K",
        "csv": os.path.join(REPO, "tmp/kuairand27k_hstu/sequences.csv"),
        "cache": os.path.join(HERE, "kuairand27k_events.npz"),
        "seed_cache": SPIKE_KUAIRAND_CACHE,
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "csv": os.path.join(REPO, "tmp/recflow_hstu/sequences.csv"),
        "cache": os.path.join(HERE, "recflow_events.npz"),
    },
    {
        "key": "taobao",
        "label": "Taobao",
        "csv": os.path.join(REPO, "tmp/taobao_hstu/sequences.csv"),
        "cache": os.path.join(HERE, "taobao_events.npz"),
    },
)


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_mitigation():
    return _load_module("dense_kv_mitigation_build", os.path.join(MITIGATION, "build_data.py"))


def load_spike():
    return _load_module("dense_kv_spike_build", os.path.join(SPIKE, "build_data.py"))


def load_events(spec: Dict[str, str], spike) -> np.ndarray:
    cache = spec["cache"]
    seed = spec.get("seed_cache")
    if not os.path.isfile(cache) and seed and os.path.isfile(seed):
        shutil.copy2(seed, cache)
        print(f"copied event cache {seed} -> {cache}", flush=True)
    if not os.path.isfile(spec["csv"]) and not os.path.isfile(cache):
        raise FileNotFoundError(f"missing sequences: {spec['csv']}")
    events = spike.load_kuairand_events(spec["csv"], cache)
    print(
        f"loaded {spec['key']:12s}  events={len(events)}  cache={os.path.relpath(cache, REPO)}",
        flush=True,
    )
    return events


def load_bench() -> Dict:
    if os.path.isfile(BENCH_PATH):
        with open(BENCH_PATH) as handle:
            return json.load(handle)
    return {}


def overlay_costs(mit, bench: Dict) -> Dict[str, float]:
    costs = mit.load_costs()
    exclusive = bench.get("exclusive_warmup_users_per_sec")
    concurrent = bench.get("concurrent_warmup_users_per_sec")
    fallback = bench.get("concurrent_fallback")
    if exclusive:
        costs["exclusive_users_per_sec"] = float(exclusive)
    else:
        costs["exclusive_users_per_sec"] = 1000.0 / max(float(costs["warm_ms"]), 1e-9)
    if concurrent and not fallback:
        costs["concurrent_users_per_sec"] = float(concurrent)
        costs["rate_source"] = "concurrent_lowpri_green_with_highpri_append"
    else:
        costs["concurrent_users_per_sec"] = float(costs["exclusive_users_per_sec"])
        costs["rate_source"] = (
            "exclusive_fallback" if fallback or concurrent is None else "exclusive"
        )
    idle = (bench.get("phases") or {}).get("baseline_append") or {}
    busy = (bench.get("phases") or {}).get("swr_append_plus_warmup") or {}
    idle_mean = float(idle.get("mean_request_ms") or 0.0)
    busy_mean = float(busy.get("mean_request_ms") or 0.0)
    if idle_mean > 0.0 and busy_mean > 0.0:
        scale = busy_mean / idle_mean
        costs["append_busy_ms"] = float(costs["append_ms"]) * scale
        costs["busy_source"] = (
            f"prewarm_bench concurrent/idle append scale {scale:.2f}x "
            f"({idle_mean:.3f}→{busy_mean:.3f} ms)"
        )
        costs["append_scale"] = scale
    else:
        costs["append_scale"] = None
    costs["bench"] = bench
    concurrent_rate = float(costs["concurrent_users_per_sec"])
    if concurrent_rate > 0:
        costs["warm_ms"] = 1000.0 / concurrent_rate
    return costs


def seconds_for(n_users: int, users_per_sec: float) -> float:
    if n_users <= 0:
        return 0.0
    return float(n_users) / max(float(users_per_sec), 1e-9)


def traffic_weighted_coverage(
    events: np.ndarray,
    start_ms: int,
    publish_min: float,
    prewarmed: Sequence[int],
    horizon_min: int = PUBLISH_HORIZON_MIN,
) -> Dict[str, float]:
    pub_ms = start_ms + int(round(publish_min * 60_000))
    end_ms = pub_ms + horizon_min * 60_000
    timestamps = events[:, 2]
    lo = int(np.searchsorted(timestamps, pub_ms, side="left"))
    hi = int(np.searchsorted(timestamps, end_ms, side="left"))
    n_req = hi - lo
    if n_req <= 0:
        return {
            "traffic_weighted_coverage": 0.0,
            "next_hour_requests": 0,
            "next_hour_covered_requests": 0,
            "next_hour_unique_users": 0,
        }
    uids = events[lo:hi, 0]
    if prewarmed:
        warmed = np.asarray(list(prewarmed), dtype=np.int64)
        covered = int(np.isin(uids, warmed).sum())
    else:
        covered = 0
    return {
        "traffic_weighted_coverage": covered / float(n_req),
        "next_hour_requests": int(n_req),
        "next_hour_covered_requests": int(covered),
        "next_hour_unique_users": int(len(np.unique(uids))),
    }


def suffix_cover_minutes(
    timeline: Dict,
    publish_min: float,
    p: float,
    horizon_min: int = PUBLISH_HORIZON_MIN,
) -> Optional[float]:
    """First minutes after publish when the remaining hour's fresh-hit rate >= p."""
    request = np.asarray(timeline["request_count"], dtype=np.float64)
    cold = np.asarray(timeline["cold_request_count"], dtype=np.float64)
    stale = np.asarray(timeline.get("stale_request_count") or np.zeros_like(request), dtype=np.float64)
    fresh = request - cold - stale
    start = min(max(int(publish_min), 0), len(request) - 1)
    end = min(start + horizon_min, len(request))
    req = request[start:end]
    hit = fresh[start:end]
    if req.size == 0 or float(req.sum()) <= 0:
        return None
    req_suf = np.cumsum(req[::-1])[::-1]
    hit_suf = np.cumsum(hit[::-1])[::-1]
    for offset in range(len(req)):
        if req_suf[offset] > 0 and hit_suf[offset] / req_suf[offset] >= p:
            return float(offset)
    return None


def attach_cover_times(summary: Dict, timeline: Dict, publish_times: np.ndarray) -> None:
    t90: List[Optional[float]] = []
    t99: List[Optional[float]] = []
    for publish_min in publish_times:
        remaining = min(PUBLISH_HORIZON_MIN, 180 - int(publish_min))
        t90.append(suffix_cover_minutes(timeline, float(publish_min), 0.90, remaining))
        t99.append(suffix_cover_minutes(timeline, float(publish_min), 0.99, remaining))
    summary["T_cover_90_per_publish"] = t90
    summary["T_cover_99_per_publish"] = t99
    summary["T_cover_90_min"] = t90[0] if t90 else None
    summary["T_cover_99_min"] = t99[0] if t99 else None
    finite90 = [x for x in t90[:2] if x is not None]
    finite99 = [x for x in t99[:2] if x is not None]
    summary["T_cover_90_mean_full_hours"] = (
        float(sum(finite90) / len(finite90)) if finite90 else None
    )
    summary["T_cover_99_mean_full_hours"] = (
        float(sum(finite99) / len(finite99)) if finite99 else None
    )
    summary["drain_success_T_cover_99_lt_60"] = (
        summary["T_cover_99_min"] is not None and summary["T_cover_99_min"] < 60.0
    )


def recency_at_publish(mit, events: np.ndarray, start_ms: int, publish_min: float):
    pub_ms = start_ms + int(round(publish_min * 60_000))
    last_seen = mit.last_seen_before(events, pub_ms)
    recent = mit.recency_users(last_seen, pub_ms, lookback_min=mit.LOOKBACK_MIN)
    return recent, last_seen, pub_ms


def run_cutover(
    mit,
    *,
    events_window: np.ndarray,
    start_ms: int,
    last_seen0: Dict[int, int],
    warm_users0: set,
    publish_times: np.ndarray,
    costs: Dict[str, float],
    leftover: str,
    drain_gpu_frac: float,
    prewarm_frac: Optional[float],
    prewarm_count: Optional[int],
    prewarm_sec: float,
    invalidate: bool,
):
    timeline, summary = mit.simulate_cutover(
        events_window,
        start_ms,
        last_seen0,
        warm_users0,
        publish_times,
        full_ms=float(costs["full_ms"]),
        append_ms=float(costs["append_ms"]),
        append_busy_ms=float(costs["append_busy_ms"]),
        warm_ms=float(costs["warm_ms"]),
        prewarm_sec=prewarm_sec,
        leftover=leftover,
        drain_gpu_frac=drain_gpu_frac,
        invalidate=invalidate,
        lookback_min=mit.LOOKBACK_MIN,
        metric_publish_times=publish_times,
        prewarm_count=prewarm_count,
        prewarm_frac=prewarm_frac,
        prewarm_align="after",
        sample_green_sec=5.0,
        sample_green_horizon_min=60.0,
    )
    attach_cover_times(summary, timeline, publish_times)
    return timeline, summary


def print_table(payload: Dict) -> None:
    header = (
        f"{'dataset':12s} {'pol':8s} {'cov':6s} {'n_rec':>7s} {'n_pre':>7s} "
        f"{'excl_s':>9s} {'conc_s':>9s} {'traf':>6s} {'peak':>8s} {'T99':>7s}"
    )
    print(header, flush=True)
    for key, panel in payload["datasets"].items():
        n_rec = int(panel["n_recency_first_publish"])
        for row in panel["table"]:
            t99 = row["T_cover_99_min"]
            t99_s = f"{t99:.1f}" if t99 is not None else ">60"
            print(
                f"{key:12s} {row['policy']:8s} {100.0 * row['coverage']:5.1f}% "
                f"{n_rec:7d} {row['n_prewarm']:7d} "
                f"{row['exclusive_s']:9.1f} {row['concurrent_s']:9.1f} "
                f"{row['traffic_weighted_coverage']:6.3f} "
                f"{row['cutover_peak_ms']:8.3f} {t99_s:>7s}",
                flush=True,
            )


def main() -> str:
    mit = load_mitigation()
    spike = load_spike()
    bench = load_bench()
    costs = overlay_costs(mit, bench)
    publish_times = mit.publish_schedule()
    first_publish = float(publish_times[0])

    datasets = {}
    for spec in DATASETS:
        events = load_events(spec, spike)
        selected, start_ms = mit.busiest_window(events)
        last_seen0 = mit.last_seen_before(events, start_ms)
        warm_users0 = set(last_seen0)
        recent, _, pub_ms = recency_at_publish(mit, events, start_ms, first_publish)
        n_recency = len(recent)
        hour_uids = selected[
            (selected[:, 2] >= pub_ms)
            & (selected[:, 2] < pub_ms + PUBLISH_HORIZON_MIN * 60_000),
            0,
        ]
        recency_traffic = (
            float(np.isin(hour_uids, np.asarray(recent, dtype=np.int64)).mean())
            if n_recency and len(hour_uids)
            else 0.0
        )
        print(
            f"{spec['key']:12s}  window_events={len(selected)}  "
            f"users={len({int(u) for u in selected[:, 0]})}  "
            f"warm0={len(warm_users0)}  recency={n_recency}  "
            f"next_hour={len(hour_uids)}  recency_traffic={recency_traffic:.3f}",
            flush=True,
        )

        series = {}
        summaries = {}
        table = []
        coverage_rows = []

        def record(
            key: str,
            label: str,
            coverage: float,
            n_prewarm: int,
            exclusive_s: float,
            concurrent_s: float,
            traffic: Dict[str, float],
            timeline: Dict,
            summary: Dict,
            leftover: str,
        ) -> None:
            summary = dict(summary)
            summary.update(
                {
                    "policy": key,
                    "label": label,
                    "coverage": coverage,
                    "n_recency": n_recency,
                    "n_prewarm": n_prewarm,
                    "exclusive_s": exclusive_s,
                    "concurrent_s": concurrent_s,
                    "within_60min_concurrent": concurrent_s < 3600.0,
                    **traffic,
                }
            )
            series[key] = {
                "label": label,
                "coverage": coverage,
                "leftover": leftover,
                "timeline": timeline,
            }
            summaries[key] = summary
            row = {
                "policy": key,
                "label": label,
                "coverage": coverage,
                "n_recency": n_recency,
                "n_prewarm": n_prewarm,
                "exclusive_s": exclusive_s,
                "concurrent_s": concurrent_s,
                "traffic_weighted_coverage": traffic["traffic_weighted_coverage"],
                "cutover_peak_ms": summary["cutover_peak_ms"],
                "cutover_mean_ms": summary["cutover_mean_ms"],
                "request_weighted_ms": summary["request_weighted_ms"],
                "mean_stale_fraction": summary["mean_stale_fraction"],
                "online_full_prefills": summary["online_full_prefills"],
                "T_cover_90_min": summary["T_cover_90_min"],
                "T_cover_99_min": summary["T_cover_99_min"],
                "drain_success_T_cover_99_lt_60": summary["drain_success_T_cover_99_lt_60"],
            }
            table.append(row)
            print(
                f"  {key:10s}  n_pre={n_prewarm:5d}  conc_s={concurrent_s:8.1f}  "
                f"traf={traffic['traffic_weighted_coverage']:.3f}  "
                f"peak={summary['cutover_peak_ms']:.3f}  "
                f"T99={summary['T_cover_99_min']}",
                flush=True,
            )

        naive_traffic = traffic_weighted_coverage(selected, start_ms, first_publish, ())
        naive_tl, naive_sum = run_cutover(
            mit,
            events_window=selected,
            start_ms=start_ms,
            last_seen0=last_seen0,
            warm_users0=warm_users0,
            publish_times=publish_times,
            costs=costs,
            leftover="lazy",
            drain_gpu_frac=0.0,
            prewarm_frac=0.0,
            prewarm_count=0,
            prewarm_sec=0.0,
            invalidate=True,
        )
        record(
            "naive",
            "Naive invalidate",
            0.0,
            0,
            0.0,
            0.0,
            naive_traffic,
            naive_tl,
            naive_sum,
            "lazy",
        )

        for frac in COVERAGES:
            n_prewarm = int(round(frac * n_recency))
            exclusive_s = seconds_for(n_prewarm, costs["exclusive_users_per_sec"])
            concurrent_s = seconds_for(n_prewarm, costs["concurrent_users_per_sec"])
            prewarmed = recent[:n_prewarm]
            traffic = traffic_weighted_coverage(
                selected, start_ms, first_publish, prewarmed
            )
            timeline, summary = run_cutover(
                mit,
                events_window=selected,
                start_ms=start_ms,
                last_seen0=last_seen0,
                warm_users0=warm_users0,
                publish_times=publish_times,
                costs=costs,
                leftover="swr",
                drain_gpu_frac=mit.DRAIN_GPU_FRAC,
                prewarm_frac=frac,
                prewarm_count=None,
                prewarm_sec=concurrent_s,
                invalidate=True,
            )
            key = f"swr_{int(round(100 * frac))}"
            record(
                key,
                f"SWR {int(round(100 * frac))}% recency",
                frac,
                n_prewarm,
                exclusive_s,
                concurrent_s,
                traffic,
                timeline,
                summary,
                "swr",
            )
            coverage_rows.append(
                {
                    "coverage": frac,
                    "n_prewarm": n_prewarm,
                    "exclusive_s": exclusive_s,
                    "concurrent_s": concurrent_s,
                    "traffic_weighted_coverage": traffic["traffic_weighted_coverage"],
                    "cutover_peak_ms": summary["cutover_peak_ms"],
                    "T_cover_90_min": summary["T_cover_90_min"],
                    "T_cover_99_min": summary["T_cover_99_min"],
                }
            )

        datasets[spec["key"]] = {
            "key": spec["key"],
            "label": spec["label"],
            "n_recency_first_publish": n_recency,
            "recency_traffic_coverage_100": recency_traffic,
            "traffic": {
                "dataset": spec["key"],
                "source": os.path.relpath(spec["csv"], REPO),
                "cache": os.path.relpath(spec["cache"], REPO),
                "selection": f"busiest contiguous {mit.WINDOW_MIN}-minute online window",
                "window_start_ms": int(start_ms),
                "events": int(len(selected)),
                "unique_users": int(len({int(uid) for uid in selected[:, 0]})),
                "pre_window_warm_users": int(len(warm_users0)),
                "first_publish_ms": int(pub_ms),
                "next_hour_requests": int(len(hour_uids)),
                "recency_users_in_lookback_60min": n_recency,
            },
            "coverage_rows": coverage_rows,
            "series": series,
            "summaries": summaries,
            "table": table,
        }

    payload = {
        "unit": "ms per request",
        "sequence_length": int(costs["online"]["sequence_length"]),
        "update_period_min": mit.UPDATE_PERIOD_MIN,
        "first_publish_min": mit.FIRST_PUBLISH_MIN,
        "bin_width_min": mit.BIN_MIN,
        "window_min": mit.WINDOW_MIN,
        "lookback_min": mit.LOOKBACK_MIN,
        "drain_gpu_frac": mit.DRAIN_GPU_FRAC,
        "coverages": list(COVERAGES),
        "full_prefill_ms": costs["full_ms"],
        "kv_append_ms": costs["append_ms"],
        "kv_append_busy_ms": costs["append_busy_ms"],
        "append_busy_source": costs["busy_source"],
        "warm_ms_per_user": costs["warm_ms"],
        "warm_source": costs["warm_source"],
        "exclusive_users_per_sec": costs["exclusive_users_per_sec"],
        "concurrent_users_per_sec": costs["concurrent_users_per_sec"],
        "rate_source": costs["rate_source"],
        "append_scale": costs.get("append_scale"),
        "benchmark": costs["online"],
        "prewarm_bench": {
            k: costs["bench"].get(k)
            for k in (
                "gpu",
                "device",
                "config",
                "exclusive_warmup_users_per_sec",
                "concurrent_warmup_users_per_sec",
                "concurrent_fallback",
                "append_scale_busy_over_idle",
                "rate_source",
                "notes",
                "phases",
            )
            if costs.get("bench")
        },
        "datasets": datasets,
        "method": (
            "User coverage: fraction of 60-min recency users whose green KV is "
            "ready at cutover. Traffic coverage: fraction of requests in the hour "
            "after publish whose user was in that prewarmed set. Recency users are "
            "those seen in the last 60 minutes at the first dense publish (minute 30 "
            "of the busiest contiguous 180-minute window); the catalog is not fully "
            "replaced. Policies: naive invalidate (leftover not SWR, 0 prewarm) and "
            "SWR leftover + 10% GPU drain at recency coverages 0/10/25/50/75/100%. "
            "Prewarm wall-clock uses measured concurrent low-priority green prefill "
            "while high-priority serving continues. T_cover(p) is minutes after "
            "publish until the remaining hour's requests hit green/fresh KV at rate "
            ">= p. Drain success is T_cover(0.99) < 60 min."
        ),
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print_table(payload)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
