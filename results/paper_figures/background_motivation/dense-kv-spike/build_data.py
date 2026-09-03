#!/usr/bin/env python3
"""Build a trace-driven dense-update KV latency timeline.

GPU kernel times are measured by benchmark.py. Cache state is simulated over
real RecFlow and KuaiRand-27K request timestamps. Users seen before the
plotted window start warm; a new user's first request pays full prefill.
A dense publish then invalidates every KV, while the no-update policy
keeps reusing it. Dense cadence matches the 1h period used in the
quality ablation.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
BENCHMARK = os.path.join(HERE, "benchmark.json")
RECFLOW = os.path.join(
    REPO,
    "results/dense_timescale_ablation/multidataset/"
    "recflow/anchor/temporal_stream.pt",
)
KUAIRAND_CSV = os.path.join(REPO, "tmp/kuairand27k_hstu/sequences.csv")
KUAIRAND_CACHE = os.path.join(HERE, "kuairand27k_events.npz")

WINDOW_MIN = 180
BIN_MIN = 1
FIRST_PUBLISH_MIN = 30
UPDATE_PERIOD_MIN = 60
N_BINS = WINDOW_MIN // BIN_MIN

DATASETS = (
    {
        "key": "recflow",
        "label": "RecFlow",
        "kind": "temporal_stream",
        "path": RECFLOW,
    },
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "kind": "kuairand_sequences",
        "path": KUAIRAND_CSV,
        "cache": KUAIRAND_CACHE,
    },
)


def load_kuairand_events(csv_path: str, cache_path: str) -> np.ndarray:
    if os.path.isfile(cache_path):
        packed = np.load(cache_path)
        return np.column_stack(
            [
                packed["uid"].astype(np.int64),
                packed["item"].astype(np.int64),
                packed["time"].astype(np.int64),
            ]
        )
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"missing KuaiRand sequences: {csv_path}")
    csv.field_size_limit(sys.maxsize)
    uids: List[int] = []
    items: List[int] = []
    times: List[int] = []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            seq_items = json.loads(row["sequence_item_ids"])
            seq_ts = json.loads(row["sequence_timestamps"])
            uid = int(row["user_id"])
            uids.extend([uid] * len(seq_ts))
            items.extend(seq_items)
            times.extend(seq_ts)
    events = np.column_stack(
        [
            np.asarray(uids, dtype=np.int64),
            np.asarray(items, dtype=np.int64),
            np.asarray(times, dtype=np.int64),
        ]
    )
    events = events[np.argsort(events[:, 2], kind="mergesort")]
    np.savez_compressed(
        cache_path, uid=events[:, 0], item=events[:, 1], time=events[:, 2]
    )
    return events


def load_dataset(spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    if spec["kind"] == "temporal_stream":
        if not os.path.isfile(spec["path"]):
            raise FileNotFoundError(f"missing traffic artifact: {spec['path']}")
        artifact = torch.load(spec["path"], map_location="cpu", weights_only=False)
        events = artifact["online_events"].numpy().astype(np.int64, copy=False)
        meta = {
            "dataset": artifact.get("dataset", spec["key"]),
            "source": os.path.relpath(spec["path"], REPO),
        }
        return events, meta
    events = load_kuairand_events(spec["path"], spec["cache"])
    meta = {
        "dataset": "kuairand-27k",
        "source": os.path.relpath(spec["path"], REPO),
        "n_users_in_sequences": 8000,
    }
    return events, meta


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


def pack_bins(
    request_counts: np.ndarray,
    cold_counts: np.ndarray,
    full_ms: float,
    append_ms: float,
) -> Dict[str, List[float]]:
    fraction = np.divide(
        cold_counts,
        request_counts,
        out=np.zeros_like(cold_counts, dtype=np.float64),
        where=request_counts > 0,
    )
    lower = np.zeros(N_BINS, dtype=np.float64)
    upper = np.zeros(N_BINS, dtype=np.float64)
    for index, (cold, total) in enumerate(zip(cold_counts, request_counts)):
        lower[index], upper[index] = wilson_interval(int(cold), int(total))
    delta = full_ms - append_ms
    return {
        "cold_request_count": cold_counts.tolist(),
        "cold_request_fraction": fraction.tolist(),
        "mean_latency_ms": (append_ms + fraction * delta).tolist(),
        "latency_ci_low_ms": (append_ms + lower * delta).tolist(),
        "latency_ci_high_ms": (append_ms + upper * delta).tolist(),
    }


def simulate(
    events: np.ndarray,
    start_ms: int,
    full_ms: float,
    append_ms: float,
    warm_users0: set[int],
    publish_times: np.ndarray | None,
) -> Dict[str, List[float]]:
    request_counts = np.zeros(N_BINS, dtype=np.int64)
    cold_counts = np.zeros(N_BINS, dtype=np.int64)
    epoch = 0
    warm_users = set(warm_users0)

    for uid_raw, _item, timestamp_raw in events:
        elapsed_min = (int(timestamp_raw) - start_ms) / 60_000.0
        if publish_times is not None and len(publish_times) > 0:
            new_epoch = int(np.searchsorted(publish_times, elapsed_min, side="right"))
            if new_epoch != epoch:
                epoch = new_epoch
                warm_users.clear()
        bin_index = min(int(elapsed_min // BIN_MIN), N_BINS - 1)
        request_counts[bin_index] += 1
        uid = int(uid_raw)
        if uid not in warm_users:
            cold_counts[bin_index] += 1
            warm_users.add(uid)

    packed = pack_bins(request_counts, cold_counts, full_ms, append_ms)
    packed["request_count"] = request_counts.tolist()
    packed["time_min"] = (np.arange(N_BINS) * BIN_MIN + BIN_MIN * 0.5).tolist()
    if publish_times is not None:
        packed["publish_times_min"] = publish_times.tolist()
    return packed


def run_dataset(
    spec: Dict[str, Any],
    full_ms: float,
    append_ms: float,
    publish_times: np.ndarray,
) -> Dict[str, Any]:
    events, meta = load_dataset(spec)
    selected, start_ms = busiest_window(events)
    warm_users0 = {
        int(uid) for uid in events[events[:, 2] < start_ms][:, 0].tolist()
    }
    window_users = {int(uid) for uid in selected[:, 0].tolist()}
    timeline = simulate(
        selected, start_ms, full_ms, append_ms, warm_users0, publish_times
    )
    timeline_no_update = simulate(
        selected, start_ms, full_ms, append_ms, warm_users0, None
    )
    print(
        f"{spec['key']:10s}  events={len(selected)}  users={len(window_users)}  "
        f"warm0={len(warm_users0)}  new={len(window_users - warm_users0)}  "
        f"qpm={len(selected) / WINDOW_MIN:.1f}",
        flush=True,
    )
    return {
        "key": spec["key"],
        "label": spec["label"],
        "traffic": {
            **meta,
            "selection": (
                f"busiest contiguous {WINDOW_MIN}-minute online window"
            ),
            "window_start_ms": start_ms,
            "events": int(len(selected)),
            "unique_users": int(len(window_users)),
            "pre_window_warm_users": int(len(warm_users0)),
            "new_users_in_window": int(len(window_users - warm_users0)),
        },
        "timeline": timeline,
        "timeline_no_update": timeline_no_update,
    }


def main() -> str:
    if not os.path.isfile(BENCHMARK):
        raise FileNotFoundError("run benchmark.py before build_data.py")

    with open(BENCHMARK) as handle:
        measured = json.load(handle)
    full_ms = float(measured["full_prefill_ms"])
    append_ms = float(measured["kv_append_ms"])
    publish_times = publish_schedule()
    panels = [run_dataset(spec, full_ms, append_ms, publish_times) for spec in DATASETS]

    payload = {
        "unit": "ms per request",
        "sequence_length": int(measured["sequence_length"]),
        "update_period_min": UPDATE_PERIOD_MIN,
        "first_publish_min": FIRST_PUBLISH_MIN,
        "bin_width_min": BIN_MIN,
        "window_min": WINDOW_MIN,
        "full_prefill_ms": full_ms,
        "kv_append_ms": append_ms,
        "spike_ratio": full_ms / append_ms,
        "benchmark": measured,
        "panels": panels,
        "method": (
            "Real RecFlow and KuaiRand-27K arrivals drive cache state. Users "
            "observed before the window already have KV. A new user's first "
            "request pays measured full-prefill latency; later requests reuse "
            "measured KV-append. Each hourly dense publish clears every KV; "
            "the no-update policy never does."
        ),
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
