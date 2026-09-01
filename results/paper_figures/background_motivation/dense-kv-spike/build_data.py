#!/usr/bin/env python3
"""Build a trace-driven dense-update KV latency timeline.

GPU kernel times are measured by benchmark.py. Cache state is simulated over
real RecFlow request timestamps. Users seen before the plotted window start
warm; a new user's first request pays full prefill. A dense publish then
invalidates every KV, while the no-update policy keeps reusing it.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
BENCHMARK = os.path.join(HERE, "benchmark.json")
TRAFFIC = os.path.join(
    REPO,
    "results/dense_timescale_ablation/multidataset/"
    "recflow/anchor/temporal_stream.pt",
)

WINDOW_MIN = 50
BIN_MIN = 1
FIRST_PUBLISH_MIN = 5
UPDATE_PERIOD_MIN = 15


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
    lower = np.zeros(WINDOW_MIN, dtype=np.float64)
    upper = np.zeros(WINDOW_MIN, dtype=np.float64)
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
    request_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    cold_counts = np.zeros(WINDOW_MIN, dtype=np.int64)
    epoch = 0
    warm_users = set(warm_users0)

    for uid_raw, _item, timestamp_raw in events:
        elapsed_min = (int(timestamp_raw) - start_ms) / 60_000.0
        if publish_times is not None and len(publish_times) > 0:
            new_epoch = int(np.searchsorted(publish_times, elapsed_min, side="right"))
            if new_epoch != epoch:
                epoch = new_epoch
                warm_users.clear()
        bin_index = min(int(elapsed_min // BIN_MIN), WINDOW_MIN - 1)
        request_counts[bin_index] += 1
        uid = int(uid_raw)
        if uid not in warm_users:
            cold_counts[bin_index] += 1
            warm_users.add(uid)

    packed = pack_bins(request_counts, cold_counts, full_ms, append_ms)
    packed["request_count"] = request_counts.tolist()
    packed["time_min"] = (np.arange(WINDOW_MIN) + 0.5).tolist()
    if publish_times is not None:
        packed["publish_times_min"] = publish_times.tolist()
    return packed


def main() -> str:
    if not os.path.isfile(BENCHMARK):
        raise FileNotFoundError("run benchmark.py before build_data.py")
    if not os.path.isfile(TRAFFIC):
        raise FileNotFoundError(f"missing RecFlow traffic artifact: {TRAFFIC}")

    with open(BENCHMARK) as handle:
        measured = json.load(handle)
    artifact = torch.load(TRAFFIC, map_location="cpu", weights_only=False)
    events = artifact["online_events"].numpy()
    selected, start_ms = busiest_window(events)
    warm_users0 = {
        int(uid) for uid in events[events[:, 2] < start_ms][:, 0].tolist()
    }
    window_users = {int(uid) for uid in selected[:, 0].tolist()}
    full_ms = float(measured["full_prefill_ms"])
    append_ms = float(measured["kv_append_ms"])
    publish_times = publish_schedule()
    timeline = simulate(
        selected, start_ms, full_ms, append_ms, warm_users0, publish_times
    )
    timeline_no_update = simulate(
        selected, start_ms, full_ms, append_ms, warm_users0, None
    )

    payload = {
        "unit": "ms per request",
        "sequence_length": int(measured["sequence_length"]),
        "update_period_min": UPDATE_PERIOD_MIN,
        "bin_width_min": BIN_MIN,
        "window_min": WINDOW_MIN,
        "full_prefill_ms": full_ms,
        "kv_append_ms": append_ms,
        "spike_ratio": full_ms / append_ms,
        "benchmark": measured,
        "traffic": {
            "dataset": artifact["dataset"],
            "source": os.path.relpath(TRAFFIC, REPO),
            "selection": "busiest contiguous 50-minute online window",
            "window_start_ms": start_ms,
            "events": int(len(selected)),
            "unique_users": int(len(window_users)),
            "pre_window_warm_users": int(len(warm_users0)),
            "new_users_in_window": int(len(window_users - warm_users0)),
        },
        "timeline": timeline,
        "timeline_no_update": timeline_no_update,
        "method": (
            "Real RecFlow arrivals drive cache state. Users observed before the "
            "window already have KV. A new user's first request pays measured "
            "full-prefill latency; later requests reuse measured KV-append. "
            "Each dense publish clears every KV; the no-update policy never does."
        ),
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
