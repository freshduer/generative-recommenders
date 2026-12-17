#!/usr/bin/env python3
"""User-level request skew: cumulative next-hour coverage of recency users.

Reuses the dense-user-value event caches, busiest 180-min window, and first
hourly publish. Recency users (seen in the 60 min before publish) are the
KV-rebuild candidates. Ranking them by next-hour request count is the
oracle recomputation value of a green prefill; a random subset of the same
size is the uniform baseline.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
USER_VALUE = os.path.abspath(os.path.join(HERE, "..", "dense-user-value"))
CURVE_POINTS = 72
HEAD_PCTS = (5.0, 10.0, 20.0, 30.0, 40.0)


def load_uv():
    path = os.path.join(USER_VALUE, "build_data.py")
    spec = importlib.util.spec_from_file_location("dense_user_value_build", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["dense_user_value_build"] = module
    spec.loader.exec_module(module)
    return module


def downsample(x: np.ndarray, y: np.ndarray, n: int) -> tuple[list, list]:
    if x.size <= n:
        return [float(v) for v in x], [float(v) for v in y]
    keep = {0, x.size - 1}
    for pct in HEAD_PCTS:
        keep.add(int(np.argmin(np.abs(x - pct))))
    keep.update(np.linspace(0, x.size - 1, n).astype(int).tolist())
    pick = np.asarray(sorted(keep), dtype=np.int64)
    return [float(v) for v in x[pick]], [float(v) for v in y[pick]]


def gini(counts: np.ndarray) -> float:
    ranked = np.sort(counts.astype(np.float64))
    n = ranked.size
    total = float(ranked.sum())
    if n <= 1 or total <= 0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * ranked) / (n * total)) - (n + 1.0) / n)


def coverage_curve(values: np.ndarray, n_all_req: int) -> dict:
    n_u = int(values.size)
    order = np.argsort(-values, kind="mergesort")
    ranked = values[order].astype(np.float64)
    covered = float(ranked.sum())
    frac_set = np.cumsum(ranked) / max(covered, 1.0)
    frac_all = np.cumsum(ranked) / max(n_all_req, 1)
    user_pct = 100.0 * np.concatenate(
        ([0.0], np.arange(1, n_u + 1, dtype=np.float64) / max(n_u, 1))
    )
    req_pct = 100.0 * np.concatenate(([0.0], frac_set))
    xs, ys = downsample(user_pct, req_pct, CURVE_POINTS)
    _, rs = downsample(user_pct, user_pct, CURVE_POINTS)
    head = []
    for pct in HEAD_PCTS:
        cut = int(max(round(pct / 100.0 * n_u), 1)) if n_u else 0
        head.append(
            {
                "user_pct": float(pct),
                "n_users": cut,
                "request_pct": float(100.0 * frac_set[cut - 1]) if n_u else 0.0,
                "all_request_pct": float(100.0 * frac_all[cut - 1]) if n_u else 0.0,
                "random_pct": float(pct),
                "value_at_cut": float(ranked[cut - 1]) if n_u else 0.0,
            }
        )
    return {
        "n_users": n_u,
        "n_requests_covered": int(covered),
        "gini": gini(ranked),
        "head": head,
        "user_pct": xs,
        "request_pct": ys,
        "random_pct": rs,
    }


def analyze(uv, cache: str) -> dict:
    events = uv.load_events(cache)
    selected, start_ms = uv.busiest_window(events)
    pub_ms = start_ms + uv.FIRST_PUBLISH_MIN * 60_000
    end_ms = pub_ms + uv.HORIZON_MIN * 60_000
    look_ms = pub_ms - uv.LOOKBACK_MIN * 60_000
    past = events[events[:, 2] < pub_ms]
    rec = past[past[:, 2] >= look_ms]
    hour = selected[(selected[:, 2] >= pub_ms) & (selected[:, 2] < end_ms)]
    rec_u, rec_c = uv.counts_for(rec[:, 0])
    hour_u, hour_c = uv.counts_for(hour[:, 0])
    n_req = int(hour.shape[0])
    future = uv.lookup(rec_u, hour_u, hour_c)
    oracle = coverage_curve(future, n_req)
    # Rank-by-lookback uses recency visit counts as the sort key, but the
    # covered mass is still next-hour requests of those same users.
    order_lb = np.argsort(-rec_c, kind="mergesort")
    covered = float(future.sum())
    frac_lb = np.cumsum(future[order_lb]) / max(covered, 1.0)
    n_rec = int(rec_u.size)
    user_pct = 100.0 * np.concatenate(
        ([0.0], np.arange(1, n_rec + 1, dtype=np.float64) / max(n_rec, 1))
    )
    req_lb = 100.0 * np.concatenate(([0.0], frac_lb))
    xs, ys_lb = downsample(user_pct, req_lb, CURVE_POINTS)
    lookback_head = []
    for pct in HEAD_PCTS:
        cut = int(max(round(pct / 100.0 * n_rec), 1)) if n_rec else 0
        lookback_head.append(
            {
                "user_pct": float(pct),
                "n_users": cut,
                "request_pct": float(100.0 * frac_lb[cut - 1]) if n_rec else 0.0,
            }
        )
    returned = future > 0
    return {
        "n_recency": n_rec,
        "n_next_requests": n_req,
        "n_next_users": int(hour_u.size),
        "n_returned": int(returned.sum()),
        "return_frac": float(returned.mean()) if n_rec else 0.0,
        "recency_traffic_frac": float(future.sum() / max(n_req, 1)),
        "mean_future_requests": float(future.mean()) if n_rec else 0.0,
        "max_future_requests": float(future.max()) if n_rec else 0.0,
        "window_start_ms": int(start_ms),
        "publish_ms": int(pub_ms),
        "oracle": oracle,
        "lookback_rank": {
            "n_users": n_rec,
            "head": lookback_head,
            "user_pct": xs,
            "request_pct": ys_lb,
            "random_pct": oracle["random_pct"],
        },
        "lookback_visits_gini": gini(rec_c.astype(np.float64)),
    }


def main() -> str:
    uv = load_uv()
    series = []
    for spec in uv.DATASETS:
        panel = analyze(uv, spec["cache"])
        panel["key"] = spec["key"]
        panel["label"] = spec["label"]
        series.append(panel)
        top20 = next(h for h in panel["oracle"]["head"] if h["user_pct"] == 20.0)
        top20_lb = next(
            h for h in panel["lookback_rank"]["head"] if h["user_pct"] == 20.0
        )
        print(
            f"{spec['label']:12s}  recency={panel['n_recency']:5d}  "
            f"next_req={panel['n_next_requests']:6d}  "
            f"return={100.0 * panel['return_frac']:5.1f}%  "
            f"recency_traf={100.0 * panel['recency_traffic_frac']:5.1f}%  "
            f"oracle@20={top20['request_pct']:5.1f}%  "
            f"lookback@20={top20_lb['request_pct']:5.1f}%  "
            f"gini={panel['oracle']['gini']:.3f}",
            flush=True,
        )
    payload = {
        "protocol": (
            "Busiest contiguous 180-min window, first hourly dense publish "
            "(minute 30). Recency users are those seen in the previous 60 min; "
            "they are the KV-rebuild candidates after a dense update. Oracle "
            "ranks those users by their actual next-hour request count, "
            "including zeros for users who do not return. Lookback ranks the "
            "same users by visit count in the lookback window. Random is the "
            "expected coverage of a uniform recency subset. The y-axis is the "
            "share of next-hour requests belonging to those recency users, so "
            "each curve ends at 100%. recency_traffic_frac is the share of "
            "all next-hour requests that this user set accounts for. "
            "No synthetic requests are added."
        ),
        "window_min": uv.WINDOW_MIN,
        "first_publish_min": uv.FIRST_PUBLISH_MIN,
        "lookback_min": uv.LOOKBACK_MIN,
        "horizon_min": uv.HORIZON_MIN,
        "head_pcts": list(HEAD_PCTS),
        "series": series,
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(out, flush=True)
    return out


if __name__ == "__main__":
    main()
