#!/usr/bin/env python3
"""Repeat-user value: one-shot vs repeat traffic, and rank-by-visits vs random.

Same busiest 180-min window and first hourly publish as the other dense
motivation figures. Next-hour requests are the value of a prefill.
"""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
PREWARM = os.path.join(HERE, "..", "dense-prewarm-coverage")
UPDATE = os.path.join(HERE, "..", "dense-update-time", "data.json")

WINDOW_MIN = 180
FIRST_PUBLISH_MIN = 30
LOOKBACK_MIN = 60
HORIZON_MIN = 60
HORIZON_30_MIN = 30
CURVE_POINTS = 36
PROFILE_POINTS = 56
HEAD_PCTS = (10.0, 20.0, 30.0)
PAPER_L = 8192


def profile_curve(user_pct: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if user_pct.size <= 1:
        return user_pct, y
    grid = np.unique(
        np.concatenate(
            (
                np.linspace(user_pct[0], 25.0, 28),
                np.linspace(25.0, user_pct[-1], PROFILE_POINTS - 27),
            )
        )
    )
    grid = grid[(grid >= user_pct[0]) & (grid <= user_pct[-1])]
    return grid, np.interp(grid, user_pct, y)


def active_window_profile(selected: np.ndarray, start_ms: int, end_ms: int) -> dict:
    sl = selected[(selected[:, 2] >= start_ms) & (selected[:, 2] < end_ms)]
    users, counts = counts_for(sl[:, 0])
    n_req = int(sl.shape[0])
    n_u = int(users.size)
    order = np.argsort(-counts, kind="mergesort")
    ranked = counts[order].astype(np.float64)
    lorenz_y = np.cumsum(ranked) / max(n_req, 1)
    user_pct = 100.0 * np.arange(1, n_u + 1, dtype=np.float64) / max(n_u, 1)
    if n_u > 1:
        grid, profile_cum = profile_curve(user_pct, 100.0 * lorenz_y)
        profile_value = np.interp(grid, user_pct, ranked)
    else:
        grid = user_pct
        profile_cum = 100.0 * lorenz_y
        profile_value = ranked
    head = []
    for pct in HEAD_PCTS:
        cut = int(max(round(pct / 100.0 * n_u), 1))
        head.append(
            {
                "user_pct": float(pct),
                "n_users": cut,
                "traffic_frac": float(lorenz_y[cut - 1]) if n_u else 0.0,
                "value_at_cut": float(ranked[cut - 1]) if n_u else 0.0,
            }
        )

    def at_pct(pct: float) -> float:
        cut = int(max(round(pct / 100.0 * n_u), 1))
        return float(lorenz_y[cut - 1]) if n_u else 0.0

    return {
        "n_users": n_u,
        "n_requests": n_req,
        "head": head,
        "top20_user_traffic_frac": at_pct(20.0),
        "top40_user_traffic_frac": at_pct(40.0),
        "value_profile": {
            "user_pct": [float(v) for v in grid],
            "requests": [float(v) for v in profile_value],
            "cum_traffic_pct": [float(v) for v in profile_cum],
        },
    }


def catalog_gpu(events: np.ndarray, past: np.ndarray, hour_u: np.ndarray, hour_c: np.ndarray, n_req: int) -> dict:
    cat_u, cat_c = counts_for(events[:, 0])
    past_u, past_c = counts_for(past[:, 0])
    n_cat = int(cat_u.size)
    hist = lookup(cat_u, past_u, past_c)
    kv = np.minimum(hist, float(PAPER_L))
    hour_on_cat = lookup(cat_u, hour_u, hour_c)
    user_pct = 100.0 * np.arange(1, n_cat + 1, dtype=np.float64) / max(n_cat, 1)
    order_g = np.argsort(-kv, kind="mergesort")
    ranked_kv = kv[order_g]
    kv_tot = float(ranked_kv.sum())
    gpu_y = np.cumsum(ranked_kv) / max(kv_tot, 1.0)
    gpu_traf_y = np.cumsum(hour_on_cat[order_g]) / max(n_req, 1)
    life = cat_c.astype(np.float64)
    order_l = np.argsort(-life, kind="mergesort")
    life_y = np.cumsum(life[order_l]) / max(float(life.sum()), 1.0)
    grid, gpu_grid = profile_curve(user_pct, 100.0 * gpu_y)
    _, gpu_traf_grid = profile_curve(user_pct, 100.0 * gpu_traf_y)
    _, life_grid = profile_curve(user_pct, 100.0 * life_y)
    gpu_head = []
    traffic_head = []
    for pct in HEAD_PCTS:
        cut = int(max(round(pct / 100.0 * n_cat), 1))
        gpu_head.append(
            {
                "user_pct": float(pct),
                "n_users": cut,
                "gpu_frac": float(gpu_y[cut - 1]) if n_cat else 0.0,
                "traffic_frac": float(gpu_traf_y[cut - 1]) if n_cat else 0.0,
                "kv_tokens_at_cut": float(ranked_kv[cut - 1]) if n_cat else 0.0,
            }
        )
        traffic_head.append(
            {
                "user_pct": float(pct),
                "n_users": cut,
                "traffic_frac": float(life_y[cut - 1]) if n_cat else 0.0,
            }
        )
    top20 = int(max(round(0.20 * n_cat), 1))
    n_active = int((hour_on_cat > 0).sum())
    return {
        "n_catalog": n_cat,
        "n_active": n_active,
        "active_user_frac": (n_active / n_cat) if n_cat else 0.0,
        "kv_tokens": kv_tot,
        "hist_p50": float(np.percentile(hist, 50)) if n_cat else 0.0,
        "hist_p90": float(np.percentile(hist, 90)) if n_cat else 0.0,
        "hist_max": float(hist.max()) if n_cat else 0.0,
        "top20_user_gpu_frac": float(gpu_y[top20 - 1]) if n_cat else 0.0,
        "top20_user_traffic_frac": float(gpu_traf_y[top20 - 1]) if n_cat else 0.0,
        "top20_catalog_req_frac": float(life_y[top20 - 1]) if n_cat else 0.0,
        "head": gpu_head,
        "traffic_head": traffic_head,
        "gpu_profile": {
            "user_pct": [float(v) for v in grid],
            "cum_gpu_pct": [float(v) for v in gpu_grid],
            "cum_traffic_pct": [float(v) for v in gpu_traf_grid],
        },
        "traffic_profile": {
            "user_pct": [float(v) for v in grid],
            "cum_traffic_pct": [float(v) for v in life_grid],
        },
    }

DATASETS = (
    {
        "key": "kuairand27k",
        "label": "KuaiRand",
        "cache": os.path.join(PREWARM, "kuairand27k_events.npz"),
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "cache": os.path.join(PREWARM, "recflow_events.npz"),
    },
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "cache": os.path.join(PREWARM, "kuairec_events.npz"),
    },
)


def load_events(cache: str) -> np.ndarray:
    packed = np.load(cache)
    return np.column_stack(
        [
            packed["uid"].astype(np.int64),
            packed["item"].astype(np.int64),
            packed["time"].astype(np.int64),
        ]
    )


def busiest_window(events: np.ndarray) -> tuple[np.ndarray, int]:
    timestamps = events[:, 2]
    first_ms = int(timestamps.min())
    minute = ((timestamps - first_ms) // 60_000).astype(np.int64)
    counts = np.bincount(minute)
    if counts.size < WINDOW_MIN:
        raise RuntimeError("trace shorter than the 180-min window")
    rolling = np.convolve(counts, np.ones(WINDOW_MIN, dtype=np.int64), mode="valid")
    start_ms = first_ms + int(np.argmax(rolling)) * 60_000
    selected = events[
        (timestamps >= start_ms) & (timestamps < start_ms + WINDOW_MIN * 60_000)
    ]
    return selected, start_ms


def counts_for(uid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if uid.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order = np.argsort(uid, kind="mergesort")
    users = uid[order]
    cuts = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    return users[cuts[:-1]], np.diff(cuts)


def lookup(keys: np.ndarray, users: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.zeros(keys.size, dtype=np.float64)
    if keys.size == 0 or users.size == 0:
        return out
    index = np.searchsorted(users, keys)
    ok = index < users.size
    clipped = np.clip(index, 0, max(users.size - 1, 0))
    ok &= users[clipped] == keys
    out[ok] = values[clipped[ok]].astype(np.float64)
    return out


def downsample_xy(x: np.ndarray, y: np.ndarray, n: int) -> tuple[list, list]:
    if x.size <= n:
        return [float(v) for v in x], [float(v) for v in y]
    pick = np.unique(
        np.concatenate(
            ([0], np.linspace(0, x.size - 1, n - 1).astype(int), [x.size - 1])
        )
    )
    return [float(v) for v in x[pick]], [float(v) for v in y[pick]]


def analyze(cache: str, n_admit: int) -> dict:
    events = load_events(cache)
    selected, start_ms = busiest_window(events)
    pub_ms = start_ms + FIRST_PUBLISH_MIN * 60_000
    end_ms = pub_ms + HORIZON_MIN * 60_000
    look_ms = pub_ms - LOOKBACK_MIN * 60_000
    past = events[events[:, 2] < pub_ms]
    rec = past[past[:, 2] >= look_ms]
    hour = selected[(selected[:, 2] >= pub_ms) & (selected[:, 2] < end_ms)]
    rec_u, rec_c = counts_for(rec[:, 0])
    hour_u, hour_c = counts_for(hour[:, 0])
    n_req = int(hour.shape[0])
    n_hour = int(hour_u.size)
    oneshot = hour_c == 1
    repeat = hour_c >= 2
    hour_on_rec = lookup(rec_u, hour_u, hour_c)
    returned = hour_on_rec > 0
    rec_traffic = float(hour_on_rec.sum())
    order = np.argsort(-rec_c, kind="mergesort")
    ranked = np.cumsum(hour_on_rec[order])
    n_rec = int(rec_u.size)
    k = np.arange(1, n_rec + 1, dtype=np.float64)
    rank_y = ranked / max(n_req, 1)
    random_y = (k / max(n_rec, 1)) * (rec_traffic / max(n_req, 1))
    win60 = active_window_profile(selected, pub_ms, end_ms)
    win30 = active_window_profile(
        selected, pub_ms, pub_ms + HORIZON_30_MIN * 60_000
    )
    mean_value = float(hour_c.mean()) if n_hour else 0.0
    gpu = catalog_gpu(events, past, hour_u, hour_c, n_req)
    admit_k = min(int(n_admit), n_rec)
    rank_at_admit = float(rank_y[admit_k - 1]) if admit_k else 0.0
    random_at_admit = float(random_y[admit_k - 1]) if admit_k else 0.0
    kx, ky = downsample_xy(k, rank_y, CURVE_POINTS)
    _, ry = downsample_xy(k, random_y, CURVE_POINTS)
    return {
        "n_recency": n_rec,
        "n_next_requests": n_req,
        "n_next_users": n_hour,
        "oneshot_users": int(oneshot.sum()),
        "oneshot_user_frac": float(oneshot.mean()) if n_hour else 0.0,
        "oneshot_traffic_frac": float(hour_c[oneshot].sum() / n_req) if n_req else 0.0,
        "repeat_users": int(repeat.sum()),
        "repeat_user_frac": float(repeat.mean()) if n_hour else 0.0,
        "repeat_traffic_frac": float(hour_c[repeat].sum() / n_req) if n_req else 0.0,
        "return_frac": float(returned.mean()) if n_rec else 0.0,
        "recency_traffic_frac": rec_traffic / max(n_req, 1),
        "top20_user_traffic_frac": win60["top20_user_traffic_frac"],
        "top40_user_traffic_frac": win60["top40_user_traffic_frac"],
        "mean_value": mean_value,
        "max_value": float(max(win60["value_profile"]["requests"])) if win60["n_users"] else 0.0,
        "head": win60["head"],
        "value_profile": win60["value_profile"],
        "window_30": win30,
        "window_60": win60,
        "admit_k": admit_k,
        "rank_traffic_at_admit": rank_at_admit,
        "random_traffic_at_admit": random_at_admit,
        "coverage": {
            "n_users": [int(v) for v in kx],
            "rank_traffic_frac": ky,
            "random_traffic_frac": ry,
        },
        "n_catalog": gpu["n_catalog"],
        "kv_tokens": gpu["kv_tokens"],
        "hist_p50": gpu["hist_p50"],
        "hist_p90": gpu["hist_p90"],
        "hist_max": gpu["hist_max"],
        "n_active_catalog": gpu["n_active"],
        "active_catalog_frac": gpu["active_user_frac"],
        "top20_catalog_gpu_frac": gpu["top20_user_gpu_frac"],
        "top20_catalog_traffic_frac": gpu["top20_user_traffic_frac"],
        "top20_catalog_req_frac": gpu["top20_catalog_req_frac"],
        "gpu_head": gpu["head"],
        "traffic_head": gpu["traffic_head"],
        "gpu_profile": gpu["gpu_profile"],
        "traffic_profile": gpu["traffic_profile"],
    }


def main() -> str:
    with open(UPDATE) as handle:
        n_admit = int(json.load(handle)["hbm"]["n_green"])
    series = []
    for spec in DATASETS:
        panel = analyze(spec["cache"], n_admit)
        panel["key"] = spec["key"]
        panel["label"] = spec["label"]
        series.append(panel)
        print(
            f"{spec['label']:10s}  oneshot {100.0 * panel['oneshot_user_frac']:4.1f}% users / "
            f"{100.0 * panel['oneshot_traffic_frac']:4.1f}% traffic  "
            f"admit {panel['admit_k']} rank={100.0 * panel['rank_traffic_at_admit']:4.1f}% "
            f"random={100.0 * panel['random_traffic_at_admit']:4.1f}%  "
            f"30min top20={100.0 * panel['window_30']['top20_user_traffic_frac']:4.1f}% "
            f"top40={100.0 * panel['window_30']['top40_user_traffic_frac']:4.1f}%  "
            f"60min top20={100.0 * panel['window_60']['top20_user_traffic_frac']:4.1f}% "
            f"top40={100.0 * panel['window_60']['top40_user_traffic_frac']:4.1f}%",
            flush=True,
        )
    payload = {
        "protocol": (
            "Busiest 180-min window, first hourly publish. Recency users are "
            "those seen in the previous 60 min. Next-hour request counts are "
            "the value of a green prefill. Rank-by-visits sorts recency users "
            "by lookback visit count; random is the expected coverage of a "
            "uniform subset of the same size. Window Lorenz ranks users who "
            "actually appear in the next 30/60 min by that window's request "
            "count; zeros are not padded in from the catalog."
        ),
        "lookback_min": LOOKBACK_MIN,
        "horizon_min": HORIZON_MIN,
        "horizon_30_min": HORIZON_30_MIN,
        "n_admit": n_admit,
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
