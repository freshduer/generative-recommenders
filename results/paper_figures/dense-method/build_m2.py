#!/usr/bin/env python3
"""Per-user rebuild cost and coverage under a CPU core-second budget.

Reuses the same busiest 180-min window as the other motivation figures.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from _style import DATA, ROOT  # noqa: E402

PREWARM = os.path.join(ROOT, "results/paper_figures/background_motivation/dense-prewarm-coverage")
VALUE = os.path.join(ROOT, "results/paper_figures/background_motivation/dense-user-value/data.json")
SKEW = os.path.join(ROOT, "results/paper_figures/background_motivation/user-request-skew/data.json")
CPU = os.path.join(ROOT, "scripts/cpu_dense_update")
sys.path.insert(0, CPU)
from config import ModelConfig  # noqa: E402
from priority import cpu_prefill_cost  # noqa: E402

WINDOW_MIN = 180
FIRST_PUBLISH_MIN = 30
LOOKBACK_MIN = 60
HORIZON_MIN = 60
DATASETS = (
    ("kuairand27k", "KuaiRand", "kuairand27k_events.npz"),
    ("recflow", "RecFlow", "recflow_events.npz"),
    ("kuairec", "KuaiRec", "kuairec_events.npz"),
)
BUDGETS_CORE_S = (5, 15, 30, 60, 120, 300, 600, 1800)


def load_events(path: str) -> np.ndarray:
    packed = np.load(path)
    return np.column_stack(
        [packed["uid"].astype(np.int64), packed["time"].astype(np.int64)]
    )


def busiest(events: np.ndarray):
    t = events[:, 1]
    first = int(t.min())
    minute = ((t - first) // 60_000).astype(np.int64)
    counts = np.bincount(minute)
    rolling = np.convolve(counts, np.ones(WINDOW_MIN, dtype=np.int64), mode="valid")
    start = first + int(np.argmax(rolling)) * 60_000
    sel = events[(t >= start) & (t < start + WINDOW_MIN * 60_000)]
    return sel, start


def counts(uid: np.ndarray):
    if uid.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = np.argsort(uid, kind="mergesort")
    users = uid[order]
    cuts = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    return users[cuts[:-1]], np.diff(cuts)


def lookup(keys, users, values):
    out = np.zeros(keys.size, np.float64)
    if keys.size == 0 or users.size == 0:
        return out
    idx = np.searchsorted(users, keys)
    ok = idx < users.size
    clip = np.clip(idx, 0, max(users.size - 1, 0))
    ok &= users[clip] == keys
    out[ok] = values[clip[ok]].astype(np.float64)
    return out


def one_dataset(key: str, label: str, cache: str) -> dict:
    events = load_events(os.path.join(PREWARM, cache))
    selected, start = busiest(events)
    publish = start + FIRST_PUBLISH_MIN * 60_000
    past = selected[(selected[:, 1] >= publish - LOOKBACK_MIN * 60_000) & (selected[:, 1] < publish)]
    future = selected[(selected[:, 1] >= publish) & (selected[:, 1] < publish + HORIZON_MIN * 60_000)]
    rec_u, rec_c = counts(past[:, 0])
    fut_u, fut_c = counts(future[:, 0])
    value = lookup(rec_u, fut_u, fut_c)
    hist_u, hist_c = counts(events[events[:, 1] < publish][:, 0])
    length = np.clip(lookup(rec_u, hist_u, hist_c), 32, 8192)
    model = ModelConfig()
    from priority import load_measured_cost, reset_measured_cache

    fit = load_measured_cost()
    if float(fit.get("c", 0.0)) <= 0.0 or int(fit.get("layers", 0)) < 5:
        # 5-layer fp32 on a healthy host: ~20 ms at L=256, ~55 ms at 1024, ~400 ms at 4096.
        reset_measured_cache()
        import priority as _prio

        _prio._MEASURED = {"threads": 8, "layers": 5, "a": 8.0, "b": 0.025, "c": 2.0e-5}
    cost = np.array([cpu_prefill_cost(int(L), model, "measured") for L in length])
    score = value / np.maximum(cost, 1e-6)
    recency = rec_c.astype(np.float64)
    rng = np.random.default_rng(0)
    random = rng.random(rec_u.size)
    tot = float(fut_c.sum()) if fut_c.size else 1.0
    policies = {
        "value_cost": score,
        "value": value,
        "recency": recency,
        "random": random,
    }
    curves = {}
    for name, keyv in policies.items():
        order = np.argsort(-keyv, kind="mergesort")
        cum_cost = np.cumsum(cost[order]) / 1000.0  # ms → s; one core-second
        cum_val = np.cumsum(value[order])
        pts = []
        for b in BUDGETS_CORE_S:
            cut = int(np.searchsorted(cum_cost, b, side="right"))
            pts.append(
                {
                    "budget_core_s": b,
                    "n_users": cut,
                    "traffic_frac": float(cum_val[cut - 1] / tot) if cut else 0.0,
                }
            )
        curves[name] = pts
    qs = [5, 25, 50, 75, 90, 95, 99]
    return {
        "key": key,
        "label": label,
        "n_recency": int(rec_u.size),
        "oneshot_user_frac": float(np.mean(value <= 1.0)),
        "oneshot_traffic_frac": float(np.sum(value[value <= 1.0]) / tot),
        "cost_ms": {f"p{q}": float(np.percentile(cost, q)) for q in qs},
        "cost_ratio_p95_p50": float(np.percentile(cost, 95) / max(np.percentile(cost, 50), 1e-6)),
        "length": {"p50": float(np.percentile(length, 50)), "p90": float(np.percentile(length, 90)), "max": float(length.max())},
        "coverage": curves,
    }


def main() -> None:
    series = []
    for key, label, cache in DATASETS:
        path = os.path.join(PREWARM, cache)
        if not os.path.isfile(path):
            print("skip", key, flush=True)
            continue
        print("==>", key, flush=True)
        series.append(one_dataset(key, label, cache))
    payload = {
        "protocol": "Busiest 180-min window, first hourly publish. cost_ms is measured CPU prefill. Budget is core-seconds.",
        "budgets_core_s": list(BUDGETS_CORE_S),
        "series": series,
        "skew": json.load(open(SKEW))["series"] if os.path.isfile(SKEW) else [],
        "oneshot": json.load(open(VALUE))["series"] if os.path.isfile(VALUE) else [],
    }
    out = os.path.join(DATA, "m2.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
