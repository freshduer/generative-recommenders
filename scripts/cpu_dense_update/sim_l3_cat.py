#!/usr/bin/env python3
"""Replay measured serve traces through a latency-aware CAT controller.

Does not write resctrl. Two measured endpoints (quiet vs same-L3 rebuild)
are mixed by rebuild_ways. The controller only sees serve P99.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from controller import L3CatConfig, L3CatController  # noqa: E402
from topology import apply_l3_split, l3_way_masks  # noqa: E402

TRACE = os.path.join(HERE, "data", "l3_trace.npz")
OUT = os.path.join(HERE, "data", "l3_cat_sim.json")
TOTAL_WAYS = 15
WIN = 200
WINDOWS = 40
SLO_MS = 20.0


def mix_latency(none: np.ndarray, same: np.ndarray, rebuild_ways: int, idx: np.ndarray) -> np.ndarray:
    span = max(TOTAL_WAYS - 3, 1)
    t = float(np.clip((rebuild_ways - 1) / span, 0.0, 1.0))
    return (1.0 - t) * none[idx] + t * same[idx]


def run_policy(name: str, none: np.ndarray, same: np.ndarray, dynamic: bool, start_ways: int) -> dict:
    ctrl = L3CatController(
        L3CatConfig(total_ways=TOTAL_WAYS, slo_ms=SLO_MS, window_s=1.0)
    )
    ctrl.rebuild_ways = start_ways
    ctrl.mba_pct = 100 if start_ways > 4 else 40
    n = none.size
    rng = np.random.default_rng(0)
    lat_all: list[float] = []
    rows = []
    now = 0.0
    for w in range(WINDOWS):
        idx = rng.integers(0, n, size=WIN)
        ways = ctrl.rebuild_ways if dynamic else start_ways
        lat = mix_latency(none, same, ways, idx)
        for x in lat:
            ctrl.observe(float(x))
        now += 1.0
        state = ctrl.step(now) if dynamic else ctrl.last
        if dynamic:
            ways = state.rebuild_ways
        lat_all.extend(float(x) for x in lat)
        rows.append(
            {
                "window": w,
                "rebuild_ways": int(ways),
                "serve_ways": int(TOTAL_WAYS - ways),
                "mba_pct": int(state.mba_pct if dynamic else ctrl.mba_pct),
                "p50_ms": float(np.median(lat)),
                "p99_ms": float(np.percentile(lat, 99)),
            }
        )
    arr = np.asarray(lat_all, dtype=np.float64)
    return {
        "name": name,
        "dynamic": dynamic,
        "p50_ms": float(np.median(arr)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_rebuild_ways": float(np.mean([r["rebuild_ways"] for r in rows])),
        "windows": rows,
    }


def main() -> None:
    blob = np.load(TRACE, allow_pickle=True)
    none = np.asarray(blob["none"], dtype=np.float64)
    same = np.asarray(blob["same_llc"], dtype=np.float64)
    serve_m, rebuild_m = l3_way_masks(4, TOTAL_WAYS)
    applied = apply_l3_split(rebuild_ways=4, mba_pct=60, total_ways=TOTAL_WAYS)
    policies = [
        run_policy("isolated", none, same, False, 1),
        run_policy("static-full", none, same, False, TOTAL_WAYS - 2),
        run_policy("dynamic-cat", none, same, True, TOTAL_WAYS - 2),
    ]
    out = {
        "host": os.uname().nodename.split(".")[0],
        "note": "CAT decisions only; resctrl write skipped unless mounted",
        "resctrl_applied": bool(applied),
        "total_ways": TOTAL_WAYS,
        "slo_ms": SLO_MS,
        "example_masks": {"serve": hex(serve_m), "rebuild_4ways": hex(rebuild_m)},
        "policies": {p["name"]: p for p in policies},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(out, handle, indent=2)
    print(json.dumps({k: out[k] for k in out if k != "policies"}, indent=2))
    for name, p in out["policies"].items():
        print(
            f"{name:13s}  p50={p['p50_ms']:.2f}  p99={p['p99_ms']:.2f}  "
            f"mean_ways={p['mean_rebuild_ways']:.1f}",
            flush=True,
        )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
