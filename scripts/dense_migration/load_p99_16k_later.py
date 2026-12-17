#!/usr/bin/env python3
"""16k P99 curve from later real windows. No QPS multiplication, no user clones.

Uses the hours after peak on the busiest day, plus the peak hour of every
later calendar day. Each window is replayed as recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

from costmodel import CostModel
from load_p99_16k import run_window
from load_sweep import aggregate_repeats, summarize
from sim import calibrate_pool
from trace import (
    DAY_MS,
    LABELS,
    TZ_OFFSET_MS,
    _visits,
    busiest_day_start_ms,
    load_day,
    window,
)

FIG = os.path.join(REPO, "results/paper_figures/background_motivation/dense-load-latency")
DEFAULT_OUT = os.path.join(FIG, "data_16k_later.json")
DEFAULT_COST = os.path.join(HERE, "cost_model_NVIDIA_A800_80GB_PCIe.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cost", default=DEFAULT_COST)
    p.add_argument("--datasets", default="kuairand,kuairec,recflow")
    p.add_argument("--max-prefill-tokens", type=int, default=16384)
    p.add_argument("--hit-target", type=float, default=0.25)
    p.add_argument("--warmup-s", type=float, default=900.0)
    p.add_argument("--measure-s", type=float, default=90.0)
    p.add_argument("--slo-ms", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--min-visits", type=int, default=40)
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def later_day_starts(key: str) -> Tuple[int, List[int]]:
    time_ms = _visits(key)["time_ms"]
    day = (time_ms + TZ_OFFSET_MS) // DAY_MS
    starts = sorted({int(d * DAY_MS - TZ_OFFSET_MS) for d in np.unique(day)})
    busy = busiest_day_start_ms(time_ms)
    return busy, [s for s in starts if s > busy]


def hour_span(day_start_s: float, hour: int, warmup_s: float, measure_s: float) -> Tuple[float, float, float]:
    hour0 = day_start_s + 3600.0 * hour
    t1 = hour0 + 3600.0
    t0 = t1 - measure_s
    return max(hour0, t0 - warmup_s), t0, t1


def run_point(job: Dict) -> Dict:
    t_start = time.time()
    cost = CostModel(job["cost"])
    base = load_day(job["key"], day_start_ms=job["day_start_ms"])
    src = window(base, job["lo"], job["t1"])
    measure, res = run_window(
        src, cost, job["pool1"], job["t0"], job["t1"],
        job["slo_ms"], job["seed"], job["max_prefill_tokens"],
    )
    return summarize(
        job["key"], job["hour"], 1.0, measure, res, job["t1"] - job["t0"],
        job["slo_ms"], time.time() - t_start,
        {
            "pool_gb": job["pool1"] / 1e9,
            "seed": job["seed"],
            "repeat": job.get("repeat", 0),
            "max_prefill_tokens": job["max_prefill_tokens"],
            "day_start_ms": job["day_start_ms"],
            "hour": job["hour"],
            "source": job["source"],
            "mean_len": float(np.mean(measure.length)) if measure.n else 0.0,
        },
    )


def main() -> None:
    args = parse_args()
    cost = CostModel(args.cost)
    cap = int(args.max_prefill_tokens)
    keys = [k.strip() for k in args.datasets.split(",") if k.strip()]
    print(
        f"gpu={cost.gpu}  cap={cap}  later-data only  k=1  "
        f"repeats={args.repeats}",
        flush=True,
    )
    payload = {
        "schema": "load-latency-16k-later-v1",
        "protocol": "later-real-windows-no-qps-multiply",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "slo_ms": args.slo_ms,
        "max_prefill_tokens": cap,
        "hit_target": args.hit_target,
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "repeats": args.repeats,
        "datasets": [],
    }
    jobs: List[Dict] = []
    for key in keys:
        busy, later = later_day_starts(key)
        base = load_day(key, day_start_ms=busy)
        hourly = base.natural_qps_by_hour()
        peak = int(np.argmax(hourly))
        later_hours = [h for h in range(peak, 24)]
        print(
            f"{LABELS[key]}: busy_peak_hour={peak} later_hours={later_hours} "
            f"later_days={len(later)}",
            flush=True,
        )
        ds = {
            "key": key,
            "label": LABELS[key],
            "peak_hour": peak,
            "busy_day_start_ms": busy,
            "n_later_days": len(later),
            "points": [],
        }
        payload["datasets"].append(ds)
        planned: List[Tuple[str, int, int]] = [("busy_later_hour", busy, h) for h in later_hours]
        for start in later:
            planned.append(("later_day_peak", start, peak))
        for source, day_ms, hour in planned:
            day = load_day(key, day_start_ms=day_ms)
            lo, t0, t1 = hour_span(day.day_start_s, hour, args.warmup_s, args.measure_s)
            measure_n = int(np.sum((day.t >= t0) & (day.t < t1)))
            if measure_n < args.min_visits:
                continue
            pool1, _ = calibrate_pool(window(day, lo, t1), cost, args.hit_target, t0)
            for r in range(args.repeats):
                jobs.append({
                    "cost": args.cost,
                    "key": key,
                    "day_start_ms": day_ms,
                    "hour": hour,
                    "source": source,
                    "lo": lo,
                    "t0": t0,
                    "t1": t1,
                    "pool1": pool1,
                    "slo_ms": args.slo_ms,
                    "seed": 17 + 1009 * r + hour + (day_ms % 10007),
                    "repeat": r,
                    "max_prefill_tokens": cap,
                })
    print(f"sweep {len(jobs)} later-data runs, {args.workers} workers", flush=True)
    try:
        from multiprocessing import get_context
        with get_context("fork").Pool(args.workers) as pool:
            results = pool.map(run_point, jobs, chunksize=1)
    except Exception:
        with Pool(args.workers) as pool:
            results = pool.map(run_point, jobs, chunksize=1)

    by_key = {ds["key"]: ds for ds in payload["datasets"]}
    for key in keys:
        rows = [r for r in results if r["key"] == key]
        # one point per (source, day, hour); load field is the hour
        grouped: Dict[tuple, List[Dict]] = {}
        for row in rows:
            grouped.setdefault((row.get("source"), row.get("day_start_ms"), row.get("hour")), []).append(row)
        points = []
        for _, rs in sorted(grouped.items(), key=lambda kv: float(kv[1][0]["offered_qps"])):
            agg = aggregate_repeats([{**r, "load": float(r.get("hour", 0))} for r in rs])[0]
            agg["source"] = rs[0].get("source")
            agg["day_start_ms"] = rs[0].get("day_start_ms")
            agg["hour"] = rs[0].get("hour")
            agg["mean_len"] = float(np.median([r.get("mean_len", 0.0) for r in rs]))
            points.append(agg)
        by_key[key]["points"] = points
        print(
            f"{LABELS[key]}: {len(points)} later windows  "
            f"qps {points[0]['offered_qps']:.2f}–{points[-1]['offered_qps']:.2f}  "
            f"p99 {min(p['p99_ms'] for p in points):.2f}–{max(p['p99_ms'] for p in points):.2f} ms",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(args.out, flush=True)
    print("LATER_DATA_DONE", flush=True)


if __name__ == "__main__":
    main()
