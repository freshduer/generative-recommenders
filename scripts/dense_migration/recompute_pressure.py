#!/usr/bin/env python3
"""KuaiRand: push every hour to the 30 ms P99 SLO, then measure recompute tax.

Timestamps, users and history lengths are the real busiest KuaiRand day.
Absolute QPS is amplified (raw peak is ~7 QPS and cannot fill an A800).
Unlike the leftover-headroom run — one k so only 21:00 sits on the SLO —
this script keeps raising each hour's offered QPS until P99 crosses 30 ms.

Amplify clones that hour's users and scales the KV pool with k, the same
protocol as dense-load-latency, so hit rate stays near 25% and the hour
mix (burstiness, lengths) is what can still move the intercept.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/eval/recompute-timing/pressure.json")

from costmodel import CostModel
from recompute_timing import (
    _init_worker,
    aggregate,
    hour_window,
    job_template,
    read_operating_point,
    run_job,
)
from sim import calibrate_pool
from trace import LABELS, load_day, window

PROBE_QPS = (900.0, 1050.0, 1150.0, 1250.0, 1400.0, 1600.0)
KNEE_OFFSETS = (-80.0, -30.0, 30.0, 80.0)
POLICIES = (
    ("hold", 0.0),
    ("budget_2", 2.0),
    ("ours", 10.0),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cost", default=os.path.join(HERE, "cost_model_NVIDIA_A800_80GB_PCIe.json"))
    p.add_argument("--dataset", default="kuairand")
    p.add_argument("--slo-ms", type=float, default=30.0)
    p.add_argument("--warmup-s", type=float, default=900.0)
    p.add_argument("--measure-s", type=float, default=90.0)
    p.add_argument("--hit-target", type=float, default=0.25)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--drain-s", type=float, default=30.0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def admit(points: List[Dict], slo: float) -> Dict | None:
    kept = []
    for pt in sorted(points, key=lambda p: p["offered_qps"]):
        if (not pt["slo_ok"]) or float(pt["p99_ms"]) > slo + 0.5:
            break
        kept.append(pt)
    return kept[-1] if kept else None


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    cost = CostModel(args.cost)
    base = load_day(dataset)
    hourly = base.natural_qps_by_hour()
    peak_hour = int(np.argmax(hourly))
    off_hour = int(np.argmin(hourly))
    mid_hour = int(np.argmin(np.abs(hourly - np.median(hourly))))
    hours = (off_hour, 12, peak_hour) if args.quick else tuple(range(24))
    repeats = 1 if args.quick else args.repeats
    probe = (800.0, 1200.0, 1600.0, 2000.0) if args.quick else PROBE_QPS
    op = read_operating_point(dataset, args.slo_ms)

    natural = {}
    pool1: Dict[int, float] = {}
    hit1: Dict[int, float] = {}
    for hour in hours:
        hour0 = base.day_start_s + 3600.0 * hour
        _, t0, t1 = hour_window(base, hour, args.warmup_s, args.measure_s)
        natural[hour] = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
        pool1[hour], hit1[hour] = calibrate_pool(
            window(base, hour0, hour0 + 3600.0), cost, args.hit_target, hour0
        )
        print(f"  hour {hour:02d} natural={natural[hour]:.2f} qps  pool1={pool1[hour]/1e9:.2f} GB hit={hit1[hour]:.3f}", flush=True)

    print(f"{LABELS[dataset]} full-pressure hours={list(hours)} peak_natural={natural[peak_hour]:.2f} qps", flush=True)

    def add_jobs(out, hour, qps, policy, t_max, extra_seed, nrep):
        lo, t0, t1 = hour_window(base, hour, args.warmup_s, args.measure_s)
        k = max(1.0, float(qps) / max(natural[hour], 1e-9))
        for r in range(nrep):
            out.append(
                job_template(
                    args, dataset, hour, lo, t0, t1, k, pool1[hour] * k,
                    policy, "pressure",
                    seed=13 + 1009 * r + 31 * hour + int(qps) + extra_seed,
                    repeat=r, t_max=t_max, rho=0.6,
                )
            )
            out[-1]["shift_s"] = 90.0

    jobs: List[Dict] = []
    for hour in hours:
        for qps in probe:
            add_jobs(jobs, hour, qps, "hold", 0.0, 0, 1)
    print(f"wave1 hold probes {len(jobs)} runs", flush=True)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.cost, dataset)) as pool:
        rows = pool.map(run_job, jobs, chunksize=1)

    knee = {}
    for hour in hours:
        hold = sorted([r for r in rows if r["hour"] == hour], key=lambda r: r["offered_qps"])
        last = admit(aggregate(hold, ("hour", "policy", "t_max_ms", "k")), args.slo_ms)
        first_bad = next((r for r in hold if not r["slo_ok"]), None)
        if last is not None and first_bad is not None:
            knee[hour] = 0.5 * (last["offered_qps"] + first_bad["offered_qps"])
        elif last is None:
            knee[hour] = max(300.0, (hold[0]["offered_qps"] if hold else 800.0) * 0.7)
        else:
            knee[hour] = last["offered_qps"] * 1.15
        print(f"  probe h={hour:02d} knee≈{knee[hour]:.0f} qps", flush=True)

    jobs2: List[Dict] = []
    nrep = repeats
    for hour in hours:
        targets = sorted({max(200.0, knee[hour] + d) for d in KNEE_OFFSETS})
        if args.quick:
            targets = sorted({knee[hour], knee[hour] + 40.0})
        for qps in targets:
            for policy, t_max in POLICIES:
                add_jobs(jobs2, hour, qps, policy, t_max, 4000, nrep)
    print(f"wave2 {len(jobs2)} runs around per-hour SLO knee", flush=True)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.cost, dataset)) as pool:
        rows.extend(pool.map(run_job, jobs2, chunksize=1))
    extra_rows = jobs2
    agg = aggregate(rows, ("hour", "policy", "t_max_ms", "k"))

    intercepts = []
    for hour in hours:
        row = {
            "hour": int(hour),
            "natural_qps": natural[hour],
            "pool_gb_1x": pool1[hour] / 1e9,
            "hit_1x": hit1[hour],
            "knee_qps": knee[hour],
        }
        for policy, t_max in POLICIES:
            pts = [
                r for r in agg
                if r["hour"] == hour and (
                    r["policy"] == policy
                    or (policy == "budget_2" and r["policy"].startswith("budget") and abs(r["t_max_ms"] - t_max) < 1e-9)
                )
            ]
            last = admit(pts, args.slo_ms)
            if last is None:
                row[f"{policy}_qps"] = None
                row[f"{policy}_p99"] = None
                row[f"{policy}_mig"] = None
            else:
                row[f"{policy}_qps"] = last["offered_qps"]
                row[f"{policy}_p99"] = last["p99_ms"]
                row[f"{policy}_mig"] = last["migrated_per_s"]
        if row.get("hold_qps") and row.get("budget_2_qps"):
            row["tax_qps"] = row["hold_qps"] - row["budget_2_qps"]
            row["tax_pct"] = 100.0 * row["tax_qps"] / row["hold_qps"]
        intercepts.append(row)
        print(
            f"  h={hour:02d}  hold={row.get('hold_qps')}  "
            f"budget2={row.get('budget_2_qps')}  ours={row.get('ours_qps')}  "
            f"tax={row.get('tax_pct')}",
            flush=True,
        )

    payload = {
        "schema": "recompute-pressure-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "dataset": dataset,
        "label": LABELS[dataset],
        "slo_ms": args.slo_ms,
        "protocol": (
            "Real KuaiRand busiest-day visits. Each hour is amplified independently "
            "until hold P99 crosses the 30 ms SLO. Pool bytes scale with k so hit "
            "rate stays near the 25% target. This is full SLO pressure, not leftover "
            "diurnal headroom."
        ),
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "repeats": repeats,
        "quick": bool(args.quick),
        "hourly_qps": hourly.astype(float).tolist(),
        "peak_hour": peak_hour,
        "off_hour": off_hour,
        "mid_hour": mid_hour,
        "operating_point": op,
        "pool_gb_1x": {str(h): pool1[h] / 1e9 for h in hours},
        "hit_1x": {str(h): hit1[h] for h in hours},
        "knee_qps": {str(h): knee[h] for h in hours},
        "points": agg,
        "intercepts": intercepts,
        "runs": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
