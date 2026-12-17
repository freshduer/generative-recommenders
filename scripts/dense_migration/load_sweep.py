#!/usr/bin/env python3
"""Steady-state load sweep: P99 latency and its breakdown vs offered load.

No dense publish. The busiest hour is amplified by cloning users (new ids)
so QPS and population grow together. The LRU is warmed on the minutes
before the measurement window so the hit rate stays near the 25% target.

Offered load is offered QPS / saturation QPS. Saturation is a flood of the
measurement window after the same LRU warmup, using the measured GPU cost
model. Breakdown is the 98.5–99.5 percentile band, so the stack ≈ P99.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/background_motivation/dense-load-latency/data.json")

from costmodel import CostModel
from sim import KIND_MISS, POLICIES, SimConfig, calibrate_pool, simulate, warm_lru
from trace import LABELS, Trace, amplify, load_day, window

LOADS = (0.50, 0.70, 0.80, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cost", default=os.path.join(HERE, "cost_model_NVIDIA_A800_80GB_PCIe.json"))
    p.add_argument("--datasets", default="kuairand,kuairec,recflow")
    p.add_argument("--loads", default=",".join(str(v) for v in LOADS))
    p.add_argument("--hit-target", type=float, default=0.25)
    p.add_argument("--warmup-s", type=float, default=900.0)
    p.add_argument("--measure-s", type=float, default=90.0)
    p.add_argument("--slo-ms", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--sat-source", choices=("probe", "flood"), default="flood")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def peak_window(base: Trace, warmup_s: float, measure_s: float) -> tuple:
    qps = base.natural_qps_by_hour()
    peak = int(np.argmax(qps))
    hour0 = base.day_start_s + 3600.0 * peak
    t1 = hour0 + 3600.0
    t0 = t1 - measure_s
    return peak, hour0, max(hour0, t0 - warmup_s), t0, t1


def _amplified(base: Trace, k: float, lo: float, t1: float, seed: int) -> Trace:
    shift = min(2.0, 0.02 * max(t1 - lo, 1.0))
    src = window(base, lo - shift, t1 + shift)
    amp = amplify(src, k, seed=seed, shift_s=shift)
    return window(amp, lo, t1)


def _run_window(amp: Trace, cost: CostModel, pool_bytes: float, t0: float, t1: float, slo_ms: float, seed: int, flood: bool = False):
    pool, used = warm_lru(amp, cost, pool_bytes, t0)
    measure = window(amp, t0, t1)
    if flood and measure.n:
        measure = replace(measure, t=np.full(measure.n, float(measure.t[0])))
    cfg = SimConfig(slo_ms=slo_ms, pool_bytes=pool_bytes, seed=seed)
    res = simulate(
        measure, cost, POLICIES["invalidate"], cfg,
        t_end=float(measure.t[-1]) + 2.0 if measure.n else 1.0,
        initial_pool=pool, initial_pool_used=used,
    )
    return measure, res


def summarize(key: str, load: float, k: float, measure: Trace, res, span: float, slo_ms: float, elapsed: float, extra: Dict) -> Dict:
    m = ~np.isnan(res.latency_ms)
    if not np.any(m):
        return {
            "key": key, "load": load, "k": k, "offered_qps": float(measure.n / max(span, 1e-9)),
            "completed_frac": 0.0, "hit_rate": float("nan"), "utilization": float("nan"),
            "p50_ms": float("inf"), "p90_ms": float("inf"), "p99_ms": float("inf"),
            "mean_ms": float("inf"), "violation": 1.0, "mean_batch": 0.0,
            "p99_band": {"n": 0, "latency_ms": 0, "queue_wait_ms": 0, "prefill_ms": 0, "append_ms": 0, "batch": 0},
            "mean_breakdown": {"queue_wait_ms": 0, "prefill_ms": 0, "append_ms": 0},
            "elapsed_s": elapsed, **extra,
        }
    lat = res.latency_ms[m]
    wait = res.wait_ms[m]
    app = res.exec_append_ms[m]
    pf = res.exec_prefill_ms[m]
    bs = res.batch_size[m]
    kind = res.kind[m]
    p50, p99 = float(np.percentile(lat, 50)), float(np.percentile(lat, 99))
    lo_b, hi_b = np.percentile(lat, [98.5, 99.5])
    band = (lat >= lo_b) & (lat <= hi_b)
    out = {
        "key": key,
        "load": load,
        "k": k,
        "offered_qps": float(measure.n / max(span, 1e-9)),
        "completed_frac": float(m.mean()) if measure.n else 0.0,
        "n_users": int(np.unique(measure.user[m]).size),
        "hit_rate": float(np.mean(kind != KIND_MISS)),
        "utilization": float(res.stats["utilization"]),
        "p50_ms": p50,
        "p90_ms": float(np.percentile(lat, 90)),
        "p99_ms": p99,
        "mean_ms": float(lat.mean()),
        "violation": float(np.mean(lat > slo_ms)),
        "mean_batch": float(bs.mean()) if bs.size else 0.0,
        "p99_band": {
            "n": int(band.sum()),
            "latency_ms": float(lat[band].mean()),
            "queue_wait_ms": float(wait[band].mean()),
            "prefill_ms": float(pf[band].mean()),
            "append_ms": float(app[band].mean()),
            "batch": float(bs[band].mean()) if band.any() else 0.0,
        },
        "mean_breakdown": {
            "queue_wait_ms": float(wait.mean()),
            "prefill_ms": float(pf.mean()),
            "append_ms": float(app.mean()),
        },
        "elapsed_s": elapsed,
    }
    out.update(extra)
    print(
        f"{LABELS[key]:13s} load={load:.2f} k={k:7.1f} qps={out['offered_qps']:8.0f} "
        f"hit={out['hit_rate']:.2f} util={out['utilization']:.2f} batch={out['mean_batch']:.1f} "
        f"p50={p50:.2f} p99={p99:.2f} ms  seed={extra.get('seed', '-')} [{elapsed:.0f}s]",
        flush=True,
    )
    return out


def aggregate_repeats(rows: List[Dict]) -> List[Dict]:
    by_load: Dict[float, List[Dict]] = {}
    for row in rows:
        by_load.setdefault(float(row["load"]), []).append(row)
    out = []
    for load in sorted(by_load):
        rs = by_load[load]
        p99 = np.asarray([r["p99_ms"] for r in rs], dtype=float)
        wait = np.asarray([r["p99_band"]["queue_wait_ms"] for r in rs], dtype=float)
        append = np.asarray([r["p99_band"]["append_ms"] for r in rs], dtype=float)
        prefill = np.asarray([r["p99_band"]["prefill_ms"] for r in rs], dtype=float)
        out.append({
            "load": load,
            "k": rs[0]["k"],
            "n_repeats": len(rs),
            "offered_qps": float(np.median([r["offered_qps"] for r in rs])),
            "hit_rate": float(np.median([r["hit_rate"] for r in rs])),
            "utilization": float(np.median([r["utilization"] for r in rs])),
            "p50_ms": float(np.median([r["p50_ms"] for r in rs])),
            "p99_ms": float(np.median(p99)),
            "p99_lo": float(np.percentile(p99, 20)),
            "p99_hi": float(np.percentile(p99, 80)),
            "p99_repeats": [float(v) for v in p99],
            "p99_band": {
                "queue_wait_ms": float(np.median(wait)),
                "append_ms": float(np.median(append)),
                "prefill_ms": float(np.median(prefill)),
            },
        })
    return out


def run_point(job: Dict) -> Dict:
    t_start = time.time()
    cost = CostModel(job["cost"])
    base = load_day(job["key"])
    amp = _amplified(base, job["k"], job["lo"], job["t1"], job["seed"])
    measure, res = _run_window(
        amp, cost, job["pool1"] * job["k"], job["t0"], job["t1"], job["slo_ms"], job["seed"], flood=False
    )
    return summarize(
        job["key"], job["load"], job["k"], measure, res, job["t1"] - job["t0"], job["slo_ms"],
        time.time() - t_start, {"pool_gb": job["pool1"] * job["k"] / 1e9, "seed": job["seed"], "repeat": job.get("repeat", 0)},
    )


def main() -> None:
    args = parse_args()
    cost = CostModel(args.cost)
    print(
        f"cost {cost.gpu}: prefill |err| {cost.models['prefill']['fit_median_abs_rel_err']:.3f}, "
        f"append |err| {cost.models['append']['fit_median_abs_rel_err']:.3f}",
        flush=True,
    )
    loads = [float(v) for v in args.loads.split(",") if v.strip()]
    payload = {
        "schema": "load-latency-cb-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "cost_path": os.path.basename(args.cost),
        "model": cost.payload["model"],
        "slo_ms": args.slo_ms,
        "hit_target": args.hit_target,
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "repeats": args.repeats,
        "datasets": [],
    }
    meta = []
    probe_jobs: List[Dict] = []
    probe_fracs = (0.16, 0.22, 0.28, 0.34, 0.40, 0.48)
    for key in args.datasets.split(","):
        base = load_day(key)
        peak, hour0, lo, t0, t1 = peak_window(base, args.warmup_s, args.measure_s)
        pool1, hit1 = calibrate_pool(window(base, hour0, hour0 + 3600.0), cost, args.hit_target, hour0)
        amp1 = _amplified(base, 1.0, lo, t1, seed=1)
        _, flood = _run_window(amp1, cost, pool1, t0, t1, args.slo_ms, seed=1, flood=True)
        n_flood = int(np.sum(~np.isnan(flood.latency_ms)))
        flood_qps = n_flood / max(flood.busy_ms / 1000.0, 1e-9)
        natural = float(np.sum((base.t >= t0) & (base.t < t1)) / (t1 - t0))
        print(
            f"{LABELS[key]}: peak_hour={peak} natural={natural:.2f} qps  "
            f"pool@1x={pool1/1e9:.3f} GB (hit {hit1:.3f})  "
            f"flood={flood_qps:.0f} qps (open-loop sat searched next)",
            flush=True,
        )
        meta.append({
            "key": key, "label": LABELS[key], "peak_hour": peak, "natural_qps": natural,
            "pool_gb_1x": pool1 / 1e9, "hit_1x": hit1, "flood_qps": flood_qps,
            "lo": lo, "t0": t0, "t1": t1, "pool1": pool1,
        })
        if args.sat_source == "probe":
            for i, frac in enumerate(probe_fracs):
                probe_jobs.append({
                    "cost": args.cost, "key": key, "load": frac, "k": max(1.0, frac * flood_qps / max(natural, 1e-9)),
                    "lo": lo, "t0": t0, "t1": t1, "pool1": pool1, "slo_ms": args.slo_ms, "seed": 3 + i,
                })
    sat_by_key = {}
    if args.sat_source == "probe":
        print("capacity probes...", flush=True)
        with Pool(args.workers) as pool:
            probes = pool.map(run_point, probe_jobs, chunksize=1)
        for ds in meta:
            rows = sorted([p for p in probes if p["key"] == ds["key"]], key=lambda r: r["k"])
            last_stable = first_bad = None
            for row in rows:
                ok = row.get("completed_frac", 1.0) >= 0.99 and row["p99_ms"] < 12.0
                if ok:
                    last_stable = row
                elif last_stable is not None and first_bad is None:
                    first_bad = row
            if last_stable and first_bad:
                sat_qps = 0.5 * (last_stable["offered_qps"] + first_bad["offered_qps"])
            elif last_stable:
                sat_qps = last_stable["offered_qps"] / 0.90
            else:
                sat_qps = rows[0]["offered_qps"]
            sat_by_key[ds["key"]] = sat_qps
            print(f"{ds['label']}: open-loop sat ≈ {sat_qps:.0f} qps (flood {ds['flood_qps']:.0f})", flush=True)
    else:
        for ds in meta:
            sat_by_key[ds["key"]] = ds["flood_qps"]
            print(f"{ds['label']}: using flood sat {ds['flood_qps']:.0f} qps", flush=True)
    jobs: List[Dict] = []
    for ds in meta:
        sat_qps = sat_by_key[ds["key"]]
        payload["datasets"].append({
            "key": ds["key"], "label": ds["label"], "peak_hour": ds["peak_hour"],
            "natural_qps": ds["natural_qps"], "pool_gb_1x": ds["pool_gb_1x"], "hit_1x": ds["hit_1x"],
            "saturation": {"qps": sat_qps, "flood_qps": ds["flood_qps"]}, "points": [],
        })
        for i, load in enumerate(loads):
            for r in range(args.repeats):
                jobs.append({
                    "cost": args.cost, "key": ds["key"], "load": load,
                    "k": max(1.0, load * sat_qps / max(ds["natural_qps"], 1e-9)),
                    "lo": ds["lo"], "t0": ds["t0"], "t1": ds["t1"], "pool1": ds["pool1"],
                    "slo_ms": args.slo_ms, "seed": 11 + 1009 * r + i, "repeat": r,
                })
    print(f"load sweep ({len(jobs)} runs, {args.repeats} seeds)...", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(run_point, jobs, chunksize=1)
    for ds in payload["datasets"]:
        ds["points"] = aggregate_repeats([r for r in results if r["key"] == ds["key"]])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
