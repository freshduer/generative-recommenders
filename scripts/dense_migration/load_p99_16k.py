#!/usr/bin/env python3
"""P99 vs offered QPS under the 16k prefill-token cap.

Same protocol as load_sweep.py (clone users to raise QPS), but SimConfig
uses max_prefill_tokens=16384 so the curve matches online_metric_16k.
Writes data_16k.json and prints the last SLO-admitted QPS.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

from costmodel import CostModel
from load_sweep import _amplified, aggregate_repeats, peak_window, summarize
from sim import POLICIES, SimConfig, calibrate_pool, simulate, warm_lru
from trace import LABELS, load_day, window

FIG = os.path.join(REPO, "results/paper_figures/background_motivation/dense-load-latency")
DEFAULT_OUT = os.path.join(FIG, "data_16k.json")
DEFAULT_COST = os.path.join(HERE, "cost_model_NVIDIA_A800_80GB_PCIe.json")
# Dense around the known KuaiRand 16k knee (~0.55) and the other two datasets.
LOADS = (0.22, 0.32, 0.40, 0.46, 0.50, 0.53, 0.55, 0.57, 0.60, 0.64, 0.70, 0.80)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cost", default=DEFAULT_COST)
    p.add_argument("--datasets", default="kuairand,kuairec,recflow")
    p.add_argument("--loads", default=",".join(str(v) for v in LOADS))
    p.add_argument("--max-prefill-tokens", type=int, default=16384)
    p.add_argument("--hit-target", type=float, default=0.25)
    p.add_argument("--warmup-s", type=float, default=900.0)
    p.add_argument("--measure-s", type=float, default=90.0)
    p.add_argument("--slo-ms", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--merge", action="store_true", help="keep existing points in --out")
    p.add_argument(
        "--fill-knee",
        action="store_true",
        help="with --merge, insert loads between the last SLO-ok point and the first overflow",
    )
    p.add_argument("--fill-n", type=int, default=0, help="points to insert per gap; 0 = adaptive")
    p.add_argument("--fill-rounds", type=int, default=2, help="repeat fill-knee if a gap remains")
    return p.parse_args()


def seed_for(load: float, repeat: int) -> int:
    return 11 + 1009 * int(repeat) + int(round(float(load) * 10000.0))


def knee_fill_loads(points: List[Dict], slo: float, n: int = 0) -> List[float]:
    pts = sorted(points, key=lambda p: float(p["load"]))
    last_ok = None
    first_bad = None
    for pt in pts:
        if float(pt["p99_ms"]) <= slo + 0.5:
            last_ok = pt
        else:
            first_bad = pt
            break
    if last_ok is None or first_bad is None:
        return []
    lo = float(last_ok["load"])
    hi = float(first_bad["load"])
    gap = hi - lo
    if gap < 0.008:
        return []
    count = n if n > 0 else max(5, min(8, int(round(gap / 0.012))))
    have = {round(float(p["load"]), 4) for p in pts}
    out: List[float] = []
    for i in range(1, count + 1):
        value = round(lo + gap * i / (count + 1), 4)
        if value not in have and lo + 1e-6 < value < hi - 1e-6:
            out.append(value)
    return out


def window_meta(key: str, cost: CostModel, warmup_s: float, measure_s: float, hit_target: float) -> Dict:
    base = load_day(key)
    peak, hour0, lo, t0, t1 = peak_window(base, warmup_s, measure_s)
    pool1, hit1 = calibrate_pool(window(base, hour0, hour0 + 3600.0), cost, hit_target, hour0)
    natural = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
    return {
        "peak": peak,
        "lo": lo,
        "t0": t0,
        "t1": t1,
        "pool1": pool1,
        "hit1": hit1,
        "natural": natural,
        "base": base,
    }


def run_jobs(jobs: List[Dict], workers: int) -> List[Dict]:
    print(f"sweep {len(jobs)} runs, {workers} workers", flush=True)
    if not jobs:
        return []
    try:
        from multiprocessing import get_context

        with get_context("fork").Pool(workers) as pool:
            return pool.map(run_point, jobs, chunksize=1)
    except Exception:
        with Pool(workers) as pool:
            return pool.map(run_point, jobs, chunksize=1)


def merge_points(old: List[Dict], rows: List[Dict]) -> List[Dict]:
    by_load = {float(pt["load"]): pt for pt in old}
    for pt in aggregate_repeats(rows):
        by_load[float(pt["load"])] = pt
    return [by_load[k] for k in sorted(by_load)]


def run_window(amp, cost, pool_bytes, t0, t1, slo_ms, seed, max_prefill_tokens: int):
    pool, used = warm_lru(amp, cost, pool_bytes, t0)
    measure = window(amp, t0, t1)
    cfg = SimConfig(
        slo_ms=slo_ms,
        pool_bytes=pool_bytes,
        seed=seed,
        max_prefill_tokens=max_prefill_tokens,
    )
    res = simulate(
        measure,
        cost,
        POLICIES["invalidate"],
        cfg,
        t_end=float(measure.t[-1]) + 2.0 if measure.n else 1.0,
        initial_pool=pool,
        initial_pool_used=used,
    )
    return measure, res


def run_point(job: Dict) -> Dict:
    t_start = time.time()
    cost = CostModel(job["cost"])
    base = load_day(job["key"])
    amp = _amplified(base, job["k"], job["lo"], job["t1"], job["seed"])
    measure, res = run_window(
        amp, cost, job["pool1"] * job["k"], job["t0"], job["t1"],
        job["slo_ms"], job["seed"], job["max_prefill_tokens"],
    )
    return summarize(
        job["key"], job["load"], job["k"], measure, res, job["t1"] - job["t0"],
        job["slo_ms"], time.time() - t_start,
        {
            "pool_gb": job["pool1"] * job["k"] / 1e9,
            "seed": job["seed"],
            "repeat": job.get("repeat", 0),
            "max_prefill_tokens": job["max_prefill_tokens"],
        },
    )


def flood_qps(base, cost, pool1, lo, t0, t1, slo_ms, max_prefill_tokens: int) -> float:
    amp1 = _amplified(base, 1.0, lo, t1, seed=1)
    pool, used = warm_lru(amp1, cost, pool1, t0)
    measure = window(amp1, t0, t1)
    if measure.n:
        from dataclasses import replace
        measure = replace(measure, t=np.full(measure.n, float(measure.t[0])))
    res = simulate(
        measure, cost, POLICIES["invalidate"],
        SimConfig(slo_ms=slo_ms, pool_bytes=pool1, seed=1, max_prefill_tokens=max_prefill_tokens),
        t_end=float(measure.t[-1]) + 2.0 if measure.n else 1.0,
        initial_pool=pool, initial_pool_used=used,
    )
    n_done = int(np.sum(~np.isnan(res.latency_ms)))
    return n_done / max(res.busy_ms / 1000.0, 1e-9)


def intercept_30(points: List[Dict], slo: float) -> Dict:
    pts = sorted(points, key=lambda p: float(p["offered_qps"]))
    last = None
    nxt = None
    for pt in pts:
        if float(pt["p99_ms"]) <= slo + 0.5:
            last = pt
        elif last is not None:
            nxt = pt
            break
    if last is None:
        return {"offered_qps": float(pts[0]["offered_qps"]), "p99_ms": float(pts[0]["p99_ms"]),
                "load": float(pts[0]["load"]), "interpolated": False}
    if nxt is None:
        return {"offered_qps": float(last["offered_qps"]), "p99_ms": float(last["p99_ms"]),
                "load": float(last["load"]), "interpolated": False}
    den = max(float(nxt["p99_ms"]) - float(last["p99_ms"]), 1e-9)
    t = (slo - float(last["p99_ms"])) / den
    t = min(max(t, 0.0), 1.0)
    return {
        "offered_qps": float(last["offered_qps"]) + t * (float(nxt["offered_qps"]) - float(last["offered_qps"])),
        "p99_ms": float(slo),
        "load": float(last["load"]) + t * (float(nxt["load"]) - float(last["load"])),
        "interpolated": True,
        "below": {"qps": float(last["offered_qps"]), "p99": float(last["p99_ms"]), "load": float(last["load"])},
        "above": {"qps": float(nxt["offered_qps"]), "p99": float(nxt["p99_ms"]), "load": float(nxt["load"])},
    }


def _make_jobs(
    key: str,
    loads: List[float],
    sat: float,
    natural: float,
    meta: Dict,
    args: argparse.Namespace,
    cap: int,
) -> List[Dict]:
    jobs = []
    for load in loads:
        for r in range(args.repeats):
            jobs.append({
                "cost": args.cost,
                "key": key,
                "load": load,
                "k": max(1.0, load * sat / max(natural, 1e-9)),
                "lo": meta["lo"],
                "t0": meta["t0"],
                "t1": meta["t1"],
                "pool1": meta["pool1"],
                "slo_ms": args.slo_ms,
                "seed": seed_for(load, r),
                "repeat": r,
                "max_prefill_tokens": cap,
            })
    return jobs


def _write_payload(payload: Dict, path: str, slo: float) -> None:
    for ds in payload["datasets"]:
        pts = ds.get("points") or []
        ds["intercept_30ms"] = intercept_30(pts, slo) if pts else None
        for key in ("lo", "t0", "t1", "pool1"):
            ds.pop(key, None)
        inter = ds["intercept_30ms"]
        if inter:
            print(
                f"{ds['label']}: 30 ms QPS ≈ {inter['offered_qps']:.1f}  "
                f"load={inter['load']:.3f}  interpolated={inter.get('interpolated')}",
                flush=True,
            )
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(path, flush=True)


def main() -> None:
    args = parse_args()
    cost = CostModel(args.cost)
    loads = [float(v) for v in args.loads.split(",") if v.strip()]
    cap = int(args.max_prefill_tokens)
    keys = [k.strip() for k in args.datasets.split(",") if k.strip()]
    print(
        f"gpu={cost.gpu}  cap={cap} prefill tokens/iter  slo={args.slo_ms:.0f} ms  "
        f"repeats={args.repeats}  merge={args.merge}  fill_knee={args.fill_knee}",
        flush=True,
    )

    if args.merge:
        if not os.path.isfile(args.out):
            raise SystemExit(f"--merge needs existing {args.out}")
        with open(args.out) as handle:
            payload = json.load(handle)
        payload["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
        by_key = {ds["key"]: ds for ds in payload["datasets"]}
        metas = {key: window_meta(key, cost, args.warmup_s, args.measure_s, args.hit_target) for key in keys}
        rounds = args.fill_rounds if args.fill_knee else 1
        for rnd in range(rounds):
            jobs: List[Dict] = []
            planned: Dict[str, List[float]] = {}
            for key in keys:
                if key not in by_key:
                    raise SystemExit(f"--merge missing dataset {key} in {args.out}")
                ds = by_key[key]
                sat = float(ds["saturation"]["qps"])
                natural = float(ds["natural_qps"])
                meta = metas[key]
                have = {round(float(pt["load"]), 4) for pt in ds["points"]}
                if args.fill_knee:
                    extra = knee_fill_loads(ds["points"], args.slo_ms, args.fill_n)
                else:
                    extra = [v for v in loads if round(v, 4) not in have]
                planned[key] = extra
                print(
                    f"{LABELS[key]} round={rnd + 1} extra_loads={extra}  "
                    f"flood_sat={sat:.0f} natural={natural:.2f}",
                    flush=True,
                )
                jobs.extend(_make_jobs(key, extra, sat, natural, meta, args, cap))
            if not jobs:
                print("no extra loads to run", flush=True)
                break
            results = run_jobs(jobs, args.workers)
            for key in keys:
                rows = [row for row in results if row["key"] == key]
                if rows:
                    by_key[key]["points"] = merge_points(by_key[key]["points"], rows)
            payload["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
            _write_payload(payload, args.out, args.slo_ms)
        print("FILL_KNEE_DONE", flush=True)
        return

    payload = {
        "schema": "load-latency-16k-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "cost_path": os.path.basename(args.cost),
        "model": cost.payload["model"],
        "slo_ms": args.slo_ms,
        "max_prefill_tokens": cap,
        "hit_target": args.hit_target,
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "repeats": args.repeats,
        "datasets": [],
    }
    jobs = []
    for key in keys:
        meta = window_meta(key, cost, args.warmup_s, args.measure_s, args.hit_target)
        sat = flood_qps(meta["base"], cost, meta["pool1"], meta["lo"], meta["t0"], meta["t1"], args.slo_ms, cap)
        print(
            f"{LABELS[key]}: peak_hour={meta['peak']} natural={meta['natural']:.2f} qps  "
            f"flood_sat={sat:.0f}  pool@1x={meta['pool1']/1e9:.3f} GB hit={meta['hit1']:.3f}",
            flush=True,
        )
        payload["datasets"].append({
            "key": key,
            "label": LABELS[key],
            "peak_hour": meta["peak"],
            "natural_qps": meta["natural"],
            "pool_gb_1x": meta["pool1"] / 1e9,
            "hit_1x": meta["hit1"],
            "saturation": {"qps": sat, "flood_qps": sat},
            "points": [],
        })
        jobs.extend(_make_jobs(key, loads, sat, meta["natural"], meta, args, cap))
    results = run_jobs(jobs, args.workers)
    for ds in payload["datasets"]:
        ds["points"] = aggregate_repeats([row for row in results if row["key"] == ds["key"]])
    _write_payload(payload, args.out, args.slo_ms)


if __name__ == "__main__":
    main()
