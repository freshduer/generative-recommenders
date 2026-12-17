#!/usr/bin/env python3
"""KuaiRand: when P99 sits near the 30 ms SLO, how much KV recompute is safe?

The production scale is the amplification that puts the peak-hour window on
the 30 ms knee (same operating point as dense-load-latency). Three questions:

  1. Diurnal. Same scale, every hour: leftover SLO headroom and how much
     background Green prefill still keeps P99 <= 30 ms.
  2. QPS tax. Peak-hour load sweep with and without recompute — the left
     shift of the SLO intercept is the capacity cost of rebuilding at peak.
  3. Mix vs load. The off-peak hour scaled to the same offered QPS as peak,
     to see whether the clock time itself (user mix / length) matters, or
     only the load.

Policies share the post-publish Blue/Green world. hold serves Blue and does
not rebuild. budget-* packs a constant leftover iteration budget. ours is
the P99 AIMD controller. invalidate rebuilds on the critical path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_COST = os.path.join(HERE, "cost_model_NVIDIA_A800_80GB_PCIe.json")
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/eval/recompute-timing/data.json")
LOAD_DATA = os.path.join(
    REPO, "results/paper_figures/background_motivation/dense-load-latency/data.json"
)

from costmodel import CostModel
from sim import KIND_MISS, POLICIES, Policy, SimConfig, calibrate_pool, simulate, warm_lru
from trace import LABELS, Trace, amplify, load_day, window

HOLD = Policy("hold", keep_blue=True, background="none", idle_fill=False)
BUDGET = Policy("budget", keep_blue=True, background="budget", idle_fill=True, order="score", aimd=False)

HOURS_ALL = tuple(range(24))
HOURS_FOCUS = (4, 8, 12, 21)
BUDGETS_MS = (1.0, 2.0, 4.0)
FOCUS_BUDGETS_MS = (0.5, 1.0, 2.0, 4.0, 8.0)
PEAK_LOADS = (0.42, 0.48, 0.52, 0.54, 0.56, 0.60)
RHO_SWEEP = (0.50, 0.60, 0.70, 0.80, 0.90)

_COST: Optional[CostModel] = None
_BASE: Optional[Trace] = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cost", default=DEFAULT_COST)
    p.add_argument("--dataset", default="kuairand")
    p.add_argument("--slo-ms", type=float, default=30.0)
    p.add_argument("--warmup-s", type=float, default=900.0)
    p.add_argument("--measure-s", type=float, default=90.0)
    p.add_argument("--hit-target", type=float, default=0.25)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--drain-s", type=float, default=30.0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def _init_worker(cost_path: str, dataset: str) -> None:
    global _COST, _BASE
    _COST = CostModel(cost_path)
    _BASE = load_day(dataset)


def hour_window(base: Trace, hour: int, warmup_s: float, measure_s: float) -> tuple:
    hour0 = base.day_start_s + 3600.0 * hour
    t1 = hour0 + 3600.0
    t0 = t1 - measure_s
    return max(0.0, t0 - warmup_s), t0, t1


def _amplified(base: Trace, k: float, lo: float, t1: float, seed: int, shift_s: float | None = None) -> Trace:
    # Small shift stacks clones on the same tick and invents bursts when k is
    # large (night hours). A shift of about one measure window keeps offered
    # QPS ≈ k × natural after clipping, without a delta-function arrival.
    if shift_s is None:
        shift_s = min(2.0, 0.02 * max(t1 - lo, 1.0))
    pad = max(float(shift_s), 2.0)
    src = window(base, lo - pad, t1 + pad)
    return window(amplify(src, k, seed=seed, shift_s=float(shift_s)), lo, t1)


def make_policy(name: str) -> Policy:
    if name == "hold":
        return HOLD
    if name.startswith("budget"):
        return BUDGET
    return POLICIES[name]


def summarize(job: Dict, measure: Trace, res, span: float, elapsed: float) -> Dict:
    m = ~np.isnan(res.latency_ms)
    offered = float(measure.n / max(span, 1e-9))
    log = res.publish_log[0] if res.publish_log else {}
    if not np.any(m):
        return {
            "phase": job["phase"],
            "hour": job["hour"],
            "policy": job["policy_name"],
            "t_max_ms": job["t_max_ms"],
            "aimd_high": job["aimd_high"],
            "k": job["k"],
            "offered_qps": offered,
            "completed_frac": 0.0,
            "p50_ms": float("inf"),
            "p99_ms": float("inf"),
            "violation": 1.0,
            "utilization": float("nan"),
            "hit_rate": float("nan"),
            "green_share": float("nan"),
            "stale_share": float("nan"),
            "n_blue": int(log.get("n_blue", 0)),
            "migrated": 0,
            "migrated_tokens": 0,
            "migrated_per_s": 0.0,
            "tokens_per_s": 0.0,
            "seed": job["seed"],
            "repeat": job["repeat"],
            "elapsed_s": elapsed,
        }
    lat = res.latency_ms[m]
    kind = res.kind[m]
    migrated = int(log.get("migrated", 0))
    tokens = int(log.get("migrated_tokens", 0))
    p99 = float(np.percentile(lat, 99))
    out = {
        "phase": job["phase"],
        "hour": job["hour"],
        "policy": job["policy_name"],
        "t_max_ms": job["t_max_ms"],
        "aimd_high": job["aimd_high"],
        "k": job["k"],
        "offered_qps": offered,
        "completed_frac": float(m.mean()) if measure.n else 0.0,
        "n_users": int(np.unique(measure.user[m]).size),
        "mean_len": float(measure.length[m].mean()) if measure.n else 0.0,
        "p50_ms": float(np.percentile(lat, 50)),
        "p90_ms": float(np.percentile(lat, 90)),
        "p99_ms": p99,
        "mean_ms": float(lat.mean()),
        "violation": float(np.mean(lat > job["slo_ms"])),
        "utilization": float(res.stats["utilization"]),
        "hit_rate": float(np.mean(kind != KIND_MISS)),
        "green_share": float(res.stats["green_share"]),
        "stale_share": float(res.stats["stale_share"]),
        "n_blue": int(log.get("n_blue", 0)),
        "migrated": migrated,
        "migrated_tokens": tokens,
        "upgraded_on_path": int(log.get("upgraded_on_path", 0)),
        "migrated_per_s": migrated / max(span, 1e-9),
        "tokens_per_s": tokens / max(span, 1e-9),
        "slo_ok": bool(p99 <= job["slo_ms"] + 0.5 and m.mean() >= 0.99),
        "seed": job["seed"],
        "repeat": job["repeat"],
        "elapsed_s": elapsed,
    }
    print(
        f"{out['phase']:11s} h={out['hour']:2d} {out['policy']:12s} "
        f"t={out['t_max_ms']:.1f} qps={offered:7.1f} p99={p99:6.2f} "
        f"hit={out['hit_rate']:.2f} mig={out['migrated_per_s']:6.1f}/s "
        f"ok={out['slo_ok']} [{elapsed:.1f}s]",
        flush=True,
    )
    return out


def run_job(job: Dict) -> Dict:
    t_start = time.time()
    cost = _COST
    base = _BASE
    amp = _amplified(base, job["k"], job["lo"], job["t1"], job["seed"], shift_s=job.get("shift_s"))
    pool, used = warm_lru(amp, cost, job["pool_bytes"], job["t0"])
    measure = window(amp, job["t0"], job["t1"])
    cfg = SimConfig(
        slo_ms=job["slo_ms"],
        pool_bytes=job["pool_bytes"],
        publish_s=job["publish_s"],
        seed=job["seed"],
        t_max_ms=job["t_max_ms"],
        aimd_high=job["aimd_high"],
        aimd_start_ms=job.get("aimd_start_ms"),
    )
    res = simulate(
        measure,
        cost,
        make_policy(job["policy_name"]),
        cfg,
        t_end=float(measure.t[-1]) + job["drain_s"] if measure.n else job["t1"] + 1.0,
        initial_pool=pool,
        initial_pool_used=used,
    )
    return summarize(job, measure, res, job["t1"] - job["t0"], time.time() - t_start)


def aggregate(rows: List[Dict], keys: tuple) -> List[Dict]:
    groups: Dict[tuple, List[Dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, rs in groups.items():
        rec = {name: key[i] for i, name in enumerate(keys)}
        rec["n_repeats"] = len(rs)
        rec["offered_qps"] = float(np.median([r["offered_qps"] for r in rs]))
        rec["k"] = float(np.median([r["k"] for r in rs]))
        for name in (
            "p50_ms",
            "p99_ms",
            "violation",
            "utilization",
            "hit_rate",
            "green_share",
            "stale_share",
            "completed_frac",
            "migrated_per_s",
            "tokens_per_s",
            "n_blue",
            "mean_len",
        ):
            vals = np.asarray([r[name] for r in rs], dtype=float)
            rec[name] = float(np.median(vals))
        p99 = np.asarray([r["p99_ms"] for r in rs], dtype=float)
        rec["p99_lo"] = float(np.percentile(p99, 20))
        rec["p99_hi"] = float(np.percentile(p99, 80))
        rec["slo_ok"] = bool(np.median([1.0 if r["slo_ok"] else 0.0 for r in rs]) >= 0.5)
        rec["repeats"] = rs
        out.append(rec)
    return out


def read_operating_point(dataset: str, slo_ms: float) -> Optional[Dict]:
    if not os.path.isfile(LOAD_DATA):
        return None
    with open(LOAD_DATA) as handle:
        payload = json.load(handle)
    ds = next((d for d in payload["datasets"] if d["key"] == dataset), None)
    if ds is None:
        return None
    admitted = []
    for pt in sorted(ds["points"], key=lambda p: p["offered_qps"]):
        if float(pt["p99_ms"]) > slo_ms + 0.5:
            break
        admitted.append(pt)
    if not admitted:
        return None
    last = admitted[-1]
    return {
        "k": float(last["k"]),
        "offered_qps": float(last["offered_qps"]),
        "p99_ms": float(last["p99_ms"]),
        "load": float(last["load"]),
        "sat_qps": float(ds["saturation"]["qps"]),
        "peak_hour": int(ds["peak_hour"]),
        "natural_qps": float(ds["natural_qps"]),
    }


def job_template(args, dataset, hour, lo, t0, t1, k, pool_bytes, policy, phase, seed, repeat, t_max, rho) -> Dict:
    return {
        "cost": args.cost,
        "dataset": dataset,
        "phase": phase,
        "hour": hour,
        "lo": lo,
        "t0": t0,
        "t1": t1,
        "k": float(k),
        "pool_bytes": float(pool_bytes),
        "policy_name": policy,
        "t_max_ms": float(t_max),
        "aimd_high": float(rho),
        "aimd_start_ms": 0.0 if policy == "ours" else None,
        "publish_s": [t0],
        "slo_ms": args.slo_ms,
        "drain_s": args.drain_s,
        "seed": int(seed),
        "repeat": int(repeat),
        "shift_s": 2.0,
    }


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    cost = CostModel(args.cost)
    base = load_day(dataset)
    hourly = base.natural_qps_by_hour()
    peak_hour = int(np.argmax(hourly))
    off_hour = int(np.argmin(hourly))
    mid_hour = int(np.argmin(np.abs(hourly - np.median(hourly))))
    pool1, hit1 = calibrate_pool(
        window(base, base.day_start_s + 3600.0 * peak_hour, base.day_start_s + 3600.0 * (peak_hour + 1)),
        cost,
        args.hit_target,
        base.day_start_s + 3600.0 * peak_hour,
    )
    op = read_operating_point(dataset, args.slo_ms)
    if op is None:
        raise SystemExit(f"need {LOAD_DATA} to pin the 30 ms operating point")
    k_slo = float(op["k"])
    repeats = 1 if args.quick else args.repeats
    hours = (off_hour, mid_hour, peak_hour) if args.quick else HOURS_ALL
    focus = (off_hour, mid_hour, peak_hour)
    budgets = (2.0,) if args.quick else BUDGETS_MS
    focus_budgets = (1.0, 2.0, 4.0) if args.quick else FOCUS_BUDGETS_MS
    loads = (0.48, 0.54, 0.60) if args.quick else PEAK_LOADS
    rhos = (0.60, 0.80) if args.quick else RHO_SWEEP

    lo_p, t0_p, t1_p = hour_window(base, peak_hour, args.warmup_s, args.measure_s)
    lo_o, t0_o, t1_o = hour_window(base, off_hour, args.warmup_s, args.measure_s)
    natural_peak = float(np.sum((base.t >= t0_p) & (base.t < t1_p)) / max(t1_p - t0_p, 1e-9))
    natural_off = float(np.sum((base.t >= t0_o) & (base.t < t1_o)) / max(t1_o - t0_o, 1e-9))
    peak_offered = k_slo * natural_peak
    k_mix = max(1.0, peak_offered / max(natural_off, 1e-9))

    print(
        f"{LABELS[dataset]} peak_hour={peak_hour} off={off_hour} mid={mid_hour}  "
        f"k_slo={k_slo:.1f} pool@1x={pool1/1e9:.2f} GB hit={hit1:.3f}  "
        f"peak_window={natural_peak:.2f} qps -> offered≈{peak_offered:.1f}",
        flush=True,
    )

    jobs: List[Dict] = []

    def add(hour, k, policy, phase, t_max, rho, extra_seed=0, pool_k=None):
        lo, t0, t1 = hour_window(base, hour, args.warmup_s, args.measure_s)
        pb = pool1 * (k if pool_k is None else pool_k)
        for r in range(repeats):
            jobs.append(
                job_template(
                    args, dataset, hour, lo, t0, t1, k, pb, policy, phase,
                    seed=11 + 1009 * r + 17 * hour + extra_seed,
                    repeat=r, t_max=t_max, rho=rho,
                )
            )

    for hour in hours:
        add(hour, k_slo, "hold", "diurnal", 0.0, 0.6)
        add(hour, k_slo, "ours", "diurnal", 10.0, 0.6)
        for t_bg in budgets:
            add(hour, k_slo, f"budget_{t_bg:g}", "diurnal", t_bg, 0.6)
    for hour in focus:
        add(hour, k_slo, "invalidate", "diurnal", 0.0, 0.6, extra_seed=101)
        for t_bg in focus_budgets:
            if t_bg in budgets:
                continue
            add(hour, k_slo, f"budget_{t_bg:g}", "budget_sweep", t_bg, 0.6, extra_seed=202)
    sat = float(op["sat_qps"])
    for i, load in enumerate(loads):
        k = max(1.0, load * sat / max(natural_peak, 1e-9))
        add(peak_hour, k, "hold", "peak_sweep", 0.0, 0.6, extra_seed=300 + i)
        add(peak_hour, k, "budget_2", "peak_sweep", 2.0, 0.6, extra_seed=400 + i)
        add(peak_hour, k, "ours", "peak_sweep", 10.0, 0.6, extra_seed=500 + i)
        add(peak_hour, k, "invalidate", "peak_sweep", 0.0, 0.6, extra_seed=600 + i)
    add(off_hour, k_mix, "hold", "mix", 0.0, 0.6, extra_seed=700, pool_k=k_slo)
    add(off_hour, k_mix, "budget_2", "mix", 2.0, 0.6, extra_seed=800, pool_k=k_slo)
    add(off_hour, k_mix, "ours", "mix", 10.0, 0.6, extra_seed=900, pool_k=k_slo)
    add(off_hour, k_mix, "invalidate", "mix", 0.0, 0.6, extra_seed=1000, pool_k=k_slo)
    for j, rho in enumerate(rhos):
        add(peak_hour, k_slo, "ours", "rho", 10.0, rho, extra_seed=1100 + j)

    print(f"{len(jobs)} runs, {repeats} seeds, {args.workers} workers", flush=True)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.cost, dataset)) as pool:
        rows = pool.map(run_job, jobs, chunksize=1)

    payload = {
        "schema": "recompute-timing-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "cost_path": os.path.basename(args.cost),
        "model": cost.payload["model"],
        "dataset": dataset,
        "label": LABELS[dataset],
        "slo_ms": args.slo_ms,
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "repeats": repeats,
        "quick": bool(args.quick),
        "hourly_qps": hourly.astype(float).tolist(),
        "peak_hour": peak_hour,
        "off_hour": off_hour,
        "mid_hour": mid_hour,
        "operating_point": op,
        "k_slo": k_slo,
        "k_mix": k_mix,
        "pool_gb_1x": pool1 / 1e9,
        "hit_1x": hit1,
        "natural_peak_qps": natural_peak,
        "natural_off_qps": natural_off,
        "diurnal": aggregate(
            [r for r in rows if r["phase"] in ("diurnal", "budget_sweep")],
            ("hour", "policy", "t_max_ms"),
        ),
        "peak_sweep": aggregate(
            [r for r in rows if r["phase"] == "peak_sweep"],
            ("policy", "t_max_ms", "k"),
        ),
        "mix": aggregate(
            [r for r in rows if r["phase"] == "mix"],
            ("policy", "t_max_ms"),
        ),
        "rho": aggregate(
            [r for r in rows if r["phase"] == "rho"],
            ("aimd_high",),
        ),
        "runs": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
