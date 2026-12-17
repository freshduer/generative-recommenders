#!/usr/bin/env python3
"""Dense-update motivation: same KV rebuild count, different batches, QPS tax.

After a dense publish the new model cannot reuse old KV. The question is not
whether to rebuild, but when. Pin KuaiRand's peak hour at the 30 ms P99 knee
and pack the same N Green prefills of a fixed length into different serving
batches. The metric is how much offered QPS must fall to keep P99 <= 30 ms.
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
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/eval/recompute-timing/batch_cost.json")
LOAD_DATA = os.path.join(
    REPO, "results/paper_figures/background_motivation/dense-load-latency/data.json"
)

from costmodel import CostModel
from load_sweep import _amplified, peak_window
from sim import KIND_MISS, KIND_UPGRADE, POLICIES, SimConfig, calibrate_pool, simulate, warm_lru
from trace import LABELS, Trace, load_day, window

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
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--n-recompute", type=int, default=1)
    p.add_argument("--recompute-len", type=int, default=2048)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--policies",
        default="pack_always,pack_short,pack_long",
        help="Comma-separated pack policies to sweep",
    )
    p.add_argument(
        "--max-prefill-tokens",
        type=int,
        default=65536,
        help="Per-iteration cap on prefill tokens of cache misses (SimConfig.max_prefill_tokens)",
    )
    p.add_argument(
        "--find-knee",
        action="store_true",
        help="Bisect the 30 ms P99 knee under --max-prefill-tokens instead of reading dense-load-latency",
    )
    p.add_argument(
        "--hold-load",
        type=float,
        default=None,
        help="Skip the knee search and replay at this offered load (fraction of saturation), e.g. a near-saturation control",
    )
    p.add_argument(
        "--tax-always-qps",
        type=float,
        default=None,
        help="Override tax_always_qps (use with --hold-load when no pack sweep is run)",
    )
    p.add_argument(
        "--sweep-loads",
        default="",
        help="Comma-separated offered loads for the pack sweep (default: knee-relative grid)",
    )
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def read_knee(dataset: str, slo_ms: float) -> dict:
    with open(LOAD_DATA) as handle:
        payload = json.load(handle)
    ds = next(d for d in payload["datasets"] if d["key"] == dataset)
    admitted = []
    hold_pts = []
    for pt in sorted(ds["points"], key=lambda p: p["offered_qps"]):
        hold_pts.append(
            {
                "policy": "hold",
                "load": float(pt["load"]),
                "k": float(pt["k"]),
                "offered_qps": float(pt["offered_qps"]),
                "p99_ms": float(pt["p99_ms"]),
                "slo_ok": bool(pt["p99_ms"] <= slo_ms + 0.5),
            }
        )
        if float(pt["p99_ms"]) <= slo_ms + 0.5:
            admitted.append(pt)
    if not admitted:
        raise SystemExit(f"no SLO-admitted point in {LOAD_DATA} for {dataset}")
    last = admitted[-1]
    return {
        "k": float(last["k"]),
        "load": float(last["load"]),
        "offered_qps": float(last["offered_qps"]),
        "p99_ms": float(last["p99_ms"]),
        "sat_qps": float(ds["saturation"]["qps"]),
        "peak_hour": int(ds["peak_hour"]),
        "natural_qps": float(ds["natural_qps"]),
        "hold_curve": hold_pts,
    }


def intercept(points: List[Dict], slo: float) -> Optional[Dict]:
    kept = []
    for pt in sorted(points, key=lambda p: p["offered_qps"]):
        if (not pt.get("slo_ok", False)) or float(pt["p99_ms"]) > slo + 0.5:
            break
        kept.append(pt)
    return kept[-1] if kept else None


def pack_extra_ms(cost: CostModel, n_pf: int, tokens: float, sum_sq: float, max_pf: float, n_add: int, extra: int) -> float:
    old = cost.prefill_ms(n_pf, tokens, sum_sq, max_pf) if n_pf else 0.0
    new = cost.prefill_ms(
        n_pf + n_add,
        tokens + extra * n_add,
        sum_sq + extra * extra * n_add,
        extra if n_pf == 0 else max(max_pf, extra),
    )
    return float(new - old)


def _init_worker(cost_path: str, dataset: str) -> None:
    global _COST, _BASE
    _COST = CostModel(cost_path)
    _BASE = load_day(dataset)


def run_job(job: Dict) -> Dict:
    t0s = time.time()
    cost = _COST
    base = _BASE
    amp = _amplified(base, job["k"], job["lo"], job["t1"], job["seed"])
    pool, used = warm_lru(amp, cost, job["pool_bytes"], job["t0"])
    measure = window(amp, job["t0"], job["t1"])
    cfg = SimConfig(
        slo_ms=job["slo_ms"],
        pool_bytes=job["pool_bytes"],
        seed=job["seed"],
        max_prefill_tokens=job["max_prefill_tokens"],
        pack_n=job["pack_n"],
        pack_len=job["pack_len"],
        pack_max_len_lo=job["pack_lo"],
        pack_max_len_hi=job["pack_hi"],
        pack_rate=job["pack_rate"],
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
    done = ~np.isnan(res.latency_ms)
    span = job["t1"] - job["t0"]
    offered = float(measure.n / max(span, 1e-9))
    p99 = float(np.percentile(res.latency_ms[done], 99)) if np.any(done) else float("inf")
    out = {
        "policy": job["policy"],
        "load": job["load"],
        "k": job["k"],
        "offered_qps": offered,
        "p99_ms": p99,
        "completed_frac": float(done.mean()) if measure.n else 0.0,
        "utilization": float(res.stats["utilization"]),
        "hit_rate": float(res.stats["hit_rate"]),
        "slo_ok": bool(p99 <= job["slo_ms"] + 0.5 and (done.mean() if measure.n else 0.0) >= 0.99),
        "elapsed_s": time.time() - t0s,
    }
    print(
        f"{out['policy']:12s} load={out['load']:.2f} qps={offered:7.1f} "
        f"p99={p99:6.2f} ok={out['slo_ok']} [{out['elapsed_s']:.1f}s]",
        flush=True,
    )
    return out


def find_knee(base: Trace, cost: CostModel, pool1: float, lo: float, t0: float, t1: float, args: argparse.Namespace) -> Dict:
    """Largest offered load whose hold P99 <= SLO under args.max_prefill_tokens (7-step bisection)."""
    ref = read_knee(args.dataset, args.slo_ms)
    sat = float(ref["sat_qps"])
    natural = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
    probes: List[Dict] = []

    def replay(load: float) -> Dict:
        k = max(1.0, load * sat / max(natural, 1e-9))
        pool_bytes = pool1 * k
        amp = _amplified(base, k, lo, t1, args.seed)
        pool, used = warm_lru(amp, cost, pool_bytes, t0)
        measure = window(amp, t0, t1)
        res = simulate(
            measure,
            cost,
            POLICIES["invalidate"],
            SimConfig(
                slo_ms=args.slo_ms,
                pool_bytes=pool_bytes,
                seed=args.seed,
                max_prefill_tokens=args.max_prefill_tokens,
            ),
            t_end=float(measure.t[-1]) + 2.0 if measure.n else 1.0,
            initial_pool=pool,
            initial_pool_used=used,
        )
        done = ~np.isnan(res.latency_ms)
        p99 = float(np.percentile(res.latency_ms[done], 99)) if np.any(done) else float("inf")
        row = {
            "policy": "hold",
            "load": load,
            "k": k,
            "offered_qps": float(measure.n / max(t1 - t0, 1e-9)),
            "p99_ms": p99,
            "slo_ok": bool(p99 <= args.slo_ms + 0.5),
        }
        probes.append(row)
        print(
            f"  knee probe load={load:.4f} k={k:.1f} qps={row['offered_qps']:.1f} "
            f"p99={p99:.2f} ok={row['slo_ok']}",
            flush=True,
        )
        return row

    a, b = 0.05, 0.6
    best: Optional[Dict] = None
    for _ in range(7):
        mid = 0.5 * (a + b)
        row = replay(mid)
        if row["slo_ok"]:
            a, best = mid, row
        else:
            b = mid
    if best is None:
        best = replay(a)
    return {
        "k": best["k"],
        "load": best["load"],
        "offered_qps": best["offered_qps"],
        "p99_ms": best["p99_ms"],
        "sat_qps": sat,
        "peak_hour": int(ref["peak_hour"]),
        "natural_qps": natural,
        "hold_curve": sorted(probes, key=lambda r: r["load"]),
        "search": "bisection",
    }


def main() -> None:
    args = parse_args()
    cost = CostModel(args.cost)
    base = load_day(args.dataset)
    op = read_knee(args.dataset, args.slo_ms)
    peak, hour0, lo, t0, t1 = peak_window(base, args.warmup_s, args.measure_s)
    pool1, hit1 = calibrate_pool(window(base, hour0, hour0 + 3600.0), cost, args.hit_target, hour0)
    if args.find_knee:
        op = find_knee(base, cost, pool1, lo, t0, t1, args)
    if args.hold_load is not None:
        natural_w = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
        op = {
            "k": max(1.0, float(args.hold_load) * float(op["sat_qps"]) / max(natural_w, 1e-9)),
            "load": float(args.hold_load),
            "offered_qps": 0.0,
            "p99_ms": float("nan"),
            "sat_qps": float(op["sat_qps"]),
            "peak_hour": int(op["peak_hour"]),
            "natural_qps": natural_w,
            "hold_curve": [],
            "search": "fixed-load",
        }
    k0 = float(op["k"])
    n_add = int(args.n_recompute)
    Lpack = int(cost.clip(args.recompute_len))
    pool_bytes = pool1 * k0

    print(
        f"{LABELS[args.dataset]} 30ms knee load={op['load']:.2f} k={k0:.1f} "
        f"qps≈{op['offered_qps']:.1f} p99={op['p99_ms']:.2f}  "
        f"pack N={n_add} L={Lpack}",
        flush=True,
    )

    t_run = time.time()
    amp = _amplified(base, k0, lo, t1, args.seed)
    pool, used = warm_lru(amp, cost, pool_bytes, t0)
    measure = window(amp, t0, t1)
    res = simulate(
        measure,
        cost,
        POLICIES["invalidate"],
        SimConfig(
            slo_ms=args.slo_ms,
            pool_bytes=pool_bytes,
            seed=args.seed,
            max_prefill_tokens=args.max_prefill_tokens,
        ),
        t_end=float(measure.t[-1]) + 2.0 if measure.n else 1.0,
        initial_pool=pool,
        initial_pool_used=used,
    )
    elapsed = time.time() - t_run
    done = ~np.isnan(res.latency_ms) & (res.batch_id >= 0)
    offered = float(measure.n / max(t1 - t0, 1e-9))
    p99 = float(np.percentile(res.latency_ms[done], 99)) if np.any(done) else float("nan")
    if args.hold_load is not None:
        op["offered_qps"] = offered
        op["p99_ms"] = p99
    print(
        f"hold replay qps={offered:.1f} p99={p99:.2f} hit={res.stats['hit_rate']:.3f} "
        f"util={res.stats['utilization']:.3f} [{elapsed:.1f}s]",
        flush=True,
    )

    lengths = np.asarray([cost.clip(int(v)) for v in measure.length.tolist()], dtype=np.int32)
    bids = res.batch_id[done]
    order = np.argsort(bids, kind="stable")
    bids = bids[order]
    idx = np.flatnonzero(done)[order]
    breaks = np.flatnonzero(np.r_[True, bids[1:] != bids[:-1], True])

    rows = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        rs = idx[a:b]
        Ls = lengths[rs]
        n = int(Ls.size)
        kinds = res.kind[rs]
        miss = (kinds == KIND_MISS) | (kinds == KIND_UPGRADE)
        pf_L = Ls[miss]
        n_pf = int(pf_L.size)
        tokens = float(pf_L.sum()) if n_pf else 0.0
        sum_sq = float((pf_L.astype(np.float64) ** 2).sum()) if n_pf else 0.0
        max_pf = float(pf_L.max()) if n_pf else 0.0
        extra = pack_extra_ms(cost, n_pf, tokens, sum_sq, max_pf, n_add, Lpack)
        iter_ms = float(
            res.exec_append_ms[rs[0]] + res.exec_prefill_ms[rs[0]] + res.exec_chunk_ms[rs[0]]
        )
        lat = res.latency_ms[rs]
        leftover = float(args.slo_ms - lat.max())
        rows.append(
            {
                "i": int(bids[a]),
                "t": float(measure.t[rs[0]] + res.wait_ms[rs[0]] / 1000.0),
                "n": n,
                "n_hit": int(n - n_pf),
                "n_miss": n_pf,
                "mean_len": float(Ls.mean()),
                "max_len": int(Ls.max()),
                "iter_ms": iter_ms,
                "pack_ms": extra,
                "leftover_ms": leftover,
                "pressure_ms": float(max(0.0, extra - leftover)),
                "lat_max_ms": float(lat.max()),
            }
        )

    # Requests already waiting when this batch launches (known at launch time):
    # arrivals up to the launch instant minus requests served up to and including this batch.
    arrived = np.searchsorted(measure.t, np.asarray([r["t"] for r in rows], dtype=float), side="right")
    served = np.cumsum(np.asarray([r["n"] for r in rows], dtype=np.int64))
    for r, q in zip(rows, arrived - served):
        r["queued_after"] = int(q)

    t = np.asarray([r["t"] for r in rows], dtype=float)
    it = np.asarray([r["iter_ms"] for r in rows], dtype=float)
    extra = np.asarray([r["pack_ms"] for r in rows], dtype=float)
    leftover = np.asarray([r["leftover_ms"] for r in rows], dtype=float)
    pressure = np.asarray([r["pressure_ms"] for r in rows], dtype=float)
    max_len = np.asarray([r["max_len"] for r in rows], dtype=float)
    end = t + it / 1000.0
    idle = np.zeros_like(t)
    idle[:-1] = np.clip((t[1:] - end[:-1]) * 1000.0, 0.0, None)
    for r, gap in zip(rows, idle):
        r["idle_ms"] = float(gap)
        r["stolen_ms"] = float(max(0.0, r["pack_ms"] - gap))

    cut = float(np.median(max_len))
    n_short = int(np.sum(max_len < cut))
    n_long = int(np.sum(max_len >= cut))
    pack_rate = min(n_short, n_long) / max(t1 - t0, 1e-9)
    print(
        f"N={n_add} L={Lpack}  pack_ms p10/p50/p90={np.percentile(extra,[10,50,90])}  "
        f"leftover p10/p50={np.percentile(leftover,[10,50])}  "
        f"frac pressure>0={np.mean(pressure>0):.3f}  "
        f"cut={cut:.0f} short={n_short} long={n_long} rate={pack_rate:.1f}/s",
        flush=True,
    )

    sat = float(op["sat_qps"])
    natural = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
    knee = float(op["load"])
    if args.sweep_loads:
        loads = tuple(float(x) for x in args.sweep_loads.split(",") if x.strip())
    else:
        loads = tuple(max(0.05, knee + off) for off in (-0.04, -0.02, -0.01, 0.0, 0.012))
    policy_spec = {
        "pack_always": (0.0, float("inf"), float("inf")),
        "pack_short": (0.0, cut, pack_rate),
        "pack_long": (cut, float("inf"), pack_rate),
    }
    wanted = [name.strip() for name in args.policies.split(",") if name.strip()]
    jobs = []
    for name in wanted:
        if name not in policy_spec:
            raise SystemExit(f"unknown policy {name}")
        lo_len, hi_len, rate = policy_spec[name]
        for i, load in enumerate(loads):
            k = max(1.0, load * sat / max(natural, 1e-9))
            jobs.append(
                {
                    "policy": name,
                    "load": load,
                    "k": k,
                    "lo": lo,
                    "t0": t0,
                    "t1": t1,
                    "pool_bytes": pool1 * k,
                    "slo_ms": args.slo_ms,
                    "seed": 11 + 17 * i,
                    "pack_n": n_add,
                    "pack_len": Lpack,
                    "pack_lo": lo_len,
                    "pack_hi": hi_len,
                    "pack_rate": rate,
                    "max_prefill_tokens": args.max_prefill_tokens,
                }
            )

    print(f"qps sweep {len(jobs)} runs, {args.workers} workers", flush=True)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.cost, args.dataset)) as pool:
        sweep_rows = pool.map(run_job, jobs, chunksize=1)

    intercepts = {}
    for name in wanted:
        pts = [r for r in sweep_rows if r["policy"] == name]
        last = intercept(pts, args.slo_ms)
        intercepts[name] = None if last is None else {
            "offered_qps": last["offered_qps"],
            "p99_ms": last["p99_ms"],
            "load": last["load"],
        }
        print(f"  intercept {name}: {intercepts[name]}", flush=True)
    hold_qps = float(op["offered_qps"])
    intercepts["hold"] = {"offered_qps": hold_qps, "p99_ms": float(op["p99_ms"]), "load": float(op["load"])}

    tax_always = None
    if args.tax_always_qps is not None:
        tax_always = float(args.tax_always_qps)
    elif intercepts.get("pack_always") is not None:
        tax_always = hold_qps - float(intercepts["pack_always"]["offered_qps"])
    tax_long = 0.0
    if intercepts.get("pack_long") is not None:
        tax_long = hold_qps - float(intercepts["pack_long"]["offered_qps"])
    ref_len = float(np.percentile(max_len, 99))
    for r in rows:
        r["tax_qps"] = float(tax_long * min(1.15, r["max_len"] / max(ref_len, 1.0)))
    scale = tax_long / max(ref_len, 1.0)

    tax = np.asarray([r["tax_qps"] for r in rows], dtype=float)
    print(
        f"hold_qps={hold_qps:.1f}  always_tax={tax_always}  "
        f"tax p50/p90/max={np.percentile(tax,[50,90])} {tax.max():.1f}",
        flush=True,
    )

    payload = {
        "schema": "recompute-batch-qps-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "dataset": args.dataset,
        "label": LABELS[args.dataset],
        "slo_ms": args.slo_ms,
        "protocol": (
            "Peak-hour KuaiRand at the 30 ms P99 intercept. Each serving batch "
            f"receives the same {n_add} Green prefills of length {Lpack}. "
            "Y is the offered-QPS that must be given up to keep P99 <= 30 ms. "
            "pack_short / pack_long use the same event rate and the same N."
        ),
        "n_recompute": n_add,
        "recompute_len": Lpack,
        "max_prefill_tokens": int(args.max_prefill_tokens),
        "hold_load": args.hold_load,
        "knee_search": op.get("search", "dense-load-latency"),
        "max_len_cut": cut,
        "pack_rate": pack_rate,
        "warmup_s": args.warmup_s,
        "measure_s": args.measure_s,
        "seed": args.seed,
        "operating_point": {k: op[k] for k in op if k != "hold_curve"},
        "replay": {
            "offered_qps": offered,
            "p99_ms": p99,
            "hit_rate": float(res.stats["hit_rate"]),
            "utilization": float(res.stats["utilization"]),
            "n_requests": int(measure.n),
            "n_completed": int(done.sum()),
            "n_batches": len(rows),
            "elapsed_s": elapsed,
        },
        "hold_curve": op["hold_curve"],
        "sweep": sweep_rows,
        "intercepts": intercepts,
        "tax_always_qps": tax_always,
        "tax_scale_qps_per_ms": scale,
        "summary": {
            "pack_ms": {
                "p10": float(np.percentile(extra, 10)),
                "p50": float(np.percentile(extra, 50)),
                "p90": float(np.percentile(extra, 90)),
                "max": float(extra.max()),
            },
            "tax_qps": {
                "p10": float(np.percentile(tax, 10)),
                "p50": float(np.percentile(tax, 50)),
                "p90": float(np.percentile(tax, 90)),
                "max": float(tax.max()),
                "frac_gt0": float(np.mean(tax > 0)),
            },
        },
        "batches": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle)
        handle.write("\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
