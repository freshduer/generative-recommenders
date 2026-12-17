#!/usr/bin/env python3
"""P99 breakdown at the same rebuild rate, packed into short vs long moments."""

from __future__ import annotations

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
BATCH_COST = os.path.join(REPO, "results/paper_figures/eval/recompute-timing/batch_cost.json")
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/background_motivation/dense-batch-cost/breakdown.json")

from costmodel import CostModel
from load_sweep import _amplified, peak_window
from sim import KIND_MISS, POLICIES, SimConfig, calibrate_pool, simulate, warm_lru
from trace import LABELS, load_day, window

_COST: Optional[CostModel] = None
_BASE = None


def _init(cost_path: str, dataset: str) -> None:
    global _COST, _BASE
    _COST = CostModel(cost_path)
    _BASE = load_day(dataset)


def breakdown(res, slo_ms: float) -> Dict:
    done = ~np.isnan(res.latency_ms)
    if not np.any(done):
        return {
            "p50_ms": float("inf"),
            "p99_ms": float("inf"),
            "p99_band": {"queue_wait_ms": 0.0, "prefill_ms": 0.0, "append_ms": 0.0, "n": 0},
            "mean_breakdown": {"queue_wait_ms": 0.0, "prefill_ms": 0.0, "append_ms": 0.0},
        }
    lat = res.latency_ms[done]
    wait = res.wait_ms[done]
    app = res.exec_append_ms[done]
    pf = res.exec_prefill_ms[done]
    lo_b, hi_b = np.percentile(lat, [98.5, 99.5])
    band = (lat >= lo_b) & (lat <= hi_b)
    return {
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
        "p99_band": {
            "queue_wait_ms": float(wait[band].mean()) if np.any(band) else 0.0,
            "prefill_ms": float(pf[band].mean()) if np.any(band) else 0.0,
            "append_ms": float(app[band].mean()) if np.any(band) else 0.0,
            "n": int(band.sum()),
        },
        "mean_breakdown": {
            "queue_wait_ms": float(wait.mean()),
            "prefill_ms": float(pf.mean()),
            "append_ms": float(app.mean()),
        },
        "slo_ok": bool(float(np.percentile(lat, 99)) <= slo_ms + 0.5),
    }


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
    out = {
        "policy": job["policy"],
        "load": job["load"],
        "k": job["k"],
        "offered_qps": float(measure.n / max(span, 1e-9)),
        "completed_frac": float(done.mean()) if measure.n else 0.0,
        "utilization": float(res.stats["utilization"]),
        "hit_rate": float(np.mean(res.kind[done] != KIND_MISS)) if np.any(done) else 0.0,
        "elapsed_s": time.time() - t0s,
    }
    out.update(breakdown(res, job["slo_ms"]))
    print(
        f"{out['policy']:12s} load={out['load']:.2f} qps={out['offered_qps']:7.1f} "
        f"p99={out['p99_ms']:6.2f} wait={out['p99_band']['queue_wait_ms']:5.2f} "
        f"pf={out['p99_band']['prefill_ms']:5.2f} app={out['p99_band']['append_ms']:5.2f} "
        f"[{out['elapsed_s']:.1f}s]",
        flush=True,
    )
    return out


def moment_split(batches: List[Dict]) -> List[Dict]:
    iter_ms = np.asarray([r["iter_ms"] for r in batches], dtype=float)
    idle = np.asarray([r["idle_ms"] for r in batches], dtype=float)
    pack = np.asarray([r["pack_ms"] for r in batches], dtype=float)
    leftover = np.asarray([r["leftover_ms"] for r in batches], dtype=float)
    edges = np.asarray([0.25, 0.45, 0.70, 1.05, 1.50, 2.20, 3.20, 4.60, 6.50])
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        last = np.isclose(b, edges[-1])
        mask = (iter_ms >= a) & (iter_ms <= b if last else iter_ms < b)
        if mask.sum() < 40:
            continue
        absorbed = np.minimum(pack[mask], idle[mask])
        stolen = np.maximum(0.0, pack[mask] - idle[mask])
        rows.append(
            {
                "iter_lo": float(a),
                "iter_hi": float(b),
                "iter_mid": float(0.5 * (a + b)),
                "n": int(mask.sum()),
                "pack_ms": float(np.median(pack[mask])),
                "idle_ms": float(np.median(idle[mask])),
                "absorbed_ms": float(np.mean(absorbed)),
                "stolen_ms": float(np.mean(stolen)),
                "leftover_ms": float(np.median(leftover[mask])),
                "leftover_after_ms": float(np.median(leftover[mask] - pack[mask])),
                "frac_idle_covers": float(np.mean(idle[mask] >= pack[mask])),
            }
        )
    return rows


def main() -> None:
    with open(BATCH_COST) as handle:
        prev = json.load(handle)
    dataset = prev["dataset"]
    slo = float(prev["slo_ms"])
    op = prev["operating_point"]
    cut = float(prev["max_len_cut"])
    pack_rate = float(prev["pack_rate"])
    n_add = int(prev["n_recompute"])
    Lpack = int(prev["recompute_len"])
    cost = CostModel(DEFAULT_COST)
    base = load_day(dataset)
    _peak, hour0, lo, t0, t1 = peak_window(base, float(prev["warmup_s"]), float(prev["measure_s"]))
    pool1, _hit = calibrate_pool(window(base, hour0, hour0 + 3600.0), cost, 0.25, hour0)

    moments = moment_split(prev["batches"])
    loads = (0.50, float(op["load"]))
    sat = float(op["sat_qps"])
    natural = float(np.sum((base.t >= t0) & (base.t < t1)) / max(t1 - t0, 1e-9))
    specs = (
        ("hold", 0, 0.0, float("inf"), 0.0),
        ("pack_short", n_add, 0.0, cut, pack_rate),
        ("pack_long", n_add, cut, float("inf"), pack_rate),
    )
    jobs = []
    for i, load in enumerate(loads):
        k = max(1.0, load * sat / max(natural, 1e-9))
        for name, pack_n, pack_lo, pack_hi, rate in specs:
            jobs.append(
                {
                    "policy": name,
                    "load": load,
                    "k": k,
                    "lo": lo,
                    "t0": t0,
                    "t1": t1,
                    "pool_bytes": pool1 * k,
                    "slo_ms": slo,
                    "seed": 11 + 17 * i,
                    "pack_n": pack_n,
                    "pack_len": Lpack,
                    "pack_lo": pack_lo,
                    "pack_hi": pack_hi,
                    "pack_rate": rate,
                }
            )

    print(f"{LABELS[dataset]} breakdown {len(jobs)} runs", flush=True)
    with Pool(min(6, len(jobs)), initializer=_init, initargs=(DEFAULT_COST, dataset)) as pool:
        sweep = pool.map(run_job, jobs, chunksize=1)

    payload = {
        "schema": "recompute-breakdown-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "label": LABELS[dataset],
        "slo_ms": slo,
        "max_len_cut": cut,
        "pack_rate": pack_rate,
        "n_recompute": n_add,
        "recompute_len": Lpack,
        "protocol": (
            "Same N,L rebuilds as batch_cost.json. hold packs nothing. "
            "pack_short / pack_long use the same rate into short vs long iterations. "
            "P99 band is the 98.5–99.5 percentile latency split."
        ),
        "moments": moments,
        "sweep": sweep,
    }
    os.makedirs(os.path.dirname(DEFAULT_OUT), exist_ok=True)
    with open(DEFAULT_OUT, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(DEFAULT_OUT, flush=True)


if __name__ == "__main__":
    main()
