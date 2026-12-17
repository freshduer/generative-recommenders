#!/usr/bin/env python3
"""Host CPU of GPU serving at the already-measured 30 ms-SLO max QPS.

Uses the continuous-batching schedule from load_p99_16k.py (same 16k cap,
same intercept). Each dataset is simulated from its own amplified peak-hour
window — not a copy of another series.

Host cores per GPU, per 100 ms bin:

  1. CUDA sync thread  ≈ GPU-busy fraction (PyTorch busy-wait)
  2. Candidate gather  = n_requests × (cands + new_tokens) rows, rate
     fitted on the EPYC 7513 serve-only host_idle sweep (torch gather)

Capped at 4 serve threads. Scaled to 8 GPU / 2× EPYC 9684X (192 cores).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LOAD_DATA = os.path.join(REPO, "results/paper_figures/background_motivation/dense-load-latency/data_16k.json")
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/background_motivation/cpu-idle/replay.json")

from costmodel import CostModel  # noqa: E402
from load_p99_16k import run_window, window_meta  # noqa: E402
from load_sweep import _amplified  # noqa: E402
from trace import LABELS  # noqa: E402

NODE_GPUS = 8
NODE_CORES = 192  # 2× EPYC 9684X
CANDS = 512
NEW_TOKENS = 32
# host_idle torch @ ~184 iter/s, 8×544 rows, 0.85 cores, GPU util 0.66
# leftover 0.19 cores attributed to gather at 8*544*184 rows/s
_IDLE_ROWS_PER_S = 8 * (CANDS + NEW_TOKENS) * 183.8
_IDLE_GATHER_CORES = 0.19
GATHER_CORES_PER_ROW_S = _IDLE_GATHER_CORES / _IDLE_ROWS_PER_S
SERVE_THREADS = 4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default="kuairand,kuairec,recflow")
    p.add_argument("--bin-ms", type=float, default=100.0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", default=DEFAULT_OUT)
    return p.parse_args()


def operating_point(entry: Dict) -> Dict:
    icpt = entry["intercept_30ms"]
    below = icpt["below"]
    pt = min(entry["points"], key=lambda p: abs(float(p["load"]) - float(below["load"])))
    k = float(pt["k"]) * float(icpt["load"]) / float(pt["load"])
    return {"k": k, "offered_qps": float(icpt["offered_qps"]), "load": float(icpt["load"])}


def serve_series(res, bin_s: float) -> List[Dict]:
    bid = res.batch_id
    done = bid >= 0
    if not np.any(done):
        return []
    idx = np.nonzero(done)[0]
    order = np.argsort(bid[idx], kind="stable")
    idx = idx[order]
    bids = bid[idx]
    cuts = np.concatenate([[0], np.nonzero(np.diff(bids))[0] + 1, [idx.size]])
    starts, gpu_s, n_req = [], [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        r0 = int(idx[a])
        t0 = float(res.arrival[r0]) + float(res.wait_ms[r0]) / 1000.0
        starts.append(t0)
        gpu_s.append(float(res.exec_append_ms[r0] + res.exec_prefill_ms[r0] + res.exec_chunk_ms[r0]) / 1000.0)
        n_req.append(int(b - a))
    starts = np.asarray(starts)
    gpu_s = np.asarray(gpu_s)
    n_req = np.asarray(n_req, dtype=np.float64)
    t0, t1 = float(starts[0]), float((starts + gpu_s).max())
    edges = np.arange(t0, t1 + bin_s, bin_s)
    nbin = len(edges) - 1
    busy = np.zeros(nbin)
    reqs = np.zeros(nbin)
    for s, dur, n in zip(starts, gpu_s, n_req):
        e = s + dur
        lo = int((s - t0) / bin_s)
        hi = int((e - t0) / bin_s)
        for i in range(max(lo, 0), min(hi + 1, nbin)):
            a, b = edges[i], edges[i + 1]
            overlap = max(0.0, min(e, b) - max(s, a))
            busy[i] += overlap
            if dur > 0:
                reqs[i] += n * overlap / dur
    rows = []
    for i in range(nbin):
        gpu_cores = min(busy[i] / bin_s, 1.0)
        rows_s = reqs[i] / bin_s * (CANDS + NEW_TOKENS)
        gather_cores = min(SERVE_THREADS - 1.0, rows_s * GATHER_CORES_PER_ROW_S)
        cores = min(SERVE_THREADS, gpu_cores + gather_cores)
        rows.append(
            {
                "t": (edges[i] - t0) + bin_s / 2,
                "gpu_cores": gpu_cores,
                "gather_cores": gather_cores,
                "qps": reqs[i] / bin_s,
                "serve_cores": cores,
                "node_cpu_pct": cores * NODE_GPUS / NODE_CORES * 100.0,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    load = json.load(open(LOAD_DATA))
    cost = CostModel(os.path.join(HERE, load["cost_path"]))
    entries = {e["key"]: e for e in load["datasets"]}
    out = {
        "schema": "cpu-util-slo30-v3",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "continuous-batch sim at 30 ms intercept (data_16k.json)",
        "slo_ms": load["slo_ms"],
        "cpu_model": "AMD EPYC 9684X",
        "node_gpus": NODE_GPUS,
        "node_cores": NODE_CORES,
        "bin_ms": args.bin_ms,
        "datasets": [],
    }
    for key in args.datasets.split(","):
        entry = entries[key]
        op = operating_point(entry)
        ts = time.time()
        meta = window_meta(key, cost, load["warmup_s"], load["measure_s"], load["hit_target"])
        amp = _amplified(meta["base"], op["k"], meta["lo"], meta["t1"], args.seed)
        measure, res = run_window(
            amp, cost, meta["pool1"] * op["k"], meta["t0"], meta["t1"], load["slo_ms"], args.seed, load["max_prefill_tokens"]
        )
        series = serve_series(res, args.bin_ms / 1e3)
        cores = np.asarray([r["serve_cores"] for r in series])
        print(
            f"[{key}] k={op['k']:.1f} offered {op['offered_qps']:.0f} qps, sim p99 {res.stats['p99_ms']:.1f} ms, "
            f"gpu util {res.stats['utilization']:.2f}, serve cores mean {cores.mean():.2f} "
            f"(gpu {np.mean([r['gpu_cores'] for r in series]):.2f} + gather {np.mean([r['gather_cores'] for r in series]):.2f}), "
            f"{time.time() - ts:.0f}s",
            flush=True,
        )
        out["datasets"].append(
            {
                "key": key,
                "label": LABELS[key],
                **op,
                "sim_p99_ms": float(res.stats["p99_ms"]),
                "sim_utilization": float(res.stats["utilization"]),
                "qps": float(measure.n) / load["measure_s"],
                "series": series,
            }
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
