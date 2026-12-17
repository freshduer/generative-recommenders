#!/usr/bin/env python3
"""Will CPU Green-KV rebuild move serve P99 on the 2× EPYC 9684X node?

Uses the event-driven sim, CCD-granular workers (1 leftover CCD = 1 worker),
and 7513-measured placement / H2D taxes. Does not invent a Zen 4 speedup.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from config import ModelConfig
from machine import EPYC_9684X, numa_local_bind, virtual_node_map
from priority import cpu_prefill_cost
from sim import SimCfg, simulate


def cpu_scale(sku) -> float:
    cost = float(cpu_prefill_cost(1024, ModelConfig(), "measured"))
    target = 1000.0 / max(sku.users8, 1e-6)
    return target / max(cost, 1e-6)


def make_cfg(sku, *, n_gpus: int, workers: int, rebuild: str, order: str, isolate: bool, tax: float, horizon_s: float) -> SimCfg:
    gps = sku.gpus_per_socket if n_gpus >= sku.gpus_per_socket else max(n_gpus, 1)
    return SimCfg(
        rebuild=rebuild,
        order=order,
        n_gpus=n_gpus,
        cores_per_gpu=max(workers // max(n_gpus, 1), 1),
        cpu_workers=max(workers, 1),
        isolate=isolate,
        gpus_per_socket=gps,
        serve_cores=sku.serve_cores,
        phys_cores_per_socket=sku.phys_per_socket,
        cpu_kind=sku.name,
        cpu_ms_scale=cpu_scale(sku),
        shared_core_p99_ms=sku.d_p99_shared,
        isolated_p99_ms=0.0,
        rebuild_tax_ms=tax,
        horizon_s=horizon_s,
        n_users=2000 * n_gpus,
        n_req=8000 * n_gpus,
        qps=200.0 * n_gpus,
        publish_at=2.0,
        seed=0,
    )


def policies(sku):
    other = sku.d_p99_other_ccd
    slotted = sku.h2d_tax_ms(True)
    bulk = sku.h2d_tax_ms(False)
    return [
        ("none", "none", "score", True, 0.0, "no rebuild, Blue SWR only"),
        ("gpu-fixed", "gpu", "score", True, 0.0, "Green prefill on the serve GPU"),
        ("gpu-qos", "gpu_qos", "score", True, 0.0, "AIMD GPU prefill, previous dense path"),
        (
            "cpu-ccd+slotted",
            "cpu",
            "tier",
            True,
            other + slotted,
            "rebuild on the other 2 CCDs of the GPU NUMA + slotted H2D",
        ),
        (
            "cpu-ccd+bulk",
            "cpu",
            "tier",
            True,
            other + bulk,
            "same CCD split, unbounded Green H2D",
        ),
        (
            "cpu-numa-bind",
            "cpu",
            "tier",
            True,
            sku.d_p99_same_ccd + slotted,
            "pin_workers_local: leftover cores on GPU NUMA walk onto the serve CCD",
        ),
        (
            "cpu-pipeline-as-is",
            "cpu",
            "tier",
            True,
            sku.d_p99_shared + bulk,
            "start_workers() steals the serve thread + same-process OMP + bulk H2D",
        ),
        (
            "cpu-naive",
            "cpu",
            "tier",
            True,
            sku.d_p99_shared + sku.d_p99_bulk_2gbps,
            "shared cores + bulk copy, the 7513 naive reference",
        ),
    ]


def run_slice(sku, n_gpus: int, horizon_s: float) -> list:
    workers = sku.rebuild_ccds_per_gpu * n_gpus
    rows = []
    for name, rebuild, order, isolate, tax, note in policies(sku):
        cfg = make_cfg(
            sku,
            n_gpus=n_gpus,
            workers=workers,
            rebuild=rebuild,
            order=order,
            isolate=isolate,
            tax=tax if rebuild == "cpu" else 0.0,
            horizon_s=horizon_s,
        )
        result = simulate(cfg, ModelConfig())
        rows.append(
            {
                "name": name,
                "note": note,
                "n_gpus": n_gpus,
                "workers": result.stats["workers"],
                "leftover_cores": result.stats["leftover_cores"],
                "rebuild": rebuild,
                "isolate": isolate,
                "tax_ms": tax if rebuild == "cpu" else 0.0,
                "p50_ms": result.p50,
                "p99_ms": result.p99,
                "slo_violation": result.slo_violation,
                "green_frac": result.green_frac,
                "rebuilt": result.rebuilt,
                "t90_s": result.t90_s,
            }
        )
        print(
            f"[{n_gpus}gpu {name:22s}] workers={result.stats['workers']:2d}  "
            f"p50 {result.p50:6.3f}  p99 {result.p99:6.3f}  "
            f"green {result.green_frac:5.3f}  t90 {result.t90_s:6.2f}s  rebuilt {result.rebuilt}",
            flush=True,
        )
    return rows


def main() -> None:
    sku = EPYC_9684X
    bind = numa_local_bind(sku, worker_threads=16)
    node = virtual_node_map(sku)
    print("sku", json.dumps(sku.to_dict(), indent=2), flush=True)
    print("numa_local_bind(16t)", json.dumps(bind), flush=True)
    print(
        "per-GPU map[0]",
        json.dumps(node[0]),
        "…",
        json.dumps(node[-1]),
        flush=True,
    )
    print(
        f"node rebuild {sku.workers_node} CCD workers × {sku.users8:.2f} u/s "
        f"= {sku.users_per_s_node():.1f} u/s, H2D {sku.h2d_gbps_gpu():.3f} GB/s / GPU",
        flush=True,
    )

    rows = []
    rows.extend(run_slice(sku, n_gpus=1, horizon_s=90.0))
    rows.extend(run_slice(sku, n_gpus=8, horizon_s=90.0))

    base = {1: None, 8: None}
    for row in rows:
        if row["name"] == "none":
            base[row["n_gpus"]] = row
    for row in rows:
        b = base[row["n_gpus"]]
        row["p50_delta_ms"] = row["p50_ms"] - b["p50_ms"]
        row["p99_delta_ms"] = row["p99_ms"] - b["p99_ms"]

    out = os.path.join(HERE, "data", "sim_9684x_impact.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    payload = {
        "schema": "cpu-dense-9684x-impact-v1",
        "sku": sku.to_dict(),
        "numa_local_bind": bind,
        "node_map": node,
        "assumption": (
            "Per-CCD rebuild rate and P99 taxes are EPYC 7513 measurements. "
            "9684X projection keeps that rate (no Zen 4 / 3D V-Cache credit) "
            "and uses CCD-granular leftover: 2 rebuild CCDs per GPU."
        ),
        "rows": rows,
    }
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print("wrote", out, flush=True)
    print("=== Δ vs no-rebuild ===", flush=True)
    for n_gpus in (1, 8):
        print(f"-- {n_gpus} GPU --")
        for row in rows:
            if row["n_gpus"] != n_gpus:
                continue
            print(
                f"  {row['name']:22s}  Δp50 {row['p50_delta_ms']:+6.3f}  "
                f"Δp99 {row['p99_delta_ms']:+6.3f}  green {row['green_frac']:.3f}  "
                f"t90 {row['t90_s']:.1f}s"
            )


if __name__ == "__main__":
    main()
