#!/usr/bin/env python3
"""Health probe: frequency, memcpy, GPU occupancy, LLC layout.

Exit 0 if the node is healthy enough to quote absolute milliseconds.
Writes data/probe_<host>_<cpu>.json.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from topology import allowed_cpus, compact_cpus, cpu_model, cpu_slug, llc_groups, numa_cpus, rebuild_layout


def memcpy_gbps(nbytes: int = 64 << 20, repeats: int = 6) -> float:
    import numpy as np

    src = np.ones(nbytes, dtype=np.uint8)
    dst = np.empty_like(src)
    times = []
    for i in range(repeats):
        t0 = time.perf_counter()
        dst[:] = src
        dt = time.perf_counter() - t0
        if i:
            times.append(dt)
    times.sort()
    mid = times[len(times) // 2]
    return nbytes / max(mid, 1e-9) / 1e9


def cpu_mhz() -> dict:
    cur, maxf = [], []
    root = "/sys/devices/system/cpu"
    for name in sorted(os.listdir(root)):
        if not name.startswith("cpu") or not name[3:].isdigit():
            continue
        base = os.path.join(root, name, "cpufreq")
        try:
            cur.append(int(open(os.path.join(base, "scaling_cur_freq")).read()))
            maxf.append(int(open(os.path.join(base, "cpuinfo_max_freq")).read()))
        except OSError:
            continue
    return {
        "n": len(cur),
        "cur_ghz_p50": (sorted(cur)[len(cur) // 2] / 1e6) if cur else 0.0,
        "max_ghz": (max(maxf) / 1e6) if maxf else 0.0,
    }


def gpu_info() -> list:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,utilization.gpu,pcie.link.gen.current",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "mem_used_mib": float(parts[2]),
                "mem_free_mib": float(parts[3]),
                "util": float(parts[4]),
                "pcie_gen": parts[5],
            }
        )
    return rows


def main() -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=os.path.join(HERE, "data"))
    args = p.parse_args()
    host = socket.gethostname()
    model = cpu_model()
    slug = cpu_slug(model)
    mhz = cpu_mhz()
    bw = memcpy_gbps()
    gpus = gpu_info()
    layout = rebuild_layout(0, n_serve=4)
    healthy = mhz["cur_ghz_p50"] >= 1.5 and bw >= 4.0
    if gpus:
        free = [g for g in gpus if g["mem_used_mib"] < 1024 and g["util"] < 15]
        healthy = healthy and bool(free)
    payload = {
        "host": host,
        "cpu_model": model,
        "cpu_slug": slug,
        "freq": mhz,
        "memcpy_gbps": bw,
        "gpus": gpus,
        "allowed": compact_cpus(allowed_cpus()),
        "numa": {i: compact_cpus(numa_cpus(i)) for i in range(4) if numa_cpus(i)},
        "llc_groups": [compact_cpus(g) for g in llc_groups()],
        "layout": layout,
        "healthy": healthy,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"probe_{host}_{slug}.json")
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({k: payload[k] for k in ("host", "cpu_model", "freq", "memcpy_gbps", "healthy")}, indent=2))
    print("wrote", path)
    return 0 if healthy else 2


if __name__ == "__main__":
    raise SystemExit(main())
