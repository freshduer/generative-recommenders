#!/usr/bin/env python3
"""How many host cores serving actually uses, and leftover rebuild capacity.

Runs a short serve-only loop, samples /proc/stat on the reserved serve
cpuset, then reports leftover physical cores × measured users/s/core.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _read_softirq() -> dict:
    idle = {}
    try:
        with open("/proc/stat") as handle:
            for line in handle:
                if not line.startswith("cpu") or line.startswith("cpu "):
                    continue
                parts = line.split()
                idx = int(parts[0][3:])
                nums = [int(x) for x in parts[1:]]
                idle[idx] = (sum(nums), nums[3] if len(nums) > 3 else 0)
    except OSError:
        pass
    return idle


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="")
    args = p.parse_args()
    from topology import cpu_model, cpu_slug, physical_first, physical_gpu_index, rebuild_layout

    logical = 0
    if str(args.device).startswith("cuda:") and str(args.device).split(":")[1].isdigit():
        logical = int(str(args.device).split(":")[1])
    layout = rebuild_layout(physical_gpu_index(logical), n_serve=4)
    serve = layout["serve_list"]
    os.sched_setaffinity(0, set(serve))
    os.environ["OMP_NUM_THREADS"] = str(max(len(serve), 1))
    import torch

    from config import ModelConfig
    from bench_interference import Server

    class _Args:
        device = args.device
        batch = 8
        new_tokens = 32
        cands = 512
        kv_len = 2048
        table_rows = 2 << 20
        uva = True
        host_kv_users = 0
        kv_swapin_frac = 0.0
        serve_threads = max(len(serve), 1)

    t0 = time.time()
    server = Server(_Args(), torch)
    before = _read_softirq()
    server.harvest(args.seconds, 200.0, None, "uva")
    after = _read_softirq()
    busy = []
    for cpu in serve:
        if cpu not in before or cpu not in after:
            continue
        dt, di = after[cpu][0] - before[cpu][0], after[cpu][1] - before[cpu][1]
        util = 1.0 - (di / dt) if dt > 0 else 0.0
        busy.append({"cpu": cpu, "util": util})
    used = sum(1 for row in busy if row["util"] > 0.15)
    leftover = []
    for spec in (layout["other_ccd_spec"], layout["disjoint"], layout["remote"]):
        from topology import parse_cpu_list

        leftover.extend(parse_cpu_list(spec.get("cpus", "")))
    leftover = sorted(set(physical_first(leftover)))
    # Prefer a measured profile next to --out, then this node archive, then local.
    per_core = 1.0
    candidates = []
    if args.out:
        candidates.append(os.path.join(os.path.dirname(args.out), "rebuild_profile.json"))
    candidates.append(os.path.join(HERE, "data", f"{socket.gethostname()}_{cpu_slug()}", "rebuild_profile.json"))
    candidates.append(os.path.join(HERE, "rebuild_profile.json"))
    for profile_path in candidates:
        if not os.path.isfile(profile_path):
            continue
        rows = [r for r in json.load(open(profile_path)).get("rows", []) if r.get("dtype") == "fp32" and r.get("length") == 1024]
        if rows:
            best = min(rows, key=lambda r: r["total_ms"] / max(r["threads"], 1))
            per_core = best["users_per_s"] / max(best["threads"], 1)
            break
    payload = {
        "host": socket.gethostname(),
        "cpu_model": cpu_model(),
        "cpu_slug": cpu_slug(),
        "layout": layout,
        "serve_cores": serve,
        "serve_busy": busy,
        "serve_cores_used": used,
        "leftover_physical": leftover,
        "leftover_n": len(leftover),
        "users_per_s_per_core_L1024": per_core,
        "rebuild_users_per_s": per_core * len(leftover),
        "serve_setup_s": time.time() - t0,
    }
    out = args.out or os.path.join(HERE, "data", f"host_idle_{payload['host']}_{payload['cpu_slug']}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({k: payload[k] for k in ("host", "serve_cores_used", "leftover_n", "rebuild_users_per_s")}, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
