#!/usr/bin/env python3
"""C2: leftover CPU is small, heterogeneous, and shared across GPUs."""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from _style import C, FIGS, ROOT, save, style

sys.path.insert(0, os.path.join(ROOT, "scripts/cpu_dense_update"))
from archive_load import DATA, load_profiles  # noqa: E402


def load_scale() -> dict:
    for path in (
        os.path.join(ROOT, "scripts/cpu_dense_update/data/scale.json"),
        os.path.join(ROOT, "scripts/cpu_dense_update/sim_scale.json"),
    ):
        if os.path.isfile(path):
            return json.load(open(path))
    return {"rows": []}


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6))
    profiles = load_profiles()
    ax = axes[0, 0]
    for pack in profiles:
        slug = pack["slug"]
        color = C["blue"] if "epyc" in slug else (C["orange"] if "xeon" in slug else C["gray"])
        tag = slug + ("" if pack.get("healthy", True) else " throttled")
        for dtype, ls, marker in (("fp32", "-", "o"), ("bf16", "--", "s")):
            rows = [r for r in pack["rows"] if r.get("dtype") == dtype and r.get("length") == 1024]
            if not rows:
                continue
            rows = sorted(rows, key=lambda r: r["threads"])
            ax.plot(
                [r["threads"] for r in rows],
                [r["users_per_s"] for r in rows],
                color=color,
                ls=ls,
                marker=marker,
                lw=1.7,
                label=f"{tag} {dtype}",
            )
    ax.set_xlabel("Rebuild threads")
    ax.set_ylabel("Users / s (L=1024, fp32)")
    ax.set_title("(a) Per-CPU rebuild throughput")
    ax.legend(loc="lower right", fontsize=7.5)

    scale = load_scale()
    ax = axes[0, 1]
    if scale.get("rows"):
        for kind, color in (("epyc7513", C["blue"]), ("xeon6438y", C["orange"])):
            for cores, ls in ((8, "-"), (4, "--")):
                pts = [
                    r
                    for r in scale["rows"]
                    if r.get("cpu_kind") == kind
                    and r.get("cores_per_gpu") == cores
                    and r.get("isolate")
                    and r.get("order", "tier") == "tier"
                    and r.get("sweep", "scale") == "scale"
                ]
                if not pts:
                    continue
                pts = sorted(pts, key=lambda r: r["n_gpus"])
                ax.plot(
                    [r["n_gpus"] for r in pts],
                    [100 * r["green_frac"] for r in pts],
                    color=color,
                    ls=ls,
                    marker="o",
                    lw=1.6,
                    label=f"{kind} {cores}c/GPU",
                )
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("GPUs")
        ax.set_ylabel("Green traffic in 10 min (%)")
        ax.set_title("(b) Simulated coverage (see fig_8gpu_node for leftover packing)")
        ax.legend(fontsize=7.5, loc="lower right")
    else:
        ax.text(0.5, 0.5, "run sim.py --scale", ha="center", transform=ax.transAxes)
        ax.set_title("(b) Scale-out coverage (simulated)")

    ax = axes[1, 0]
    if scale.get("rows"):
        for isolate, color, lab in ((True, C["green"], "isolated"), (False, C["red"], "shared cores")):
            pts = [
                r
                for r in scale["rows"]
                if r.get("cpu_kind") == "epyc7513"
                and r.get("cores_per_gpu") == 8
                and bool(r.get("isolate")) == isolate
                and r.get("order", "tier") == "tier"
                and r.get("sweep", "scale") == "scale"
            ]
            if not pts:
                continue
            by_g = {}
            for r in pts:
                by_g.setdefault(r["n_gpus"], r)
            gs = sorted(by_g)
            ax.plot(gs, [by_g[g]["p99_ms"] for g in gs], color=color, marker="o", lw=1.7, label=lab)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("GPUs (4 / socket at 4 and 8)")
        ax.set_ylabel("Serve P99 (ms)")
        ax.set_title("(c) Host isolation vs 4 GPUs / socket")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "run sim.py --scale", ha="center", transform=ax.transAxes)
        ax.set_title("(c) Host isolation vs 4 GPUs / socket")

    ax = axes[1, 1]
    aimd = None
    if os.path.isdir(DATA):
        for name in sorted(os.listdir(DATA)):
            path = os.path.join(DATA, name, "aimd.json")
            if os.path.isfile(path) and "throttled" not in name and "partial" not in name:
                probe = None
                for fn in os.listdir(os.path.join(DATA, name)):
                    if fn.startswith("probe") and fn.endswith(".json"):
                        probe = json.load(open(os.path.join(DATA, name, fn)))
                        break
                if probe is not None and not probe.get("healthy", True):
                    continue
                aimd = json.load(open(path))
    if aimd and aimd.get("trace"):
        t = [r["t"] for r in aimd["trace"]]
        ax.plot(t, [r["workers"] for r in aimd["trace"]], color=C["blue"], lw=1.7, label="rebuild threads")
        ax2 = ax.twinx()
        ax2.plot(t, [r["window_p99"] for r in aimd["trace"]], color=C["red"], lw=1.4, label="serve window P99")
        ax2.axhline(aimd.get("slo_ms", 4) * 0.8, color=C["mute"], ls="--", lw=1.0)
        ax2.set_ylabel("P99 (ms)")
        ax2.grid(False)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Workers")
        ax.set_title("(d) AIMD backs off when serve P99 rises")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")
    else:
        from controller import AimdController
        from config import ControllerConfig

        ctl = AimdController(ControllerConfig(slo_ms=4.0, window_s=1.0, max_workers=8, min_workers=1))
        ctl.workers = 8
        ts, ws, p99s = [], [], []
        rng = np.random.default_rng(0)
        for step in range(24):
            qps_high = step >= 10
            lat = 1.8 + (2.8 if qps_high else 0.0) + rng.normal(0, 0.15)
            for _ in range(40):
                ctl.observe(lat)
            ctl.step(float(step + 1))
            ts.append(step)
            ws.append(ctl.workers)
            p99s.append(ctl.last.p99_ms)
        ax.plot(ts, ws, color=C["blue"], lw=1.7, label="rebuild threads")
        ax2 = ax.twinx()
        ax2.plot(ts, p99s, color=C["red"], lw=1.4, label="window P99")
        ax2.set_ylabel("P99 (ms)")
        ax2.grid(False)
        ax.set_xlabel("Window")
        ax.set_ylabel("Workers")
        ax.set_title("(d) AIMD (sketch until node run finishes)")
        ax.legend(loc="upper right")

    fig.suptitle("Problem 2: leftover cores, two CPU kinds, 8-GPU sockets", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, FIGS, "fig_c2_budget_scale")


if __name__ == "__main__":
    main()
