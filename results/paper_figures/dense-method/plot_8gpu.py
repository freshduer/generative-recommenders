#!/usr/bin/env python3
"""8-GPU node on 2x EPYC 9684X: CCD-granular split, 3 CCDs per GPU."""

from __future__ import annotations

import json
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from _style import C, FIGS, ROOT, save, style

ARCHIVE = os.path.join(ROOT, "scripts/cpu_dense_update/data/gpu25_epyc7513")

GPUS = 8
SOCKETS = 2
GPUS_PER_SOCKET = GPUS // SOCKETS
CORES_PER_CCD = 8
SERVE_CORES = 4
COPY_CORES = 1

SKUS = (
    ("2× EPYC 7513\n(Milan, 32c)", 4),
    ("2× EPYC 9554\n(Genoa, 64c)", 8),
    ("2× EPYC 9684X\n(Genoa-X, 96c)", 12),
)

SERVE_C = C["blue"]
COPY_C = C["green"]
RESV_C = "#C9CED6"
REB_C = C["gold"]


def measured() -> dict:
    out = {"users8": 15.49, "users16": 21.77, "same_ccd": 0.153, "other_ccd": 0.028}
    path = os.path.join(ARCHIVE, "rebuild_profile.json")
    if os.path.isfile(path):
        for r in json.load(open(path)).get("rows", []):
            if r.get("dtype") == "fp32" and r.get("length") == 1024 and r.get("threads") in (8, 16):
                out[f"users{r['threads']}"] = float(r["users_per_s"])
    path = os.path.join(ARCHIVE, "interference_summary.json")
    if os.path.isfile(path):
        s = json.load(open(path))
        out["same_ccd"] = float(s.get("rb-same-ccd", {}).get("d_e2e_p99", out["same_ccd"]))
        out["other_ccd"] = float(s.get("rb-other-ccd", {}).get("d_e2e_p99", out["other_ccd"]))
    return out


def rebuild_ccds(ccds_per_socket: int, gpus_per_serve_ccd: int) -> int:
    serve_ccds = int(np.ceil(GPUS_PER_SOCKET / gpus_per_serve_ccd))
    return SOCKETS * max(ccds_per_socket - serve_ccds, 0)


def budget(ccds_per_socket: int) -> dict:
    total = SOCKETS * ccds_per_socket * CORES_PER_CCD
    serve = GPUS * SERVE_CORES
    copy = GPUS * COPY_CORES
    serve_ccd_cores = min(GPUS, SOCKETS * ccds_per_socket) * CORES_PER_CCD
    reserved = serve_ccd_cores - serve - copy
    rebuild = rebuild_ccds(ccds_per_socket, 1) * CORES_PER_CCD
    return {"total": total, "serve": serve, "copy": copy, "reserved": reserved, "rebuild": rebuild}


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.05, ls="-", z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=z,
        )
    )


def text(ax, x, y, s, *, size=8.5, color=None, w="normal", ha="center", va="center", z=6):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=color or C["ink"], ha=ha, va=va, zorder=z)


def ccd_tile(ax, x, y, w, h, ccd: int, role: str) -> None:
    ec = SERVE_C if role == "serve" else REB_C
    fc = "#EEF4FA" if role == "serve" else "#FBF4EA"
    rbox(ax, x, y, w, h, fc, ec, lw=0.9, r=0.04, z=3)
    lo = ccd * CORES_PER_CCD
    text(ax, x + 0.07, y + h - 0.15, f"CCD{ccd}", size=7.0, w="bold", ha="left", color=ec)
    text(ax, x + w - 0.07, y + h - 0.15, role, size=6.6, ha="right", color=ec)
    pad = 0.07
    gap = 0.03
    cw = (w - 2 * pad - 7 * gap) / 8
    if role == "serve":
        colors = [SERVE_C] * SERVE_CORES + [COPY_C] * COPY_CORES + [RESV_C] * (8 - SERVE_CORES - COPY_CORES)
    else:
        colors = [REB_C] * 8
    for i, col in enumerate(colors):
        ax.add_patch(
            Rectangle((x + pad + i * (cw + gap), y + 0.08), cw, h * 0.36, facecolor=col, edgecolor="white", lw=0.4, zorder=4)
        )
    sub = f"c{lo}–{lo + 7}" if role == "serve" else f"c{lo}–{lo + 7} · 8t worker"
    text(ax, x + w / 2, y + h * 0.36 + 0.18, sub, size=6.0, color=C["mute"])


def draw_socket(ax, x0, y0, sock: int) -> None:
    w, h = 6.42, 4.05
    rbox(ax, x0, y0, w, h, "#F7F8FA", "#B8C2CC", lw=1.2, r=0.08, z=1)
    text(ax, x0 + 0.16, y0 + h - 0.24, f"Socket {sock}  ·  EPYC 9684X", size=10.5, w="bold", ha="left", color=C["purple"])
    text(
        ax,
        x0 + w - 0.16,
        y0 + h - 0.24,
        "96 cores · 12 CCDs · 96 MB L3 / CCD",
        size=8.2,
        ha="right",
        color=C["mute"],
    )
    gpus = range(sock * GPUS_PER_SOCKET, (sock + 1) * GPUS_PER_SOCKET)
    text(
        ax,
        x0 + 0.16,
        y0 + h - 0.5,
        "users  uid % 8 ∈ {" + ",".join(str(g) for g in gpus) + "}   ·   NPS4: one quadrant per GPU",
        size=7.8,
        ha="left",
        color=C["mute"],
    )
    qw = (w - 0.24) / GPUS_PER_SOCKET
    qy, qh = y0 + 0.12, h - 0.74
    for q, g in enumerate(gpus):
        qx = x0 + 0.12 + q * qw
        rbox(ax, qx + 0.03, qy, qw - 0.06, qh, "white", "#C9D1DA", lw=0.8, r=0.05, ls=(0, (3, 2)), z=2)
        gy = qy + qh - 0.62
        rbox(ax, qx + 0.1, gy, qw - 0.2, 0.52, "#F1ECF7", C["purple"], lw=1.0, r=0.04, z=3)
        text(ax, qx + qw / 2, gy + 0.33, f"GPU{g}", size=9.2, w="bold", color=C["purple"])
        text(ax, qx + qw / 2, gy + 0.13, f"NUMA {sock * 4 + q} · 24 cores", size=6.4, color=C["mute"])
        th, tg = 0.8, 0.09
        for k in range(3):
            ccd = sock * 12 + q * 3 + k
            ty = gy - 0.1 - (k + 1) * th - k * tg
            ccd_tile(ax, qx + 0.1, ty, qw - 0.2, th, ccd, "serve" if k == 0 else "rebuild")


def topology(ax, m: dict) -> None:
    ax.set_xlim(0, 13.1)
    ax.set_ylim(-0.32, 4.2)
    ax.axis("off")
    ax.set_title(
        "(a) 2× EPYC 9684X + 8 GPUs = 192 cores, 24 CCDs → 3 CCDs (24 cores) per GPU: 1 serve CCD + 2 rebuild CCDs",
        loc="left",
        pad=4,
    )
    draw_socket(ax, 0.05, 0.1, 0)
    draw_socket(ax, 6.63, 0.1, 1)
    handles = [
        Patch(facecolor=SERVE_C, label=f"serve threads ({SERVE_CORES}/GPU)"),
        Patch(facecolor=COPY_C, label="copy core (slotted H2D)"),
        Patch(facecolor=RESV_C, label="OS / IRQ / controller (serve L3, no rebuild)"),
        Patch(facecolor=REB_C, label="rebuild worker: 1 CCD = 8 threads = 1 user"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=4, fontsize=8.0, handlelength=1.1)


def budget_panel(ax) -> None:
    rows = [(lab.replace("\n", " "), budget(ccds)) for lab, ccds in SKUS]
    keys = (
        ("serve", SERVE_C, "serve"),
        ("copy", COPY_C, "copy"),
        ("reserved", RESV_C, "serve-CCD rest"),
        ("rebuild", REB_C, "rebuild CCDs"),
    )
    y = np.arange(len(rows))[::-1]
    for yi, (lab, b) in zip(y, rows):
        left = 0
        for key, col, _ in keys:
            v = b[key]
            if v <= 0:
                continue
            ax.barh(yi, v, left=left, color=col, height=0.56, edgecolor="white", lw=0.8)
            if v >= 8:
                tc = "white" if key != "reserved" else C["ink"]
                ax.text(left + v / 2, yi, f"{v}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=tc)
            left += v
        ax.text(b["total"] + 3, yi, f"{b['total']} cores", va="center", fontsize=8.4, color=C["ink"])
        if b["rebuild"] == 0:
            ax.text(b["total"] + 3, yi - 0.3, "no CCD left for rebuild", va="center", fontsize=7.6, color=C["red"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(0, 235)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.set_xlabel("Physical cores in the 8-GPU node (SMT siblings unused)")
    ax.grid(axis="x", color=C["grid"], lw=0.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("(b) Core budget with one serve CCD per GPU", loc="left")
    ax.legend(
        handles=[Patch(facecolor=col, label=lab) for _, col, lab in keys],
        loc="upper right",
        fontsize=7.6,
        ncol=4,
        handlelength=1.0,
        columnspacing=0.9,
        borderaxespad=0.25,
    )


def workers_panel(ax, m: dict) -> None:
    labels = ["Today\n1 GPU, 1×16t"] + [lab for lab, _ in SKUS]
    x = np.arange(1, len(labels))
    rate = m["users8"]
    dedicated = [rebuild_ccds(ccds, 1) for _, ccds in SKUS]
    shared = [rebuild_ccds(ccds, 2) for _, ccds in SKUS]
    bw = 0.36
    ax.bar(0, m["users16"], 0.5, color=C["gray"])
    ax.text(0, m["users16"] + 6, f"{m['users16']:.0f}/s", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axvline(0.5, color=C["grid"], lw=1.0)
    b1 = ax.bar(x - bw / 2 - 0.01, [d * rate for d in dedicated], bw, color=C["green"], label="1 serve CCD / GPU (isolation measured)")
    b2 = ax.bar(
        x + bw / 2 + 0.01,
        [s * rate for s in shared],
        bw,
        color="white",
        edgecolor=C["green"],
        hatch="///",
        lw=1.0,
        label="2 GPUs share a serve CCD (not measured)",
    )
    for bars, ws in ((b1, dedicated), (b2, shared)):
        for bar, wk in zip(bars, ws):
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 6,
                f"{wk} W\n{v:.0f}/s" if wk else "0 W",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=C["ink"] if wk else C["red"],
                linespacing=1.05,
            )
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Node rebuild users / s  (L=1024)")
    ax.set_ylim(0, max(s * rate for s in shared) * 1.28)
    ax.set_title("(c) Rebuild workers per 8-GPU node", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    m = measured()
    fig = plt.figure(figsize=(13.2, 8.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.32, 1.0], hspace=0.16, wspace=0.3, width_ratios=[1.05, 1.0])
    topology(fig.add_subplot(gs[0, :]), m)
    budget_panel(fig.add_subplot(gs[1, 0]))
    workers_panel(fig.add_subplot(gs[1, 1]), m)
    fig.text(
        0.01,
        0.015,
        f"Measured on EPYC 7513: 8t worker on one CCD = {m['users8']:.1f} users/s; 16t across two CCDs = {m['users16']:.1f}/s; "
        f"rebuild on serve CCD +{m['same_ccd']:.2f} ms serve P99, on another CCD +{m['other_ccd']:.2f} ms.\n"
        "Projection assumes the Zen 3 per-CCD rate on Zen 4 (not measured) and linear scaling across independent CCD workers.",
        fontsize=7.8,
        color=C["mute"],
        ha="left",
    )
    save(fig, FIGS, "fig_8gpu_node")


if __name__ == "__main__":
    main()
