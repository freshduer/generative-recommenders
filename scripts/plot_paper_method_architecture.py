#!/usr/bin/env python3
"""Paper method architecture: system overview + per-request controller."""

from __future__ import annotations

import os
from typing import Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "results", "paper_figures", "method")

C = {
    "frozen": "#8A8A8A",
    "frozen_fill": "#F4F4F4",
    "emb": "#C47A2C",
    "emb_fill": "#FBF4EA",
    "kv": "#2C6EAA",
    "kv_fill": "#EEF5F9",
    "ours": "#1F4E79",
    "ours_fill": "#E8EEF4",
    "full": "#B33B3B",
    "full_fill": "#F8EEEE",
    "cheap": "#3E7A4C",
    "cheap_fill": "#EEF5F0",
    "ink": "#222222",
    "mute": "#5A5A5A",
    "line": "#4A4A4A",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "white",
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, name: str) -> str:
    os.makedirs(OUT, exist_ok=True)
    png = os.path.join(OUT, f"{name}.png")
    pdf = os.path.join(OUT, f"{name}.pdf")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return png


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: Sequence[str] = (),
    *,
    edge: str,
    fill: str,
    title_size: float = 11.5,
    body_size: float = 9.0,
    lw: float = 1.4,
) -> Tuple[float, float, float, float]:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            linewidth=lw,
            edgecolor=edge,
            facecolor=fill,
            zorder=2,
        )
    )
    if lines:
        ax.text(
            x + w / 2,
            y + h - 0.26,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=C["ink"],
        )
        ax.text(
            x + w / 2,
            y + (h - 0.46) / 2,
            "\n".join(lines),
            ha="center",
            va="center",
            fontsize=body_size,
            color=C["mute"],
            linespacing=1.38,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=C["ink"],
        )
    return x, y, w, h


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#4A4A4A",
    lw: float = 1.55,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2.0,
            "mutation_scale": 11,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=5,
        annotation_clip=False,
    )


def shaft(ax, xs: Sequence[float], ys: Sequence[float], color: str = "#4A4A4A") -> None:
    ax.plot(
        xs,
        ys,
        color=color,
        lw=2.0,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4,
        clip_on=False,
    )


def hline(ax, x1: float, x2: float, y: float, color: str = "#4A4A4A") -> None:
    shaft(ax, [x1, x2], [y, y], color)


def vline(ax, x: float, y1: float, y2: float, color: str = "#4A4A4A") -> None:
    shaft(ax, [x, x], [y1, y2], color)


def label(ax, x: float, y: float, text: str, color: str | None = None, size: float = 8.8) -> None:
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color or C["mute"])


def panel(ax, x: float, y: float, w: float, h: float, edge: str, fill: str) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            linewidth=1.15,
            edgecolor=edge,
            facecolor=fill,
            zorder=1,
        )
    )


def plot_overview() -> str:
    fig, ax = plt.subplots(figsize=(12.6, 7.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 7.4)
    ax.margins(0)
    ax.set_clip_on(False)
    ax.axis("off")

    box(
        ax,
        0.3,
        6.45,
        12.0,
        0.62,
        r"Frozen dense HSTU  $\theta$   (LayerNorm, UVQK, attention weights never updated)",
        edge=C["frozen"],
        fill=C["frozen_fill"],
        title_size=12,
    )

    box(
        ax,
        0.3,
        4.25,
        3.55,
        1.85,
        "1   Live item table",
        (
            r"stream $e_{\mathrm{now}}[\mathrm{id}]$ only",
            "hot items update often",
            "candidates always read live",
        ),
        edge=C["emb"],
        fill=C["emb_fill"],
    )
    box(
        ax,
        4.45,
        4.25,
        3.7,
        1.85,
        "2   Per-user KV cache",
        (
            "historical slots stay frozen",
            r"new click: append $e_{\mathrm{now}}$",
            r"store $e_{\mathrm{birth}}$ at write time",
        ),
        edge=C["kv"],
        fill=C["kv_fill"],
    )
    box(
        ax,
        8.75,
        4.25,
        3.55,
        1.85,
        "3   Request controller",
        (
            r"Sidecar corrects $u_{\mathrm{stale}}\rightarrow\hat{u}$",
            r"Monitor predicts leftover angle $\hat{\alpha}$",
            r"rebuild only if $\hat{\alpha}\geq\tau$",
        ),
        edge=C["ours"],
        fill=C["ours_fill"],
    )
    arrow(ax, 3.78, 5.18, 4.52, 5.18)
    arrow(ax, 8.08, 5.18, 8.82, 5.18)
    label(ax, 4.15, 5.50, r"$e_{\mathrm{now}}$", C["emb"], 10)
    label(ax, 8.45, 5.50, r"$u_{\mathrm{stale}},\ \Delta$", C["kv"], 10)

    panel(ax, 0.3, 0.28, 5.85, 3.15, C["cheap"], C["cheap_fill"])
    ax.text(
        3.22,
        3.12,
        "Cheap path   (default)",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=C["cheap"],
    )
    box(
        ax,
        0.52,
        1.55,
        2.55,
        1.25,
        "Sidecar",
        (r"attend to $\Delta,\ e_{\mathrm{now}},$ age", r"residual $r$ on the sphere"),
        edge=C["ours"],
        fill="white",
        title_size=11,
        body_size=8.7,
    )
    box(
        ax,
        3.38,
        1.55,
        2.52,
        1.25,
        r"score  $\hat{u}\cdot e_{\mathrm{now}}$",
        ("live candidates", "history KV can stay stale"),
        edge=C["cheap"],
        fill="white",
        title_size=11,
        body_size=8.7,
    )
    arrow(ax, 2.95, 2.18, 3.50, 2.18, C["cheap"])
    ax.text(
        3.22,
        0.78,
        r"$\Delta_t = e_{\mathrm{now}}[\mathrm{id}_t]-e_{\mathrm{birth}}[\mathrm{id}_t]$"
        "\n"
        r"$\hat{u}=\mathrm{normalize}(u_{\mathrm{stale}}+\mathrm{tangent}(r))$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=C["mute"],
    )

    panel(ax, 6.45, 0.28, 5.85, 3.15, C["full"], C["full_fill"])
    ax.text(
        9.38,
        3.12,
        r"Exact path   ($\hat{\alpha}\geq\tau$ and age $\geq 8$)",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=C["full"],
    )
    box(
        ax,
        6.67,
        1.55,
        2.52,
        1.25,
        "Full HSTU",
        ("recompute all layers", r"same frozen $\theta$"),
        edge=C["full"],
        fill="white",
        title_size=11,
        body_size=8.7,
    )
    box(
        ax,
        9.50,
        1.55,
        2.55,
        1.25,
        "Refresh cache",
        (r"KV $\leftarrow$ exact", r"$e_{\mathrm{birth}}\leftarrow e_{\mathrm{now}}$"),
        edge=C["full"],
        fill="white",
        title_size=11,
        body_size=8.7,
    )
    arrow(ax, 9.07, 2.18, 9.62, 2.18, C["full"])
    ax.text(
        9.38,
        0.78,
        r"$u,\ \mathrm{KV}\leftarrow\mathrm{HSTU}(\mathrm{history};\,e_{\mathrm{now}})$"
        "\n"
        "then rank with live candidates",
        ha="center",
        va="center",
        fontsize=9.2,
        color=C["mute"],
    )

    ctrl_x, split_x, bar_y = 10.525, 6.30, 3.78
    cheap_x, exact_x, panel_top = 3.22, 9.38, 3.43
    verts = [
        (ctrl_x, 4.25),
        (ctrl_x, 3.98),
        (split_x, 3.98),
        (split_x, bar_y),
        (cheap_x, bar_y),
        (cheap_x, panel_top),
        (split_x, bar_y),
        (exact_x, bar_y),
        (exact_x, panel_top),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
        Path.LINETO,
        Path.MOVETO,
        Path.LINETO,
        Path.LINETO,
    ]
    ax.add_patch(
        PathPatch(
            Path(verts, codes),
            facecolor="none",
            edgecolor=C["line"],
            lw=2.0,
            capstyle="round",
            joinstyle="round",
            zorder=5,
            clip_on=False,
        )
    )
    arrow(ax, cheap_x, bar_y + 0.10, cheap_x, panel_top, C["cheap"])
    arrow(ax, exact_x, bar_y + 0.10, exact_x, panel_top, C["full"])
    label(ax, cheap_x - 0.42, 3.60, "No", C["cheap"], 9.5)
    label(ax, exact_x + 0.46, 3.60, "Yes", C["full"], 9.5)
    return save(fig, "method_arch_overview")


def plot_request() -> str:
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    specs = [
        (0.35, "Request", "history + candidates", C["frozen"], C["frozen_fill"]),
        (3.35, "Append", r"new click with $e_{\mathrm{now}}$", C["emb"], C["emb_fill"]),
        (6.35, "Sidecar", r"$r$ from $\Delta$, token, age", C["ours"], C["ours_fill"]),
        (9.35, "Monitor", r"predict leftover $\hat{\alpha}$", C["kv"], C["kv_fill"]),
    ]
    for x, title, body, edge, fill in specs:
        box(ax, x, 4.85, 2.85, 1.10, title, (body,), edge=edge, fill=fill)
    for x in (3.20, 6.20, 9.20):
        arrow(ax, x, 5.40, x + 0.15, 5.40)

    box(
        ax,
        3.85,
        3.05,
        4.90,
        1.10,
        r"Rebuild?   $\hat{\alpha}\geq\tau$  and  age $\geq 8$",
        (r"operating point  $\tau=2^{\circ}$",),
        edge=C["ink"],
        fill="white",
        title_size=12,
    )
    vline(ax, 10.78, 4.85, 3.60)
    arrow(ax, 10.78, 3.60, 8.75, 3.60)

    box(
        ax,
        0.35,
        0.35,
        5.55,
        2.05,
        r"No  $\rightarrow$  serve $\hat{u}$",
        (
            "keep historical KV",
            r"score $=\hat{u}\cdot e_{\mathrm{now}}[\mathrm{cands}]$",
            r"$\sim 0.19\,\mathrm{ms}$      age $\leftarrow$ age $+1$",
        ),
        edge=C["cheap"],
        fill=C["cheap_fill"],
        title_size=12.5,
    )
    box(
        ax,
        6.70,
        0.35,
        5.55,
        2.05,
        r"Yes  $\rightarrow$  full recompute",
        (
            r"$u,\mathrm{KV}\leftarrow$ vanilla HSTU(history; $e_{\mathrm{now}}$)",
            r"$e_{\mathrm{birth}}\leftarrow e_{\mathrm{now}}$     age $\leftarrow 1$",
            r"$\sim 2.81\,\mathrm{ms}$      then score live candidates",
        ),
        edge=C["full"],
        fill=C["full_fill"],
        title_size=12.5,
    )

    vline(ax, 6.30, 3.05, 2.72)
    hline(ax, 3.12, 9.48, 2.72)
    arrow(ax, 3.12, 2.72, 3.12, 2.40, C["cheap"])
    arrow(ax, 9.48, 2.72, 9.48, 2.40, C["full"])
    label(ax, 3.12, 2.88, "No", C["cheap"], 11)
    label(ax, 9.48, 2.88, "Yes", C["full"], 11)
    return save(fig, "method_arch_request")


def plot_sidecar() -> str:
    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    box(
        ax,
        0.3,
        4.55,
        2.55,
        1.15,
        r"$u_{\mathrm{stale}}$",
        ("user vector from frozen KV",),
        edge=C["kv"],
        fill=C["kv_fill"],
    )
    box(
        ax,
        0.3,
        2.75,
        2.55,
        1.15,
        r"mean $|\Delta|$",
        ("how much history moved",),
        edge=C["emb"],
        fill=C["emb_fill"],
    )
    box(
        ax,
        0.3,
        0.55,
        2.55,
        1.55,
        "Each history token",
        (r"$\Delta_t=e_{\mathrm{now}}-e_{\mathrm{birth}}$", r"$e_{\mathrm{now}}[t]$,   age$_t$"),
        edge=C["emb"],
        fill=C["emb_fill"],
    )

    box(ax, 3.55, 4.75, 1.85, 0.78, r"$Q_{\mathrm{user}}$", edge=C["ours"], fill=C["ours_fill"], title_size=12.5)
    box(ax, 3.55, 2.95, 1.85, 0.78, r"$Q_{\mathrm{drift}}$", edge=C["emb"], fill=C["emb_fill"], title_size=12.5)
    box(
        ax,
        3.55,
        0.85,
        1.85,
        0.95,
        r"$K,\ V$",
        (r"$(\Delta,\ e_{\mathrm{now}},\ \mathrm{age})$",),
        edge=C["ink"],
        fill="white",
        title_size=12.5,
    )
    arrow(ax, 2.85, 5.12, 3.55, 5.14)
    arrow(ax, 2.85, 3.32, 3.55, 3.34)
    arrow(ax, 2.85, 1.32, 3.55, 1.32)

    box(
        ax,
        6.15,
        1.35,
        2.70,
        3.95,
        "Multi-head attention",
        (
            r"logits $=QK^{T}/\sqrt{d}$",
            r"minus $\lambda\cdot$ pos-age",
            "softmax over tokens",
            r"pool $V$  $\rightarrow$  residual $r$",
        ),
        edge=C["ours"],
        fill=C["ours_fill"],
        title_size=12,
        body_size=9.4,
    )
    arrow(ax, 5.40, 5.14, 6.15, 4.15)
    arrow(ax, 5.40, 3.34, 6.15, 3.35)
    arrow(ax, 5.40, 1.32, 6.15, 2.35)

    box(
        ax,
        9.55,
        3.55,
        2.75,
        1.55,
        r"Gated residual $r$",
        (r"clip $\|r\|\leq 1.5$", r"project tangent to $u_{\mathrm{stale}}$"),
        edge=C["ours"],
        fill=C["ours_fill"],
    )
    box(
        ax,
        9.55,
        0.85,
        2.75,
        2.05,
        r"Serve  $\hat{u}$",
        (r"$\hat{u}=\mathrm{normalize}(u+r_{\perp})$", "does not rewrite KV"),
        edge=C["cheap"],
        fill=C["cheap_fill"],
        title_size=12.5,
    )
    arrow(ax, 8.85, 3.35, 9.55, 4.32)
    arrow(ax, 10.92, 3.55, 10.92, 2.90)

    ax.text(
        0.3,
        0.18,
        "HSTU is unchanged. The sidecar only moves the user vector used for scoring.",
        ha="left",
        va="center",
        fontsize=9.5,
        color=C["mute"],
    )
    return save(fig, "method_arch_sidecar")


def main() -> None:
    style()
    for path in (plot_overview(), plot_request(), plot_sidecar()):
        print(path)


if __name__ == "__main__":
    main()
