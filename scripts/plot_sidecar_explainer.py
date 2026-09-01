#!/usr/bin/env python3
"""Teaching figures for RecencyDeltaAttentionV2 (sidecar)."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, FancyArrow
import numpy as np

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
    fig.savefig(png, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return png


def _box(ax, x, y, w, h, fc, ec, lw=1.2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
            zorder=2,
        )
    )


def plot_tokens() -> str:
    """History strip: birth / now / delta / pos-age."""
    fig, ax = plt.subplots(figsize=(12.4, 6.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    n = 6
    xs = np.linspace(1.55, 11.15, n)
    w, h = 1.15, 0.72
    pos_age = (n - 1 - np.arange(n)) / (n - 1)

    ax.text(0.28, 6.28, "Each history slot  (sidecar never touches HSTU K/V)", fontsize=13, fontweight="bold", color=C["ink"])
    ax.text(
        0.28,
        5.92,
        r"latest click is $t=L-1$; pos-age $= (L-1-t)/(L-1)$  $\rightarrow$  0 = newest,  1 = oldest",
        fontsize=10,
        color=C["mute"],
    )

    row_titles = [
        (5.26, r"$e_{\mathrm{birth}}[t]$  (frozen at KV write)"),
        (4.26, r"$e_{\mathrm{now}}[t]$   (live item table)"),
        (3.26, r"$\Delta_t = e_{\mathrm{now}}-e_{\mathrm{birth}}$"),
        (2.05, "pos-age  (0 = newest)"),
    ]
    for y, title in row_titles:
        ax.text(0.22, y, title, fontsize=10, color=C["mute"], va="center")

    for i, x in enumerate(xs):
        cx = x - w / 2
        # birth
        _box(ax, cx, 4.90, w, h, C["frozen_fill"], C["frozen"])
        ax.text(x, 5.26, r"$e^{b}$", ha="center", va="center", fontsize=11, color=C["frozen"])
        # now
        _box(ax, cx, 3.90, w, h, C["emb_fill"], C["emb"])
        ax.text(x, 4.26, r"$e^{n}$", ha="center", va="center", fontsize=11, color=C["emb"])
        # delta arrow
        ax.annotate(
            "",
            xy=(x, 3.90),
            xytext=(x, 4.90),
            arrowprops={"arrowstyle": "-|>", "color": C["kv"], "lw": 1.4, "mutation_scale": 9},
            zorder=3,
        )
        _box(ax, cx, 2.90, w, h, C["kv_fill"], C["kv"])
        ax.text(x, 3.26, r"$\Delta$", ha="center", va="center", fontsize=12, color=C["kv"], fontweight="bold")
        # pos-age bar
        bh = 0.16 + 0.95 * float(pos_age[i])
        ax.add_patch(
            FancyBboxPatch(
                (cx + 0.22, 1.45),
                0.70,
                bh,
                boxstyle="round,pad=0.01,rounding_size=0.04",
                linewidth=1.1,
                edgecolor=C["ours"],
                facecolor=C["ours_fill"],
                zorder=2,
            )
        )
        ax.text(x, 1.32, f"{pos_age[i]:.1f}", ha="center", va="top", fontsize=10, color=C["ours"])
        tag = "oldest" if i == 0 else ("newest" if i == n - 1 else f"t={i}")
        ax.text(x, 5.78, tag, ha="center", va="center", fontsize=9.5, color=C["ink"] if i in (0, n - 1) else C["mute"])

    ax.text(0.28, 0.78, "Goes into K:   [ Δ ,  e_now ,  pos-age ,  log-hours ,  valid ,  log(1+||Δ||) ]", fontsize=10.5, color=C["ink"])
    ax.text(0.28, 0.38, "Goes into V:   [ Δ ,  e_now ]     — age is score-only, not content", fontsize=10.5, color=C["mute"])
    return save(fig, "sidecar_explainer_tokens")


def plot_attention() -> str:
    """Two queries + recency penalty on logits."""
    fig = plt.figure(figsize=(12.4, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    n = 6
    labels = ["t=0\noldest", "t=1", "t=2", "t=3", "t=4", "t=5\nnewest"]
    pos_age = (n - 1 - np.arange(n)) / (n - 1)
    lam = 0.95
    # schematic content logits (not a real forward)
    q_user = np.array([0.15, 0.35, 0.05, 0.90, 0.40, 0.55])
    q_drift = np.array([0.70, 0.55, 0.20, 0.45, 0.30, 0.25])
    penalty = lam * pos_age

    ax0.axis("off")
    ax0.set_xlim(0, 12.4)
    ax0.set_ylim(0, 3.35)
    ax0.text(0.1, 3.12, "Two queries attend over the same L tokens", fontsize=13, fontweight="bold", color=C["ink"])

    def node(x, y, w, h, title, body, ec, fc):
        _box(ax0, x, y, w, h, fc, ec, lw=1.35)
        ax0.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=11, fontweight="bold", color=C["ink"])
        ax0.text(x + w / 2, y + 0.32, body, ha="center", va="center", fontsize=9.2, color=C["mute"])

    node(0.15, 1.55, 2.55, 1.35, r"$Q_{\mathrm{user}}$", r"$W_q^{u}\,u_{\mathrm{stale}}$", C["ours"], C["ours_fill"])
    node(0.15, 0.05, 2.55, 1.35, r"$Q_{\mathrm{drift}}$", r"$W_q^{d}\,\mathrm{mean}|\Delta|$", C["emb"], C["emb_fill"])
    node(3.15, 0.55, 2.70, 1.85, "K / V per token", r"$K\leftarrow[\Delta,e,\mathrm{age}]$" + "\n" + r"$V\leftarrow[\Delta,e]$", C["ink"], "white")
    node(6.25, 0.55, 2.85, 1.85, "logits", r"$QK^{\top}/\sqrt{d_h}$" + "\n" + r"$-\ \lambda\cdot$ pos-age", C["ours"], C["ours_fill"])
    node(9.50, 0.55, 2.70, 1.85, "pool", "softmax over t" + "\n" + r"then $A V$  $\to r$", C["cheap"], C["cheap_fill"])
    for y in (2.22, 0.72):
        ax0.annotate("", xy=(3.15, y), xytext=(2.70, y), arrowprops={"arrowstyle": "-|>", "color": C["line"], "lw": 1.6, "mutation_scale": 10})
    ax0.annotate("", xy=(6.25, 1.48), xytext=(5.85, 1.48), arrowprops={"arrowstyle": "-|>", "color": C["line"], "lw": 1.6, "mutation_scale": 10})
    ax0.annotate("", xy=(9.50, 1.48), xytext=(9.10, 1.48), arrowprops={"arrowstyle": "-|>", "color": C["line"], "lw": 1.6, "mutation_scale": 10})

    x = np.arange(n)
    wbar = 0.36
    ax1.bar(x - wbar / 2, q_user, wbar, color=C["ours"], label=r"$Q_{\mathrm{user}}$ content")
    ax1.bar(x + wbar / 2, q_drift, wbar, color=C["emb"], label=r"$Q_{\mathrm{drift}}$ content")
    ax1.plot(x, penalty, "o--", color=C["full"], lw=1.6, ms=6, label=r"$\lambda\cdot$ pos-age  (subtracted)")
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("logit units (schematic)")
    ax1.set_title(r"Before softmax: content vs recency penalty", fontsize=11)
    ax1.legend(frameon=False, fontsize=8.6, loc="upper left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylim(0, 1.15)

    def sm(z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    a_user = sm(q_user - penalty)
    a_drift = sm(q_drift - penalty)
    ax2.plot(x, a_user, "o-", color=C["ours"], lw=2.0, label=r"attn  $Q_{\mathrm{user}}$")
    ax2.plot(x, a_drift, "s-", color=C["emb"], lw=2.0, label=r"attn  $Q_{\mathrm{drift}}$")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("attention mass")
    ax2.set_title(r"After softmax: recency tilt, not a hard window", fontsize=11)
    ax2.legend(frameon=False, fontsize=8.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylim(0, 0.42)
    fig.text(
        0.02,
        0.01,
        r"Toy numbers, $\lambda=0.95$. Real $\lambda=\mathrm{softplus}(\mathrm{raw\_recency\_decay})$. Penalty uses only pos-age, not hours.",
        fontsize=9,
        color=C["mute"],
    )
    return save(fig, "sidecar_explainer_attention")


def plot_sphere() -> str:
    """Tangent residual on the unit sphere."""
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.set_xlim(-0.15, 2.55)
    ax.set_ylim(-0.15, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.0, 1.48, r"Output lives on the sphere: sidecar never rewrites KV", fontsize=13, fontweight="bold", color=C["ink"])

    # left: sphere
    circ = Circle((0.62, 0.68), 0.52, fill=False, lw=1.5, edgecolor=C["line"], zorder=1)
    ax.add_patch(circ)
    # u_stale at ~ 40 deg
    ang_u = np.deg2rad(38)
    ang_hat = np.deg2rad(58)
    ang_o = np.deg2rad(64)
    u = np.array([np.cos(ang_u), np.sin(ang_u)])
    uh = np.array([np.cos(ang_hat), np.sin(ang_hat)])
    o = np.array([np.cos(ang_o), np.sin(ang_o)])
    c = np.array([0.62, 0.68])
    pu, ph, po = c + 0.52 * u, c + 0.52 * uh, c + 0.52 * o
    ax.plot([c[0], pu[0]], [c[1], pu[1]], color=C["kv"], lw=2.0)
    ax.plot([c[0], ph[0]], [c[1], ph[1]], color=C["cheap"], lw=2.2)
    ax.plot([c[0], po[0]], [c[1], po[1]], color=C["full"], lw=1.4, ls="--")
    ax.scatter(*pu, s=36, color=C["kv"], zorder=4)
    ax.scatter(*ph, s=42, color=C["cheap"], zorder=4)
    ax.scatter(*po, s=36, color=C["full"], zorder=4)
    # tangent
    tdir = np.array([-u[1], u[0]])
    t0 = pu
    t1 = pu + 0.34 * tdir
    ax.annotate("", xy=t1, xytext=t0, arrowprops={"arrowstyle": "-|>", "color": C["ours"], "lw": 2.0, "mutation_scale": 11})
    ax.text(0.18, 1.18, r"$u_{\mathrm{stale}}$", color=C["kv"], fontsize=11, fontweight="bold")
    ax.text(0.95, 1.22, r"$r_\perp$", color=C["ours"], fontsize=12, fontweight="bold")
    ax.text(1.05, 1.05, r"$\hat{u}$", color=C["cheap"], fontsize=12, fontweight="bold")
    ax.text(0.72, 1.30, r"$u_{\mathrm{oracle}}$", color=C["full"], fontsize=10)

    # right: equations
    ax.text(1.42, 1.22, "What sidecar actually writes", fontsize=12, fontweight="bold", color=C["ink"])
    lines = [
        r"$r = \mathrm{gate}(u,\ \mathrm{pool}_{Q_{\mathrm{user}}})\ \odot\ \mathrm{MLP}(\mathrm{pool}_{both})$",
        r"clip  $\|r\| \le 1.5$",
        r"$r_\perp = r - (r\cdot u)\,u$",
        r"$\hat{u} = \mathrm{normalize}(u + r_\perp)$",
        r"$\mathrm{score} = \hat{u}\cdot e_{\mathrm{now}}[\mathrm{cands}]$",
    ]
    for i, line in enumerate(lines):
        ax.text(1.42, 1.02 - 0.18 * i, line, fontsize=11, color=C["ink"])
    ax.text(
        1.42,
        0.08,
        "Historical K/V stay stale.\nOnly the scoring vector moves.",
        fontsize=10.5,
        color=C["mute"],
        va="bottom",
    )
    return save(fig, "sidecar_explainer_sphere")


def main() -> None:
    style()
    for path in (plot_tokens(), plot_attention(), plot_sphere()):
        print(path)


if __name__ == "__main__":
    main()
