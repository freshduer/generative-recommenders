#!/usr/bin/env python3
"""Effect figure: one hour after publish, who is on the new model."""

from __future__ import annotations

from matplotlib.patches import FancyBboxPatch, Rectangle

from _style import C, FIGS, save, style


def box(ax, x, y, w, h, fc, ec, lw=1.25, r=0.05, hatch=None):
    if hatch:
        ax.add_patch(Rectangle((x, y), w, h, lw=lw, ec=ec, fc=fc, hatch=hatch, zorder=2))
        return
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.01,rounding_size={r}",
            linewidth=lw,
            edgecolor=ec,
            facecolor=fc,
            zorder=2,
        )
    )


def t(ax, x, y, s, *, size=11, color=None, w="normal", ha="center", va="center"):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=color or C["ink"], ha=ha, va=va, zorder=6)


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    fw, fh = 13.4, 7.35
    fig, ax = plt.subplots(figsize=(fw, fh))
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.grid(False)

    gpu, gpu_fill = C["purple"], "#F1ECF7"
    cpu, cpu_fill = C["gold"], "#FBF4EA"
    ours = C["blue"]
    ok, ok_fill = C["green"], "#EAF5EE"
    blue, blue_fill = C["blue"], "#EEF5F9"
    edge = "#D0D5DD"
    line = "#6B7280"

    t(ax, 0.28, 7.08, "One hour after publish: GPU keeps serving, CPU quietly moves users to the new model", size=14.2, w="bold", ha="left")
    t(ax, 0.28, 6.74, "High-value GPU-resident users first.  A request is never blocked waiting for a rebuild.", size=10, color=C["mute"], ha="left")

    x0, x1 = 2.55, 12.95
    t0, t1 = -15.0, 60.0

    def xx(min_):
        return x0 + (min_ - t0) / (t1 - t0) * (x1 - x0)

    x_pub, x_cov, x_end = xx(0.0), xx(24.0), xx(60.0)

    lanes = [
        (5.55, 0.78, "GPU serve", gpu),
        (4.55, 0.78, "CPU rebuild", cpu),
        (3.55, 0.78, "PCIe copy", ours),
        (2.40, 0.92, "Who is served", ok),
    ]
    for y, h, label, ec in lanes:
        t(ax, 0.28, y + h / 2, label, size=10.5, w="bold", color=ec, ha="left")
        ax.add_patch(Rectangle((x0, y), x1 - x0, h, lw=0.8, ec="#E5E7EB", fc="#FCFCFD", zorder=0))

    box(ax, x0, 5.63, x1 - x0, 0.62, gpu_fill, gpu)
    t(ax, (x0 + x1) / 2, 5.94, "Live requests only   ·   no Green prefill on the GPU", size=10, w="bold", color=gpu)

    box(ax, x0, 4.63, x_pub - x0, 0.62, "#F3F4F6", edge)
    t(ax, (x0 + x_pub) / 2, 4.94, "idle", size=9.5, color=C["mute"])
    box(ax, x_pub, 4.63, x_cov - x_pub, 0.62, cpu_fill, cpu)
    t(ax, (x_pub + x_cov) / 2, 4.94, "Queue A: users already on GPU", size=9.6, w="bold", color=cpu)
    box(ax, x_cov, 4.63, x_end - x_cov, 0.62, "#F8EEDC", cpu, lw=1.05)
    t(ax, (x_cov + x_end) / 2, 4.94, "Queue B: users still on host DRAM", size=9.4, color=cpu)

    box(ax, x0, 3.63, x_pub - x0, 0.62, "#F3F4F6", edge)
    t(ax, (x0 + x_pub) / 2, 3.94, "idle", size=9.5, color=C["mute"])
    box(ax, x_pub, 3.63, x_end - x_pub, 0.62, "#E8EEF4", ours, hatch="////")
    t(ax, (x_pub + x_end) / 2, 3.94, "small page copies into new Green slots   (rate-limited)", size=9.6, w="bold", color=ours)

    box(ax, x0, 2.50, x_pub - x0, 0.72, blue_fill, blue)
    t(ax, (x0 + x_pub) / 2, 2.86, "everyone on old model", size=9.8, w="bold", color=blue)
    box(ax, x_pub, 2.50, x_cov - x_pub, 0.72, blue_fill, blue, hatch="///")
    t(ax, (x_pub + x_cov) / 2, 2.96, "hot users flip to new model", size=9.4, w="bold", color=ok)
    t(ax, (x_pub + x_cov) / 2, 2.66, "others stay on old model", size=8.4, color=blue)
    box(ax, x_cov, 2.50, x_end - x_cov, 0.72, ok_fill, ok)
    t(ax, (x_cov + x_end) / 2, 2.86, "most next-hour traffic is Green", size=9.8, w="bold", color=ok)

    y_ax = 2.12
    ax.plot([x0, x1], [y_ax, y_ax], color=line, lw=1.1, zorder=3)
    for m, lab, col, wt in (
        (0, "publish\nnew model", ours, "bold"),
        (24, "hot users\nready", ok, "bold"),
        (60, "+60 min\nretire old model", C["mute"], "normal"),
    ):
        ax.plot([xx(m), xx(m)], [y_ax - 0.05, 6.30], color=col, lw=1.15, ls=(0, (3, 2)), zorder=1)
        ax.plot([xx(m), xx(m)], [y_ax - 0.06, y_ax + 0.06], color=col, lw=1.3, zorder=3)
        t(ax, xx(m), 1.72, lab, size=8.8, color=col, w=wt)

    box(ax, 0.22, 0.18, 12.95, 1.28, "#F7F8FA", edge, lw=1.1)
    t(ax, 6.70, 1.10, "Takeaway", size=10.5, w="bold", color=ours)
    t(
        ax,
        6.70,
        0.58,
        "The GPU never rebuilds in the background.  CPU finishes the people who will come back first.\n"
        "A late request still gets an answer on the old model until its new KV is copied in.",
        size=10.2,
        color=C["ink"],
    )
    save(fig, FIGS, "fig_dense_timeline")


if __name__ == "__main__":
    main()
