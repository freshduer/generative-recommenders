#!/usr/bin/env python3
"""Paper figures for recency-KV prewarm coverage."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))

C_GRID = "#dde3ea"
C_UPDATE = "#6E6E6E"
C_NAIVE = "#B33B3B"
C_LIMIT = "#8A3A3A"
C_IDLE = "#5A5A5A"
C_BUSY = "#C45C26"

DATASET_STYLE = {
    "kuairand27k": ("#2C6EAA", "o", "KuaiRand-27K"),
    "recflow": ("#C45C26", "s", "RecFlow"),
    "taobao": ("#4C8C5C", "D", "Taobao"),
}

TIMELINE_STYLE = (
    ("naive", "#B33B3B", 2.15, "solid", "Naive invalidate"),
    ("swr_10", "#8FA8C4", 1.85, "solid", "SWR 10% recency"),
    ("swr_50", "#2C6EAA", 2.15, "solid", "SWR 50% recency"),
    ("swr_100", "#1B3F66", 2.25, "solid", "SWR 100% recency"),
)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 11,
            "axes.linewidth": 1.05,
            "axes.edgecolor": "black",
            "mathtext.fontset": "stix",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": C_GRID,
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "xtick.bottom": False,
            "ytick.left": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> str:
    png = os.path.join(HERE, f"{stem}.png")
    pdf = os.path.join(HERE, f"{stem}.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    print(png, flush=True)
    return png


def causal_smooth(
    values: np.ndarray,
    time_h: np.ndarray,
    publish_h: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    smoothed = values.copy()
    reset_indices = {int(np.searchsorted(time_h, update_h)) for update_h in publish_h}
    for index in range(1, len(values)):
        if index in reset_indices:
            smoothed[index] = values[index]
        else:
            smoothed[index] = alpha * values[index] + (1.0 - alpha) * smoothed[index - 1]
    return smoothed


def coverage_xy(panel: dict, field: str):
    rows = panel["coverage_rows"]
    x = [100.0 * float(row["coverage"]) for row in rows]
    y = [row[field] for row in rows]
    return np.asarray(x, dtype=np.float64), y


def plot_a(axis, payload: dict) -> None:
    max_s = 0.0
    for key, color, marker, label in (
        (k, *DATASET_STYLE[k][:2], DATASET_STYLE[k][2]) for k in DATASET_STYLE
    ):
        panel = payload["datasets"][key]
        x, y = coverage_xy(panel, "concurrent_s")
        y = np.asarray(y, dtype=np.float64)
        max_s = max(max_s, float(y.max()) if len(y) else 0.0)
        axis.plot(
            x,
            y,
            color=color,
            marker=marker,
            ms=4.0,
            lw=2.0,
            label=label,
            zorder=4,
            markerfacecolor="white",
            markeredgewidth=1.0,
        )
    if max_s > 3600.0:
        axis.axhline(3600.0, color=C_LIMIT, lw=1.2, ls=(0, (3.2, 2.0)), zorder=3)
        axis.text(
            1.0,
            3600.0,
            "60 min publish period",
            color=C_LIMIT,
            fontsize=8.5,
            va="bottom",
            ha="left",
        )
    axis.set_xlabel("Recency user coverage (%)")
    axis.set_ylabel("Prewarm wall-clock (s)")
    axis.set_xlim(-2, 102)
    axis.set_xticks([0, 25, 50, 75, 100])
    ymax = max(max_s * 1.12, 1.0)
    axis.set_ylim(0.0, ymax)
    axis.set_title("A  Concurrent low-pri prewarm time", loc="left", fontsize=11)
    axis.legend(frameon=False, handlelength=1.6, loc="upper left")


def _tcover(row: dict, field: str = "T_cover_99_min"):
    value = row.get(field)
    if value is None:
        return None
    return float(value)


def _coarse_green(
    timeline: dict, publish_min: float, horizon_min: float
) -> tuple[np.ndarray, np.ndarray]:
    request = np.asarray(timeline["request_count"], dtype=np.float64)
    cold = np.asarray(timeline["cold_request_count"], dtype=np.float64)
    stale = np.asarray(
        timeline.get("stale_request_count") or np.zeros_like(request), dtype=np.float64
    )
    fresh = request - cold - stale
    time_min = np.asarray(timeline["time_min"], dtype=np.float64)
    keep = (time_min >= publish_min) & (time_min <= publish_min + horizon_min)
    req = request[keep]
    hit = np.clip(fresh[keep], 0.0, None)
    minutes = time_min[keep] - publish_min
    if req.size == 0:
        return np.asarray([0.0]), np.asarray([0.0])
    denom = np.cumsum(req)
    numer = np.cumsum(hit)
    share = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    return np.concatenate(([0.0], minutes)), np.concatenate(([0.0], 100.0 * share))


def _cumulative_green(
    timeline: dict, publish_min: float, horizon_min: float = 60.0
) -> tuple[np.ndarray, np.ndarray]:
    coarse_t, coarse_y = _coarse_green(timeline, publish_min, horizon_min)
    fine_t = timeline.get("green_t_min")
    fine_y = timeline.get("green_pct")
    if not (fine_t and fine_y):
        return coarse_t, coarse_y
    minutes = np.asarray(fine_t, dtype=np.float64)
    share = np.asarray(fine_y, dtype=np.float64)
    keep = minutes <= horizon_min
    minutes = minutes[keep]
    share = share[keep]
    if minutes.size == 0:
        return coarse_t, coarse_y
    uniq = np.ones(len(minutes), dtype=bool)
    uniq[1:] = np.diff(minutes) > 1e-9
    minutes = minutes[uniq]
    share = share[uniq]
    extra = coarse_t > float(minutes[-1]) + 0.4
    if extra.any():
        minutes = np.concatenate([minutes, coarse_t[extra]])
        share = np.concatenate([share, coarse_y[extra]])
    return minutes, share


def _marker_picks(minutes: np.ndarray) -> list[int]:
    pick = [0]
    for i in range(1, len(minutes)):
        t = float(minutes[i])
        prev = float(minutes[pick[-1]])
        if t <= 3.0:
            gap = 0.25
        elif t <= 15.0:
            gap = 2.0
        else:
            gap = 5.0
        if t + 1e-9 >= prev + gap or i == len(minutes) - 1:
            pick.append(i)
    return pick


B_COVERAGES = (
    (0.1, "swr_10", "0.1", "#2C6EAA", 1.55),
    (0.3, "swr_30", "0.3", "#D4893A", 1.65),
    (0.5, "swr_50", "0.5", "#4C8C5C", 1.80),
    (0.8, "swr_80", "0.8", "#B33B3B", 1.95),
    (1.0, "swr_100", "1.0", "#6E6E6E", 2.15),
)


def plot_b_panel(axis, payload: dict, dataset_key: str, *, ylabel: bool = True) -> list:
    panel = payload["datasets"][dataset_key]
    publish0 = float(panel["series"]["naive"]["timeline"]["publish_times_min"][0])
    handles = []
    for _frac, pol, name, color, lw in B_COVERAGES:
        minutes, green = _cumulative_green(
            panel["series"][pol]["timeline"], publish0, horizon_min=60.0
        )
        axis.plot(
            minutes,
            green,
            color=color,
            lw=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        pick = [0]
        for i in range(1, len(minutes)):
            t = float(minutes[i])
            prev = float(minutes[pick[-1]])
            gap = 2.0 if t <= 10.0 else 10.0
            if t + 1e-9 >= prev + gap or i == len(minutes) - 1:
                pick.append(i)
        handle = axis.plot(
            minutes[pick],
            green[pick],
            color=color,
            marker="o",
            ms=3.4,
            lw=0.0,
            label=name,
            zorder=4,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )[0]
        handles.append(handle)
    axis.set_xlim(0.0, 60.0)
    axis.set_xticks([0, 20, 40, 60])
    axis.set_ylim(0.0, 100.0)
    axis.set_xlabel(DATASET_STYLE[dataset_key][2])
    if ylabel:
        axis.set_ylabel("On new dense (%)", labelpad=3)
    axis.legend(
        frameon=False,
        loc="lower right",
        fontsize=8.5,
        handlelength=1.15,
        handletextpad=0.30,
        labelspacing=0.22,
        borderaxespad=0.2,
    )
    return handles


def plot_b(axis, payload: dict, *, title: bool = True, legend: bool = True) -> list:
    """Single-axis fallback: KuaiRand coverage sweep."""
    return plot_b_panel(axis, payload, "kuairand27k")


def save_fig_b(payload: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), sharey=True)
    for i, key in enumerate(DATASET_STYLE):
        plot_b_panel(axes[i], payload, key, ylabel=(i == 0))
        if i > 0:
            axes[i].set_ylabel("")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.96, bottom=0.22, wspace=0.16)
    fig.text(0.53, 0.02, "Minutes after publish", ha="center", va="bottom", fontsize=12)
    return save(fig, "fig_b_tcover")


LAT_HORIZON_MIN = 60.0
LAT_P_GRID = np.linspace(1.0, 99.5, 180)
LAT_MARKS = (10, 25, 50, 75, 90, 99)
LAT_R_KEYS = ("swr_10", "swr_30", "swr_50", "swr_80")


def _window_latency_atoms(
    timeline: dict, full_ms: float, publish_min: float, horizon_min: float
) -> tuple[np.ndarray, np.ndarray]:
    """Serving-path latency mix over the hour after publish.

    Full prefill costs the same on old or new dense. What changes is the
    mix: naive pays it on the request path; Recency-KV keeps serving on
    KV-append and moves that same prefill to low-pri warmup.
    """
    time_min = np.asarray(timeline["time_min"], dtype=np.float64)
    keep = (time_min >= publish_min) & (time_min < publish_min + horizon_min)
    cold = float(np.asarray(timeline["cold_request_count"], dtype=np.float64)[keep].sum())
    hit_n = np.asarray(timeline["hit_request_count"], dtype=np.float64)[keep]
    hit_lat = np.asarray(timeline["hit_latency_ms"], dtype=np.float64)[keep]
    values: list[float] = []
    weights: list[float] = []
    if cold > 0:
        values.append(float(full_ms))
        weights.append(cold)
    mask = hit_n > 0
    values.extend(hit_lat[mask].tolist())
    weights.extend(hit_n[mask].tolist())
    return np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, p_pct: np.ndarray
) -> np.ndarray:
    if values.size == 0 or float(weights.sum()) <= 0:
        return np.full_like(p_pct, np.nan, dtype=np.float64)
    order = np.argsort(values)
    v = values[order]
    cdf = 100.0 * np.cumsum(weights[order]) / float(weights.sum())
    idx = np.searchsorted(cdf, p_pct, side="left")
    return v[np.clip(idx, 0, len(v) - 1)]


def _policy_quantiles(payload: dict, dataset_key: str, pol: str) -> np.ndarray:
    panel = payload["datasets"][dataset_key]
    full_ms = float(payload["full_prefill_ms"])
    key = "naive" if pol == "invalid" else pol
    publish0 = float(panel["series"]["naive"]["timeline"]["publish_times_min"][0])
    values, weights = _window_latency_atoms(
        panel["series"][key]["timeline"], full_ms, publish0, LAT_HORIZON_MIN
    )
    return _weighted_quantile(values, weights, LAT_P_GRID)


def _mark_quantiles(p_grid: np.ndarray, q: np.ndarray, marks: tuple) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for mark in marks:
        j = int(np.argmin(np.abs(p_grid - mark)))
        x.append(p_grid[j])
        y.append(q[j])
    return np.asarray(x), np.asarray(y)


def plot_cdf_panel(
    axis,
    payload: dict,
    dataset_key: str,
    *,
    title: str | None = None,
) -> list:
    """Traffic-percentile plot: x is the average-over-requests axis."""
    band = np.vstack([_policy_quantiles(payload, dataset_key, pol) for pol in LAT_R_KEYS])
    recency = np.median(band, axis=0)
    invalid = _policy_quantiles(payload, dataset_key, "invalid")
    axis.fill_between(
        LAT_P_GRID,
        band.min(axis=0),
        band.max(axis=0),
        color="#2C6EAA",
        alpha=0.16,
        linewidth=0,
        zorder=2,
    )
    h_rec = axis.plot(
        LAT_P_GRID,
        recency,
        color="#2C6EAA",
        lw=2.05,
        ls="-",
        label="Recency-KV",
        zorder=3,
        solid_capstyle="round",
    )[0]
    mx, my = _mark_quantiles(LAT_P_GRID, recency, LAT_MARKS)
    axis.plot(
        mx,
        my,
        color="#2C6EAA",
        ls="None",
        marker="o",
        ms=5.2,
        markeredgecolor="white",
        markeredgewidth=0.55,
        zorder=4,
    )
    h_inv = axis.plot(
        LAT_P_GRID,
        invalid,
        color="#7A7A7A",
        lw=1.85,
        ls="--",
        label="Dense invalid",
        zorder=3,
        solid_capstyle="round",
    )[0]
    mx, my = _mark_quantiles(LAT_P_GRID, invalid, LAT_MARKS)
    axis.plot(
        mx,
        my,
        color="#7A7A7A",
        ls="None",
        marker="x",
        ms=5.6,
        mew=1.2,
        zorder=4,
    )
    axis.grid(True, axis="both", color=C_GRID, linewidth=0.45)
    axis.tick_params(
        axis="both",
        which="major",
        length=3.0,
        width=0.6,
        bottom=True,
        left=True,
        labelleft=True,
        labelsize=10,
    )
    axis.set_xlim(0.0, 100.0)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_yscale("log")
    axis.set_ylim(0.12, 32.0)
    axis.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20])
    axis.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    axis.minorticks_off()
    axis.set_title("")
    axis.set_xlabel(
        f"Traffic percentile (%)\n{title or DATASET_STYLE[dataset_key][2]}",
        linespacing=1.35,
    )
    axis.set_ylabel("Latency (ms)", labelpad=2)
    return [h_rec, h_inv]


def save_fig_cdf(payload: dict) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.20), sharey=False)
    handles = []
    for i, key in enumerate(DATASET_STYLE):
        handles = plot_cdf_panel(
            axes[i],
            payload,
            key,
            title=f"({chr(ord('a') + i)}) {DATASET_STYLE[key][2]}",
        )
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=11,
        handlelength=2.2,
        handletextpad=0.45,
        columnspacing=1.8,
        bbox_to_anchor=(0.53, 1.02),
    )
    fig.subplots_adjust(left=0.058, right=0.99, top=0.84, bottom=0.24, wspace=0.30)
    return save(fig, "fig_latency_cdf")


def _mark_updates(axis, publish) -> None:
    for update_h in publish:
        axis.axvline(update_h, color=C_UPDATE, lw=1.2, ls=(0, (2.5, 2)), zorder=3)


def _first_publish_h(panel: dict) -> float:
    return float(panel["series"]["naive"]["timeline"]["publish_times_min"][0]) / 60.0


def _zoom_hours(payload: dict, panel: dict) -> tuple[float, float, float]:
    publish_h = _first_publish_h(panel)
    return publish_h - 12.0 / 60.0, publish_h + 45.0 / 60.0, publish_h


def plot_c_latency(axis, payload: dict, dataset_key: str = "kuairand27k") -> None:
    """Hourly publishes: every line stays flat until Update, then declines."""
    panel = payload["datasets"][dataset_key]
    publish = (
        np.asarray(
            panel["series"]["naive"]["timeline"]["publish_times_min"],
            dtype=np.float64,
        )
        / 60.0
    )
    specs = (
        ("naive", C_NAIVE, 2.15, "Naive invalidate"),
        ("swr_0", "#8FA8C4", 1.8, "SWR 0% recency"),
        ("swr_50", "#2C6EAA", 2.1, "SWR 50% recency"),
        ("swr_100", "#1B3F66", 2.25, "SWR 100% recency"),
    )
    for key, color, lw, label in specs:
        timeline = panel["series"][key]["timeline"]
        time_h = np.asarray(timeline["time_min"], dtype=np.float64) / 60.0
        latency = np.asarray(timeline["mean_latency_ms"], dtype=np.float64)
        axis.plot(time_h, latency, color=color, lw=lw, label=label, zorder=5)
    _mark_updates(axis, publish)
    for update_h in publish:
        axis.text(
            update_h,
            1.02,
            "Update",
            transform=axis.get_xaxis_transform(),
            fontsize=8.5,
            color=C_UPDATE,
            ha="center",
            va="bottom",
            clip_on=False,
        )
    axis.set_xlim(0.0, float(payload["window_min"]) / 60.0)
    axis.set_xticks([0, 1, 2, 3])
    axis.set_yscale("log")
    axis.set_ylim(0.08, 20.0)
    axis.set_ylabel("Latency (ms)")
    label = DATASET_STYLE[dataset_key][2]
    axis.set_title(
        f"C  {label}: hourly dense publish",
        loc="left",
        fontsize=11,
    )
    axis.legend(frameon=False, handlelength=1.5, loc="upper right", fontsize=8.5)


def plot_c_stale(axis, payload: dict, dataset_key: str = "kuairand27k") -> None:
    """Leftover old-epoch traffic, reset at every hourly publish."""
    panel = payload["datasets"][dataset_key]
    publish = (
        np.asarray(
            panel["series"]["naive"]["timeline"]["publish_times_min"],
            dtype=np.float64,
        )
        / 60.0
    )
    styles = (
        ("swr_0", "#8FA8C4", 1.7, "0% recency"),
        ("swr_50", "#2C6EAA", 2.05, "50% recency"),
        ("swr_100", "#1B3F66", 2.2, "100% recency"),
    )
    for key, color, lw, label in styles:
        timeline = panel["series"][key]["timeline"]
        time_h = np.asarray(timeline["time_min"], dtype=np.float64) / 60.0
        stale = np.asarray(timeline["stale_request_fraction"], dtype=np.float64)
        axis.plot(time_h, 100.0 * stale, color=color, lw=lw, label=label, zorder=5)
    _mark_updates(axis, publish)
    axis.set_xlim(0.0, float(payload["window_min"]) / 60.0)
    axis.set_xticks([0, 1, 2, 3])
    axis.set_ylim(0.0, 100.0)
    axis.set_xlabel("Time (hours)")
    axis.set_ylabel("Still on old epoch (%)")
    axis.legend(
        frameon=False,
        ncol=3,
        handlelength=1.4,
        loc="upper right",
        fontsize=8.5,
        columnspacing=0.8,
    )


def plot_d(axis, payload: dict) -> None:
    bench = payload.get("prewarm_bench") or {}
    phases = bench.get("phases") or {}
    idle = phases.get("baseline_append") or {}
    busy = phases.get("swr_append_plus_warmup") or {}
    labels = ["P50", "P99"]
    idle_vals = [
        float(idle.get("p50_request_ms") or 0.0),
        float(idle.get("p99_request_ms") or 0.0),
    ]
    busy_vals = [
        float(busy.get("p50_request_ms") or 0.0),
        float(busy.get("p99_request_ms") or 0.0),
    ]
    x = np.arange(len(labels))
    width = 0.36
    axis.bar(
        x - width / 2,
        idle_vals,
        width,
        color=C_IDLE,
        label="Idle append",
        zorder=3,
    )
    axis.bar(
        x + width / 2,
        busy_vals,
        width,
        color=C_BUSY,
        label="Append + low-pri warmup",
        zorder=3,
    )
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_ylabel("Serving request (ms)")
    axis.set_title("D  Priority-stream serving tax", loc="left", fontsize=11)
    axis.legend(frameon=False, handlelength=1.2, loc="upper left", fontsize=8.5)
    fallback = bench.get("concurrent_fallback")
    if fallback:
        axis.text(
            0.5,
            0.92,
            "concurrent fallback: exclusive rate",
            transform=axis.transAxes,
            ha="center",
            fontsize=8,
            color=C_LIMIT,
        )


def print_table(payload: dict) -> None:
    header = (
        f"{'dataset':12s} {'pol':8s} {'cov':6s} {'n_rec':>7s} {'n_pre':>7s} "
        f"{'excl_s':>9s} {'conc_s':>9s} {'traf':>6s} {'peak':>8s} {'T99':>7s}"
    )
    print(header, flush=True)
    for key, panel in payload["datasets"].items():
        n_rec = int(panel["n_recency_first_publish"])
        for row in panel["table"]:
            t99 = row["T_cover_99_min"]
            t99_s = f"{t99:.1f}" if t99 is not None else ">60"
            print(
                f"{key:12s} {row['policy']:8s} {100.0 * row['coverage']:5.1f}% "
                f"{n_rec:7d} {row['n_prewarm']:7d} "
                f"{row['exclusive_s']:9.1f} {row['concurrent_s']:9.1f} "
                f"{row['traffic_weighted_coverage']:6.3f} "
                f"{row['cutover_peak_ms']:8.3f} {t99_s:>7s}",
                flush=True,
            )


def main() -> str:
    style()
    with open(os.path.join(HERE, "data.json")) as handle:
        payload = json.load(handle)

    fig = plt.figure(figsize=(7.2, 9.05))
    grid = GridSpec(
        5,
        3,
        figure=fig,
        height_ratios=[1.00, 1.08, 0.95, 0.85, 0.85],
        hspace=0.42,
        wspace=0.18,
        left=0.10,
        right=0.98,
        top=0.96,
        bottom=0.05,
    )
    plot_a(fig.add_subplot(grid[0, 0]), payload)
    b_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for i, key in enumerate(DATASET_STYLE):
        plot_b_panel(b_axes[i], payload, key, ylabel=(i == 0))
        if i > 0:
            b_axes[i].set_ylabel("")
    plot_c_latency(fig.add_subplot(grid[2, :]), payload, "kuairand27k")
    plot_c_stale(fig.add_subplot(grid[3, :]), payload, "kuairand27k")
    plot_d(fig.add_subplot(grid[4, :]), payload)
    combined = save(fig, "figure")

    fig_a, ax_a = plt.subplots(figsize=(3.5, 2.7))
    plot_a(ax_a, payload)
    fig_a.tight_layout()
    save(fig_a, "fig_a_prewarm_wall")

    save_fig_b(payload)
    save_fig_cdf(payload)

    def save_c(dataset_key: str, stem: str) -> None:
        fig_c, (ax_lat, ax_stale) = plt.subplots(
            2,
            1,
            figsize=(7.0, 4.15),
            sharex=True,
            gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.18},
        )
        plot_c_latency(ax_lat, payload, dataset_key)
        plot_c_stale(ax_stale, payload, dataset_key)
        ax_lat.set_xlabel("")
        fig_c.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.12, hspace=0.22)
        save(fig_c, stem)

    save_c("kuairand27k", "fig_c_timeline")
    if "recflow" in payload["datasets"]:
        save_c("recflow", "fig_c_timeline_recflow")

    fig_d, ax_d = plt.subplots(figsize=(3.5, 2.55))
    plot_d(ax_d, payload)
    fig_d.tight_layout()
    save(fig_d, "fig_d_serving")

    print_table(payload)
    return combined


if __name__ == "__main__":
    main()
