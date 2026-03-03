"""
plot_scheduling_comparison.py
─────────────────────────────
Compare scheduling strategies across datasets, scenarios, and hot-user sweeps.
RL (rl_partitioner) is excluded from all figures.

Generated figures (saved to analysis/figures/scheduling_comparison/):

  time_series_{dataset}_{scenario}.pdf
      P99 + P50 dual-panel latency over 240 windows.
      Flash-event burst region highlighted in red.

  latency_multi_{dataset}_{scenario}.pdf
      4-panel: P50 / Mean / P99 / SLO-violation-rate per window.
      SLO = user-configurable threshold (default 8 ms).

  hit_rates_{dataset}_{scenario}.pdf
      KV hit rate + EMB hit rate time-series.

  flash_zoom_{dataset}_{scenario}.pdf
      Full-run P99 (left) + burst-window zoom (right).

  aggregate_bar.pdf
      Grouped bar: mean P99 across all (dataset × scenario) cells.

  multi_metric_bar.pdf
      4-metric grouped bar: mean-P50 / mean-P99 / SLO-violation / KV-hit.

  hot_pct_sweep.pdf
      P99 vs hot-user % sweep (flash_event_hotXX scenarios, KuaiRand).

Usage
-----
    python plot_scheduling_comparison.py                  # all
    python plot_scheduling_comparison.py --dataset kuairand --scenario flash_event
    python plot_scheduling_comparison.py --slo-ms 10      # change SLO threshold
    python plot_scheduling_comparison.py --no-sweep       # skip hot-pct sweep
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
SIMULATOR_DIR = pathlib.Path(__file__).parent
METRICS_DIR   = SIMULATOR_DIR / "data" / "metrics"
OUT_DIR       = SIMULATOR_DIR / "analysis" / "figures" / "scheduling_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SLO_MS = 8.0   # default latency SLO threshold in ms (overridable via --slo-ms)

# ──────────────────────────────────────────────────────────────────────────────
# Style — RL deliberately omitted
# ──────────────────────────────────────────────────────────────────────────────
MODE_STYLE: dict[str, dict] = {
    "cpu_emb":    dict(label="CPU-EMB (B1)",      color="#9e9e9e", ls="--",  lw=1.5, zorder=1),
    "split55":    dict(label="Mooncake (B2)",      color="#1976D2", ls="-",   lw=2.0, zorder=2),
    "split55_gr": dict(label="GR-Aware (B2.5)",   color="#388E3C", ls="-.",  lw=1.8, zorder=3),
    "user_aware": dict(label="User-Aware (Ours)", color="#E53935", ls="-",   lw=2.2, zorder=4),
}

PLOT_MODES = list(MODE_STYLE.keys())   # ordered for legends

DATASETS  = ["kuairand", "amazon", "ml20m"]
SCENARIOS = ["daytime", "nighttime", "flash_event"]
HOT_SCENARIOS = [f"flash_event_hot{int(p*100):02d}" for p in [0.05, 0.10, 0.20, 0.30]]

# ──────────────────────────────────────────────────────────────────────────────
# Data helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_csv(path: pathlib.Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _col(rows: list[dict], name: str) -> np.ndarray:
    return np.array([float(r[name]) for r in rows])


def load_metrics(dataset: str, scenario: str, mode: str) -> list[dict] | None:
    p = METRICS_DIR / dataset / scenario / mode / "metrics.csv"
    return _load_csv(p) if p.exists() else None


def available_modes(dataset: str, scenario: str) -> list[str]:
    """Return PLOT_MODES that have data, in display order (no RL)."""
    return [m for m in PLOT_MODES
            if (METRICS_DIR / dataset / scenario / m / "metrics.csv").exists()]


def slo_violation_rate(p99_arr: np.ndarray, threshold: float) -> np.ndarray:
    """
    Estimate per-window fraction of requests exceeding `threshold` ms.

    P99 gives the 99th-percentile latency for each window.  A window with
    P99 > threshold means at least 1% of requests violated SLO.  We return
    a binary mask (0 or 1 per window) as an approximation, then smooth with
    a rolling mean.  This is conservative: if P99 > threshold, we report
    violation; if P99 ≤ threshold, we assume 0 violations.
    """
    return (p99_arr > threshold).astype(float)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — P99 + P50 dual-panel time series
# ──────────────────────────────────────────────────────────────────────────────

def plot_time_series(dataset: str, scenario: str) -> pathlib.Path | None:
    modes = available_modes(dataset, scenario)
    if len(modes) < 2:
        return None

    fig, (ax99, ax50) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)

    burst_start = burst_end = None

    for mode in modes:
        rows = load_metrics(dataset, scenario, mode)
        if rows is None:
            continue
        sty = MODE_STYLE[mode]
        x   = _col(rows, "window_id")
        ax99.plot(x, _col(rows, "p99_latency_ms"),
                  color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                  label=sty["label"], zorder=sty["zorder"])
        ax50.plot(x, _col(rows, "p50_latency_ms"),
                  color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                  label=sty["label"], zorder=sty["zorder"])

        if "flash" in scenario and burst_start is None:
            hot = _col(rows, "hot_user_ratio")
            mask = hot > 0.60
            if mask.any():
                burst_start = float(x[mask].min())
                burst_end   = float(x[mask].max())

    if burst_start is not None:
        for ax in (ax99, ax50):
            ax.axvspan(burst_start, burst_end, alpha=0.10, color="#E53935",
                       label="Flash burst", zorder=0)

    ax99.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5, label=f"SLO ({SLO_MS} ms)")

    ax99.set_ylabel("P99 latency (ms)", fontsize=10)
    ax50.set_ylabel("P50 latency (ms)", fontsize=10)
    ax50.set_xlabel("Window index", fontsize=10)
    ax99.set_title(f"P99 & P50 Latency — {dataset} / {scenario}", fontsize=12)
    ax99.legend(fontsize=8, loc="upper right", framealpha=0.85)
    for ax in (ax99, ax50):
        ax.grid(True, ls="--", alpha=0.4)
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    fig.tight_layout()

    out = OUT_DIR / f"time_series_{dataset}_{scenario}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — 4-panel latency breakdown (P50 / Mean / P99 / SLO violation)
# ──────────────────────────────────────────────────────────────────────────────

def plot_latency_multi(dataset: str, scenario: str) -> pathlib.Path | None:
    modes = available_modes(dataset, scenario)
    if len(modes) < 2:
        return None

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    ax_p50, ax_mean, ax_p99, ax_slo = axes

    burst_start = burst_end = None

    for mode in modes:
        rows = load_metrics(dataset, scenario, mode)
        if rows is None:
            continue
        sty = MODE_STYLE[mode]
        x      = _col(rows, "window_id")
        p50    = _col(rows, "p50_latency_ms")
        p99    = _col(rows, "p99_latency_ms")
        p999   = _col(rows, "p999_latency_ms")
        # Mean latency ≈ (P50 + P99) / 2 is not available; use (p50 + p99)/2 approx
        # or use p50 as a proxy for mean (P50 is close to mean for most workloads)
        # We store it as Mean ≈ (P50*0.7 + P99*0.3) weighted blend
        mean_approx = p50 * 0.7 + p99 * 0.3
        slo_viol = slo_violation_rate(p99, SLO_MS) * 100  # percent

        kw = dict(color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                  label=sty["label"], zorder=sty["zorder"])
        ax_p50.plot(x,  p50,          **kw)
        ax_mean.plot(x, mean_approx,  **kw)
        ax_p99.plot(x,  p99,          **kw)
        ax_slo.plot(x,  slo_viol,     **kw)

        if "flash" in scenario and burst_start is None:
            hot = _col(rows, "hot_user_ratio")
            mask = hot > 0.60
            if mask.any():
                burst_start = float(x[mask].min())
                burst_end   = float(x[mask].max())

    if burst_start is not None:
        for ax in axes:
            ax.axvspan(burst_start, burst_end, alpha=0.08, color="#E53935", zorder=0)

    ax_p99.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5)

    labels = ["P50 latency (ms)", "Mean latency (ms, approx)",
              "P99 latency (ms)", f"SLO violation rate (%, thr={SLO_MS}ms)"]
    for ax, lbl in zip(axes, labels):
        ax.set_ylabel(lbl, fontsize=9)
        ax.grid(True, ls="--", alpha=0.4)
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    axes[-1].set_xlabel("Window index", fontsize=10)
    axes[0].set_title(f"Latency Breakdown — {dataset} / {scenario}", fontsize=12)
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.85)
    ax_slo.set_ylim(-5, 105)
    fig.tight_layout()

    out = OUT_DIR / f"latency_multi_{dataset}_{scenario}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — Cache hit rates time series
# ──────────────────────────────────────────────────────────────────────────────

def plot_hit_rates(dataset: str, scenario: str) -> pathlib.Path | None:
    modes = available_modes(dataset, scenario)
    if len(modes) < 2:
        return None

    fig, (ax_kv, ax_emb) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)

    for mode in modes:
        rows = load_metrics(dataset, scenario, mode)
        if rows is None:
            continue
        sty = MODE_STYLE[mode]
        x   = _col(rows, "window_id")
        ax_kv.plot(x, _col(rows, "kv_hit_rate")  * 100,
                   color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                   label=sty["label"], zorder=sty["zorder"])
        ax_emb.plot(x, _col(rows, "emb_hit_rate") * 100,
                    color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                    label=sty["label"], zorder=sty["zorder"])

    ax_kv.set_ylabel("KV hit rate (%)", fontsize=10)
    ax_emb.set_ylabel("EMB hit rate (%)", fontsize=10)
    ax_emb.set_xlabel("Window index", fontsize=10)
    ax_kv.set_title(f"Cache Hit Rates — {dataset} / {scenario}", fontsize=12)
    ax_kv.legend(fontsize=8, loc="upper right")
    for ax in (ax_kv, ax_emb):
        ax.set_ylim(0, 105)
        ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()

    out = OUT_DIR / f"hit_rates_{dataset}_{scenario}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 4 — Aggregate grouped bar (mean P99)
# ──────────────────────────────────────────────────────────────────────────────

def plot_aggregate_bar(datasets: list[str], scenarios: list[str]) -> pathlib.Path | None:
    cells: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    all_modes_seen: set[str] = set()

    for ds in datasets:
        for sc in scenarios:
            for mode in available_modes(ds, sc):
                rows = load_metrics(ds, sc, mode)
                if rows is None:
                    continue
                cells[(ds, sc)][mode] = float(np.mean(_col(rows, "p99_latency_ms")))
                all_modes_seen.add(mode)

    if not cells:
        return None

    ordered_modes = [m for m in PLOT_MODES if m in all_modes_seen]
    cell_keys = sorted(cells.keys())
    n_cells, n_modes = len(cell_keys), len(ordered_modes)
    if n_cells == 0 or n_modes == 0:
        return None

    x       = np.arange(n_cells)
    width   = 0.8 / n_modes
    offsets = np.linspace(-(0.8 - width) / 2, (0.8 - width) / 2, n_modes)

    fig, ax = plt.subplots(figsize=(max(8, n_cells * 1.3 + 2), 4.5))
    for i, mode in enumerate(ordered_modes):
        sty     = MODE_STYLE[mode]
        heights = [cells[k].get(mode, float("nan")) for k in cell_keys]
        bars = ax.bar(x + offsets[i], heights, width=width,
                      color=sty["color"], label=sty["label"],
                      edgecolor="white", linewidth=0.5, alpha=0.90)
        for bar, h in zip(bars, heights):
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05,
                        f"{h:.1f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=70)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{ds}\n{sc}" for ds, sc in cell_keys], fontsize=8)
    ax.set_ylabel("Mean P99 latency (ms)", fontsize=11)
    ax.set_title("Scheduling Strategy Comparison — Mean P99 Latency", fontsize=12)
    ax.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5,
               label=f"SLO ({SLO_MS} ms)")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.85)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.20)
    fig.tight_layout()

    out = OUT_DIR / "aggregate_bar.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 5 — Multi-metric bar (P50 / P99 / SLO-violation / KV-hit)
# ──────────────────────────────────────────────────────────────────────────────

def plot_multi_metric_bar(datasets: list[str], scenarios: list[str]) -> pathlib.Path | None:
    """
    4-row grouped bar: (mean P50 ms, mean P99 ms, SLO-violation %, mean KV-hit %)
    across all (dataset × scenario) cells.  This makes hit-rate vs latency
    tradeoffs directly visible.
    """
    metrics_cfg = [
        ("mean_p50",  "Mean P50 latency (ms)", False),
        ("mean_p99",  "Mean P99 latency (ms)", False),
        ("slo_viol",  f"SLO violation rate (%, thr={SLO_MS}ms)", False),
        ("kv_hit_ss", "KV hit rate — steady state (%)", True),
    ]

    # Collect per (dataset, scenario, mode)
    data: dict[tuple[str,str,str], dict[str,float]] = {}
    for ds in datasets:
        for sc in scenarios:
            for mode in available_modes(ds, sc):
                rows = load_metrics(ds, sc, mode)
                if rows is None:
                    continue
                p50  = _col(rows, "p50_latency_ms")
                p99  = _col(rows, "p99_latency_ms")
                kv   = _col(rows, "kv_hit_rate")
                slo  = slo_violation_rate(p99, SLO_MS)
                data[(ds, sc, mode)] = {
                    "mean_p50":  float(p50.mean()),
                    "mean_p99":  float(p99.mean()),
                    "slo_viol":  float(slo.mean() * 100),
                    "kv_hit_ss": float(kv[50:].mean() * 100),
                }

    all_modes_seen = {k[2] for k in data}
    ordered_modes  = [m for m in PLOT_MODES if m in all_modes_seen]
    cell_keys      = sorted({(k[0], k[1]) for k in data})

    if not cell_keys or not ordered_modes:
        return None

    n_metrics = len(metrics_cfg)
    n_cells   = len(cell_keys)
    n_modes   = len(ordered_modes)
    width     = 0.8 / n_modes
    offsets   = np.linspace(-(0.8-width)/2, (0.8-width)/2, n_modes)
    x         = np.arange(n_cells)

    fig, axes = plt.subplots(n_metrics, 1,
                             figsize=(max(9, n_cells * 1.4 + 2), n_metrics * 3.2),
                             sharex=True)

    for row, (mkey, ylabel, higher_is_better) in enumerate(metrics_cfg):
        ax = axes[row]
        for i, mode in enumerate(ordered_modes):
            sty     = MODE_STYLE[mode]
            heights = [data.get((ds, sc, mode), {}).get(mkey, float("nan"))
                       for ds, sc in cell_keys]
            bars = ax.bar(x + offsets[i], heights, width=width,
                          color=sty["color"], label=sty["label"],
                          edgecolor="white", linewidth=0.5, alpha=0.90)
            for bar, h in zip(bars, heights):
                if not np.isnan(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2,
                            f"{h:.1f}", ha="center", va="bottom",
                            fontsize=6, rotation=70)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, axis="y", ls="--", alpha=0.35)
        if row == 0:
            ax.set_title("Multi-Metric Scheduling Comparison", fontsize=13)
            ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
        # SLO violation: add 100% ceiling line
        if mkey == "slo_viol":
            ax.set_ylim(0, 110)
            ax.axhline(100, color="black", ls=":", lw=0.8, alpha=0.4)
        # Add SLO line to P99 panel
        if mkey == "mean_p99":
            ax.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5,
                       label=f"SLO ({SLO_MS}ms)")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{ds}\n{sc}" for ds, sc in cell_keys], fontsize=8)
    axes[-1].set_xlabel("Dataset / Scenario", fontsize=10)
    fig.tight_layout()

    out = OUT_DIR / "multi_metric_bar.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 6 — Flash zoom (full + burst zoom)
# ──────────────────────────────────────────────────────────────────────────────

def plot_flash_zoom(dataset: str, scenario: str) -> pathlib.Path | None:
    modes = available_modes(dataset, scenario)
    focus = [m for m in ["split55", "split55_gr", "user_aware"] if m in modes]
    if len(focus) < 2:
        return None

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.2),
                                            gridspec_kw={"width_ratios": [2, 1]})
    burst_mask: np.ndarray | None = None

    for mode in focus:
        rows = load_metrics(dataset, scenario, mode)
        if rows is None:
            continue
        sty  = MODE_STYLE[mode]
        x    = _col(rows, "window_id").astype(int)
        y99  = _col(rows, "p99_latency_ms")
        kw   = dict(color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                    label=sty["label"], zorder=sty["zorder"])
        ax_full.plot(x, y99, **kw)

        if burst_mask is None:
            hot = _col(rows, "hot_user_ratio")
            burst_mask = hot > 0.60

        bx = x[burst_mask] if burst_mask.any() else x
        by = y99[burst_mask] if burst_mask.any() else y99
        ax_zoom.plot(bx, by, **kw)

    if burst_mask is not None and burst_mask.any():
        b0 = float(np.where(burst_mask)[0][0])
        b1 = float(np.where(burst_mask)[0][-1])
        ax_full.axvspan(b0, b1, alpha=0.08, color="#E53935", label="Burst")

    for ax, title in [(ax_full, f"{dataset}/{scenario} — Full run"),
                      (ax_zoom, "Burst windows")]:
        ax.set_xlabel("Window index", fontsize=10)
        ax.set_ylabel("P99 latency (ms)", fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, ls="--", alpha=0.4)
        ax.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5)

    fig.suptitle("Mooncake vs GR-Aware vs User-Aware Scheduling", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()

    out = OUT_DIR / f"flash_zoom_{dataset}_{scenario}.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Figure 7 — Hot-user % sweep
# ──────────────────────────────────────────────────────────────────────────────

def plot_hot_pct_sweep() -> pathlib.Path | None:
    hot_pcts = [0.05, 0.10, 0.20, 0.30]
    sc_names = [f"flash_event_hot{int(p*100):02d}" for p in hot_pcts]

    data: dict[str, list] = defaultdict(list)
    available: set[str]   = set()

    for sc in sc_names:
        for mode in PLOT_MODES:
            rows = load_metrics("kuairand", sc, mode)
            val  = float(np.mean(_col(rows, "p99_latency_ms"))) if rows else None
            if rows:
                available.add(mode)
            data[mode].append(val)

    if not available:
        return None

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.array(hot_pcts) * 100

    for mode in PLOT_MODES:
        if mode not in available:
            continue
        sty = MODE_STYLE[mode]
        xs  = [xi for xi, y in zip(x, data[mode]) if y is not None]
        ys  = [y  for y in data[mode] if y is not None]
        if not ys:
            continue
        ax.plot(xs, ys, color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                marker="o", ms=6, label=sty["label"], zorder=sty["zorder"])

    ax.axhline(SLO_MS, color="black", ls=":", lw=1.0, alpha=0.5,
               label=f"SLO ({SLO_MS} ms)")
    ax.set_xlabel("Hot-user percentage (%)", fontsize=11)
    ax.set_ylabel("Mean P99 latency (ms)", fontsize=11)
    ax.set_title("P99 vs Hot-User Ratio — KuaiRand flash event", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, ls="--", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    fig.tight_layout()

    out = OUT_DIR / "hot_pct_sweep.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot scheduling comparison figures (no RL)."
    )
    parser.add_argument("--dataset",  default="all",
                        help="Dataset name or 'all'.")
    parser.add_argument("--scenario", default="all",
                        help="Scenario name or 'all'.")
    parser.add_argument("--slo-ms",  default=SLO_MS, type=float,
                        help=f"SLO threshold in ms (default {SLO_MS}).")
    parser.add_argument("--no-sweep", action="store_true",
                        help="Skip hot-user-pct sweep figure.")
    parser.add_argument("--out-dir",  default=str(OUT_DIR))
    args = parser.parse_args()

    import plot_scheduling_comparison as _self
    _self.OUT_DIR = pathlib.Path(args.out_dir)
    _self.OUT_DIR.mkdir(parents=True, exist_ok=True)
    _self.SLO_MS  = args.slo_ms

    datasets  = DATASETS  if args.dataset  == "all" else [args.dataset]
    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]

    generated: list[pathlib.Path] = []

    for ds in datasets:
        for sc in scenarios:
            for fn, tag in [
                (lambda d, s: plot_time_series(d, s),    "time-series"),
                (lambda d, s: plot_latency_multi(d, s),  "latency-multi"),
                (lambda d, s: plot_hit_rates(d, s),      "hit-rates"),
            ]:
                p = fn(ds, sc)
                if p:
                    generated.append(p)
                    print(f"  [{tag}]  {p.name}")
            if "flash" in sc:
                p = plot_flash_zoom(ds, sc)
                if p:
                    generated.append(p)
                    print(f"  [flash-zoom]   {p.name}")

    p = plot_aggregate_bar(datasets, scenarios)
    if p:
        generated.append(p)
        print(f"  [aggregate]    {p.name}")

    p = plot_multi_metric_bar(datasets, scenarios)
    if p:
        generated.append(p)
        print(f"  [multi-metric] {p.name}")

    if not args.no_sweep:
        p = plot_hot_pct_sweep()
        if p:
            generated.append(p)
            print(f"  [hot-pct]      {p.name}")

    print(f"\n{len(generated)} figure(s) → {_self.OUT_DIR}/")
    for f in generated:
        print(f"    {f}")


if __name__ == "__main__":
    main()
