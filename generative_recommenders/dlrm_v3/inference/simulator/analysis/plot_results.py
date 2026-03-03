"""
plot_results.py -- Generate figures for KuaiRand hot_user_pct sweep experiment.

Single-dataset story: hot_user_pct → KV hit rate → optimal EMB ratio → RL wins.

Usage:
    python analysis/plot_results.py          # hot_pct sweep (default)
    python analysis/plot_results.py --mode legacy  # old 3-dataset figures

Figures (hot_pct mode):
  fig1_p99_vs_hot_pct.{pdf,png}         -- Main result: p99 vs hot_user_pct
  fig2_partition_trajectory.{pdf,png}   -- RL ratio over time (hot_pct=10%)
  fig3_learned_ratio.{pdf,png}          -- Mean RL ratio vs hot_pct (money fig)
  fig4_hit_rates.{pdf,png}              -- KV + EMB hit rates per hot_pct
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIMULATOR_DIR = pathlib.Path(__file__).parent.parent
if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_DIR))

METRICS_DIR = SIMULATOR_DIR / "data" / "metrics"
FIGURES_DIR = pathlib.Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Sweep configuration
# ---------------------------------------------------------------------------
HOT_PCTS    = [0.05, 0.10, 0.20, 0.30]
PCT_LABELS  = ["5%", "10%", "20%", "30%"]
DATASET     = "kuairand"
MODES       = ["cpu_emb", "split55", "split55_gr", "rl_partitioner"]


def pct_to_scenario(pct: float) -> str:
    return f"flash_event_hot{int(round(pct * 100)):02d}"


# ---------------------------------------------------------------------------
# Colour / style
# ---------------------------------------------------------------------------
B1   = "#4878d0"   # cpu_emb    — blue
B2   = "#ee854a"   # split55    — orange
B25  = "#f5c518"   # split55_gr — yellow  (B2.5)
B3   = "#6acc65"   # RL         — green

LABEL = {
    "cpu_emb":        "B1  cpu_emb    (no GPU EMB, Mooncake)",
    "split55":        "B2  split55    (fixed 55%, Mooncake)",
    "split55_gr":     "B2.5 split55_gr (fixed 55%, GR-aware)",
    "rl_partitioner": "B3  RL         (dynamic ratio, GR-aware)",
}

COLORS = {
    "cpu_emb":        B1,
    "split55":        B2,
    "split55_gr":     B25,
    "rl_partitioner": B3,
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "axes.grid.axis":    "y",
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.labelsize":    10,
    "legend.fontsize":   8,
    "figure.dpi":        200,
})


def load_metrics(scenario: str, mode: str) -> pd.DataFrame | None:
    path = METRICS_DIR / DATASET / scenario / mode / "metrics.csv"
    if not path.exists():
        warnings.warn(f"Missing: {path}")
        return None
    return pd.read_csv(path)


def load_trajectory(scenario: str) -> pd.DataFrame | None:
    path = METRICS_DIR / DATASET / scenario / "rl_partitioner" / "partition_trajectory.csv"
    if not path.exists():
        warnings.warn(f"Missing: {path}")
        return None
    return pd.read_csv(path)


def save_fig(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.pdf + .png")


# ---------------------------------------------------------------------------
# Figure 1 — Main result: p99 latency vs hot_user_pct (bar chart with error bars)
# ---------------------------------------------------------------------------

def fig1_p99_vs_hot_pct():
    """
    3 bars per hot_pct group (B1, B2, B3).
    X-axis: hot_user_pct ∈ {5%, 10%, 20%, 30%}.
    Y-axis: mean p99 latency (ms).
    Error bars: std across 240 windows.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(
        "p99 Latency vs hot_user_pct  —  KuaiRand flash_event\n"
        "Key finding: B3 RL stays near-optimal across all hot_user_pct;\n"
        "B2's fixed split is only optimal near 15%",
        fontsize=10, y=1.01,
    )

    x     = np.arange(len(HOT_PCTS))
    width = 0.18
    colors  = [B1, B2, B25, B3]
    hatches = [None, None, None, "///"]

    for i, (mode, color, hatch) in enumerate(zip(MODES, colors, hatches)):
        means, stds = [], []
        for pct in HOT_PCTS:
            df = load_metrics(pct_to_scenario(pct), mode)
            if df is None:
                means.append(np.nan); stds.append(0.0)
            else:
                means.append(df["p99_latency_ms"].mean())
                stds.append(df["p99_latency_ms"].std())
        offset = (i - 1.5) * width
        ax.bar(
            x + offset, means, width,
            label=LABEL[mode], color=color, yerr=stds, capsize=4,
            hatch=hatch, edgecolor="white",
        )

    # Improvement annotations: B2.5→B3 above each B3 bar.
    for j, pct in enumerate(HOT_PCTS):
        df_b25 = load_metrics(pct_to_scenario(pct), "split55_gr")
        df_b3  = load_metrics(pct_to_scenario(pct), "rl_partitioner")
        if df_b25 is not None and df_b3 is not None:
            b25 = df_b25["p99_latency_ms"].mean()
            b3  = df_b3["p99_latency_ms"].mean()
            pct_imp = (b25 - b3) / max(b25, 1) * 100
            bar_top = b3 + df_b3["p99_latency_ms"].std()
            ax.text(
                x[j] + 1.5 * width, bar_top + 0.1,
                f"−{pct_imp:.0f}%\npart",
                ha="center", va="bottom", fontsize=7,
                color="darkgreen", fontweight="bold",
            )

    # "B2 optimal zone" annotation.
    ax.annotate(
        "B2 near-optimal\nzone (≈15%)",
        xy=(0.5, ax.get_ylim()[1] * 0.55),
        xytext=(0.5, ax.get_ylim()[1] * 0.82),
        arrowprops=dict(arrowstyle="->", color="gray"),
        ha="center", fontsize=8, color="gray",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(PCT_LABELS)
    ax.set_xlabel("hot_user_pct")
    ax.set_ylabel("mean p99 latency (ms)")
    ax.legend(loc="upper right")
    ax.set_ylim(bottom=0)

    # Summary table
    print("\n  [fig1] p99 summary (ms):")
    print(f"  {'hot_pct':>8}  {'B1':>6}  {'B2':>6}  {'B2.5':>6}  {'B3':>6}  "
          f"{'B2→B2.5':>8}  {'B2.5→B3':>8}  {'B2→B3':>7}")
    for pct, label in zip(HOT_PCTS, PCT_LABELS):
        scen  = pct_to_scenario(pct)
        df_b1  = load_metrics(scen, "cpu_emb")
        df_b2  = load_metrics(scen, "split55")
        df_b25 = load_metrics(scen, "split55_gr")
        df_b3  = load_metrics(scen, "rl_partitioner")
        b1  = df_b1["p99_latency_ms"].mean()  if df_b1  is not None else float("nan")
        b2  = df_b2["p99_latency_ms"].mean()  if df_b2  is not None else float("nan")
        b25 = df_b25["p99_latency_ms"].mean() if df_b25 is not None else float("nan")
        b3  = df_b3["p99_latency_ms"].mean()  if df_b3  is not None else float("nan")
        sched = f"{(b2-b25)/b2*100:+.1f}%"  if not (np.isnan(b2)  or np.isnan(b25)) else " N/A"
        part  = f"{(b25-b3)/b25*100:+.1f}%" if not (np.isnan(b25) or np.isnan(b3))  else " N/A"
        comb  = f"{(b2-b3)/b2*100:+.1f}%"  if not (np.isnan(b2)  or np.isnan(b3))  else " N/A"
        print(
            f"  {label:>8}  {b1:>6.2f}  {b2:>6.2f}  {b25:>6.2f}  {b3:>6.2f}"
            f"  {sched:>8}  {part:>8}  {comb:>7}"
        )

    fig.tight_layout()
    save_fig(fig, "fig1_p99_vs_hot_pct")


# ---------------------------------------------------------------------------
# Figure 2 — Partition trajectory (hot_pct=10%, flash_event)
# ---------------------------------------------------------------------------

def fig2_partition_trajectory():
    """
    Top: emb_ratio over 240 windows (B2 fixed line vs B3 dynamic).
    Bottom: rho_req(t) from window_summary.
    """
    pct      = 0.10
    scenario = pct_to_scenario(pct)
    traj     = load_trajectory(scenario)

    if traj is None:
        print("  [fig2] No trajectory data; skipping.")
        return

    # Load window_summary for rho_req.
    summary_path = (
        SIMULATOR_DIR / "data" / "traces" / DATASET / scenario / "window_summary.parquet"
    )
    summary = pd.read_parquet(summary_path) if summary_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    fig.suptitle(
        f"RL Partition Ratio Trajectory — KuaiRand flash_event_hot{int(pct*100):02d}",
        fontsize=11,
    )

    windows = traj["window_id"].values

    ax1.plot(windows, traj["emb_ratio"].values, color=B3, lw=1.6, label="B3 RL (dynamic)")
    ax1.axhline(0.55, color=B2, lw=1.4, ls="--", label="B2 split55 (fixed 0.55)")
    ax1.axvspan(105, 135, color="lightyellow", alpha=0.8, zorder=0, label="Flash burst zone")
    ax1.set_ylabel("emb_ratio")
    ax1.set_ylim(0.15, 0.90)
    ax1.legend(fontsize=8)
    ax1.set_title("EMB Cache Partition Ratio over Time")

    if summary is not None and "rho_req" in summary.columns:
        ax2.fill_between(
            np.arange(len(summary)),
            summary["rho_req"].values,
            alpha=0.35, color="darkorange",
        )
        ax2.plot(
            np.arange(len(summary)),
            summary["rho_req"].values,
            color="darkorange", lw=1.4, label=r"$\rho_{req}$(t)",
        )
    ax2.axvspan(105, 135, color="lightyellow", alpha=0.8, zorder=0)
    ax2.set_ylabel(r"$\rho_{req}(t)$  (hot user fraction)")
    ax2.set_xlabel("window index  (0 → 120 min)")
    ax2.set_title("Hot User Request Fraction")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig2_partition_trajectory")


# ---------------------------------------------------------------------------
# Figure 3 — Learned optimal EMB ratio vs hot_user_pct (the "money figure")
# ---------------------------------------------------------------------------

def fig3_learned_ratio():
    """
    X: hot_user_pct {5,10,20,30}%.
    Y: mean emb_ratio chosen by RL over 240 windows.
    Single line + markers + B2 horizontal dashed line.
    This demonstrates the monotonically decreasing relationship:
      more hot users → KV matters more → RL allocates less to EMB.
    """
    rl_means  = []
    rl_stds   = []
    b2_line   = 0.55

    for pct in HOT_PCTS:
        traj = load_trajectory(pct_to_scenario(pct))
        if traj is not None and "emb_ratio" in traj.columns:
            rl_means.append(traj["emb_ratio"].mean())
            rl_stds.append(traj["emb_ratio"].std())
        else:
            rl_means.append(np.nan)
            rl_stds.append(0.0)

    x_pct = np.array([p * 100 for p in HOT_PCTS])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.suptitle(
        "Learned Optimal EMB Ratio vs hot_user_pct\n"
        "More hot users → KV matters more → RL allocates less to EMB",
        fontsize=10, y=1.01,
    )

    ax.errorbar(
        x_pct, rl_means, yerr=rl_stds,
        color=B3, marker="o", ms=8, lw=2, capsize=5,
        label="B3 RL mean emb_ratio (±std)",
    )
    ax.axhline(b2_line, color=B2, lw=1.8, ls="--", label="B2 fixed ratio = 0.55")

    # Shade the "RL advantage" region.
    ax.fill_between(
        x_pct,
        np.array(rl_means) - np.array(rl_stds),
        np.array(rl_means) + np.array(rl_stds),
        color=B3, alpha=0.2,
    )

    # Annotate each point with the ratio value.
    for xp, ym in zip(x_pct, rl_means):
        if not np.isnan(ym):
            ax.annotate(
                f"{ym:.2f}",
                xy=(xp, ym), xytext=(xp + 0.5, ym + 0.025),
                fontsize=8.5, color=B3, fontweight="bold",
            )

    ax.set_xlabel("hot_user_pct (%)")
    ax.set_ylabel("mean emb_ratio over 240 windows")
    ax.set_xlim(3, 32)
    ax.set_ylim(0.20, 0.85)
    ax.set_xticks([5, 10, 20, 30])
    ax.set_xticklabels(PCT_LABELS)
    ax.legend()

    # Print table.
    print("\n  [fig3] learned ratio summary:")
    print(f"  {'hot_pct':>8}  {'RL ratio':>9}  {'B2 ratio':>9}  {'diff':>8}")
    for pct, label, ym, ys in zip(HOT_PCTS, PCT_LABELS, rl_means, rl_stds):
        if not np.isnan(ym):
            print(f"  {label:>8}  {ym:>8.3f}±{ys:.3f}  {b2_line:>9.3f}  {ym-b2_line:>+7.3f}")

    fig.tight_layout()
    save_fig(fig, "fig3_learned_ratio")


# ---------------------------------------------------------------------------
# Figure 4 — KV and EMB hit rates vs hot_user_pct (4-subplot grid)
# ---------------------------------------------------------------------------

def fig4_hit_rates():
    """
    4 subplots (one per hot_pct), each showing a 30-s window timeline.
    Each subplot: kv_hit and emb_hit for B2 and B3, over 240 windows.
    Shows: B3 achieves better hit rates by adapting the partition.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.suptitle(
        "KV and EMB Hit Rates over Time — KuaiRand flash_event\n"
        "B3 (RL) adapts ratio to maximise the more-valuable cache per hot_pct",
        fontsize=10, y=1.01,
    )
    axes = axes.flatten()
    windows = np.arange(240)

    for ax, pct, label in zip(axes, HOT_PCTS, PCT_LABELS):
        scen  = pct_to_scenario(pct)
        df_b2 = load_metrics(scen, "split55")
        df_b3 = load_metrics(scen, "rl_partitioner")

        if df_b2 is not None:
            ax.plot(windows, df_b2["kv_hit_rate"].values,
                    color=B2, lw=1.2, ls="--", alpha=0.8, label="B2 kv_hit")
            ax.plot(windows, df_b2["emb_hit_rate"].values,
                    color=B2, lw=1.2, ls=":",  alpha=0.8, label="B2 emb_hit")
        if df_b3 is not None:
            ax.plot(windows, df_b3["kv_hit_rate"].values,
                    color=B3, lw=1.4, ls="--", label="B3 kv_hit")
            ax.plot(windows, df_b3["emb_hit_rate"].values,
                    color=B3, lw=1.4, ls=":",  label="B3 emb_hit")

        ax.axvspan(105, 135, alpha=0.12, color="gray", zorder=0)
        ax.set_title(f"hot_user_pct = {label}", fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("hit rate")
        ax.legend(ncol=2, fontsize=7, loc="upper left")

        # Show mean RL ratio.
        traj = load_trajectory(scen)
        if traj is not None:
            mean_r = traj["emb_ratio"].mean()
            ax.text(
                0.98, 0.97,
                f"RL ratio={mean_r:.2f} vs B2=0.55",
                ha="right", va="top", transform=ax.transAxes,
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8),
            )

    for ax in axes[2:]:
        ax.set_xlabel("window index (0→120 min)")

    fig.tight_layout()
    save_fig(fig, "fig4_hit_rates")


# ---------------------------------------------------------------------------
# Legacy figures — 3-dataset × 3-scenario, 4 baselines (B1/B2/B2.5/B3)
# ---------------------------------------------------------------------------

_LEG_DATASETS  = ["kuairand", "amazon", "ml20m"]
_LEG_SCENARIOS = ["daytime", "nighttime", "flash_event"]
_LEG_MODES     = ["cpu_emb", "split55", "split55_gr", "rl_partitioner"]


def _load_leg(dataset: str, scenario: str, mode: str) -> pd.DataFrame | None:
    path = METRICS_DIR / dataset / scenario / mode / "metrics.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _load_leg_traj(dataset: str, scenario: str) -> pd.DataFrame | None:
    path = METRICS_DIR / dataset / scenario / "rl_partitioner" / "partition_trajectory.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def _leg_mean_p99(dataset: str, scenario: str, mode: str) -> float:
    df = _load_leg(dataset, scenario, mode)
    if df is None:
        return float("nan")
    return float(df["p99_latency_ms"].mean())


def _leg_std_p99(dataset: str, scenario: str, mode: str) -> float:
    df = _load_leg(dataset, scenario, mode)
    if df is None:
        return 0.0
    return float(df["p99_latency_ms"].std())


# ── Fig 1: p99 latency timeline (kuairand / flash_event, all 4 baselines) ──

def leg_fig1_latency_timeline():
    """
    p99 latency over 240 windows for kuairand/flash_event.
    Shows all 4 baselines on the same axes so the burst-region improvement
    of B2.5 and B3 over B2 is visually clear.
    """
    ds       = "kuairand"
    scenario = "flash_event"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.suptitle(
        f"p99 Latency Timeline — {ds} / {scenario}  (4 baselines)",
        fontsize=11,
    )

    windows = np.arange(240)
    plotted = False
    for mode in _LEG_MODES:
        df = _load_leg(ds, scenario, mode)
        if df is None:
            warnings.warn(f"Missing: {ds}/{scenario}/{mode}")
            continue
        ax.plot(
            windows, df["p99_latency_ms"].values,
            color=COLORS[mode], lw=1.6,
            label=LABEL[mode],
            ls="--" if mode == "split55_gr" else "-",
        )
        plotted = True

    if not plotted:
        print("  [leg fig1] No data found; skipping.")
        plt.close(fig)
        return

    ax.axvspan(105, 135, color="lightyellow", alpha=0.85, zorder=0, label="Flash burst zone")
    ax.set_xlabel("window index  (0 → 120 min)")
    ax.set_ylabel("p99 latency (ms)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(bottom=0)

    # Annotate peak burst window
    ax.axvline(120, color="gray", lw=0.8, ls=":")
    ax.text(121, ax.get_ylim()[1] * 0.97, "burst peak\n(w=120)", fontsize=7.5, color="gray", va="top")

    fig.tight_layout()
    save_fig(fig, "fig1_latency_timeline")


# ── Fig 2: partition trajectory + B2.5 flat line ──

def leg_fig2_partition_trajectory():
    """
    Top:    emb_ratio — B3 RL dynamic curve, B2 flat, B2.5 flat (yellow).
    Bottom: rho_req(t) from window_summary.

    B2 vs B2.5: same ratio=0.55, different scheduling — shows scheduling lift.
    B2.5 vs B3: same GR-aware scheduling, static vs dynamic — shows RL lift.
    """
    ds       = "kuairand"
    scenario = "flash_event"
    traj     = _load_leg_traj(ds, scenario)

    summary_path = (
        SIMULATOR_DIR / "data" / "traces" / ds / scenario / "window_summary.parquet"
    )
    summary = pd.read_parquet(summary_path) if summary_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    fig.suptitle(
        f"RL Partition Trajectory — {ds} / {scenario}\n"
        "B2.5 (yellow) = same ratio as B2 but GR-aware scheduling",
        fontsize=10,
    )

    # Top panel: emb_ratio
    if traj is not None and "emb_ratio" in traj.columns:
        ax1.plot(
            traj["window_id"].values, traj["emb_ratio"].values,
            color=B3, lw=1.8, label=LABEL["rl_partitioner"],
        )
    ax1.axhline(0.55, color=B2,  lw=1.4, ls="--",  label=LABEL["split55"])
    ax1.axhline(0.55, color=B25, lw=1.4, ls="-.",   label=LABEL["split55_gr"])
    ax1.axvspan(105, 135, color="lightyellow", alpha=0.85, zorder=0, label="Flash burst zone")
    ax1.set_ylabel("emb_ratio")
    ax1.set_ylim(0.15, 0.90)
    ax1.legend(fontsize=7.5, ncol=2)
    ax1.set_title("EMB Cache Partition Ratio  (B2 = B2.5 = 0.55 fixed;  B3 = RL dynamic)")

    # Bottom panel: rho_req
    if summary is not None and "rho_req" in summary.columns:
        rho = summary["rho_req"].values
        ax2.fill_between(np.arange(len(rho)), rho, alpha=0.30, color="darkorange")
        ax2.plot(np.arange(len(rho)), rho, color="darkorange", lw=1.4,
                 label=r"$\rho_{req}$(t)")
    ax2.axvspan(105, 135, color="lightyellow", alpha=0.85, zorder=0)
    ax2.set_ylabel(r"$\rho_{req}(t)$  (hot user fraction)")
    ax2.set_xlabel("window index  (0 → 120 min)")
    ax2.set_title("Hot User Request Fraction")
    ax2.legend(fontsize=8)

    # Bracket annotations on top panel
    for w_center, label, ypos in [(120, "burst peak", 0.78)]:
        ax1.annotate(
            label,
            xy=(w_center, ypos), xytext=(w_center + 18, ypos + 0.04),
            arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
            fontsize=7.5, color="gray",
        )

    fig.tight_layout()
    save_fig(fig, "fig2_partition_trajectory")


# ── Fig 3: summary bar chart — 4 baselines, all datasets × scenarios ──

def leg_fig3_summary_bars():
    """
    Grouped bar chart: 4 bars (B1/B2/B2.5/B3) per group.
    Groups: 3 datasets × 3 scenarios = 9 groups.
    Annotation arrows between B2→B2.5 (scheduling) and B2.5→B3 (partition).
    """
    groups   = [(d, s) for d in _LEG_DATASETS for s in _LEG_SCENARIOS]
    n_groups = len(groups)
    n_modes  = len(_LEG_MODES)

    x     = np.arange(n_groups)
    width = 0.18
    offsets = np.linspace(-(n_modes - 1) / 2, (n_modes - 1) / 2, n_modes) * width

    fig, ax = plt.subplots(figsize=(15, 5.5))
    fig.suptitle(
        "Mean p99 Latency — 3 Datasets × 3 Scenarios  (4 baselines)\n"
        "B2 → B2.5: scheduling gain  |  B2.5 → B3: dynamic partition gain",
        fontsize=10, y=1.02,
    )

    bar_tops: dict[str, list[float]] = {m: [] for m in _LEG_MODES}

    for i, mode in enumerate(_LEG_MODES):
        means, stds = [], []
        for ds, sc in groups:
            means.append(_leg_mean_p99(ds, sc, mode))
            stds.append(_leg_std_p99(ds, sc, mode))
        bars = ax.bar(
            x + offsets[i], means, width,
            label=LABEL[mode],
            color=COLORS[mode],
            yerr=stds, capsize=3,
            edgecolor="white", linewidth=0.5,
        )
        for j, (m, s) in enumerate(zip(means, stds)):
            bar_tops[mode].append(m + s if not np.isnan(m) else 0.0)

    # Annotation arrows: B2 → B2.5 (scheduling) and B2.5 → B3 (partition)
    arrow_props = dict(arrowstyle="-|>", color="gray", lw=0.9,
                       mutation_scale=8)
    for j in range(n_groups):
        b2  = _leg_mean_p99(*groups[j], "split55")
        b25 = _leg_mean_p99(*groups[j], "split55_gr")
        b3  = _leg_mean_p99(*groups[j], "rl_partitioner")

        if np.isnan(b2) or np.isnan(b25):
            continue

        # Arrow from top of B2 bar to top of B2.5 bar (scheduling gain)
        x_b2  = x[j] + offsets[_LEG_MODES.index("split55")]
        x_b25 = x[j] + offsets[_LEG_MODES.index("split55_gr")]
        y_top = max(bar_tops["split55"][j], bar_tops["split55_gr"][j]) + 0.15

        ax.annotate(
            "", xy=(x_b25, b25 + 0.05), xytext=(x_b2, b2 + 0.05),
            arrowprops={**arrow_props, "color": B25},
        )
        sched_pct = (b2 - b25) / max(b2, 1e-6) * 100
        if abs(sched_pct) > 0.5:
            ax.text(
                (x_b2 + x_b25) / 2, y_top,
                f"−{sched_pct:.0f}%\nsched",
                ha="center", va="bottom", fontsize=6,
                color=B25, fontweight="bold",
            )

        if not np.isnan(b3):
            x_b3 = x[j] + offsets[_LEG_MODES.index("rl_partitioner")]
            ax.annotate(
                "", xy=(x_b3, b3 + 0.05), xytext=(x_b25, b25 + 0.05),
                arrowprops={**arrow_props, "color": B3},
            )
            part_pct = (b25 - b3) / max(b25, 1e-6) * 100
            if abs(part_pct) > 0.5:
                y_top2 = max(bar_tops["split55_gr"][j], bar_tops["rl_partitioner"][j]) + 0.15
                ax.text(
                    (x_b25 + x_b3) / 2, y_top2,
                    f"−{part_pct:.0f}%\npart",
                    ha="center", va="bottom", fontsize=6,
                    color=B3, fontweight="bold",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{d[:3]}\n{s[:5]}" for d, s in groups], fontsize=7.5
    )
    ax.set_ylabel("mean p99 latency (ms)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    # Vertical separators between dataset groups
    for sep in [2.5, 5.5]:
        ax.axvline(sep, color="lightgray", lw=1.0, ls="--", zorder=0)

    # Dataset labels above separator lines
    for xi, label in zip([1, 4, 7], _LEG_DATASETS):
        ax.text(xi, ax.get_ylim()[1] * 0.99, label.upper(),
                ha="center", va="top", fontsize=8, color="gray",
                fontweight="bold")

    # Print summary table
    print("\n  [fig3] p99 summary (ms):")
    print(f"  {'dataset':>10} {'scenario':>14}  {'B1':>6} {'B2':>6} {'B2.5':>6} {'B3':>6}  {'B2→B3':>8}")
    for ds, sc in groups:
        b1  = _leg_mean_p99(ds, sc, "cpu_emb")
        b2  = _leg_mean_p99(ds, sc, "split55")
        b25 = _leg_mean_p99(ds, sc, "split55_gr")
        b3  = _leg_mean_p99(ds, sc, "rl_partitioner")
        b2b3 = f"{(b2 - b3)/b2*100:+.1f}%" if not (np.isnan(b2) or np.isnan(b3)) else "  N/A"
        print(
            f"  {ds:>10} {sc:>14}"
            f"  {b1:>6.2f} {b2:>6.2f} {b25:>6.2f} {b3:>6.2f}  {b2b3:>8}"
        )

    fig.tight_layout()
    save_fig(fig, "fig3_summary_bars")


def legacy_main():
    """Generate 3-dataset × 3-scenario figures with 4 baselines."""
    print("Generating legacy 3-dataset figures (4 baselines: B1/B2/B2.5/B3)...")
    leg_fig1_latency_timeline()
    leg_fig2_partition_trajectory()
    leg_fig3_summary_bars()
    print(f"\nAll legacy figures saved to {FIGURES_DIR}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", default="hot_pct",
        choices=["hot_pct", "single_dataset", "legacy"],
        help="hot_pct/single_dataset: KuaiRand sweep figures; legacy: 3-dataset figures",
    )
    args = parser.parse_args()

    if args.mode == "legacy":
        legacy_main()
        return

    print("Generating hot_pct sweep figures (B1/B2/B2.5/B3)...")
    fig1_p99_vs_hot_pct()
    fig2_partition_trajectory()
    fig3_learned_ratio()
    fig4_hit_rates()
    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
