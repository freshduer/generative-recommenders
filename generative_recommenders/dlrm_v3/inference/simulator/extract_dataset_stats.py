#!/usr/bin/env python3
"""
extract_dataset_stats.py — Extract dataset statistics into per-dataset YAML files
and generate English visualization plots.

Reads from:
  - data/dataset_stats.json          (produced by scan_fast.py, contains kuairand + ml20m)
  - data/amazon_stats_fixed.json     (amazon stats)
  - analysis/kuairand_calibration.json  (optional, detailed item-level calibration)

Outputs per dataset:
  - config/{dataset}_dataset_stats.yaml
  - analysis/figures/dataset_stats_{dataset}.png / .pdf

Usage:
    python extract_dataset_stats.py --dataset all
    python extract_dataset_stats.py --dataset kuairand --fig-dir analysis/figures/
    python extract_dataset_stats.py --dataset ml20m --no-plot
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SIMULATOR_DIR = pathlib.Path(__file__).parent
DATA_DIR      = SIMULATOR_DIR / "data"
CONFIG_DIR    = SIMULATOR_DIR / "config"
FIGURES_DIR   = SIMULATOR_DIR / "analysis" / "figures" / "dataset_stats"

DATASET_DISPLAY_NAMES: dict[str, str] = {
    "kuairand": "KuaiRand-27K",
    "ml20m":    "MovieLens-20M",
    "amazon":   "Amazon Reviews",
}

# ---------------------------------------------------------------------------
# Recommended trace parameters (hot user seq_len: 8k–20k per user request)
# ---------------------------------------------------------------------------
TRACE_RECOMMENDATIONS: dict[str, dict] = {
    "kuairand": {
        "hot_user_pct":           0.10,
        "hot_user_request_share": 0.70,
        "seq_len_hot":  {"dist": "uniform",   "low": 8000, "high": 20000},
        # kuairand overall median=8646 → cold users approx lognormal
        "seq_len_cold": {"dist": "lognormal", "mu": 7.0, "sigma": 0.9,
                         "clip_min": 200, "clip_max": 8000},
        "emb_tables":   8,
        "emb_dim":      512,
        "emb_dtype":    "float16",
    },
    "ml20m": {
        "hot_user_pct":           0.05,
        "hot_user_request_share": 0.50,
        "seq_len_hot":  {"dist": "uniform",   "low": 8000, "high": 20000},
        # ml20m overall median=68, p99=1113
        "seq_len_cold": {"dist": "lognormal", "mu": 4.2, "sigma": 1.0,
                         "clip_min": 20, "clip_max": 2000},
        "emb_tables":   8,
        "emb_dim":      512,
        "emb_dtype":    "float16",
    },
    "amazon": {
        "hot_user_pct":           0.10,
        "hot_user_request_share": 0.70,
        "seq_len_hot":  {"dist": "uniform",   "low": 8000, "high": 20000},
        # amazon overall median=2, p99=26 → extremely sparse cold users
        "seq_len_cold": {"dist": "lognormal", "mu": 0.8, "sigma": 0.7,
                         "clip_min": 1, "clip_max": 50},
        "emb_tables":   8,
        "emb_dim":      512,
        "emb_dtype":    "float16",
    },
}

# ---------------------------------------------------------------------------
# Load statistics from existing JSON files
# ---------------------------------------------------------------------------

def load_all_stats() -> dict[str, dict]:
    """Load and merge stats from dataset_stats.json, amazon_stats_fixed.json,
    and kuairand_calibration.json."""
    stats: dict[str, dict] = {}

    # --- dataset_stats.json (kuairand + ml20m from scan_fast.py) ---
    stats_json = DATA_DIR / "dataset_stats.json"
    if stats_json.exists():
        with open(stats_json) as f:
            raw = json.load(f)
        for ds, s in raw.items():
            stats[ds] = {
                "n_users":         int(s["n_users"]),
                "n_items":         int(s["n_items"]),
                "n_interactions":  int(s["n_interactions"]),
                "seq_len_median":  float(s["median_seq"]),
                "seq_len_p99":     float(s["p99_seq"]),
                "zipf_alpha":      round(float(s["zipf_alpha"]), 4),
                "top10pct_coverage": round(float(s["top10pct"]), 2),
            }
        print(f"  Loaded dataset_stats.json: {list(raw.keys())}")
    else:
        print(f"  WARNING: {stats_json} not found. Run scan_fast.py first.",
              file=sys.stderr)

    # --- amazon_stats_fixed.json ---
    amazon_json = DATA_DIR / "amazon_stats_fixed.json"
    if amazon_json.exists():
        with open(amazon_json) as f:
            a = json.load(f)
        stats["amazon"] = {
            "n_users":         int(a["n_users"]),
            "n_items":         int(a["n_items"]),
            "n_interactions":  int(a["n_interactions"]),
            "seq_len_median":  float(a["median_seq"]),
            "seq_len_p99":     float(a["p99_seq"]),
            "zipf_alpha":      round(float(a["zipf_alpha"]), 4),
            "top10pct_coverage": round(float(a["top10pct"]), 2),
        }
        print("  Loaded amazon_stats_fixed.json")

    # --- kuairand_calibration.json (enrich KuaiRand with item-level detail) ---
    cal_json = SIMULATOR_DIR / "analysis" / "kuairand_calibration.json"
    if cal_json.exists() and "kuairand" in stats:
        with open(cal_json) as f:
            cal = json.load(f)
        stats["kuairand"].update({
            "top1pct_coverage":  cal.get("top1_pct_coverage"),
            "top5pct_coverage":  cal.get("top5_pct_coverage"),
            "top20pct_coverage": cal.get("top20_pct_coverage"),
            "item_freq_p50":     cal.get("item_freq_p50"),
            "item_freq_p90":     cal.get("item_freq_p90"),
            "item_freq_p99":     cal.get("item_freq_p99"),
            "item_freq_max":     cal.get("item_freq_max"),
            # overwrite with more accurate calibration values if available
            "zipf_alpha":        round(float(cal.get("zipf_alpha_fitted",
                                           stats["kuairand"]["zipf_alpha"])), 4),
            "top10pct_coverage": float(cal.get("top10_pct_coverage",
                                        stats["kuairand"]["top10pct_coverage"])),
        })
        print("  Loaded kuairand_calibration.json (enriched kuairand stats)")

    return stats


# ---------------------------------------------------------------------------
# Derived stats
# ---------------------------------------------------------------------------

def estimate_seq_len_p90(median: float, p99: float) -> float:
    """Estimate p90 from median and p99 assuming lognormal distribution."""
    if median <= 0 or p99 <= median:
        return max(median, p99 * 0.5)
    mu    = math.log(max(median, 1.0))
    sigma = (math.log(max(p99, median + 1.0)) - mu) / 2.326
    return math.exp(mu + 1.282 * sigma)


# ---------------------------------------------------------------------------
# Write YAML
# ---------------------------------------------------------------------------

def _yaml_str(val: object) -> str:
    """Format a Python value as a simple YAML scalar."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return f"{val:.4f}" if abs(val) < 1e6 else f"{val:.2e}"
    return str(val)


def write_dataset_yaml(ds: str, stats: dict, out_dir: pathlib.Path) -> pathlib.Path:
    """Write per-dataset YAML with actual stats + recommended trace params."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ds}_dataset_stats.yaml"

    display = DATASET_DISPLAY_NAMES.get(ds, ds)
    p90_est = estimate_seq_len_p90(stats["seq_len_median"], stats["seq_len_p99"])
    rec     = TRACE_RECOMMENDATIONS.get(ds, {})
    sh      = rec.get("seq_len_hot",  {})
    sc      = rec.get("seq_len_cold", {})

    lines: list[str] = [
        f"# Dataset: {display}",
        f"# Generated by extract_dataset_stats.py",
        f"",
        f"dataset: {ds}",
        f"",
        f"# ── Observed dataset statistics ─────────────────────────",
        f"n_users:        {stats['n_users']}",
        f"n_items:        {stats['n_items']}",
        f"n_interactions: {stats['n_interactions']}",
        f"",
        f"# User interaction count (= seq_len proxy)",
        f"seq_len_median:   {stats['seq_len_median']:.1f}",
        f"seq_len_p90_est:  {p90_est:.1f}   # estimated via lognormal fit",
        f"seq_len_p99:      {stats['seq_len_p99']:.1f}",
        f"",
        f"# Item access Zipf power-law",
        f"zipf_alpha:        {stats['zipf_alpha']:.4f}",
        f"top10pct_coverage: {stats['top10pct_coverage']:.2f}  "
        f"# top-10% items → {stats['top10pct_coverage']:.2f}% of accesses",
    ]

    # Optional granular coverage (kuairand only)
    for key, label in [
        ("top1pct_coverage",  "top-1%"),
        ("top5pct_coverage",  "top-5%"),
        ("top20pct_coverage", "top-20%"),
    ]:
        if stats.get(key) is not None:
            lines.append(f"{key}: {stats[key]:.2f}   # {label} coverage")

    # Item frequency percentiles (kuairand only)
    if stats.get("item_freq_p50") is not None:
        lines += [
            f"",
            f"# Item access frequency percentiles (from calibration)",
            f"item_freq_p50: {stats['item_freq_p50']}",
            f"item_freq_p90: {stats.get('item_freq_p90', 'N/A')}",
            f"item_freq_p99: {stats.get('item_freq_p99', 'N/A')}",
            f"item_freq_max: {stats.get('item_freq_max', 'N/A')}",
        ]

    # Recommended trace generation parameters
    lines += [
        f"",
        f"# ── Recommended trace generation parameters ─────────────",
        f"# (hot user seq_len targets 8k–20k as specified)",
        f"trace_params:",
        f"  hot_user_pct:            {rec.get('hot_user_pct', 0.10)}",
        f"  hot_user_request_share:  {rec.get('hot_user_request_share', 0.70)}",
        f"  emb_tables:              {rec.get('emb_tables', 8)}",
        f"  emb_dim:                 {rec.get('emb_dim', 512)}",
        f"  emb_dtype:               {rec.get('emb_dtype', 'float16')}",
    ]

    if sh:
        lines += [
            f"  seq_len_hot:",
            f"    dist:  {sh.get('dist', 'uniform')}",
            f"    low:   {sh.get('low', 8000)}",
            f"    high:  {sh.get('high', 20000)}",
        ]
    if sc:
        lines += [
            f"  seq_len_cold:",
            f"    dist:     {sc.get('dist', 'lognormal')}",
            f"    mu:       {sc.get('mu', 6.5)}",
            f"    sigma:    {sc.get('sigma', 0.9)}",
            f"    clip_min: {sc.get('clip_min', 100)}",
            f"    clip_max: {sc.get('clip_max', 5000)}",
        ]

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"  Written: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_dataset_stats(ds: str, stats: dict, out_dir: pathlib.Path) -> None:
    """Generate a 2-panel English figure: Zipf CDF (left) + seq-length PDF (right)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("  matplotlib not available, skipping plots", file=sys.stderr)
        return

    display  = DATASET_DISPLAY_NAMES.get(ds, ds)
    n_items  = stats["n_items"]
    alpha    = stats["zipf_alpha"]
    top10    = stats["top10pct_coverage"]
    median   = stats["seq_len_median"]
    p99      = stats["seq_len_p99"]
    p90_est  = estimate_seq_len_p90(median, p99)
    rec      = TRACE_RECOMMENDATIONS.get(ds, {})

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: Zipf CDF ──────────────────────────────────────────────────────
    ax = axes[0]

    n_plot = min(n_items, 500_000)
    ranks  = np.arange(1, n_plot + 1, dtype=np.float64)
    w      = 1.0 / np.power(ranks, alpha)
    w     /= w.sum()
    cum_item_pct   = ranks / n_plot * 100.0
    cum_access_pct = np.cumsum(w) * 100.0

    ax.plot(cum_item_pct, cum_access_pct, color="#2563eb", linewidth=2.0,
            label=f"Theoretical Zipf (α = {alpha:.3f})")

    # Annotate top-10%
    ax.axvline(x=10,   color="#6b7280", linestyle=":", linewidth=1.2)
    ax.axhline(y=top10, color="#6b7280", linestyle=":", linewidth=1.2)
    ax.scatter([10], [top10], color="#f59e0b", s=80, zorder=5,
               label=f"Top 10% items → {top10:.1f}% accesses")

    # Optional extra coverage levels (kuairand)
    for pct_key, pct_val, color in [
        ("top1pct_coverage",  1,  "#dc2626"),
        ("top5pct_coverage",  5,  "#16a34a"),
        ("top20pct_coverage", 20, "#7c3aed"),
    ]:
        if stats.get(pct_key) is not None:
            cov = stats[pct_key]
            ax.scatter([pct_val], [cov], color=color, s=50, zorder=5,
                       label=f"Top {pct_val}% → {cov:.1f}%", marker="^")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Item percentile (ranked by access frequency, %)", fontsize=11)
    ax.set_ylabel("Cumulative access share (%)", fontsize=11)
    ax.set_title(f"{display} — Item Popularity CDF", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Stats box
    info = (
        f"n_items: {n_items:,}\n"
        f"n_users: {stats['n_users']:,}\n"
        f"n_interactions: {stats['n_interactions']:,}\n"
        f"Zipf α: {alpha:.4f}"
    )
    ax.text(0.97, 0.03, info, transform=ax.transAxes, fontsize=8,
            va="bottom", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    # ── Right: Seq-length distribution ──────────────────────────────────────
    ax2 = axes[1]

    # Fit lognormal from median + p99
    if median > 0 and p99 > median:
        mu    = math.log(max(median, 1.0))
        sigma = (math.log(max(p99, median + 1.0)) - mu) / 2.326
    else:
        mu, sigma = math.log(max(median, 1.0)), 0.5

    x_lo  = math.exp(max(0.0, mu - 3.0 * sigma))
    x_hi  = math.exp(mu + 2.5 * sigma)
    x_vals = np.exp(np.linspace(math.log(max(x_lo, 0.1)), math.log(x_hi), 600))
    pdf    = (np.exp(-0.5 * ((np.log(x_vals) - mu) / sigma) ** 2)
              / (x_vals * sigma * math.sqrt(2.0 * math.pi)))

    ax2.fill_between(x_vals, pdf, alpha=0.20, color="#2563eb")
    ax2.plot(x_vals, pdf, color="#2563eb", linewidth=2.0,
             label=f"LogNormal fit  (median={median:.0f})")

    # Percentile markers
    ax2.axvline(x=median,  color="#16a34a", linewidth=1.5, linestyle="--",
                label=f"Median = {median:.0f}")
    ax2.axvline(x=p90_est, color="#f59e0b", linewidth=1.5, linestyle="--",
                label=f"Est. P90 = {p90_est:.0f}")
    ax2.axvline(x=p99,     color="#dc2626", linewidth=1.5, linestyle="--",
                label=f"P99 = {p99:.0f}")

    # Hot user range shading
    sh = rec.get("seq_len_hot", {})
    if sh:
        lo, hi = sh.get("low", 8000), sh.get("high", 20000)
        ax2.axvspan(lo, hi, alpha=0.12, color="#7c3aed",
                    label=f"Hot-user range [{lo:,}–{hi:,}]")

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.1f}"
    ))
    ax2.set_xlabel("Sequence length (log scale)", fontsize=11)
    ax2.set_ylabel("Probability density", fontsize=11)
    ax2.set_title(f"{display} — Sequence-Length Distribution", fontsize=12,
                  fontweight="bold")
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(True, alpha=0.3, which="both")

    # Suptitle
    fig.suptitle(f"{display} Dataset Statistics Summary", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"dataset_stats_{ds}.png"
    pdf_path = out_dir / f"dataset_stats_{ds}.pdf"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {png_path}")
    print(f"  Plot saved: {pdf_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract dataset statistics → per-dataset YAML + English plots"
    )
    ap.add_argument(
        "--dataset", choices=["kuairand", "ml20m", "amazon", "all"], default="all",
        help="Dataset(s) to process (default: all)",
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=CONFIG_DIR,
        help=f"Directory for YAML output (default: {CONFIG_DIR})",
    )
    ap.add_argument(
        "--fig-dir", type=pathlib.Path, default=FIGURES_DIR,
        help=f"Directory for figure output (default: {FIGURES_DIR})",
    )
    ap.add_argument(
        "--no-plot", action="store_true", help="Skip figure generation",
    )
    args = ap.parse_args()

    print("\nLoading dataset statistics...")
    all_stats = load_all_stats()

    if not all_stats:
        print("ERROR: No statistics found. Run scan_fast.py first.", file=sys.stderr)
        sys.exit(1)

    datasets = (
        list(DATASET_DISPLAY_NAMES.keys()) if args.dataset == "all"
        else [args.dataset]
    )

    for ds in datasets:
        if ds not in all_stats:
            print(f"\nWARNING: No stats for '{ds}' — skipping.", file=sys.stderr)
            continue

        s = all_stats[ds]
        display = DATASET_DISPLAY_NAMES.get(ds, ds)
        print(f"\n── {display} ──────────────────────────────────")
        print(f"  Users: {s['n_users']:,}   Items: {s['n_items']:,}   "
              f"Interactions: {s['n_interactions']:,}")
        print(f"  Seq-len: median={s['seq_len_median']:.0f}   "
              f"p90≈{estimate_seq_len_p90(s['seq_len_median'], s['seq_len_p99']):.0f}   "
              f"p99={s['seq_len_p99']:.0f}")
        print(f"  Zipf α={s['zipf_alpha']:.4f}   "
              f"top-10% coverage={s['top10pct_coverage']:.2f}%")

        write_dataset_yaml(ds, s, args.out_dir)

        if not args.no_plot:
            plot_dataset_stats(ds, s, args.fig_dir)

    print(f"\nDone.")
    print(f"  YAML  → {args.out_dir}")
    print(f"  Plots → {args.fig_dir}")


if __name__ == "__main__":
    main()
