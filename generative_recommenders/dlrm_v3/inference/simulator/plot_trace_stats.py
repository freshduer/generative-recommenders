#!/usr/bin/env python3
"""
plot_trace_stats.py — Visualize generated trace statistics and compare to dataset stats.

Reads:
  - data/traces/{dataset}/{scenario}/window_summary.parquet
  - config/{dataset}_dataset_stats.yaml  (optional, for overlay)

Outputs (analysis/figures/trace_stats_{dataset}_{scenario}.png / .pdf):
  - Panel 1: Request rate over time windows (hot / cold stacked area)
  - Panel 2: Seq-length CDF — hot vs cold, with dataset reference
  - Panel 3: Hot-user ratio per window (time series)
  - Panel 4: Mean EMB bytes per window (hot / cold split)

All labels, titles, and legends are in English.

Usage:
    python plot_trace_stats.py --trace-dir data/traces/kuairand/flash_event
    python plot_trace_stats.py --trace-dir data/traces/kuairand/daytime \\
                                --stats-yaml config/kuairand_dataset_stats.yaml
    python plot_trace_stats.py --all-traces   # process every trace directory
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Optional

import numpy as np
import pandas as pd

SIMULATOR_DIR = pathlib.Path(__file__).parent
TRACES_DIR    = SIMULATOR_DIR / "data" / "traces"
FIGURES_DIR   = SIMULATOR_DIR / "analysis" / "figures" / "trace_stats"
CONFIG_DIR    = SIMULATOR_DIR / "config"


# ---------------------------------------------------------------------------
# Load window summary
# ---------------------------------------------------------------------------

def load_window_summary(trace_dir: pathlib.Path) -> pd.DataFrame:
    """Load window_summary.parquet from a trace directory."""
    summary_path = trace_dir / "window_summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(f"window_summary.parquet not found in {trace_dir}")
    df = pd.read_parquet(summary_path)
    return df.sort_values("window_id").reset_index(drop=True)


def load_window_seq_lens(
    trace_dir: pathlib.Path,
    max_windows: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load seq_len values from individual window parquet files for CDF computation.
    Samples up to max_windows windows for efficiency.

    Returns (hot_seq_lens, cold_seq_lens) as flat arrays.
    """
    files = sorted(trace_dir.glob("window_???.parquet"))
    if not files:
        return np.array([]), np.array([])

    step = max(1, len(files) // max_windows)
    sampled = files[::step]

    hot_seqs:  list[np.ndarray] = []
    cold_seqs: list[np.ndarray] = []

    for f in sampled:
        try:
            df = pd.read_parquet(f, columns=["seq_len", "is_hot"])
            hot  = df.loc[df["is_hot"],  "seq_len"].to_numpy(dtype=np.float64)
            cold = df.loc[~df["is_hot"], "seq_len"].to_numpy(dtype=np.float64)
            if len(hot)  > 0: hot_seqs.append(hot)
            if len(cold) > 0: cold_seqs.append(cold)
        except Exception:
            continue

    return (
        np.concatenate(hot_seqs)  if hot_seqs  else np.array([]),
        np.concatenate(cold_seqs) if cold_seqs else np.array([]),
    )


# ---------------------------------------------------------------------------
# YAML loader (minimal, same approach as synthesize_trace.py)
# ---------------------------------------------------------------------------

def load_stats_yaml(yaml_path: pathlib.Path) -> dict:
    """Parse a dataset_stats YAML produced by extract_dataset_stats.py."""
    raw: dict = {}
    trace_params: dict = {}
    seq_hot: dict = {}
    seq_cold: dict = {}
    section = "root"

    with open(yaml_path) as f:
        for line in f:
            stripped = line.rstrip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            parts = stripped.strip().split(":", 1)
            if len(parts) < 2:
                continue
            key = parts[0].strip()
            val = parts[1].strip() if len(parts) > 1 else ""

            if indent == 0:
                section = key if not val else "root"
                if val:
                    raw[key] = _parse_scalar(val)
            elif indent == 2:
                if section == "trace_params":
                    if val:
                        trace_params[key] = _parse_scalar(val)
                    else:
                        section = f"trace_params.{key}"
            elif indent == 4:
                if section == "trace_params.seq_len_hot":
                    if val:
                        seq_hot[key] = _parse_scalar(val)
                elif section == "trace_params.seq_len_cold":
                    if val:
                        seq_cold[key] = _parse_scalar(val)

    return {
        "dataset":           str(raw.get("dataset", "")),
        "n_users":           int(raw.get("n_users",   0)),
        "n_items":           int(raw.get("n_items",   0)),
        "seq_len_median":    float(raw.get("seq_len_median", 0)),
        "seq_len_p99":       float(raw.get("seq_len_p99",   0)),
        "zipf_alpha":        float(raw.get("zipf_alpha",     0)),
        "top10pct_coverage": float(raw.get("top10pct_coverage", 0)),
        "hot_user_pct":      float(trace_params.get("hot_user_pct", 0.10)),
        "seq_len_hot_low":   int(seq_hot.get("low",  8000)),
        "seq_len_hot_high":  int(seq_hot.get("high", 20000)),
        "seq_len_cold_mu":   float(seq_cold.get("mu",    6.5)),
        "seq_len_cold_sigma":float(seq_cold.get("sigma", 0.9)),
    }


def _parse_scalar(s: str) -> object:
    s = s.split("#")[0].strip()
    if not s:
        return s
    if s.lower() in ("true", "yes"):  return True
    if s.lower() in ("false", "no"): return False
    try:    return int(s)
    except: pass
    try:    return float(s)
    except: pass
    return s


# ---------------------------------------------------------------------------
# Auto-detect dataset + scenario from trace_dir path
# ---------------------------------------------------------------------------

def _detect_dataset_scenario(trace_dir: pathlib.Path) -> tuple[str, str]:
    parts = trace_dir.parts
    # expect .../traces/{dataset}/{scenario}
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    return "unknown", trace_dir.name


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def plot_trace(
    trace_dir:  pathlib.Path,
    stats_yaml: Optional[pathlib.Path] = None,
    out_dir:    pathlib.Path = FIGURES_DIR,
    max_seq_windows: int = 20,
) -> pathlib.Path:
    """
    Generate a 4-panel diagnostic figure for one trace directory.
    Returns the path to the saved PNG.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("ERROR: matplotlib not installed. Run: pip install matplotlib",
              file=sys.stderr)
        sys.exit(1)

    # ── Load data ───────────────────────────────────────────────────────────
    dataset, scenario = _detect_dataset_scenario(trace_dir)
    print(f"\n  [{dataset} / {scenario}]")

    summary = load_window_summary(trace_dir)
    print(f"    Loaded window_summary: {len(summary)} windows")

    # Dataset reference stats (optional)
    ds_stats: dict = {}
    if stats_yaml is None:
        # Try to auto-detect from config directory
        auto = CONFIG_DIR / f"{dataset}_dataset_stats.yaml"
        if auto.exists():
            stats_yaml = auto
    if stats_yaml and stats_yaml.exists():
        ds_stats = load_stats_yaml(stats_yaml)
        print(f"    Loaded dataset stats: {stats_yaml.name}")

    # Seq-len arrays from per-window parquets (sampled)
    hot_seqs, cold_seqs = load_window_seq_lens(trace_dir, max_windows=max_seq_windows)
    print(f"    Seq-len samples: hot={len(hot_seqs):,}  cold={len(cold_seqs):,}")

    # ── Derived quantities ────────────────────────────────────────────────
    windows    = summary["window_id"].to_numpy()
    time_min   = windows * 30.0 / 60.0           # wall-clock minutes
    n_hot      = summary.get("n_hot",  summary["n_requests"] * summary["rho_req"]).to_numpy()
    n_cold     = summary.get("n_cold", summary["n_requests"] * (1 - summary["rho_req"])).to_numpy()
    lambda_act = summary["lambda_actual"].to_numpy()
    rho_req    = summary["rho_req"].to_numpy()
    emb_mb     = summary["emb_bytes_mean_mb"].to_numpy()

    # EMB bytes per category (estimated from rho and mean)
    mean_seq_hot  = summary.get("mean_seq_len_hot",  pd.Series(np.zeros(len(summary)))).to_numpy()
    mean_seq_cold = summary.get("mean_seq_len_cold", pd.Series(np.zeros(len(summary)))).to_numpy()
    n_tables = int(summary.get("n_emb_tables", pd.Series([8])).iloc[0])

    emb_mb_hot  = mean_seq_hot  * n_tables * 512 * 2 / (1024**2)
    emb_mb_cold = mean_seq_cold * n_tables * 512 * 2 / (1024**2)

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.flatten()

    BLUE   = "#2563eb"
    RED    = "#dc2626"
    GREEN  = "#16a34a"
    PURPLE = "#7c3aed"
    AMBER  = "#f59e0b"
    GRAY   = "#6b7280"

    scenario_display = scenario.replace("_", " ").title()
    dataset_display  = {
        "kuairand": "KuaiRand-27K",
        "ml20m":    "MovieLens-20M",
        "amazon":   "Amazon Reviews",
    }.get(dataset, dataset)

    # ── Panel 1: Request rate (stacked hot / cold) ───────────────────────────
    ax = axes[0]
    ax.stackplot(time_min,
                 n_hot  / 30.0,    # req/s
                 n_cold / 30.0,
                 labels=["Hot users", "Cold users"],
                 colors=[RED, BLUE], alpha=0.75)
    ax.plot(time_min, lambda_act, color=GRAY, linewidth=1.0, linestyle="--",
            alpha=0.8, label="Total λ (req/s)")
    ax.set_xlabel("Wall-clock time (min)", fontsize=10)
    ax.set_ylabel("Request rate (req/s)", fontsize=10)
    ax.set_title("Request Rate Over Time", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Seq-length CDF ───────────────────────────────────────────────
    ax2 = axes[1]

    def _plot_ecdf(ax, data, label, color, lw=1.8, ls="-"):
        if len(data) == 0:
            return
        sorted_d = np.sort(data)
        cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
        ax.plot(sorted_d, cdf * 100.0, color=color, linewidth=lw,
                linestyle=ls, label=label)

    _plot_ecdf(ax2, hot_seqs,  "Hot users (trace)",  RED)
    _plot_ecdf(ax2, cold_seqs, "Cold users (trace)", BLUE)

    # Dataset reference overlay (lognormal)
    if ds_stats.get("seq_len_median", 0) > 0:
        med = ds_stats["seq_len_median"]
        p99 = ds_stats["seq_len_p99"]
        if p99 > med:
            mu    = math.log(max(med, 1.0))
            sigma = (math.log(max(p99, med + 1.0)) - mu) / 2.326
            x_ref = np.exp(np.linspace(math.log(max(med * 0.01, 0.1)),
                                       math.log(p99 * 1.5), 500))
            cdf_ref = 0.5 * (1 + np.array(
                [math.erf((math.log(max(v, 1e-9)) - mu) / (sigma * math.sqrt(2)))
                 for v in x_ref]
            ))
            ax2.plot(x_ref, cdf_ref * 100.0, color=GRAY, linewidth=1.5,
                     linestyle=":", alpha=0.8,
                     label=f"Dataset ref (median={med:.0f}, p99={p99:.0f})")

    # Hot-user target range
    if ds_stats.get("seq_len_hot_low"):
        lo, hi = ds_stats["seq_len_hot_low"], ds_stats["seq_len_hot_high"]
        ax2.axvspan(lo, hi, alpha=0.08, color=PURPLE,
                    label=f"Hot-user target [{lo:,}–{hi:,}]")

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.1f}"
    ))
    ax2.set_xlabel("Sequence length (log scale)", fontsize=10)
    ax2.set_ylabel("Cumulative fraction (%)", fontsize=10)
    ax2.set_title("Sequence-Length CDF — Hot vs Cold", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, alpha=0.3, which="both")

    # ── Panel 3: Hot-user ratio per window ───────────────────────────────────
    ax3 = axes[2]
    ax3.plot(time_min, rho_req * 100.0, color=RED, linewidth=1.5, label="Hot ratio (%)")

    # 7-window rolling mean
    if len(rho_req) >= 7:
        roll = np.convolve(rho_req, np.ones(7) / 7, mode="valid")
        t_roll = time_min[3:3 + len(roll)]
        ax3.plot(t_roll, roll * 100.0, color=GRAY, linewidth=2.0,
                 linestyle="--", label="7-window rolling mean")

    # Dataset reference line
    if ds_stats.get("hot_user_pct"):
        ref = ds_stats["hot_user_pct"] * 100.0
        ax3.axhline(y=ref, color=GREEN, linewidth=1.2, linestyle=":",
                    label=f"hot_user_pct = {ds_stats['hot_user_pct']:.0%}")

    ax3.set_xlabel("Wall-clock time (min)", fontsize=10)
    ax3.set_ylabel("Hot-user request fraction (%)", fontsize=10)
    ax3.set_title("Hot-User Ratio Over Time", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, 105)
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Mean EMB bytes per window ────────────────────────────────────
    ax4 = axes[3]

    has_split = (emb_mb_hot.max() > 0 or emb_mb_cold.max() > 0)
    if has_split:
        ax4.stackplot(time_min, emb_mb_hot, emb_mb_cold,
                      labels=["Hot users (EMB MB)", "Cold users (EMB MB)"],
                      colors=[RED, BLUE], alpha=0.7)
    else:
        ax4.plot(time_min, emb_mb, color=BLUE, linewidth=1.5,
                 label="Mean EMB MB per request")

    ax4.set_xlabel("Wall-clock time (min)", fontsize=10)
    ax4.set_ylabel("Mean EMB bytes per request (MB)", fontsize=10)
    ax4.set_title("Embedding Transfer Volume Over Time", fontsize=11,
                  fontweight="bold")
    ax4.legend(fontsize=8, loc="upper right")
    ax4.grid(True, alpha=0.3)

    # ── Global title + summary stats text ────────────────────────────────────
    total_requests = int(summary["n_requests"].sum())
    mean_lambda    = float(summary["lambda_actual"].mean())
    mean_hot_pct   = float(rho_req.mean()) * 100.0
    mean_seq_h     = float(mean_seq_hot.mean())
    mean_seq_c     = float(mean_seq_cold.mean())

    title = (
        f"{dataset_display} — Scenario: {scenario_display}\n"
        f"Total requests: {total_requests:,}   "
        f"Mean λ: {mean_lambda:.1f} req/s   "
        f"Mean hot ratio: {mean_hot_pct:.1f}%   "
        f"Seq-len hot: {mean_seq_h:.0f}   cold: {mean_seq_c:.0f}   "
        f"EMB tables: {n_tables}"
    )
    fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()

    # ── Save ─────────────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    stem     = f"trace_stats_{dataset}_{scenario}"
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"    Plot saved: {png_path}")
    return png_path


# ---------------------------------------------------------------------------
# Batch mode: process all trace directories
# ---------------------------------------------------------------------------

def find_all_trace_dirs(traces_root: pathlib.Path) -> list[pathlib.Path]:
    """Return every directory that contains window_summary.parquet."""
    return sorted(
        p.parent for p in traces_root.rglob("window_summary.parquet")
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot trace statistics: 4-panel English diagnostic figure"
    )

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--trace-dir", type=pathlib.Path, metavar="DIR",
        help="Path to a single trace directory (e.g. data/traces/kuairand/flash_event).",
    )
    src.add_argument(
        "--all-traces", action="store_true",
        help="Process all trace directories under data/traces/.",
    )

    ap.add_argument(
        "--stats-yaml", type=pathlib.Path, default=None, metavar="YAML",
        help="Dataset stats YAML for reference overlay (auto-detected if omitted).",
    )
    ap.add_argument(
        "--out-dir", type=pathlib.Path, default=FIGURES_DIR,
        help=f"Output directory for figures (default: {FIGURES_DIR}).",
    )
    ap.add_argument(
        "--max-seq-windows", type=int, default=20, metavar="N",
        help="Max window parquets to sample for CDF computation (default: 20).",
    )
    args = ap.parse_args()

    if args.all_traces:
        dirs = find_all_trace_dirs(TRACES_DIR)
        if not dirs:
            print(f"ERROR: No trace directories found under {TRACES_DIR}",
                  file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(dirs)} trace directories:")
        for d in dirs:
            print(f"  {d.relative_to(SIMULATOR_DIR)}")
        for d in dirs:
            try:
                plot_trace(
                    trace_dir        = d,
                    stats_yaml       = args.stats_yaml,
                    out_dir          = args.out_dir,
                    max_seq_windows  = args.max_seq_windows,
                )
            except FileNotFoundError as e:
                print(f"  SKIP {d.name}: {e}", file=sys.stderr)
    else:
        td = args.trace_dir.expanduser().resolve()
        if not td.is_dir():
            print(f"ERROR: trace directory not found: {td}", file=sys.stderr)
            sys.exit(1)
        plot_trace(
            trace_dir       = td,
            stats_yaml      = args.stats_yaml,
            out_dir         = args.out_dir,
            max_seq_windows = args.max_seq_windows,
        )

    print(f"\nDone. Figures saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
