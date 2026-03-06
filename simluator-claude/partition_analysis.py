"""
Experiment Runner: KV–EMB GPU Memory Partition Analysis
========================================================
Single-node & multi-node analysis for ML20M production scale.

This module is the experiment runner only. It does NOT contain latency formulas;
those live in LatencyModel, KVCacheModel, and EmbeddingModel. Responsibilities:
  - Memory partition sweep (alpha)
  - Hit-rate estimation (emb_hit_rate, kv_hit_rate)
  - Latency calculation via LatencyModel
  - Dataset generation and plotting

Usage:
    python partition_analysis.py

Configuration:
    Loads config/ directory (config/hardware.yaml, dataset.yaml, model.yaml, experiment.yaml).
    Override via run_all_experiments(config_path="config") or a single config file path.

Output:
    figures/fig1_regime_map.png
    figures/fig2_alpha_vs_nodes.png
    figures/fig3_alpha_vs_hrs.png
    figures/fig4_seqlen_effect.png
    figures/fig5_latency_curves.png
    results/grid_regime.csv, results/alpha_vs_nodes.csv, results/alpha_vs_hrs.csv, results/seq_effect.csv

Dependencies:
    pip install numpy matplotlib pandas pyyaml
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from embedding_model import EmbeddingModel
from kv_cache_model import KVCacheModel
from latency_model import LatencyModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Default config: directory with hardware.yaml, dataset.yaml, model.yaml, experiment.yaml
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "config"
CONFIG_SECTIONS = ("hardware", "dataset", "model", "experiment")


def _expand_range_spec(spec: dict[str, Any]) -> list[float]:
    """Expand a range spec {start, stop, step, round?} into a list of values."""
    start = spec["start"]
    stop = spec["stop"]
    step = spec["step"]
    decimals = spec.get("round")
    arr = np.arange(start, stop, step)
    if decimals is not None:
        arr = np.round(arr, decimals)
    return arr.tolist()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration.

    - If path is None: load from DEFAULT_CONFIG_DIR (config/hardware.yaml, dataset.yaml, model.yaml, experiment.yaml).
    - If path is a directory: load all section YAMLs from it and merge.
    - If path is a file: load single YAML (backward compatible with one-file config).
    """
    p = Path(path) if path is not None else DEFAULT_CONFIG_DIR
    if p.is_dir():
        cfg: dict[str, Any] = {}
        for section in CONFIG_SECTIONS:
            f = p / f"{section}.yaml"
            if f.is_file():
                with open(f, encoding="utf-8") as fp:
                    cfg[section] = yaml.safe_load(fp) or {}
            else:
                cfg[section] = {}
        return cfg
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    raise FileNotFoundError(f"Config not found: {p} (expected directory or file)")


def config_to_system_config(cfg: dict[str, Any]) -> "SystemConfig":
    """Build SystemConfig from loaded YAML (top-level keys: hardware, dataset, model)."""
    h = cfg.get("hardware", {})
    d = cfg.get("dataset", {})
    m = cfg.get("model", {})
    return SystemConfig(
        num_gpus_per_node=int(h.get("num_gpus_per_node", 8)),
        gpu_total_gb=float(h.get("gpu_total_gb", 80.0)),
        model_overhead_gb=float(h.get("model_overhead_gb", 20.0)),
        avail_gb=float(h.get("avail_gb", 60.0)),
        pcie_bw_gibps=float(h.get("pcie_bw_gibps", 32.0)),
        total_embedding_gb=float(d.get("total_embedding_gb", 5000.0)),
        hotspot_fraction=float(d.get("hotspot_fraction", 0.10)),
        top10_coverage=float(d.get("top10_coverage", 0.8605)),
        zipf_exp=float(d.get("zipf_exp", 0.6)),
        n_users_total=int(d.get("n_users_total", 138493)),
        hot_user_pct=float(d.get("hot_user_pct", 0.05)),
        n_emb_tables=int(d.get("n_emb_tables", 8)),
        emb_dim=int(d.get("emb_dim", 512)),
        emb_dtype_bytes=int(d.get("emb_dtype_bytes", 2)),
        lat_emb_hit_ms=float(d.get("lat_emb_hit_ms", 0.9)),
        kv_num_layers=int(m.get("kv_num_layers", 6)),
        kv_num_heads=int(m.get("kv_num_heads", 4)),
        kv_head_dim=int(m.get("kv_head_dim", 64)),
        kv_dtype_bytes=int(m.get("kv_dtype_bytes", 2)),
    )


def _to_list_or_expand(value: Any) -> list:
    """If value is a dict with start/stop/step, expand to list; else return as list."""
    if isinstance(value, dict) and "start" in value and "stop" in value and "step" in value:
        return _expand_range_spec(value)
    if isinstance(value, list):
        return value
    return list(value)


def config_to_experiment_config(cfg: dict[str, Any]) -> "ExperimentConfig":
    """Build ExperimentConfig from loaded YAML (top-level key: experiment)."""
    e = cfg.get("experiment", {})
    hrs_list = _to_list_or_expand(e.get("hrs_list", []))
    seq_range = _to_list_or_expand(e.get("seq_range", []))
    hrs_fine = _to_list_or_expand(e.get("hrs_fine", []))
    node_list = e.get("node_list", [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
    hrs_lines = e.get("hrs_lines", [0.10, 0.20, 0.30, 0.40, 0.50, 0.70])
    node_lines = e.get("node_lines", [1, 2, 4, 8, 16])
    seq_node_hrs_raw = e.get("seq_node_hrs", [[1, 0.20], [1, 0.40], [2, 0.20], [2, 0.40]])
    latency_cases_raw = e.get("latency_curves_cases", [[1, 0.20], [1, 0.40], [2, 0.20], [8, 0.20]])
    return ExperimentConfig(
        node_list=list(node_list),
        hrs_list=[float(x) for x in hrs_list],
        seq_hot_low=int(e.get("seq_hot_low", 8000)),
        seq_hot_high=int(e.get("seq_hot_high", 20000)),
        seq_range=[int(x) for x in seq_range],
        alpha_steps=int(e.get("alpha_steps", 200)),
        hrs_lines=[float(x) for x in hrs_lines],
        node_lines=[int(x) for x in node_lines],
        hrs_fine=[float(x) for x in hrs_fine],
        seq_node_hrs=[tuple(pair) for pair in seq_node_hrs_raw],
        latency_curves_cases=[tuple(pair) for pair in latency_cases_raw],
        summary_log_nodes=list(e.get("summary_log_nodes", [1, 2, 4, 8, 16, 32])),
        regime_tol=float(e.get("regime_tol", 0.05)),
        latency_curve_alpha_steps=int(e.get("latency_curve_alpha_steps", 201)),
        split_alpha_lo=float(e.get("split_alpha_lo", 0.05)),
        split_alpha_hi=float(e.get("split_alpha_hi", 0.95)),
        boundary_node_label=int(e.get("boundary_node_label", 32)),
    )


# ---------------------------------------------------------------------------
# SystemConfig — all system parameters (populated from config.yaml)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SystemConfig:
    """All system and workload parameters. Immutable for reproducibility."""

    # Hardware
    num_gpus_per_node: int
    gpu_total_gb: float
    model_overhead_gb: float
    avail_gb: float
    pcie_bw_gibps: float

    # Embedding table (production scale)
    total_embedding_gb: float
    hotspot_fraction: float
    top10_coverage: float
    zipf_exp: float

    # EMB — n_emb_tables 张表，num_indices = seq_len * n_emb_tables (seq_len 由 trace 提供)
    n_emb_tables: int
    emb_dim: int
    emb_dtype_bytes: int
    lat_emb_hit_ms: float  # 参考 hit 延迟，用于校准 GPU 带宽 (参考 seq_len = exp.seq_hot_mean)

    # ML20M user stats
    n_users_total: int
    hot_user_pct: float

    # KV cache — HSTU config
    kv_num_layers: int
    kv_num_heads: int
    kv_head_dim: int
    kv_dtype_bytes: int

    @property
    def hotspot_emb_per_gpu(self) -> float:
        return self.total_embedding_gb * self.hotspot_fraction / self.num_gpus_per_node

    @property
    def n_hot_total(self) -> int:
        return int(self.n_users_total * self.hot_user_pct)


# ---------------------------------------------------------------------------
# ExperimentConfig — sweep ranges and experiment axes (from config.yaml)
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    """Sweep ranges and experiment axes. Populated from config.yaml."""

    node_list: list
    hrs_list: list
    # hot 用户序列长度范围；seq_hot_mean 作为各分析图的参考 seq_len
    seq_hot_low: int
    seq_hot_high: int
    seq_range: list
    alpha_steps: int
    hrs_lines: list
    node_lines: list
    hrs_fine: list
    seq_node_hrs: list  # list of (n_nodes, hot_req_share)
    latency_curves_cases: list  # list of (n_nodes, hrs)
    summary_log_nodes: list
    regime_tol: float
    latency_curve_alpha_steps: int
    split_alpha_lo: float
    split_alpha_hi: float
    boundary_node_label: int

    @property
    def seq_hot_mean(self) -> float:
        return (self.seq_hot_low + self.seq_hot_high) / 2.0


# ---------------------------------------------------------------------------
# PartitionModel — hit rates and KV size (no latency formulas)
# ---------------------------------------------------------------------------
class PartitionModel:
    """Hit-rate estimation and KV size. Uses KVCacheModel for size/latency only."""

    def __init__(self, config: SystemConfig, kv_model: KVCacheModel):
        self._config = config
        self._kv_model = kv_model

    def kv_size_gb(self, seq_len: float) -> float:
        """KV cache size in GB for a single user with given seq_len."""
        return self._kv_model.size(seq_len) / (1024**3)

    def emb_hit_rate(self, emb_alloc_gb: float) -> float:
        """EMB cache hit rate given GPU allocation (GB).
        Zipf power-law: covers fraction of hotspot, hotspot = 86% of traffic.
        """
        cfg = self._config
        if cfg.hotspot_emb_per_gpu <= 0:
            return 0.0
        frac = min(1.0, emb_alloc_gb / cfg.hotspot_emb_per_gpu)
        hr = cfg.top10_coverage * min(1.0, frac**cfg.zipf_exp)
        return float(np.clip(hr, 0.0, 1.0))

    def kv_hit_rate(
        self, kv_alloc_gb: float, n_hot_per_gpu: float, seq_len: float
    ) -> float:
        """KV cache hit rate given GPU allocation, hot-user count, seq_len."""
        if n_hot_per_gpu <= 0:
            return 1.0
        kv_sz = self.kv_size_gb(seq_len)
        if kv_sz <= 0:
            return 1.0
        # (kv_alloc_gb / kv_sz) = slots; slots / n_hot_per_gpu = hit rate
        hr = (kv_alloc_gb / kv_sz) / n_hot_per_gpu
        return float(np.clip(hr, 0.0, 1.0))


# ---------------------------------------------------------------------------
# ExperimentRunner — total_latency, optimal_alpha, dataset generation
# ---------------------------------------------------------------------------
class ExperimentRunner:
    """Runs partition sweep, hit-rate estimation, and dataset generation."""

    def __init__(
        self,
        config: SystemConfig,
        experiment_config: ExperimentConfig,
        partition_model: PartitionModel,
        latency_model: LatencyModel,
        kv_model: KVCacheModel,
    ):
        self._config = config
        self._exp_cfg = experiment_config
        self._partition = partition_model
        self._latency_model = latency_model
        self._kv_model = kv_model

    def total_latency(
        self,
        alpha: float,
        n_hot_per_gpu: float,
        seq_len: float,
        hot_req_share: float,
    ) -> dict:
        """Compute total inference latency and components for a given alpha.

        Performs memory partition sweep (alpha -> emb/kv allocation), hit-rate
        estimation, then latency via LatencyModel.
        """
        alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
        avail = self._config.avail_gb
        emb_alloc = avail * alpha_clamped
        kv_alloc = avail * (1.0 - alpha_clamped)

        eh = self._partition.emb_hit_rate(emb_alloc)
        kh = self._partition.kv_hit_rate(kv_alloc, n_hot_per_gpu, seq_len)

        return self._latency_model.request_latency_components(
            seq_len, kh, eh, hot_req_share
        )

    def optimal_alpha(
        self,
        n_hot_per_gpu: float,
        seq_len: float,
        hot_req_share: float,
        n_steps: int | None = None,
    ) -> dict:
        """Find alpha* that minimises total latency by grid search."""
        n_steps = n_steps if n_steps is not None else self._exp_cfg.alpha_steps
        n_steps = max(1, n_steps)
        best = {"alpha": 0.0, "lat": 1e9}
        for i in range(n_steps + 1):
            a = i / n_steps
            r = self.total_latency(a, n_hot_per_gpu, seq_len, hot_req_share)
            if r["lat"] < best["lat"]:
                best = {"alpha": a, **r}
        return best

    def regime(self, alpha: float, tol: float | None = None) -> str:
        """Classify alpha into trivial / split regime."""
        t = tol if tol is not None else self._exp_cfg.regime_tol
        if alpha <= t:
            return "all-KV"
        if alpha >= 1.0 - t:
            return "all-EMB"
        return "split"

    def generate_grid_regime(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        """Dataset: regime grid (n_nodes × hot_req_share)."""
        cfg = self._config
        rows = []
        for nn in exp_config.node_list:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_list:
                r = self.optimal_alpha(
                    nhpg, exp_config.seq_hot_mean, hrs, n_steps=exp_config.alpha_steps
                )
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "n_hot_per_gpu": round(nhpg, 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                    "emb_hit": round(r["emb_hit"], 4),
                    "kv_hit": round(r["kv_hit"], 4),
                    "regime": self.regime(r["alpha"]),
                })
        return pd.DataFrame(rows)

    def generate_alpha_vs_nodes(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        """Dataset: alpha* vs n_nodes (per hot_req_share)."""
        cfg = self._config
        rows = []
        for nn in exp_config.node_list:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_lines:
                r = self.optimal_alpha(
                    nhpg, exp_config.seq_hot_mean, hrs, n_steps=exp_config.alpha_steps
                )
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "n_hot_per_gpu": round(nhpg, 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)

    def generate_alpha_vs_hrs(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        """Dataset: alpha* vs hot_req_share (per n_nodes)."""
        cfg = self._config
        rows = []
        for nn in exp_config.node_lines:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_fine:
                r = self.optimal_alpha(
                    nhpg, exp_config.seq_hot_mean, hrs, n_steps=exp_config.alpha_steps
                )
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "n_hot_per_gpu": round(nhpg, 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)

    def generate_seq_effect(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        """Dataset: seq_len effect for selected (n_nodes, hrs) pairs."""
        cfg = self._config
        rows = []
        for nn, hrs in exp_config.seq_node_hrs:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for seq in exp_config.seq_range:
                r = self.optimal_alpha(
                    nhpg, seq, hrs, n_steps=exp_config.alpha_steps
                )
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "seq_len": seq,
                    "kv_mb": round(self._partition.kv_size_gb(seq) * 1024, 1),
                    "recomp_ms": round(self._kv_model.recompute_latency(seq), 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotter — shared style and all figure generation
# ---------------------------------------------------------------------------
def setup_matplotlib_style() -> None:
    """Apply consistent style across all figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e0e0dc",
        "grid.linewidth": 0.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })


PALETTE_HRS = ["#1f4e79", "#2d6a4f", "#7b2d2d", "#5a3d7b", "#7a5c00", "#444444"]
PALETTE_NODE = ["#1f4e79", "#2d6a4f", "#7b2d2d", "#5a3d7b", "#7a5c00"]
PALETTE_SEQ = ["#1f4e79", "#7b2d2d", "#2d6a4f", "#5a3d7b"]


class Plotter:
    """All plotting functions. Uses shared style and preserves figure/CSV outputs."""

    def __init__(
        self,
        system_config: SystemConfig,
        experiment_config: ExperimentConfig,
        kv_model: KVCacheModel,
    ):
        self._sys = system_config
        self._exp = experiment_config
        self._kv_model = kv_model

    def plot_regime_map(self, df: pd.DataFrame, save_path: str) -> None:
        """Heatmap of alpha* regime over (n_nodes × hot_req_share)."""
        nn_vals = sorted(df["n_nodes"].unique())
        hrs_vals = sorted(df["hot_req_share"].unique())

        alpha_matrix = np.full((len(nn_vals), len(hrs_vals)), np.nan)
        for row in df.itertuples():
            i = nn_vals.index(row.n_nodes)
            j = hrs_vals.index(row.hot_req_share)
            alpha_matrix[i, j] = row.alpha_star

        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.grid(False)

        lo, hi = self._exp.split_alpha_lo, self._exp.split_alpha_hi
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "regime",
            [
                (0.0, "#5cad5c"),
                (lo, "#5cad5c"),
                (lo + 0.03, "#5a9fd4"),
                (0.50, "#2a6090"),
                (hi - 0.05, "#2a6090"),
                (hi, "#F8CDAC"),
                (1.0, "#F8CDAC"),
            ],
        )
        im = ax.imshow(
            alpha_matrix,
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
            origin="upper",
            extent=[
                -0.5,
                len(hrs_vals) - 0.5,
                len(nn_vals) - 0.5,
                -0.5,
            ],
            interpolation="nearest",
        )

        for i, nn in enumerate(nn_vals):
            for j, hrs in enumerate(hrs_vals):
                a = alpha_matrix[i, j]
                if np.isnan(a):
                    continue
                if a <= self._exp.split_alpha_lo:
                    txt, col = "KV", "white"
                elif a >= self._exp.split_alpha_hi:
                    txt, col = "EMB", "#7a2500"
                else:
                    txt, col = f"{a:.2f}", "white"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=col,
                    fontfamily="DejaVu Sans Mono",
                )

        boundary_node = self._exp.boundary_node_label
        if boundary_node in nn_vals:
            boundary_i = nn_vals.index(boundary_node) - 0.5
            ax.axhline(boundary_i, color="#b34000", lw=1.2, ls="--", alpha=0.8)
            ax.text(
                len(hrs_vals) - 0.3,
                boundary_i - 0.15,
                f"n≥{boundary_node}: no split",
                color="#b34000",
                fontsize=7.5,
                ha="right",
            )

        ax.set_xticks(range(len(hrs_vals)))
        ax.set_xticklabels(
            [f"{h:.2f}" for h in hrs_vals], fontsize=7.5, rotation=30, ha="right"
        )
        ax.set_yticks(range(len(nn_vals)))
        ax.set_yticklabels([str(n) for n in nn_vals], fontsize=8.5)
        ax.tick_params(axis="both", length=0)
        ax.set_xlabel(
            "hot_req_share (fraction of requests from hot users)", fontsize=9
        )
        ax.set_ylabel("n_nodes", fontsize=9)
        ax.set_title(
            "Figure 1 — Partition regime map: α* over (n_nodes × hot_req_share)",
            fontsize=10,
            pad=6,
        )

        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("α*  (EMB fraction)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

        lo, hi = self._exp.split_alpha_lo, self._exp.split_alpha_hi
        handles = [
            mpatches.Patch(facecolor="#5cad5c", edgecolor="#888", label=f"all-KV (α*≤{lo})"),
            mpatches.Patch(facecolor="#2a6090", edgecolor="#888", label="split"),
            mpatches.Patch(facecolor="#F8CDAC", edgecolor="#888", label=f"all-EMB (α*≥{hi})"),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=8)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)

    def plot_alpha_vs_nodes(self, df: pd.DataFrame, save_path: str) -> None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.yaxis.grid(False)

        for idx, hrs in enumerate(self._exp.hrs_lines):
            sub = df[df["hot_req_share"] == hrs].sort_values("n_nodes")
            ax.plot(
                sub["n_nodes"],
                sub["alpha_star"],
                color=PALETTE_HRS[idx],
                lw=1.8,
                marker="o",
                ms=4,
                label=f"hrs = {hrs}",
            )

        bn = self._exp.boundary_node_label
        ax.axvline(bn, color="#b34000", lw=1.0, ls="--", alpha=0.7, label=f"n={bn} (split vanishes)")
        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi, color="#dce8f5", alpha=0.35, zorder=0)

        ax.set_xscale("log")
        ax.set_xticks(self._exp.node_list)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlim(0.8, max(self._exp.node_list) * 1.1)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel("Number of nodes (log scale)", fontsize=9)
        ax.set_ylabel("Optimal α* (EMB fraction)", fontsize=9)
        ax.set_title("Figure 2 — α* vs n_nodes", fontsize=10, pad=6)
        ax.legend(fontsize=8, ncol=2, loc="center right")
        ax.text(bn + 6, 0.52, f"all-EMB\n(n≥{bn})", color="#b34000", fontsize=7.5, va="center")

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)

    def plot_alpha_vs_hrs(self, df: pd.DataFrame, save_path: str) -> None:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.yaxis.grid(False)

        for idx, nn in enumerate(self._exp.node_lines):
            sub = df[df["n_nodes"] == nn].sort_values("hot_req_share")
            nhpg = sub["n_hot_per_gpu"].iloc[0]
            ax.plot(
                sub["hot_req_share"],
                sub["alpha_star"],
                color=PALETTE_NODE[idx],
                lw=1.8,
                label=f"n_nodes={nn}  ({nhpg:.0f}/GPU)",
            )

        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi, color="#dce8f5", alpha=0.35, zorder=0)
        ax.axvline(0.25, color=PALETTE_NODE[0], lw=0.8, ls=":", alpha=0.6)
        ax.text(
            0.26,
            0.08,
            "hrs≈0.25\n(split onset,\nn=1)",
            color=PALETTE_NODE[0],
            fontsize=7.5,
        )

        ax.set_xlim(0, 0.87)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel("hot_req_share", fontsize=9)
        ax.set_ylabel("Optimal α* (EMB fraction)", fontsize=9)
        ax.set_title("Figure 3 — α* vs hot_req_share", fontsize=10, pad=6)
        ax.legend(fontsize=8, loc="upper right")

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)

    def plot_seq_effect(self, df: pd.DataFrame, save_path: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
        for ax in axes:
            ax.yaxis.grid(False)

        cases = self._exp.seq_node_hrs
        colors_cases = PALETTE_SEQ
        dashes_cases = [None, None, (5, 3), (5, 3)]
        labels_cases = [
            f"n_nodes={nn}, hrs={hrs}" for nn, hrs in cases
        ]

        ax = axes[0]
        for (nn, hrs), col, dash, lbl in zip(
            cases, colors_cases, dashes_cases, labels_cases
        ):
            sub = df[(df["n_nodes"] == nn) & (df["hot_req_share"] == hrs)].sort_values(
                "seq_len"
            )
            ls = (0, dash) if dash else "-"
            ax.plot(
                sub["seq_len"] / 1000,
                sub["alpha_star"],
                color=col,
                lw=1.8,
                ls=ls,
                label=lbl,
            )

        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi, color="#dce8f5", alpha=0.35, zorder=0)
        ax.set_xlabel("seq_len (k tokens)", fontsize=9)
        ax.set_ylabel("Optimal α* (EMB fraction)", fontsize=9)
        ax.set_title("α* vs seq_len", fontsize=10)
        ax.set_xlim(min(self._exp.seq_range) / 1000, max(self._exp.seq_range) / 1000)
        ax.set_ylim(-0.05, 1.08)
        ax.legend(fontsize=7.5, loc="upper left")

        ax2 = axes[1]
        ax2.set_ylabel("Optimal latency (ms)", fontsize=9.5)
        ax2_r = ax2.twinx()
        ax2_r.set_ylabel("KV recompute cost (ms)", fontsize=8.5, color="#888")

        for (nn, hrs), col, dash, lbl in zip(
            cases, colors_cases, dashes_cases, labels_cases
        ):
            sub = df[(df["n_nodes"] == nn) & (df["hot_req_share"] == hrs)].sort_values(
                "seq_len"
            )
            ls = (0, dash) if dash else "-"
            ax2.plot(
                sub["seq_len"] / 1000,
                sub["lat_opt_ms"],
                color=col,
                lw=1.8,
                ls=ls,
            )

        seq_vals = sorted(df["seq_len"].unique())
        recomp = [self._kv_model.recompute_latency(s) for s in seq_vals]
        ax2_r.plot(
            [s / 1000 for s in seq_vals],
            recomp,
            color="#aaa",
            lw=1.0,
            ls=":",
            label="KV recomp (ref)",
        )
        ax2_r.tick_params(labelsize=8, colors="#888")
        ax2_r.set_ylim(0, 18)

        ax2.set_xlabel("seq_len (k tokens)", fontsize=9)
        ax2.set_title("Optimal latency vs seq_len", fontsize=10)
        ax2.set_xlim(min(self._exp.seq_range) / 1000, max(self._exp.seq_range) / 1000)

        fig.suptitle(
            "Figure 4 — Effect of seq_len on α* and latency", fontsize=10, y=1.02
        )
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)

    def plot_latency_curves(
        self, runner: ExperimentRunner, save_path: str
    ) -> None:
        """Full alpha sweep for selected (n_nodes, hrs) pairs."""
        cfg = self._sys
        cases = self._exp.latency_curves_cases
        colors = PALETTE_SEQ
        labels = [f"n={nn}, hrs={hrs:.2f}" for nn, hrs in cases]

        alphas = np.linspace(0, 1, self._exp.latency_curve_alpha_steps)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.yaxis.grid(False)

        for (nn, hrs), col, lbl in zip(cases, colors, labels):
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            lats = [
                runner.total_latency(a, nhpg, self._exp.seq_hot_mean, hrs)["lat"]
                for a in alphas
            ]
            ax.plot(alphas, lats, color=col, lw=1.8, label=lbl)
            opt_i = int(np.argmin(lats))
            ax.scatter(
                alphas[opt_i],
                lats[opt_i],
                color=col,
                s=40,
                zorder=5,
                edgecolors="white",
                linewidths=1.2,
            )

        ax.set_xlabel("α (EMB cache fraction)", fontsize=9)
        ax.set_ylabel("Total inference latency (ms)", fontsize=9)
        ax.set_title("Figure 5 — Latency vs α (● = optimal α*)", fontsize=10, pad=6)
        ax.legend(fontsize=8.5)
        ax.set_xlim(0, 1)

        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)


# ---------------------------------------------------------------------------
# Model factory (builds KVCacheModel, EmbeddingModel, LatencyModel from config)
# ---------------------------------------------------------------------------
def _build_models(config: SystemConfig, exp_cfg: "ExperimentConfig"):
    """Build KV, Embedding, and Latency models from SystemConfig + ExperimentConfig.

    GPU bandwidth is calibrated from lat_emb_hit_ms at the reference seq_len
    (exp_cfg.seq_hot_mean). The LatencyModel dynamically scales to any seq_len
    via n_emb_tables * seq_len at call time.
    """
    ref_num_indices = config.n_emb_tables * exp_cfg.seq_hot_mean
    emb_lookup_bytes = ref_num_indices * config.emb_dim * config.emb_dtype_bytes
    gpu_bandwidth = emb_lookup_bytes / config.lat_emb_hit_ms * 1000.0  # bytes/s

    embedding_model = EmbeddingModel(
        embedding_dim=config.emb_dim,
        dtype_bytes=config.emb_dtype_bytes,
        gpu_bandwidth=gpu_bandwidth,
    )

    kv_model = KVCacheModel(
        num_layers=config.kv_num_layers,
        num_heads=config.kv_num_heads,
        head_dim=config.kv_head_dim,
        dtype_bytes=config.kv_dtype_bytes,
    )

    latency_model = LatencyModel(
        kv_model,
        embedding_model,
        config.n_emb_tables,
        config.pcie_bw_gibps,
    )
    return kv_model, embedding_model, latency_model


# ---------------------------------------------------------------------------
# Experiment entrypoint
# ---------------------------------------------------------------------------
def run_all_experiments(
    results_dir: str = "results",
    figures_dir: str = "figures",
    config_path: str | Path | None = None,
    system_config: SystemConfig | None = None,
    experiment_config: ExperimentConfig | None = None,
) -> dict:
    """Generate all CSVs and figures. Entrypoint for reproducibility.

    If system_config or experiment_config are None, they are built from
    config.yaml (or config_path if provided).

    Returns:
        Dict with keys: df_grid, df_nodes, df_hrs, df_seq (DataFrames).
    """
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    if system_config is None or experiment_config is None:
        cfg = load_config(config_path)
        if system_config is None:
            sys_cfg = config_to_system_config(cfg)
        else:
            sys_cfg = system_config
        if experiment_config is None:
            exp_cfg = config_to_experiment_config(cfg)
        else:
            exp_cfg = experiment_config
    else:
        sys_cfg = system_config
        exp_cfg = experiment_config

    setup_matplotlib_style()

    kv_model, embedding_model, latency_model = _build_models(sys_cfg, exp_cfg)
    partition_model = PartitionModel(sys_cfg, kv_model)
    runner = ExperimentRunner(sys_cfg, exp_cfg, partition_model, latency_model, kv_model)
    plotter = Plotter(sys_cfg, exp_cfg, kv_model)

    logger.info("Computing regime grid (n_nodes × hot_req_share)...")
    df_grid = runner.generate_grid_regime(exp_cfg)
    df_grid.to_csv(os.path.join(results_dir, "grid_regime.csv"), index=False)

    logger.info("Computing alpha* vs n_nodes (per hot_req_share)...")
    df_nodes = runner.generate_alpha_vs_nodes(exp_cfg)
    df_nodes.to_csv(os.path.join(results_dir, "alpha_vs_nodes.csv"), index=False)

    logger.info("Computing alpha* vs hot_req_share (per n_nodes)...")
    df_hrs = runner.generate_alpha_vs_hrs(exp_cfg)
    df_hrs.to_csv(os.path.join(results_dir, "alpha_vs_hrs.csv"), index=False)

    logger.info("Computing seq_len effect...")
    df_seq = runner.generate_seq_effect(exp_cfg)
    df_seq.to_csv(os.path.join(results_dir, "seq_effect.csv"), index=False)
    logger.info("CSVs saved to %s/", results_dir)

    logger.info("Generating figures...")
    plotter.plot_regime_map(df_grid, os.path.join(figures_dir, "fig1_regime_map.png"))
    plotter.plot_alpha_vs_nodes(
        df_nodes, os.path.join(figures_dir, "fig2_alpha_vs_nodes.png")
    )
    plotter.plot_alpha_vs_hrs(
        df_hrs, os.path.join(figures_dir, "fig3_alpha_vs_hrs.png")
    )
    plotter.plot_seq_effect(
        df_seq, os.path.join(figures_dir, "fig4_seqlen_effect.png")
    )
    plotter.plot_latency_curves(
        runner, os.path.join(figures_dir, "fig5_latency_curves.png")
    )

    # Summary log — reference values at seq_hot_mean
    ref_num_indices = sys_cfg.n_emb_tables * int(exp_cfg.seq_hot_mean)
    emb_req_mb = embedding_model.lookup_size(ref_num_indices) / (1024**2)
    ref_full_miss_ms = (
        embedding_model.lookup_size(ref_num_indices)
        / (sys_cfg.pcie_bw_gibps * 1024**3)
        * 1000.0
    )
    from kv_cache_model import SEQ_REF

    logger.info("Done. Summary:")
    logger.info("  n_hot total:        %s", sys_cfg.n_hot_total)
    logger.info(
        "  KV/user (seq_hot_mean=%.0f):  %.1f MB",
        exp_cfg.seq_hot_mean,
        partition_model.kv_size_gb(exp_cfg.seq_hot_mean) * 1024,
    )
    logger.info(
        "  EMB req size (ref):  %.1f MB  (%d tables × seq_hot_mean %.0f)",
        emb_req_mb, sys_cfg.n_emb_tables, exp_cfg.seq_hot_mean,
    )
    logger.info(
        "  EMB hit lat (ref):   %.2f ms",
        embedding_model.lookup_latency(ref_num_indices),
    )
    logger.info("  EMB hotspot/GPU:    %.1f GB", sys_cfg.hotspot_emb_per_gpu)
    logger.info(
        "  EMB full-miss lat (ref):  %.2f ms",
        ref_full_miss_ms,
    )
    logger.info(
        "  KV model @ %s:  %.1f MB, hit %.2f ms, recomp %.2f ms",
        SEQ_REF,
        kv_model.size(SEQ_REF) / (1024**2),
        kv_model.hit_latency(SEQ_REF),
        kv_model.recompute_latency(SEQ_REF),
    )

    logger.info("Regime boundaries (seq_len=14k):")
    logger.info("  %8s  %10s  %30s", "n_nodes", "n_hot/GPU", "split hrs range")
    logger.info("  " + "-" * 52)
    for nn in exp_cfg.summary_log_nodes:
        nhpg = sys_cfg.n_hot_total / (nn * sys_cfg.num_gpus_per_node)
        sub = df_hrs[df_hrs["n_nodes"] == nn].sort_values("hot_req_share")
        split_hrs = sub[sub["alpha_star"].between(exp_cfg.split_alpha_lo, exp_cfg.split_alpha_hi)]["hot_req_share"].tolist()
        rng = f"[{min(split_hrs):.2f}, {max(split_hrs):.2f}]" if split_hrs else "none"
        logger.info("  %8s  %10.1f  %30s", nn, nhpg, rng)

    return {"df_grid": df_grid, "df_nodes": df_nodes, "df_hrs": df_hrs, "df_seq": df_seq}


if __name__ == "__main__":
    run_all_experiments()
