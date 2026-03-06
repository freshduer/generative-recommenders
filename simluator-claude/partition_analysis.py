"""
Experiment Runner: KV–EMB GPU Memory Partition Analysis
========================================================
Single-node & multi-node analysis for ML20M production scale.

This module is the experiment runner only. Latency formulas live in LatencyModel;
memory partition lives in MemoryModel. Responsibilities here:
  - Config loading and dataclass definitions
  - PartitionModel: hit-rate estimation (uses MemoryModel + LatencyModel)
  - ExperimentRunner: alpha sweep, dataset generation
  - run_all_experiments: top-level entrypoint

Plotting is handled by plotter.py.

Usage:
    python partition_analysis.py

Configuration:
    config/ directory (hardware.yaml, dataset.yaml, model.yaml, experiment.yaml).

Output:
    figures/fig1_regime_map.png … fig5_latency_curves.png
    results/grid_regime.csv, alpha_vs_nodes.csv, alpha_vs_hrs.csv, seq_effect.csv

Dependencies:
    pip install numpy matplotlib pandas pyyaml
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from models.embedding_model import EmbeddingModel
from models.kv_cache_model import KVCacheModel
from models.latency_model import LatencyModel
from models.memory_model import MemoryModel
from plotter import Plotter, setup_matplotlib_style

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "config"
CONFIG_SECTIONS = ("hardware", "dataset", "model", "experiment")


# ---------------------------------------------------------------------------
# Config loading helpers
# ---------------------------------------------------------------------------

def _expand_range_spec(spec: dict[str, Any]) -> list[float]:
    """Expand a range spec {start, stop, step, round?} into a list of values."""
    arr = np.arange(spec["start"], spec["stop"], spec["step"])
    decimals = spec.get("round")
    if decimals is not None:
        arr = np.round(arr, decimals)
    return arr.tolist()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from a directory or single file."""
    p = Path(path) if path is not None else DEFAULT_CONFIG_DIR
    if p.is_dir():
        cfg: dict[str, Any] = {}
        for section in CONFIG_SECTIONS:
            f = p / f"{section}.yaml"
            cfg[section] = yaml.safe_load(f.read_text(encoding="utf-8")) or {} if f.is_file() else {}
        return cfg
    if p.is_file():
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    raise FileNotFoundError(f"Config not found: {p}")


def _to_list_or_expand(value: Any) -> list:
    if isinstance(value, dict) and "start" in value and "stop" in value and "step" in value:
        return _expand_range_spec(value)
    if isinstance(value, list):
        return value
    return list(value)


def config_to_system_config(cfg: dict[str, Any]) -> "SystemConfig":
    h, d, m = cfg.get("hardware", {}), cfg.get("dataset", {}), cfg.get("model", {})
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
        kv_zipf_exp=float(d.get("kv_zipf_exp", 0.6)),
        kv_num_layers=int(m.get("kv_num_layers", 6)),
        kv_num_heads=int(m.get("kv_num_heads", 4)),
        kv_head_dim=int(m.get("kv_head_dim", 64)),
        kv_dtype_bytes=int(m.get("kv_dtype_bytes", 2)),
    )


def config_to_experiment_config(cfg: dict[str, Any]) -> "ExperimentConfig":
    e = cfg.get("experiment", {})
    return ExperimentConfig(
        node_list=list(e.get("node_list", [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])),
        hrs_list=[float(x) for x in _to_list_or_expand(e.get("hrs_list", []))],
        seq_hot_low=int(e.get("seq_hot_low", 8000)),
        seq_hot_high=int(e.get("seq_hot_high", 20000)),
        seq_range=[int(x) for x in _to_list_or_expand(e.get("seq_range", []))],
        alpha_steps=int(e.get("alpha_steps", 200)),
        hrs_lines=[float(x) for x in e.get("hrs_lines", [0.10, 0.20, 0.30, 0.40, 0.50, 0.70])],
        node_lines=[int(x) for x in e.get("node_lines", [1, 2, 4, 8, 16])],
        hrs_fine=[float(x) for x in _to_list_or_expand(e.get("hrs_fine", []))],
        seq_node_hrs=[tuple(p) for p in e.get("seq_node_hrs", [[1, 0.20], [1, 0.40], [2, 0.20], [2, 0.40]])],
        latency_curves_cases=[tuple(p) for p in e.get("latency_curves_cases", [[1, 0.20], [1, 0.40], [2, 0.20], [8, 0.20]])],
        summary_log_nodes=list(e.get("summary_log_nodes", [1, 2, 4, 8, 16, 32])),
        regime_tol=float(e.get("regime_tol", 0.05)),
        latency_curve_alpha_steps=int(e.get("latency_curve_alpha_steps", 201)),
        split_alpha_lo=float(e.get("split_alpha_lo", 0.05)),
        split_alpha_hi=float(e.get("split_alpha_hi", 0.95)),
        boundary_node_label=int(e.get("boundary_node_label", 32)),
    )


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SystemConfig:
    """All system and workload parameters. Immutable for reproducibility."""
    num_gpus_per_node: int
    gpu_total_gb: float
    model_overhead_gb: float
    avail_gb: float
    pcie_bw_gibps: float
    total_embedding_gb: float
    hotspot_fraction: float
    top10_coverage: float
    zipf_exp: float
    n_users_total: int
    hot_user_pct: float
    n_emb_tables: int
    emb_dim: int
    emb_dtype_bytes: int
    lat_emb_hit_ms: float
    kv_zipf_exp: float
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


@dataclass
class ExperimentConfig:
    """Sweep ranges and experiment axes."""
    node_list: list
    hrs_list: list
    seq_hot_low: int
    seq_hot_high: int
    seq_range: list
    alpha_steps: int
    hrs_lines: list
    node_lines: list
    hrs_fine: list
    seq_node_hrs: list
    latency_curves_cases: list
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
# PartitionModel — hit rates via MemoryModel + LatencyModel
# ---------------------------------------------------------------------------

class PartitionModel:
    """Hit-rate estimation. Uses MemoryModel for allocation and LatencyModel for KV size."""

    def __init__(
        self,
        config: SystemConfig,
        memory_model: MemoryModel,
        latency_model: LatencyModel,
    ):
        self._config = config
        self._memory = memory_model
        self._latency = latency_model

    def kv_size_gb(self, seq_len: float) -> float:
        """KV cache size in GB for a single user with given seq_len."""
        return self._latency.kv_model.size(seq_len) / (1024**3)

    def emb_hit_rate(self, alpha: float) -> float:
        """EMB cache hit rate given partition alpha.

        Zipf power-law: hotspot covers top10_coverage of traffic.
        """
        emb_alloc_gb, _ = self._memory.partition(alpha)
        cfg = self._config
        if cfg.hotspot_emb_per_gpu <= 0:
            return 0.0
        frac = min(1.0, emb_alloc_gb / cfg.hotspot_emb_per_gpu)
        hr = cfg.top10_coverage * min(1.0, frac ** cfg.zipf_exp)
        return float(np.clip(hr, 0.0, 1.0))

    def kv_hit_rate(self, alpha: float, n_hot_per_gpu: float, seq_len: float) -> float:
        """KV cache hit rate given partition alpha, hot-user count, seq_len.

        Uses Zipf power-law: caching the top-frac of hot users covers
        disproportionately more requests (head users are much hotter).
        This mirrors the EMB hit rate model and produces smooth marginal returns
        instead of a hard linear-then-saturate curve.
        """
        if n_hot_per_gpu <= 0:
            return 1.0
        kv_sz = self.kv_size_gb(seq_len)
        if kv_sz <= 0:
            return 1.0
        _, kv_alloc_gb = self._memory.partition(alpha)
        
        # fraction of hot users whose KV fits in budget
        frac = min(1.0, (kv_alloc_gb / kv_sz) / n_hot_per_gpu)
        
        # Zipf CDF: caching top-frac users covers frac^kv_zipf_exp of hot requests
        kv_zipf_exp = self._config.kv_zipf_exp
        hr = frac ** kv_zipf_exp
        return float(np.clip(hr, 0.0, 1.0))


# ---------------------------------------------------------------------------
# ExperimentRunner — sweep and dataset generation
# ---------------------------------------------------------------------------

class ExperimentRunner:
    """Runs partition sweep, hit-rate estimation, and dataset generation."""

    def __init__(
        self,
        config: SystemConfig,
        experiment_config: ExperimentConfig,
        partition_model: PartitionModel,
        latency_model: LatencyModel,
    ):
        self._config = config
        self._exp_cfg = experiment_config
        self._partition = partition_model
        self._latency = latency_model

    def total_latency(
        self,
        alpha: float,
        n_hot_per_gpu: float,
        seq_len: float,
        hot_req_share: float,
    ) -> dict:
        """Compute total inference latency components for a given alpha."""
        alpha = float(np.clip(alpha, 0.0, 1.0))
        eh = self._partition.emb_hit_rate(alpha)
        kh = self._partition.kv_hit_rate(alpha, n_hot_per_gpu, seq_len)
        return self._latency.request_latency_components(seq_len, kh, eh, hot_req_share)

    def optimal_alpha(
        self,
        n_hot_per_gpu: float,
        seq_len: float,
        hot_req_share: float,
        n_steps: int | None = None,
    ) -> dict:
        """Find alpha* that minimises total latency by grid search."""
        n_steps = max(1, n_steps if n_steps is not None else self._exp_cfg.alpha_steps)
        best: dict = {"alpha": 0.0, "lat": 1e9}
        for i in range(n_steps + 1):
            a = i / n_steps
            r = self.total_latency(a, n_hot_per_gpu, seq_len, hot_req_share)
            if r["lat"] < best["lat"]:
                best = {"alpha": a, **r}
        return best

    def regime(self, alpha: float, tol: float | None = None) -> str:
        t = tol if tol is not None else self._exp_cfg.regime_tol
        if alpha <= t:
            return "all-KV"
        if alpha >= 1.0 - t:
            return "all-EMB"
        return "split"

    def generate_grid_regime(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        cfg = self._config
        rows = []
        for nn in exp_config.node_list:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_list:
                r = self.optimal_alpha(nhpg, exp_config.seq_hot_mean, hrs, exp_config.alpha_steps)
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
        cfg = self._config
        rows = []
        for nn in exp_config.node_list:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_lines:
                r = self.optimal_alpha(nhpg, exp_config.seq_hot_mean, hrs, exp_config.alpha_steps)
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "n_hot_per_gpu": round(nhpg, 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)

    def generate_alpha_vs_hrs(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        cfg = self._config
        rows = []
        for nn in exp_config.node_lines:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for hrs in exp_config.hrs_fine:
                r = self.optimal_alpha(nhpg, exp_config.seq_hot_mean, hrs, exp_config.alpha_steps)
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "n_hot_per_gpu": round(nhpg, 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)

    def generate_seq_effect(self, exp_config: ExperimentConfig) -> pd.DataFrame:
        cfg = self._config
        rows = []
        for nn, hrs in exp_config.seq_node_hrs:
            nhpg = cfg.n_hot_total / (nn * cfg.num_gpus_per_node)
            for seq in exp_config.seq_range:
                r = self.optimal_alpha(nhpg, seq, hrs, exp_config.alpha_steps)
                rows.append({
                    "n_nodes": nn,
                    "hot_req_share": hrs,
                    "seq_len": seq,
                    "kv_mb": round(self._partition.kv_size_gb(seq) * 1024, 1),
                    "recomp_ms": round(self._latency.kv_model.recompute_latency(seq), 2),
                    "alpha_star": r["alpha"],
                    "lat_opt_ms": round(r["lat"], 4),
                })
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _build_models(
    config: SystemConfig, exp_cfg: ExperimentConfig
) -> tuple[MemoryModel, LatencyModel]:
    """Build MemoryModel and LatencyModel from config.

    GPU bandwidth is calibrated from lat_emb_hit_ms at the reference seq_len
    (exp_cfg.seq_hot_mean) so EmbeddingModel matches observed latency.
    """
    memory_model = MemoryModel(
        gpu_total_gb=config.gpu_total_gb,
        model_overhead_gb=config.model_overhead_gb,
    )

    ref_num_indices = config.n_emb_tables * exp_cfg.seq_hot_mean
    emb_lookup_bytes = ref_num_indices * config.emb_dim * config.emb_dtype_bytes
    gpu_bandwidth = emb_lookup_bytes / config.lat_emb_hit_ms * 1000.0  # bytes/s

    latency_model = LatencyModel(
        kv_model=KVCacheModel(
            num_layers=config.kv_num_layers,
            num_heads=config.kv_num_heads,
            head_dim=config.kv_head_dim,
            dtype_bytes=config.kv_dtype_bytes,
        ),
        embedding_model=EmbeddingModel(
            embedding_dim=config.emb_dim,
            dtype_bytes=config.emb_dtype_bytes,
            gpu_bandwidth=gpu_bandwidth,
        ),
        n_emb_tables=config.n_emb_tables,
        pcie_bw_gibps=config.pcie_bw_gibps,
    )
    return memory_model, latency_model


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
    """Generate all CSVs and figures."""
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    if system_config is None or experiment_config is None:
        cfg = load_config(config_path)
        sys_cfg = system_config or config_to_system_config(cfg)
        exp_cfg = experiment_config or config_to_experiment_config(cfg)
    else:
        sys_cfg, exp_cfg = system_config, experiment_config

    setup_matplotlib_style()

    memory_model, latency_model = _build_models(sys_cfg, exp_cfg)
    partition_model = PartitionModel(sys_cfg, memory_model, latency_model)
    runner = ExperimentRunner(sys_cfg, exp_cfg, partition_model, latency_model)
    plotter = Plotter(sys_cfg, exp_cfg)

    logger.info("Computing regime grid (n_nodes × hot_req_share)...")
    df_grid = runner.generate_grid_regime(exp_cfg)
    df_grid.to_csv(os.path.join(results_dir, "grid_regime.csv"), index=False)

    logger.info("Computing alpha* vs n_nodes...")
    df_nodes = runner.generate_alpha_vs_nodes(exp_cfg)
    df_nodes.to_csv(os.path.join(results_dir, "alpha_vs_nodes.csv"), index=False)

    logger.info("Computing alpha* vs hot_req_share...")
    df_hrs = runner.generate_alpha_vs_hrs(exp_cfg)
    df_hrs.to_csv(os.path.join(results_dir, "alpha_vs_hrs.csv"), index=False)

    logger.info("Computing seq_len effect...")
    df_seq = runner.generate_seq_effect(exp_cfg)
    df_seq.to_csv(os.path.join(results_dir, "seq_effect.csv"), index=False)
    logger.info("CSVs saved to %s/", results_dir)

    logger.info("Generating figures...")
    plotter.plot_regime_map(df_grid, os.path.join(figures_dir, "fig1_regime_map.png"))
    plotter.plot_alpha_vs_nodes(df_nodes, os.path.join(figures_dir, "fig2_alpha_vs_nodes.png"))
    plotter.plot_alpha_vs_hrs(df_hrs, os.path.join(figures_dir, "fig3_alpha_vs_hrs.png"))
    plotter.plot_seq_effect(df_seq, os.path.join(figures_dir, "fig4_seqlen_effect.png"))
    plotter.plot_latency_curves(runner, os.path.join(figures_dir, "fig5_latency_curves.png"))

    # --- Summary log ---
    kv = latency_model.kv_model
    emb = latency_model.embedding_model
    ref_num_indices = sys_cfg.n_emb_tables * int(exp_cfg.seq_hot_mean)
    emb_req_mb = emb.lookup_size(ref_num_indices) / (1024**2)
    ref_full_miss_ms = emb.lookup_size(ref_num_indices) / (sys_cfg.pcie_bw_gibps * 1024**3) * 1000.0

    logger.info("Done. Summary:")
    logger.info("  n_hot total:             %s", sys_cfg.n_hot_total)
    logger.info("  KV/user (seq_hot_mean=%.0f): %.1f MB",
                exp_cfg.seq_hot_mean, partition_model.kv_size_gb(exp_cfg.seq_hot_mean) * 1024)
    logger.info("  EMB req size (ref):      %.1f MB  (%d tables × seq_hot_mean %.0f)",
                emb_req_mb, sys_cfg.n_emb_tables, exp_cfg.seq_hot_mean)
    logger.info("  EMB hit lat (ref):       %.2f ms", emb.lookup_latency(ref_num_indices))
    logger.info("  EMB hotspot/GPU:         %.1f GB", sys_cfg.hotspot_emb_per_gpu)
    logger.info("  EMB full-miss lat (ref): %.2f ms", ref_full_miss_ms)
    logger.info("  KV model @ %s:  %.1f MB, hit %.2f ms, recomp %.2f ms",
                kv.seq_ref,
                kv.size(kv.seq_ref) / (1024**2),
                kv.hit_latency(kv.seq_ref),
                kv.recompute_latency(kv.seq_ref))

    logger.info("Regime boundaries (seq_len=14k):")
    logger.info("  %8s  %10s  %30s", "n_nodes", "n_hot/GPU", "split hrs range")
    logger.info("  " + "-" * 52)
    for nn in exp_cfg.summary_log_nodes:
        nhpg = sys_cfg.n_hot_total / (nn * sys_cfg.num_gpus_per_node)
        sub = df_hrs[df_hrs["n_nodes"] == nn].sort_values("hot_req_share")
        split_hrs = sub[sub["alpha_star"].between(
            exp_cfg.split_alpha_lo, exp_cfg.split_alpha_hi
        )]["hot_req_share"].tolist()
        rng = f"[{min(split_hrs):.2f}, {max(split_hrs):.2f}]" if split_hrs else "none"
        logger.info("  %8s  %10.1f  %30s", nn, nhpg, rng)

    return {"df_grid": df_grid, "df_nodes": df_nodes, "df_hrs": df_hrs, "df_seq": df_seq}


if __name__ == "__main__":
    run_all_experiments()
