#!/usr/bin/env python3
"""Shared matplotlib style for Section 5 evaluation figures.

Colors follow the six-method palette used by Figure 11 / Figure 12 / Figure 13.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIG_DIR = REPO_ROOT / "results" / "paper_figures" / "eval"

# Strict method colors for Figure 11–13.
COLORS: Dict[str, str] = {
    "oracle": "#333333",
    "grupdate": "#0072B2",
    "periodic": "#E67E22",
    "ang_mean": "#157A5C",
    "dlrm_emb_opt": "#984ea3",
    "stale": "#666666",
    "cpu_rebuild": "#F4A261",
    "gpu_recompute": "#E31A1C",
    "slo": "#e41a1c",
    "grid": "#dde3ea",
    "ink": "#1F2328",
    "mute": "#5C6370",
}

METHOD_ORDER: Tuple[str, ...] = (
    "oracle",
    "grupdate",
    "periodic",
    "ang_mean",
    "dlrm_emb_opt",
    "stale",
)

METHOD_LABELS: Dict[str, str] = {
    "oracle": "Oracle",
    "grupdate": "GRUpdate (Ours)",
    "periodic": "Ang-Periodic",
    "ang_mean": "Ang-Mean",
    "dlrm_emb_opt": "DLRM-emb-opt",
    "stale": "DLRM-emb-opt",
}

LINESTYLES: Dict[str, str] = {
    "oracle": ":",
    "grupdate": "-",
    "periodic": "-",
    "ang_mean": ":",
    "dlrm_emb_opt": "--",
    "stale": "-",
}

LINEWIDTHS: Dict[str, float] = {
    "oracle": 1.15,
    "grupdate": 1.85,
    "periodic": 1.35,
    "ang_mean": 1.35,
    "dlrm_emb_opt": 1.30,
    "stale": 1.25,
}

DATASET_ORDER: Tuple[str, ...] = ("kuairand", "kuairec", "recflow")
DATASET_TITLE: Dict[str, str] = {
    "kuairand": "(a) KuaiRand-27K",
    "kuairec": "(b) KuaiRec",
    "recflow": "(c) RecFlow",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.85,
            "axes.edgecolor": COLORS["ink"],
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.40,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 140,
        }
    )


def method_handle(method_id: str) -> Line2D:
    return Line2D(
        [0],
        [0],
        color=COLORS[method_id],
        linestyle=LINESTYLES[method_id],
        linewidth=LINEWIDTHS[method_id],
        solid_capstyle="round",
    )


def legend_handles(
    methods: Sequence[str] = METHOD_ORDER,
) -> Tuple[list, list]:
    handles = [method_handle(key) for key in methods]
    labels = [METHOD_LABELS[key] for key in methods]
    return handles, labels


def save_fig(
    fig: plt.Figure,
    stem: str,
    out_dir: Optional[Path] = None,
    *,
    pad_inches: float = 0.02,
) -> Path:
    """Write PNG next to other Section 5 figures."""
    directory = Path(out_dir) if out_dir is not None else DEFAULT_FIG_DIR / "fig13_accuracy_trace"
    directory.mkdir(parents=True, exist_ok=True)
    png_path = directory / f"{stem}.png"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"[plot_style] wrote {png_path}")
    return png_path
