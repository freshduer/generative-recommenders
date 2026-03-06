"""
Plotter
=======
All figure generation for the KV–EMB partition analysis.

Depends only on matplotlib / numpy / pandas and the config dataclasses from
partition_analysis.  Does NOT import any model classes directly; all model
values are passed in via DataFrames or the ExperimentRunner.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from partition_analysis import ExperimentConfig, ExperimentRunner, SystemConfig

logger = logging.getLogger(__name__)

PALETTE_HRS = ["#1f4e79", "#2d6a4f", "#7b2d2d", "#5a3d7b", "#7a5c00", "#444444"]
PALETTE_NODE = ["#1f4e79", "#2d6a4f", "#7b2d2d", "#5a3d7b", "#7a5c00"]
PALETTE_SEQ = ["#1f4e79", "#7b2d2d", "#2d6a4f", "#5a3d7b"]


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


class Plotter:
    """All plotting functions. Reads data from DataFrames; no model classes needed."""

    def __init__(
        self,
        system_config: "SystemConfig",
        experiment_config: "ExperimentConfig",
    ):
        self._sys = system_config
        self._exp = experiment_config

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
            extent=(
                -0.5,
                len(hrs_vals) - 0.5,
                len(nn_vals) - 0.5,
                -0.5,
            ),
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
                    j, i, txt,
                    ha="center", va="center",
                    fontsize=7.5, color=col,
                    fontfamily="DejaVu Sans Mono",
                )

        boundary_node = self._exp.boundary_node_label
        if boundary_node in nn_vals:
            boundary_i = nn_vals.index(boundary_node) - 0.5
            ax.axhline(boundary_i, color="#b34000", lw=1.2, ls="--", alpha=0.8)
            ax.text(
                len(hrs_vals) - 0.3, boundary_i - 0.15,
                f"n≥{boundary_node}: no split",
                color="#b34000", fontsize=7.5, ha="right",
            )

        ax.set_xticks(range(len(hrs_vals)))
        ax.set_xticklabels(
            [f"{h:.2f}" for h in hrs_vals], fontsize=7.5, rotation=30, ha="right"
        )
        ax.set_yticks(range(len(nn_vals)))
        ax.set_yticklabels([str(n) for n in nn_vals], fontsize=8.5)
        ax.tick_params(axis="both", length=0)
        ax.set_xlabel("hot_req_share (fraction of requests from hot users)", fontsize=9)
        ax.set_ylabel("n_nodes", fontsize=9)
        ax.set_title(
            "Figure 1 — Partition regime map: α* over (n_nodes × hot_req_share)",
            fontsize=10, pad=6,
        )

        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("α*  (EMB fraction)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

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
                sub["n_nodes"], sub["alpha_star"],
                color=PALETTE_HRS[idx], lw=1.8, marker="o", ms=4,
                label=f"hrs = {hrs}",
            )

        bn = self._exp.boundary_node_label
        ax.axvline(bn, color="#b34000", lw=1.0, ls="--", alpha=0.7,
                   label=f"n={bn} (split vanishes)")
        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi,
                   color="#dce8f5", alpha=0.35, zorder=0)

        ax.set_xscale("log")
        ax.set_xticks(self._exp.node_list)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlim(0.8, max(self._exp.node_list) * 1.1)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel("Number of nodes (log scale)", fontsize=9)
        ax.set_ylabel("Optimal α* (EMB fraction)", fontsize=9)
        ax.set_title("Figure 2 — α* vs n_nodes", fontsize=10, pad=6)
        ax.legend(fontsize=8, ncol=2, loc="center right")
        ax.text(bn + 6, 0.52, f"all-EMB\n(n≥{bn})", color="#b34000",
                fontsize=7.5, va="center")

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
                sub["hot_req_share"], sub["alpha_star"],
                color=PALETTE_NODE[idx], lw=1.8,
                label=f"n_nodes={nn}  ({nhpg:.0f}/GPU)",
            )

        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi,
                   color="#dce8f5", alpha=0.35, zorder=0)
        ax.axvline(0.25, color=PALETTE_NODE[0], lw=0.8, ls=":", alpha=0.6)
        ax.text(0.26, 0.08, "hrs≈0.25\n(split onset,\nn=1)",
                color=PALETTE_NODE[0], fontsize=7.5)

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
        labels_cases = [f"n_nodes={nn}, hrs={hrs}" for nn, hrs in cases]

        ax = axes[0]
        for (nn, hrs), col, dash, lbl in zip(cases, colors_cases, dashes_cases, labels_cases):
            sub = df[(df["n_nodes"] == nn) & (df["hot_req_share"] == hrs)].sort_values("seq_len")
            ls = (0, dash) if dash else "-"
            ax.plot(sub["seq_len"] / 1000, sub["alpha_star"],
                    color=col, lw=1.8, ls=ls, label=lbl)

        ax.axhspan(self._exp.split_alpha_lo, self._exp.split_alpha_hi,
                   color="#dce8f5", alpha=0.35, zorder=0)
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

        for (nn, hrs), col, dash, lbl in zip(cases, colors_cases, dashes_cases, labels_cases):
            sub = df[(df["n_nodes"] == nn) & (df["hot_req_share"] == hrs)].sort_values("seq_len")
            ls = (0, dash) if dash else "-"
            ax2.plot(sub["seq_len"] / 1000, sub["lat_opt_ms"],
                     color=col, lw=1.8, ls=ls)

        # recomp_ms is pre-computed by ExperimentRunner.generate_seq_effect
        recomp_ref = (
            df.groupby("seq_len")["recomp_ms"].first()
            .reset_index()
            .sort_values("seq_len")
        )
        ax2_r.plot(recomp_ref["seq_len"] / 1000, recomp_ref["recomp_ms"],
                   color="#aaa", lw=1.0, ls=":", label="KV recomp (ref)")
        ax2_r.tick_params(labelsize=8, colors="#888")
        ax2_r.set_ylim(0, 18)

        ax2.set_xlabel("seq_len (k tokens)", fontsize=9)
        ax2.set_title("Optimal latency vs seq_len", fontsize=10)
        ax2.set_xlim(min(self._exp.seq_range) / 1000, max(self._exp.seq_range) / 1000)

        fig.suptitle("Figure 4 — Effect of seq_len on α* and latency", fontsize=10, y=1.02)
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved: %s", save_path)

    def plot_latency_curves(self, runner: "ExperimentRunner", save_path: str) -> None:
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
                alphas[opt_i], lats[opt_i],
                color=col, s=40, zorder=5, edgecolors="white", linewidths=1.2,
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
