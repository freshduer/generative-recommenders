#!/usr/bin/env python3
"""Plot embedding/KV drift logged during training (Taylor KV-cache motivation)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "emb": "#2563eb",
    "k": "#7c3aed",
    "taylor": "#dc2626",
    "grid": "#e5e7eb",
    "text": "#1f2937",
}


def _load_csv(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _f(rows: List[Dict[str, Any]], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows], dtype=np.float64)


def _filter_stable(
    rows: List[Dict[str, Any]], burn_in_epochs: int
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    steps = [r for r in rows if r["tag"] == "step"]
    epochs = [r for r in rows if r["tag"] == "epoch"]
    stable_steps = [r for r in steps if int(r["epoch"]) >= burn_in_epochs]
    stable_epochs = [r for r in epochs if int(r["epoch"]) >= burn_in_epochs]
    return stable_steps, stable_epochs


def _stats_pct(vals: np.ndarray) -> Dict[str, float]:
    if vals.size == 0:
        return {"median": 0.0, "p95": 0.0, "mean": 0.0}
    return {
        "median": float(np.median(vals)),
        "p95": float(np.percentile(vals, 95)),
        "mean": float(np.mean(vals)),
    }


def plot_drift(
    run_dir: str,
    out_dir: str | None = None,
    burn_in_epochs: int = 20,
) -> None:
    csv_path = os.path.join(run_dir, "drift_during_training.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(csv_path)

    rows = _load_csv(csv_path)
    steps_all = [r for r in rows if r["tag"] == "step"]
    epochs_all = [r for r in rows if r["tag"] == "epoch"]
    steps, epochs = _filter_stable(rows, burn_in_epochs)
    max_ep = max(int(r["epoch"]) for r in steps_all) if steps_all else -1
    if not steps and not epochs:
        raise ValueError(
            f"No stable records (epoch>={burn_in_epochs}). "
            f"Max epoch in CSV: {max_ep}. Need more training or lower --burn-in-epochs."
        )

    out_dir = out_dir or os.path.join(run_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.edgecolor": PALETTE["grid"],
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
        }
    )

    t_step = _f(steps, "elapsed_s")
    emb_rel = _f(steps, "emb_rel_mean") * 100
    k_rel = _f(steps, "k_rel_mean") * 100
    emb_stats = _stats_pct(emb_rel)
    med_emb = emb_stats["median"]
    burn_label = f"epoch ≥ {burn_in_epochs} (stable)"

    ep_emb = np.array([], dtype=np.float64)
    ep_t = np.array([], dtype=np.float64)
    taylor_v = np.array([], dtype=np.float64)
    ep = np.array([], dtype=np.float64)

    # --- Fig 1: wall-clock drift (step level) ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    ax0, ax1 = axes

    ax0.plot(t_step, emb_rel, color=PALETTE["emb"], lw=1.2, alpha=0.85, label=r"$\|\Delta e\|/\|e\|$ (mean)")
    ax0.set_ylabel("Embedding drift (%)")
    ax0.set_title(f"Per-step drift vs time [{burn_label}]")
    ax0.grid(True, alpha=0.5)
    ax0.axhline(med_emb, color=PALETTE["emb"], ls="--", lw=0.9, alpha=0.6)
    ax0.text(
        0.99,
        0.95,
        f"median step drift: {med_emb:.4f}%",
        transform=ax0.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color=PALETTE["text"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["grid"], alpha=0.9),
    )

    ax1.plot(t_step, k_rel, color=PALETTE["k"], lw=1.2, alpha=0.85, label=r"$\|\Delta K\|/\|K\|$ (mean)")
    ax1.set_xlabel("Elapsed time (s)")
    ax1.set_ylabel("Layer-0 K drift (%)")
    ax1.grid(True, alpha=0.5)

    fig.savefig(os.path.join(out_dir, "01_step_drift_wallclock.png"), dpi=160)
    plt.close(fig)

    # --- Fig 2: histogram of step-level emb drift ---
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bins = np.linspace(0, max(emb_rel.max() * 1.1, 0.01), 40)
    ax.hist(emb_rel, bins=bins, color=PALETTE["emb"], alpha=0.75, edgecolor="white", lw=0.5)
    ax.axvline(med_emb, color="#111827", ls="--", lw=1.2, label=f"median {med_emb:.4f}%")
    ax.axvline(np.percentile(emb_rel, 95), color=PALETTE["taylor"], ls=":", lw=1.2, label=f"p95 {np.percentile(emb_rel, 95):.4f}%")
    ax.set_xlabel("Per-step relative embedding change (%)")
    ax.set_ylabel("Count")
    ax.set_title(f"Step-level Δemb distribution [{burn_label}]")
    ax.legend(frameon=True)
    ax.grid(True, axis="y", alpha=0.4)
    fig.savefig(os.path.join(out_dir, "02_step_emb_hist.png"), dpi=160)
    plt.close(fig)

    # --- Fig 3: epoch-level drift + Taylor (stable only) ---
    if epochs:
        ep = _f(epochs, "epoch")
        ep_emb = _f(epochs, "emb_rel_mean") * 100
        ep_k = _f(epochs, "k_rel_mean") * 100
        taylor = _f(epochs, "taylor_k_rel_err") * 100
        valid = np.isfinite(taylor) & (taylor > 0)
        ep_t, taylor_v = ep[valid], taylor[valid]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        axes[0].plot(ep, ep_emb, "o-", color=PALETTE["emb"], lw=1.5, ms=4)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Per-epoch Δemb (%)")
        axes[0].set_title(f"Epoch-boundary embedding drift [{burn_label}]")
        axes[0].grid(True, alpha=0.5)

        if len(taylor_v) > 0:
            axes[1].plot(ep_t, taylor_v, "o-", color=PALETTE["taylor"], lw=1.5, ms=4)
            axes[1].axhline(1.0, color="#059669", ls="--", lw=1, alpha=0.7)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Taylor K error (%)")
        axes[1].set_title(f"Taylor correction error [{burn_label}]")
        axes[1].grid(True, alpha=0.5)
        fig.savefig(os.path.join(out_dir, "03_epoch_drift_taylor.png"), dpi=160)
        plt.close(fig)

    # --- Fig 4: combined motivation panel ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    axes[0].semilogy(t_step + 1e-3, emb_rel + 1e-8, color=PALETTE["emb"], lw=1)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Emb drift (%)")
    axes[0].set_title("(a) Step-level Δemb")
    axes[0].grid(True, which="both", alpha=0.4)

    axes[1].semilogy(t_step + 1e-3, k_rel + 1e-8, color=PALETTE["k"], lw=1)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("K drift (%)")
    axes[1].set_title("(b) Step-level ΔK")
    axes[1].grid(True, which="both", alpha=0.4)

    if epochs and len(taylor_v) > 0:
        axes[2].plot(ep_t, taylor_v, "o-", color=PALETTE["taylor"], ms=3, lw=1.2)
        axes[2].axhline(1.0, color="#059669", ls="--", lw=0.9)
    elif epochs:
        axes[2].plot(ep, ep_emb, "o-", color=PALETTE["emb"], ms=3, lw=1.2)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Taylor err (%)")
    axes[2].set_title("(c) Epoch Taylor error")
    axes[2].grid(True, alpha=0.4)

    fig.suptitle(
        f"Stable-phase drift (skip first {burn_in_epochs} epochs) → Taylor KV motivation",
        fontsize=13,
        y=1.02,
    )
    fig.savefig(os.path.join(out_dir, "04_motivation_panel.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    ep_emb_stats = _stats_pct(ep_emb) if epochs else {"median": 0.0, "p95": 0.0, "mean": 0.0}
    with open(os.path.join(out_dir, "plot_caption.txt"), "w") as f:
        f.write(f"Burn-in: first {burn_in_epochs} epochs excluded\n")
        f.write(f"Max epoch in log: {max_ep}\n")
        f.write(
            f"Stable step Δemb median: {emb_stats['median']:.4f}%  "
            f"p95: {emb_stats['p95']:.4f}%\n"
        )
        if epochs:
            f.write(
                f"Stable per-epoch Δemb median: {ep_emb_stats['median']:.4f}%  "
                f"p95: {ep_emb_stats['p95']:.4f}%\n"
            )
        if len(taylor_v) > 0:
            f.write(
                f"Stable Taylor K err median: {float(np.median(taylor_v)):.4f}%\n"
            )

    print(f"Wrote plots to {out_dir}")

    sweep_path = os.path.join(
        REPO_ROOT, "results/emb_kv_drift/20260630_drift/taylor_sweep.csv"
    )
    if os.path.isfile(sweep_path):
        _plot_taylor_sweep_bridge(sweep_path, out_dir, med_emb)


def _plot_taylor_sweep_bridge(
    sweep_path: str, out_dir: str, step_emb_median_pct: float
) -> None:
    import csv as _csv

    rows = list(_csv.DictReader(open(sweep_path)))
    scale = np.array([float(r["scale"]) for r in rows]) * 100
    taylor = np.array([float(r["taylor_k_rel_err_mean"]) for r in rows]) * 100
    delta_emb = np.array([float(r["delta_emb_l2_mean"]) for r in rows]) * 100

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(delta_emb, taylor, "o-", color=PALETTE["taylor"], lw=1.8, ms=6)
    ax.axhline(1.0, color="#059669", ls="--", lw=1, alpha=0.8, label="1% Taylor err")
    ax.axvline(
        step_emb_median_pct,
        color=PALETTE["emb"],
        ls=":",
        lw=1.2,
        label=f"median step Δemb ({step_emb_median_pct:.2f}%)",
    )
    ax.set_xlabel("Synthetic Δemb magnitude (% of full train span)")
    ax.set_ylabel("Taylor K relative error (%)")
    ax.set_title("Taylor error vs perturbation size (bridge to online scale)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()
    fig.savefig(os.path.join(out_dir, "05_taylor_sweep_bridge.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", help="Directory with drift_during_training.csv")
    p.add_argument("--out-dir", default=None)
    p.add_argument(
        "--burn-in-epochs",
        type=int,
        default=20,
        help="Skip first N epochs (default 20, HR@10 plateau region)",
    )
    args = p.parse_args()
    plot_drift(args.run_dir, args.out_dir, burn_in_epochs=args.burn_in_epochs)


if __name__ == "__main__":
    main()
