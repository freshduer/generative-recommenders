#!/usr/bin/env python3
"""Taylor KV-cache motivation: sweep curve + live per-step drift (lr=3e-4)."""

from __future__ import annotations

import argparse
import csv
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "sweep": "#dc2626",
    "live": "#2563eb",
    "ok": "#059669",
    "grid": "#e5e7eb",
}


def _interp_taylor(delta_emb_pct: float, sweep_de: np.ndarray, sweep_te: np.ndarray) -> float:
    """Log-linear interp of Taylor error (%) at given Δemb (%)."""
    x = np.log10(np.maximum(sweep_de, 1e-6))
    y = np.log10(np.maximum(sweep_te, 1e-6))
    lx = np.log10(max(delta_emb_pct, 1e-6))
    return float(10 ** np.interp(lx, x, y))


def plot_taylor_motivation(
    sweep_csv: str,
    live_drift_csv: str,
    out_dir: str,
    burn_in_epochs: int = 10,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    sweep = list(csv.DictReader(open(sweep_csv)))
    sweep_de = np.array([float(r["delta_emb_l2_mean"]) for r in sweep]) * 100
    sweep_te = np.array([float(r["taylor_k_rel_err_mean"]) for r in sweep]) * 100

    live = list(csv.DictReader(open(live_drift_csv)))
    steps = [
        r for r in live if r["tag"] == "step" and int(r["epoch"]) >= burn_in_epochs
    ]
    if not steps:
        steps = [r for r in live if r["tag"] == "step"]
    step_emb = np.array([float(r["emb_rel_mean"]) for r in steps]) * 100
    step_k = np.array([float(r["k_rel_mean"]) for r in steps]) * 100
    med_emb = float(np.median(step_emb))
    p95_emb = float(np.percentile(step_emb, 95))
    est_taylor_med = _interp_taylor(med_emb, sweep_de, sweep_te)
    est_taylor_p95 = _interp_taylor(p95_emb, sweep_de, sweep_te)

    plt.rcParams.update(
        {
            "font.size": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), constrained_layout=True)

    # (a) Taylor sweep
    ax = axes[0]
    ax.plot(sweep_de, sweep_te, "o-", color=PALETTE["sweep"], lw=2, ms=7)
    ax.axhline(1.0, color=PALETTE["ok"], ls="--", lw=1, alpha=0.8, label="1% err")
    ax.axvline(med_emb, color=PALETTE["live"], ls=":", lw=1.2, label=f"live step med {med_emb:.3f}%")
    ax.scatter(
        [med_emb],
        [est_taylor_med],
        s=80,
        c=PALETTE["live"],
        zorder=5,
        edgecolors="white",
        linewidths=1.5,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Δemb magnitude (% of ep1→ep100 span)")
    ax.set_ylabel("Taylor K relative error (%)")
    ax.set_title("(a) Taylor error vs perturbation")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=9, loc="upper left")

    # (b) Live step Δemb histogram
    ax = axes[1]
    hi = max(step_emb.max() * 1.2, 0.05)
    ax.hist(
        step_emb,
        bins=np.linspace(0, hi, 35),
        color=PALETTE["live"],
        alpha=0.75,
        edgecolor="white",
    )
    ax.axvline(med_emb, color="#111827", ls="--", lw=1.2, label=f"median {med_emb:.3f}%")
    ax.axvline(p95_emb, color=PALETTE["sweep"], ls=":", lw=1.2, label=f"p95 {p95_emb:.3f}%")
    ax.set_xlabel("Per-step Δemb (%)  [lr=3e-4, 1 step]")
    ax.set_ylabel("Count")
    ax.set_title(f"(b) Live drift (epoch≥{burn_in_epochs})")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.35)

    # (c) Timeline
    ax = axes[2]
    t = np.array([float(r["elapsed_s"]) for r in steps]) / 60.0
    ax.plot(t, step_emb, color=PALETTE["live"], lw=0.8, alpha=0.85)
    ax.axhline(med_emb, color="#111827", ls="--", lw=0.9, alpha=0.6)
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Per-step Δemb (%)")
    ax.set_title("(c) Drift vs wall-clock")
    ax.grid(True, alpha=0.35)

    fig.suptitle(
        "Taylor KV refresh motivation: small live Δemb → sub-1% Taylor error",
        fontsize=13,
        y=1.03,
    )
    fig.savefig(os.path.join(out_dir, "taylor_motivation_panel.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Annotated bridge only
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    ax.plot(sweep_de, sweep_te, "o-", color=PALETTE["sweep"], lw=2.2, ms=8, label="Taylor sweep (ep100)")
    ax.fill_between(
        [sweep_de.min(), med_emb],
        1e-4,
        1.0,
        color=PALETTE["ok"],
        alpha=0.08,
        label="Taylor-safe zone (<1%)",
    )
    ax.axhline(1.0, color=PALETTE["ok"], ls="--", lw=1)
    for pct, lab in [(med_emb, "median"), (p95_emb, "p95")]:
        te = _interp_taylor(pct, sweep_de, sweep_te)
        ax.scatter([pct], [te], s=100, c=PALETTE["live"], zorder=5, edgecolors="white")
        ax.annotate(
            f"live {lab}\nΔemb={pct:.2f}%\nTaylor≈{te:.2f}%",
            xy=(pct, te),
            xytext=(pct * 2.5, te * 3),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color=PALETTE["live"], lw=1),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Δemb (% of full training span)")
    ax.set_ylabel("Taylor K error (%)")
    ax.set_title("Mapping live step drift → expected Taylor error")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(out_dir, "taylor_sweep_with_live.png"), dpi=170)
    plt.close(fig)

    caption = (
        f"Live run: {live_drift_csv}\n"
        f"Burn-in epochs: {burn_in_epochs}\n"
        f"Per-step Δemb median: {med_emb:.4f}%  p95: {p95_emb:.4f}%\n"
        f"Per-step ΔK median: {np.median(step_k):.4f}%\n"
        f"Interpolated Taylor K err @ median Δemb: {est_taylor_med:.4f}%\n"
        f"Interpolated Taylor K err @ p95 Δemb: {est_taylor_p95:.4f}%\n"
        f"Reference ep1→ep100 Taylor err (full jump): ~613%\n"
    )
    with open(os.path.join(out_dir, "taylor_motivation_caption.txt"), "w") as f:
        f.write(caption)

    print(caption)
    print(f"Wrote plots to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--live-drift-csv",
        default="results/emb_kv_drift/live_run/20260630_192111/drift_during_training.csv",
    )
    p.add_argument(
        "--sweep-csv",
        default="results/emb_kv_drift/20260630_drift/taylor_sweep.csv",
    )
    p.add_argument("--out-dir", default="results/emb_kv_drift/taylor_plots")
    p.add_argument("--burn-in-epochs", type=int, default=10)
    args = p.parse_args()
    plot_taylor_motivation(
        args.sweep_csv, args.live_drift_csv, args.out_dir, args.burn_in_epochs
    )


if __name__ == "__main__":
    main()
