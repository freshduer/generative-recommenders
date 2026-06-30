#!/usr/bin/env python3
"""Compare emb-only vs full finetune: HR timeline + embedding drift."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from typing import Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {"emb_only": "#2563eb", "full": "#dc2626", "grid": "#e5e7eb"}


def _load_metrics(path: str) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _latest_drift_csv(base_dir: str) -> Optional[str]:
    runs = sorted(glob.glob(os.path.join(base_dir, "*/drift_during_training.csv")))
    return runs[-1] if runs else None


def compare(
    out_dir: str,
    emb_metrics: str,
    full_metrics: str,
    emb_drift_dir: str,
    full_drift_dir: str,
    burn_in_epochs: int = 3,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    series: Dict[str, List[Dict[str, str]]] = {}
    for mode, path in [("emb_only", emb_metrics), ("full", full_metrics)]:
        if os.path.isfile(path):
            series[mode] = _load_metrics(path)

    # --- HR@10 vs wall-clock ---
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for mode, rows in series.items():
        t = np.array([float(r["elapsed_s"]) for r in rows], dtype=np.float64)
        hr = np.array([float(r["hr10"]) for r in rows], dtype=np.float64) * 100
        ax.plot(t, hr, "o-", ms=4, lw=1.5, color=PALETTE[mode], label=mode)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("HR@10 (%)")
    ax.set_title("Finetune from ep100: accuracy vs time")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.savefig(os.path.join(out_dir, "01_hr10_timeline.png"), dpi=160)
    plt.close(fig)

    # --- HR@10 vs epoch ---
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for mode, rows in series.items():
        ep_rows = [r for r in rows if r["phase"] == "epoch"]
        ep = np.array([int(r["epoch"]) for r in ep_rows])
        hr = np.array([float(r["hr10"]) for r in ep_rows], dtype=np.float64) * 100
        ax.plot(ep, hr, "o-", ms=4, lw=1.5, color=PALETTE[mode], label=mode)
        init = [r for r in rows if r["phase"] == "init"]
        if init:
            ax.axhline(
                float(init[0]["hr10"]) * 100,
                color=PALETTE[mode],
                ls=":",
                alpha=0.5,
            )
    ax.set_xlabel("Finetune epoch")
    ax.set_ylabel("HR@10 (%)")
    ax.set_title("HR@10 per epoch (dotted = init ckpt level)")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.savefig(os.path.join(out_dir, "02_hr10_per_epoch.png"), dpi=160)
    plt.close(fig)

    # --- Step drift timeline ---
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    summary_lines: List[str] = []
    for mode, base in [("emb_only", emb_drift_dir), ("full", full_drift_dir)]:
        drift_path = _latest_drift_csv(base)
        if not drift_path:
            continue
        rows = list(csv.DictReader(open(drift_path)))
        steps = [
            r
            for r in rows
            if r["tag"] == "step" and int(r["epoch"]) >= burn_in_epochs
        ]
        if not steps:
            steps = [r for r in rows if r["tag"] == "step"]
        t = np.array([float(r["elapsed_s"]) for r in steps])
        e = np.array([float(r["emb_rel_mean"]) for r in steps]) * 100
        ax.plot(t, e, lw=1, alpha=0.85, color=PALETTE[mode], label=mode)
        summary_lines.append(
            f"{mode}: step Δemb med={np.median(e):.4f}% p95={np.percentile(e,95):.4f}%"
        )
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Per-step Δemb (%)")
    ax.set_title(f"Embedding drift during finetune (epoch ≥ {burn_in_epochs})")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.savefig(os.path.join(out_dir, "03_emb_drift_timeline.png"), dpi=160)
    plt.close(fig)

    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        for mode, rows in series.items():
            if not rows:
                continue
            init = [r for r in rows if r["phase"] == "init"]
            last = [r for r in rows if r["phase"] == "epoch"]
            if init and last:
                f.write(
                    f"{mode}: init HR@10={float(init[0]['hr10'])*100:.3f}% "
                    f"→ final={float(last[-1]['hr10'])*100:.3f}% "
                    f"(Δ={(float(last[-1]['hr10'])-float(init[0]['hr10']))*100:+.3f}%)\n"
                )
        f.write("\n".join(summary_lines))
        f.write("\n")

    print(f"Wrote comparison to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        default="results/emb_kv_finetune_ab/plots",
    )
    p.add_argument(
        "--emb-metrics",
        default="results/emb_kv_finetune_ab/emb_only_metrics.csv",
    )
    p.add_argument(
        "--full-metrics",
        default="results/emb_kv_finetune_ab/full_metrics.csv",
    )
    p.add_argument("--emb-drift-dir", default="results/emb_kv_finetune_ab/emb_only")
    p.add_argument("--full-drift-dir", default="results/emb_kv_finetune_ab/full")
    p.add_argument("--burn-in-epochs", type=int, default=3)
    args = p.parse_args()
    compare(
        args.out_dir,
        args.emb_metrics,
        args.full_metrics,
        args.emb_drift_dir,
        args.full_drift_dir,
        args.burn_in_epochs,
    )


if __name__ == "__main__":
    main()
