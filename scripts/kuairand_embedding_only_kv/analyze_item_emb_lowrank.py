#!/usr/bin/env python3
"""Is item-embedding drift low-rank?  (for AngularAdapter / side-net design)

Replays embedding-only walk caches (initial_table + sparse_log) and reports
the spectrum of ΔE = E_t - E_0 under several views that matter for a side net:

  1. cumulative table drift of changed rows
  2. magnitude-stratified rows (all / ≥p50 / ≥p90 / top 1%)
  3. per-step updates (sampled-softmax writes)
  4. global affine drift  Δe ≈ e_0 A + b
  5. radial vs tangential split
  6. optional per-user history-token Δe  (train_data.delta)

A globally low-rank ΔE would let the side net be a shared LoRA / linear map
and skip per-item birth embeddings.  A full-rank but row-sparse ΔE means the
side net must read per-item Δe; a small token encoder is then justified only
if the *large* deltas still live in a few directions.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, "..", ".."))

DEFAULT_DATASETS: Tuple[Dict[str, str], ...] = (
    {
        "key": "kuairec",
        "label": "KuaiRec",
        "cache": (
            "results/kuairec_embedding_only_kv/"
            "impact_ablation_u40_e12_v48/impact/walk_cache.pt"
        ),
    },
    {
        "key": "kuairand",
        "label": "KuaiRand-27K",
        "cache": (
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    },
    {
        "key": "recflow",
        "label": "RecFlow",
        "cache": (
            "results/recflow_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    },
)

RANKS = (1, 2, 4, 8, 16, 24, 32, 40, 48)
MIN_NORM = 1e-6
INK = "#1F2328"
MUTE = "#5C6370"
GRID = "#dde3ea"
COLORS = {
    "kuairec": "#2C6EAA",
    "kuairand": "#C45C26",
    "recflow": "#2E7D4F",
}


def repo_path(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(REPO_ROOT, rel)


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def rank_energy(singular: np.ndarray) -> Dict[str, float]:
    energy = np.square(singular.astype(np.float64))
    total = float(energy.sum())
    share = energy / max(total, 1e-12)
    cumulative = np.cumsum(share)
    entropy = -float(np.sum(share * np.log(np.maximum(share, 1e-12))))
    n = int(len(cumulative))
    return {
        "n_singular": float(n),
        "effective_rank": float(np.exp(entropy)) if n else 0.0,
        "stable_rank": float(total / max(float(energy[0]) if n else 1e-12, 1e-12)),
        "energy_top1": float(cumulative[0]) if n else 0.0,
        "energy_top2": float(cumulative[min(1, n - 1)]) if n else 0.0,
        "energy_top4": float(cumulative[min(3, n - 1)]) if n else 0.0,
        "energy_top8": float(cumulative[min(7, n - 1)]) if n else 0.0,
        "energy_top16": float(cumulative[min(15, n - 1)]) if n else 0.0,
        "rank90": float(int(np.searchsorted(cumulative, 0.90) + 1)) if n else 0.0,
        "rank95": float(int(np.searchsorted(cumulative, 0.95) + 1)) if n else 0.0,
        "frobenius": float(np.sqrt(total)),
    }


def svd_full(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matrix.size == 0 or matrix.shape[0] == 0:
        d = int(matrix.shape[1]) if matrix.ndim == 2 else 0
        empty = np.zeros((0,), dtype=np.float64)
        return np.zeros((0, d), dtype=np.float64), empty, np.zeros((0, d), dtype=np.float64)
    return np.linalg.svd(matrix.astype(np.float64), full_matrices=False)


def spectrum_of(
    rows: np.ndarray,
    *,
    center: bool = False,
    row_normalize: bool = False,
) -> Dict[str, Any]:
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        empty = rank_energy(np.zeros((0,), dtype=np.float64))
        empty["n_rows"] = 0.0
        empty["centered"] = float(center)
        empty["row_normalized"] = float(row_normalize)
        empty["cumulative_energy"] = []
        empty["singular"] = []
        empty["recon_rel"] = {}
        return empty
    if row_normalize:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.clip(norms, 1e-12, None)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    left, singular, right = svd_full(x)
    energy = rank_energy(singular)
    energy["n_rows"] = float(x.shape[0])
    energy["n_cols"] = float(x.shape[1])
    energy["centered"] = float(center)
    energy["row_normalized"] = float(row_normalize)
    share = np.square(singular)
    share = share / max(float(share.sum()), 1e-12)
    energy["cumulative_energy"] = np.cumsum(share).tolist()
    recon: Dict[str, float] = {}
    dim = int(x.shape[1])
    for rank in RANKS:
        r = min(int(rank), int(singular.shape[0]), dim)
        if r <= 0:
            recon[str(rank)] = 1.0
            continue
        approx = (left[:, :r] * singular[:r]) @ right[:r]
        recon[str(rank)] = float(
            np.linalg.norm(x - approx) / max(np.linalg.norm(x), 1e-12)
        )
    energy["recon_rel"] = recon
    return energy


def radial_split(e0: np.ndarray, delta: np.ndarray) -> Dict[str, float]:
    e_dir = e0 / np.clip(np.linalg.norm(e0, axis=1, keepdims=True), 1e-12, None)
    radial = np.sum(delta * e_dir, axis=1, keepdims=True) * e_dir
    tangent = delta - radial
    d2 = np.square(delta).sum(axis=1)
    r2 = np.square(radial).sum(axis=1)
    t2 = np.square(tangent).sum(axis=1)
    total = float(d2.sum())
    cosine = np.sum(e0 * (e0 + delta), axis=1) / np.clip(
        np.linalg.norm(e0, axis=1) * np.linalg.norm(e0 + delta, axis=1),
        1e-12,
        None,
    )
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return {
        "radial_energy": float(r2.sum() / max(total, 1e-12)),
        "tangent_energy": float(t2.sum() / max(total, 1e-12)),
        "mean_radial_frac": float(np.mean(r2 / np.clip(d2, 1e-12, None))),
        "mean_angle_deg": float(np.mean(angle)),
        "p90_angle_deg": float(np.percentile(angle, 90)),
        "mean_abs_delta": float(np.mean(np.sqrt(d2))),
        "p90_abs_delta": float(np.percentile(np.sqrt(d2), 90)),
    }


def affine_fit(e0: np.ndarray, delta: np.ndarray) -> Dict[str, float]:
    n, dim = e0.shape
    if n < dim + 2:
        return {"explained_energy": 0.0, "r2": 0.0, "n_rows": float(n)}
    design = np.concatenate([e0, np.ones((n, 1), dtype=np.float64)], axis=1)
    weights, _, _, _ = np.linalg.lstsq(design, delta, rcond=None)
    pred = design @ weights
    resid = delta - pred
    energy = float(np.square(delta).sum())
    centered = delta - delta.mean(axis=0, keepdims=True)
    return {
        "explained_energy": float(1.0 - np.square(resid).sum() / max(energy, 1e-12)),
        "r2": float(1.0 - np.square(resid).sum() / max(float(np.square(centered).sum()), 1e-12)),
        "n_rows": float(n),
        "n_params": float(weights.size),
    }


def mean_stats(rows: Sequence[Mapping[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {"n": float(len(rows))}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row]
        out[f"mean_{key}"] = float(np.mean(values)) if values else 0.0
        out[f"p50_{key}"] = float(np.median(values)) if values else 0.0
    return out


def load_walk_pieces(
    path: str,
    *,
    load_user_delta: bool,
    max_user_samples: int,
    seed: int,
) -> Tuple[torch.Tensor, List[Tuple[int, torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    print(f"loading {path} ({os.path.getsize(path) / 1e9:.2f} GB)", flush=True)
    t0 = time.time()
    cache = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    initial = cache["initial_table"].detach().float().contiguous().clone()
    sparse_log = list(cache["sparse_log"])
    extra: Dict[str, Any] = {
        "dataset": cache.get("dataset"),
        "n_train_users": len(cache.get("train_users", []) or []),
        "n_eval_users": len(cache.get("eval_users", []) or []),
        "n_sparse": len(sparse_log),
        "table_shape": list(initial.shape),
        "load_s": time.time() - t0,
    }
    user_delta = None
    user_lengths = None
    if load_user_delta and "train_data" in cache:
        payload = cache["train_data"]
        if isinstance(payload, dict) and "delta" in payload:
            delta = payload["delta"]
            lengths = payload.get("lengths")
            n = int(delta.shape[0])
            if max_user_samples > 0 and n > max_user_samples:
                rng = np.random.default_rng(seed)
                idx = np.sort(rng.choice(n, size=max_user_samples, replace=False))
                user_delta = delta[idx].float().clone()
                user_lengths = lengths[idx].clone() if lengths is not None else None
            else:
                user_delta = delta.float().clone()
                user_lengths = lengths.clone() if lengths is not None else None
            extra["n_user_rows"] = int(user_delta.shape[0])
            extra["user_width"] = int(user_delta.shape[1])
    del cache
    extra["kept_s"] = time.time() - t0
    print(
        f"  table={tuple(initial.shape)} sparse={len(sparse_log)} "
        f"load={extra['kept_s']:.1f}s",
        flush=True,
    )
    extra["user_delta"] = user_delta
    extra["user_lengths"] = user_lengths
    return initial, sparse_log, extra


def replay_and_analyze(
    initial: torch.Tensor,
    sparse_log: Sequence[Tuple[int, torch.Tensor, torch.Tensor]],
    *,
    step_limit: int,
    step_stride: int,
) -> Dict[str, Any]:
    e0 = initial.detach().cpu().numpy().astype(np.float32, copy=True)
    table = e0.copy()
    n_items, dim = table.shape
    n_steps = len(sparse_log)
    stride = int(step_stride)
    if stride > 0 and n_steps > 4000:
        stride = max(stride, int(np.ceil(n_steps / 400)))
    step_rows: List[Dict[str, float]] = []
    step_touch: List[int] = []
    checkpoints = {
        max(1, int(frac * n_steps)): frac
        for frac in (0.25, 0.50, 0.75, 1.00)
    }
    checkpoint_spec: Dict[str, Any] = {}
    t0 = time.time()
    for index, (_uid, ids, values) in enumerate(sparse_log, start=1):
        ids_np = ids.detach().cpu().numpy().astype(np.int64, copy=False)
        new = values.detach().cpu().numpy().astype(np.float32, copy=False)
        if ids_np.size == 0:
            continue
        old = table[ids_np]
        n_touch = int(ids_np.size)
        step_touch.append(n_touch)
        take = index <= step_limit or (stride > 0 and index % stride == 0)
        if take and n_touch >= 2:
            spec = spectrum_of((new - old).astype(np.float64), center=True)
            step_rows.append(
                {
                    "step": float(index),
                    "n_touch": float(n_touch),
                    "energy_top1": spec["energy_top1"],
                    "energy_top4": spec["energy_top4"],
                    "energy_top8": spec["energy_top8"],
                    "rank90": spec["rank90"],
                    "effective_rank": spec["effective_rank"],
                }
            )
        table[ids_np] = new
        if index in checkpoints:
            frac = checkpoints[index]
            delta = (table - e0).astype(np.float64)
            norms = np.linalg.norm(delta, axis=1)
            changed = norms > MIN_NORM
            changed[0] = False
            checkpoint_spec[f"{frac:.2f}"] = spectrum_of(delta[changed], center=True)
            print(
                f"  replay {index}/{n_steps} frac={frac:.2f} "
                f"changed={int(changed.sum())} "
                f"E@4={checkpoint_spec[f'{frac:.2f}']['energy_top4']:.3f} "
                f"rank90={int(checkpoint_spec[f'{frac:.2f}']['rank90'])}",
                flush=True,
            )
    delta = (table - e0).astype(np.float64)
    e0 = e0.astype(np.float64)
    norms = np.linalg.norm(delta, axis=1)
    changed = norms > MIN_NORM
    changed[0] = False
    rows = delta[changed]
    base = e0[changed]
    print(
        f"  final changed={int(changed.sum())}/{n_items} "
        f"dim={dim} replay={time.time() - t0:.1f}s",
        flush=True,
    )

    strata = {
        "all_changed": changed,
        "ge_p50": changed & (norms >= (np.median(norms[changed]) if changed.any() else 0)),
        "ge_p90": changed & (norms >= (np.percentile(norms[changed], 90) if changed.any() else 0)),
        "top1pct": changed & (norms >= (np.percentile(norms[changed], 99) if changed.any() else 0)),
    }
    stratified = {}
    for name, mask in strata.items():
        stratified[name] = {
            "raw": spectrum_of(delta[mask], center=False),
            "centered": spectrum_of(delta[mask], center=True),
            "direction": spectrum_of(delta[mask], center=True, row_normalize=True),
            "n": int(mask.sum()),
        }

    return {
        "n_items": int(n_items),
        "dim": int(dim),
        "n_steps": int(n_steps),
        "n_changed": int(changed.sum()),
        "changed_frac": float(changed.mean()),
        "mean_touch": float(np.mean(step_touch)) if step_touch else 0.0,
        "delta_norm": {
            "mean": float(norms[changed].mean()) if changed.any() else 0.0,
            "p50": float(np.median(norms[changed])) if changed.any() else 0.0,
            "p90": float(np.percentile(norms[changed], 90)) if changed.any() else 0.0,
            "p99": float(np.percentile(norms[changed], 99)) if changed.any() else 0.0,
        },
        "radial": radial_split(base, rows) if rows.size else {},
        "affine": affine_fit(base, rows) if rows.size else {},
        "strata": stratified,
        "checkpoints": checkpoint_spec,
        "per_step": mean_stats(
            step_rows,
            ("energy_top1", "energy_top4", "energy_top8", "rank90", "effective_rank", "n_touch"),
        ),
        "per_step_n_sampled": len(step_rows),
    }


def user_token_spectrum(
    delta: torch.Tensor,
    lengths: Optional[torch.Tensor],
    *,
    min_changed: int = 4,
) -> Dict[str, Any]:
    matrix = delta.numpy().astype(np.float64)
    batch, width, _dim = matrix.shape
    if lengths is None:
        length_np = np.full((batch,), width, dtype=np.int64)
    else:
        length_np = lengths.numpy().astype(np.int64)
    per_user: List[Dict[str, float]] = []
    stacked: List[np.ndarray] = []
    for i in range(batch):
        length = int(length_np[i])
        rows = matrix[i, :length]
        keep = np.linalg.norm(rows, axis=1) > MIN_NORM
        kept = rows[keep]
        if kept.shape[0] < min_changed:
            continue
        spec = spectrum_of(kept, center=True)
        per_user.append(
            {
                "n_changed": float(kept.shape[0]),
                "energy_top1": spec["energy_top1"],
                "energy_top4": spec["energy_top4"],
                "rank90": spec["rank90"],
                "effective_rank": spec["effective_rank"],
            }
        )
        if len(stacked) < 200_000:
            stacked.append(kept)
    packed = np.concatenate(stacked, axis=0) if stacked else np.zeros((0, matrix.shape[-1]))
    return {
        "n_users": len(per_user),
        "per_user": mean_stats(
            per_user,
            ("n_changed", "energy_top1", "energy_top4", "rank90", "effective_rank"),
        ),
        "stacked_changed": spectrum_of(packed, center=True),
    }


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.linewidth": 1.05,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, directory: str, stem: str) -> str:
    os.makedirs(directory, exist_ok=True)
    png = os.path.join(directory, f"{stem}.png")
    pdf = os.path.join(directory, f"{stem}.pdf")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(png, flush=True)
    return png


def plot_all(results: Mapping[str, Any], figure_dir: str) -> None:
    style()
    datasets = [row for row in results["datasets"] if "error" not in row]
    if not datasets:
        return

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for row in datasets:
        spec = row["table"]["strata"]["all_changed"]["centered"]
        ys = spec["cumulative_energy"]
        xs = np.arange(1, len(ys) + 1)
        ax.plot(
            xs,
            ys,
            color=COLORS.get(row["key"], MUTE),
            lw=2.0,
            marker="o",
            ms=3.5,
            markevery=max(1, len(xs) // 10),
            label=f"{row['label']}  (D={int(row['table']['dim'])})",
        )
    ax.axhline(0.90, color=MUTE, ls="--", lw=0.9)
    ax.axhline(0.95, color=MUTE, ls=":", lw=0.9)
    ax.set_xlabel("Rank r")
    ax.set_ylabel("Cumulative energy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title(r"Centered SVD of changed-item $\Delta E$")
    ax.legend(loc="lower right")
    save_fig(fig, figure_dir, "spectrum_cumulative")

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
    for ax, view, title in (
        (axes[0], "raw", r"Raw $\Delta E$ (includes shared shift)"),
        (axes[1], "centered", r"After subtracting mean $\Delta e$"),
    ):
        for row in datasets:
            spec = row["table"]["strata"]["all_changed"][view]
            ys = spec["cumulative_energy"]
            xs = np.arange(1, len(ys) + 1)
            ax.plot(
                xs,
                ys,
                color=COLORS.get(row["key"], MUTE),
                lw=2.0,
                label=row["label"],
            )
        ax.axhline(0.90, color=MUTE, ls="--", lw=0.8)
        ax.set_xlabel("Rank r")
        ax.set_ylabel("Cumulative energy")
        ax.set_ylim(0.0, 1.02)
        ax.set_title(title)
        ax.legend(loc="lower right")
    save_fig(fig, figure_dir, "spectrum_raw_vs_centered")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for row in datasets:
        recon = row["table"]["strata"]["all_changed"]["centered"]["recon_rel"]
        xs = [int(k) for k in recon]
        ys = [recon[str(k)] for k in xs]
        ax.plot(
            xs,
            ys,
            color=COLORS.get(row["key"], MUTE),
            lw=2.0,
            marker="o",
            ms=4.0,
            label=row["label"],
        )
    ax.set_xlabel("Rank r")
    ax.set_ylabel(r"$\|\Delta E - \Delta E_r\|_F / \|\Delta E\|_F$")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Low-rank reconstruction error")
    ax.legend()
    save_fig(fig, figure_dir, "recon_vs_rank")

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    labels = [row["label"] for row in datasets]
    x = np.arange(len(labels))
    width = 0.24
    series = [
        (
            r"Per-step $E_4$",
            [row["table"]["per_step"].get("mean_energy_top4", 0.0) for row in datasets],
            "#2C6EAA",
        ),
        (
            r"Cumulative $E_4$",
            [
                row["table"]["strata"]["all_changed"]["centered"]["energy_top4"]
                for row in datasets
            ],
            "#C45C26",
        ),
        (
            r"Top-1% $E_4$",
            [
                row["table"]["strata"]["top1pct"]["centered"]["energy_top4"]
                for row in datasets
            ],
            "#2E7D4F",
        ),
    ]
    for i, (name, values, color) in enumerate(series):
        ax.bar(x + (i - 1) * width, values, width, color=color, label=name, edgecolor=INK, lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Energy in top-4 singular directions")
    ax.set_title(r"Neither per-step nor accumulated $\Delta E$ is low-rank")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    save_fig(fig, figure_dir, "per_step_vs_cumulative")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    radial = [row["table"]["radial"].get("radial_energy", 0.0) for row in datasets]
    tangent = [row["table"]["radial"].get("tangent_energy", 0.0) for row in datasets]
    affine_e = [row["table"]["affine"].get("explained_energy", 0.0) for row in datasets]
    affine_r2 = [row["table"]["affine"].get("r2", 0.0) for row in datasets]
    axes[0].bar(x - 0.16, radial, 0.32, color="#6B4C9A", label="Radial (∥ e)", edgecolor=INK, lw=0.4)
    axes[0].bar(x + 0.16, tangent, 0.32, color="#C47A2C", label="Tangential", edgecolor=INK, lw=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Energy share")
    axes[0].set_title(r"$\Delta e$ is almost entirely angular")
    axes[0].legend()
    axes[1].bar(x - 0.16, affine_e, 0.32, color="#2C6EAA", label=r"Energy of $e_0A+b$", edgecolor=INK, lw=0.4)
    axes[1].bar(x + 0.16, affine_r2, 0.32, color="#C45C26", label=r"$R^2$ after centering", edgecolor=INK, lw=0.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Fit quality")
    axes[1].set_title(r"Shared affine map does not replace per-item $\Delta e$")
    axes[1].legend()
    save_fig(fig, figure_dir, "radial_and_affine")

    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    width = 0.18
    names = [
        ("all_changed", "All changed"),
        ("ge_p50", r"$\|\Delta e\|\geq p50$"),
        ("ge_p90", r"$\|\Delta e\|\geq p90$"),
        ("top1pct", "Top 1%"),
    ]
    for i, (key, label) in enumerate(names):
        ys = [
            row["table"]["strata"][key]["centered"]["energy_top8"]
            for row in datasets
        ]
        ax.bar(
            x + (i - 1.5) * width,
            ys,
            width,
            label=label,
            color=("#8A8A8A", "#2C6EAA", "#C45C26", "#2E7D4F")[i],
            edgecolor=INK,
            lw=0.35,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Energy in top-8 directions")
    ax.set_title(r"Large $\|\Delta e\|$ residuals are still high-rank")
    ax.legend(ncols=2)
    save_fig(fig, figure_dir, "magnitude_strata")

    user_rows = [row for row in datasets if row.get("user")]
    if user_rows:
        fig, ax = plt.subplots(figsize=(6.2, 3.7))
        ux = np.arange(len(user_rows))
        e4 = [row["user"]["per_user"].get("mean_energy_top4", 0.0) for row in user_rows]
        r90 = [row["user"]["per_user"].get("mean_rank90", 0.0) for row in user_rows]
        ax.bar(ux - 0.16, e4, 0.32, color="#2C6EAA", label=r"Per-user $E_4$", edgecolor=INK, lw=0.4)
        ax2 = ax.twinx()
        ax2.bar(ux + 0.16, r90, 0.32, color="#C45C26", label="Per-user rank@90%", edgecolor=INK, lw=0.4)
        ax.set_xticks(ux)
        ax.set_xticklabels([row["label"] for row in user_rows])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Energy in top-4")
        ax2.set_ylabel("Rank capturing 90% energy")
        ax.set_title(r"Per-user history $\Delta e$ is only moderately low-rank")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left")
        ax2.grid(False)
        save_fig(fig, figure_dir, "user_token_spectrum")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--datasets",
        default="kuairec,kuairand,recflow",
        help="comma-separated keys from the default table, or 'all'",
    )
    result.add_argument(
        "--output-dir",
        default=os.path.join(
            REPO_ROOT,
            "results/paper_figures/background_motivation/item-emb-lowrank",
        ),
    )
    result.add_argument("--step-limit", type=int, default=256)
    result.add_argument("--step-stride", type=int, default=20)
    result.add_argument("--user-deltas", action="store_true")
    result.add_argument("--max-user-samples", type=int, default=1500)
    result.add_argument("--seed", type=int, default=20261014)
    result.add_argument("--plot-only", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    wanted = {part.strip() for part in args.datasets.split(",") if part.strip()}
    if "all" in wanted:
        wanted = {row["key"] for row in DEFAULT_DATASETS}
    os.makedirs(args.output_dir, exist_ok=True)
    fig_dir = os.path.join(args.output_dir, "figs")
    if args.plot_only:
        existing = os.path.join(args.output_dir, "data.json")
        payload = json.load(open(existing))
        plot_all(payload, fig_dir)
        print(f"replot {existing}", flush=True)
        return
    rows: List[Dict[str, Any]] = []
    for spec in DEFAULT_DATASETS:
        if spec["key"] not in wanted:
            continue
        path = repo_path(spec["cache"])
        print("=" * 72, flush=True)
        print(spec["label"], flush=True)
        if not os.path.isfile(path):
            rows.append({"key": spec["key"], "label": spec["label"], "error": f"missing {path}"})
            print(f"  missing {path}", flush=True)
            continue
        load_user = bool(args.user_deltas)
        if spec["key"] == "kuairec":
            load_user = True
        initial, sparse_log, extra = load_walk_pieces(
            path,
            load_user_delta=load_user,
            max_user_samples=args.max_user_samples,
            seed=args.seed,
        )
        table_stats = replay_and_analyze(
            initial,
            sparse_log,
            step_limit=args.step_limit,
            step_stride=args.step_stride,
        )
        user_stats = None
        user_delta = extra.pop("user_delta", None)
        user_lengths = extra.pop("user_lengths", None)
        if user_delta is not None:
            print("  user-token spectrum...", flush=True)
            user_stats = user_token_spectrum(user_delta, user_lengths)
            print(
                f"  users={user_stats['n_users']} "
                f"per-user E@4={user_stats['per_user'].get('mean_energy_top4', 0):.3f} "
                f"rank90={user_stats['per_user'].get('mean_rank90', 0):.1f}",
                flush=True,
            )
        centered = table_stats["strata"]["all_changed"]["centered"]
        print(
            f"  cumulative centered: E@1={centered['energy_top1']:.3f} "
            f"E@4={centered['energy_top4']:.3f} E@8={centered['energy_top8']:.3f} "
            f"rank90={int(centered['rank90'])} eff={centered['effective_rank']:.1f} "
            f"affine={table_stats['affine'].get('explained_energy', 0):.3f} "
            f"radial={table_stats['radial'].get('radial_energy', 0):.3f}",
            flush=True,
        )
        # drop bulky right vectors from the on-disk JSON
        slim_table = json.loads(json.dumps(table_stats))
        for bucket in slim_table["strata"].values():
            for view in bucket.values():
                if isinstance(view, dict):
                    view.pop("singular", None)
        for view in slim_table["checkpoints"].values():
            view.pop("singular", None)
        extra.pop("user_delta", None)
        extra.pop("user_lengths", None)
        row = {
            "key": spec["key"],
            "label": spec["label"],
            "cache": spec["cache"],
            "load": extra,
            "table": slim_table,
            "user": user_stats,
        }
        json_dump(os.path.join(args.output_dir, f"{spec['key']}.json"), row)
        rows.append(row)
        del initial, sparse_log, user_delta, user_lengths

    existing = os.path.join(args.output_dir, "data.json")
    if os.path.isfile(existing) and rows:
        try:
            old = json.load(open(existing))
            merged = {item["key"]: item for item in old.get("datasets", []) if "error" not in item}
            for item in rows:
                merged[item["key"]] = item
            order = [spec["key"] for spec in DEFAULT_DATASETS]
            rows = [merged[key] for key in order if key in merged] + [
                item for key, item in merged.items() if key not in set(order)
            ]
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ranks": list(RANKS),
        "datasets": rows,
    }
    json_dump(os.path.join(args.output_dir, "data.json"), payload)
    plot_all(payload, fig_dir)
    print(f"wrote {os.path.join(args.output_dir, 'data.json')}", flush=True)


if __name__ == "__main__":
    main()
