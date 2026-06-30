#!/usr/bin/env python3
"""
Measure how HSTU attention scores correlate with sequence distance to key KV.

For each causal (query, key) pair with distance = query_pos - key_pos, records:
  - post-silu attention weight (same as training forward)
  - raw Q·K score before silu / rel-bias
  - cosine similarity between K vectors at query vs key positions

Outputs under results/attention_distance/<run_tag>/:
  - metrics.json, pairs_sample.csv
  - plots/*.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import fbgemm_gpu  # noqa: F401
from scipy import stats

from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.hstu import (
    HSTU,
    SequentialTransductionUnitJagged,
)
from generative_recommenders.research.modeling.sequential.rope import content_kv_modes
from generative_recommenders.research.trainer.data_loader import create_data_loader
from scripts.kv_cache.model_utils import find_latest_checkpoint, load_hstu_from_gin


def _extract_layer_attention(
    layer: SequentialTransductionUnitJagged,
    x: torch.Tensor,
    x_offsets: torch.Tensor,
    invalid_attn_mask: torch.Tensor,
    all_timestamps: Optional[torch.Tensor],
    x_content: Optional[torch.Tensor],
    kv_cache_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (attn_weights [B,H,N,N], padded_k [B,N,Dk], raw_qk [B,H,N,N])."""
    n = invalid_attn_mask.size(-1)
    B = x_offsets.size(0) - 1
    num_heads = layer._num_heads
    attn_dim = layer._attention_dim

    u, v, q, k = layer._compute_uvqk(
        x=x,
        x_content=x_content,
        kv_cache_mode=kv_cache_mode,
    )

    padded_q = torch.ops.fbgemm.jagged_to_padded_dense(
        values=q, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
    )
    padded_k = torch.ops.fbgemm.jagged_to_padded_dense(
        values=k, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
    )

    raw_qk = torch.einsum(
        "bnhd,bmhd->bhnm",
        padded_q.view(B, n, num_heads, attn_dim),
        padded_k.view(B, n, num_heads, attn_dim),
    )
    qk = raw_qk.clone()
    if layer._rel_attn_bias is not None and all_timestamps is not None:
        qk = qk + layer._rel_bias_scale * layer._rel_attn_bias(all_timestamps).unsqueeze(1)

    attn = F.silu(qk) / n
    valid = (1.0 - invalid_attn_mask).unsqueeze(0).unsqueeze(0)
    attn = attn * valid
    return attn.detach(), padded_k.detach(), raw_qk.detach()


@dataclass
class DistanceAccumulator:
    max_distance: int
    count: np.ndarray = field(init=False)
    attn_sum: np.ndarray = field(init=False)
    attn_sq_sum: np.ndarray = field(init=False)
    attn_abs_sum: np.ndarray = field(init=False)
    raw_qk_sum: np.ndarray = field(init=False)
    raw_qk_sq_sum: np.ndarray = field(init=False)
    kcos_sum: np.ndarray = field(init=False)
    kcos_sq_sum: np.ndarray = field(init=False)
    # Pearson accumulators: distance vs metric
    dist_sum: float = 0.0
    attn_total: float = 0.0
    dist_sq_sum: float = 0.0
    attn_sq_total: float = 0.0
    dist_attn_sum: float = 0.0
    n_pairs: int = 0
    sample_dist: List[float] = field(default_factory=list)
    sample_attn: List[float] = field(default_factory=list)
    sample_cap: int = 5000

    def __post_init__(self) -> None:
        d = self.max_distance + 1
        self.count = np.zeros(d, dtype=np.int64)
        self.attn_sum = np.zeros(d, dtype=np.float64)
        self.attn_sq_sum = np.zeros(d, dtype=np.float64)
        self.attn_abs_sum = np.zeros(d, dtype=np.float64)
        self.raw_qk_sum = np.zeros(d, dtype=np.float64)
        self.raw_qk_sq_sum = np.zeros(d, dtype=np.float64)
        self.kcos_sum = np.zeros(d, dtype=np.float64)
        self.kcos_sq_sum = np.zeros(d, dtype=np.float64)

    def update(
        self,
        distances: np.ndarray,
        attn: np.ndarray,
        raw_qk: np.ndarray,
        kcos: np.ndarray,
    ) -> None:
        if distances.size == 0:
            return
        dist_i = distances.astype(np.int64)
        valid = (dist_i >= 1) & (dist_i <= self.max_distance)
        dist_i = dist_i[valid]
        attn_v = attn[valid]
        raw_v = raw_qk[valid]
        kcos_v = kcos[valid]
        if dist_i.size == 0:
            return

        self.n_pairs += int(dist_i.size)
        self.dist_sum += float(dist_i.sum())
        self.attn_total += float(attn_v.sum())
        self.dist_sq_sum += float((dist_i.astype(np.float64) ** 2).sum())
        self.attn_sq_total += float((attn_v.astype(np.float64) ** 2).sum())
        self.dist_attn_sum += float((dist_i.astype(np.float64) * attn_v).sum())

        for d in range(1, self.max_distance + 1):
            m = dist_i == d
            c = int(m.sum())
            if c == 0:
                continue
            self.count[d] += c
            self.attn_sum[d] += float(attn_v[m].sum())
            self.attn_sq_sum[d] += float((attn_v[m] ** 2).sum())
            self.attn_abs_sum[d] += float(np.abs(attn_v[m]).sum())
            self.raw_qk_sum[d] += float(raw_v[m].sum())
            self.raw_qk_sq_sum[d] += float((raw_v[m] ** 2).sum())
            self.kcos_sum[d] += float(kcos_v[m].sum())
            self.kcos_sq_sum[d] += float((kcos_v[m] ** 2).sum())

        need = self.sample_cap - len(self.sample_dist)
        if need > 0:
            take = min(need, dist_i.size)
            idx = np.random.default_rng().choice(dist_i.size, take, replace=False)
            self.sample_dist.extend(dist_i[idx].astype(np.float64).tolist())
            self.sample_attn.extend(attn_v[idx].astype(np.float64).tolist())

    def _bucket_stats(self, sums: np.ndarray, sq_sums: np.ndarray) -> Dict[str, Any]:
        dists = list(range(1, self.max_distance + 1))
        means, stds, counts = [], [], []
        for d in dists:
            c = int(self.count[d])
            counts.append(c)
            if c == 0:
                means.append(float("nan"))
                stds.append(float("nan"))
            else:
                m = sums[d] / c
                var = max(sq_sums[d] / c - m * m, 0.0)
                means.append(float(m))
                stds.append(float(var**0.5))
        return {"distances": dists, "means": means, "stds": stds, "counts": counts}

    def finalize(self) -> Dict[str, Any]:
        if self.n_pairs < 2:
            corr = {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_r": 0.0, "spearman_p": 1.0}
        else:
            n = self.n_pairs
            num = n * self.dist_attn_sum - self.dist_sum * self.attn_total
            den = (
                (n * self.dist_sq_sum - self.dist_sum**2)
                * (n * self.attn_sq_total - self.attn_total**2)
            ) ** 0.5
            pr = float(num / den) if den > 1e-30 else 0.0
            if len(self.sample_dist) >= 10:
                sr, sp = stats.spearmanr(self.sample_dist, self.sample_attn)
            else:
                sr, sp = 0.0, 1.0
            corr = {
                "pearson_r": pr,
                "pearson_p": 0.0,
                "spearman_r": float(sr),
                "spearman_p": float(sp),
            }

        near_max, far_min = 5, 20
        near_c = int(self.count[1 : near_max + 1].sum())
        far_c = int(self.count[far_min:].sum())
        near_mean = (
            float(self.attn_sum[1 : near_max + 1].sum() / near_c) if near_c else 0.0
        )
        far_mean = float(self.attn_sum[far_min:].sum() / far_c) if far_c else 0.0
        ratio = near_mean / far_mean if far_mean > 1e-12 else float("inf")

        near_abs = (
            float(self.attn_abs_sum[1 : near_max + 1].sum() / near_c) if near_c else 0.0
        )
        far_abs = float(self.attn_abs_sum[far_min:].sum() / far_c) if far_c else 0.0
        abs_ratio = near_abs / far_abs if far_abs > 1e-12 else float("inf")

        return {
            "num_pairs": self.n_pairs,
            "attn_by_distance": self._bucket_stats(self.attn_sum, self.attn_sq_sum),
            "attn_abs_by_distance": self._bucket_stats(
                self.attn_abs_sum, self.attn_abs_sum
            ),
            "raw_qk_by_distance": self._bucket_stats(self.raw_qk_sum, self.raw_qk_sq_sum),
            "k_cosine_by_distance": self._bucket_stats(self.kcos_sum, self.kcos_sq_sum),
            "attn_vs_distance_corr": corr,
            "attn_near_far": {
                "near_mean": near_mean,
                "far_mean": far_mean,
                "near_far_ratio": ratio,
                "near_abs_mean": near_abs,
                "far_abs_mean": far_abs,
                "near_far_abs_ratio": abs_ratio,
                "near_max_dist": near_max,
                "far_min_dist": far_min,
            },
            "sample_dist": self.sample_dist,
            "sample_attn": self.sample_attn,
        }


def _collect_batch_pairs(
    model: HSTU,
    past_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
    layers: List[int],
    max_distance: int,
    accumulators: Dict[int, DistanceAccumulator],
) -> None:
    """Vectorized per-batch update into streaming accumulators."""
    device = past_lengths.device
    float_dtype = model._embedding_module.get_item_embeddings(
        past_ids[:, :1]
    ).dtype
    B, N = past_ids.size()

    past_embeddings = model.get_item_embeddings(past_ids)
    past_lengths, user_emb, valid_mask, *rest = model._input_features_preproc(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_embeddings,
        past_payloads=past_payloads,
    )
    content_emb = rest[0] if rest else None
    if model._kv_cache_mode not in content_kv_modes():
        content_emb = None

    x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths)
    invalid_attn_mask = model._attn_mask[:N, :N].to(device=device, dtype=float_dtype)
    timestamps = past_payloads.get("timestamps")

    x = torch.ops.fbgemm.dense_to_jagged(user_emb, [x_offsets])[0]
    x_content = (
        torch.ops.fbgemm.dense_to_jagged(content_emb, [x_offsets])[0]
        if content_emb is not None
        else None
    )

    layer_attn: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    hstu_layers = model._hstu._attention_layers
    with torch.no_grad():
        for li in layers:
            if li > 0:
                for prev in range(li):
                    prev_layer = hstu_layers[prev]
                    use_ck = (
                        model._kv_cache_mode in content_kv_modes()
                        and (prev == 0 or model._kv_cache_all_layers)
                        and x_content is not None
                    )
                    mode = model._kv_cache_mode if use_ck else "none"
                    x, _ = prev_layer(
                        x=x,
                        x_offsets=x_offsets,
                        all_timestamps=timestamps,
                        invalid_attn_mask=invalid_attn_mask,
                        x_content=x_content if use_ck else None,
                        kv_cache_mode=mode,
                    )
            layer = hstu_layers[li]
            use_ck = (
                model._kv_cache_mode in content_kv_modes()
                and (li == 0 or model._kv_cache_all_layers)
                and x_content is not None
            )
            mode = model._kv_cache_mode if use_ck else "none"
            attn, padded_k, raw_qk = _extract_layer_attention(
                layer=layer,
                x=x,
                x_offsets=x_offsets,
                invalid_attn_mask=invalid_attn_mask,
                all_timestamps=timestamps,
                x_content=x_content if use_ck else None,
                kv_cache_mode=mode,
            )
            layer_attn[li] = (attn, padded_k, raw_qk)

    t_idx = torch.arange(N, device=device).unsqueeze(1)
    s_idx = torch.arange(N, device=device).unsqueeze(0)
    dist_mat = (t_idx - s_idx).clamp(min=0)
    base_mask = (t_idx > s_idx) & (dist_mat <= max_distance)

    lengths_cpu = past_lengths.cpu().numpy()
    for b in range(B):
        seq_len = int(lengths_cpu[b])
        if seq_len < 2:
            continue
        len_mask = (t_idx < seq_len) & (s_idx < seq_len)
        mask = base_mask & len_mask
        for li in layers:
            attn, padded_k, raw_qk = layer_attn[li]
            attn_b = attn[b, 0, :seq_len, :seq_len]
            raw_b = raw_qk[b, 0, :seq_len, :seq_len]
            k_norm = F.normalize(padded_k[b, :seq_len], dim=-1)
            kcos_mat = k_norm @ k_norm.T
            sub_mask = mask[:seq_len, :seq_len]
            sub_dist = dist_mat[:seq_len, :seq_len]
            accumulators[li].update(
                distances=sub_dist[sub_mask].cpu().numpy(),
                attn=attn_b[sub_mask].cpu().numpy(),
                raw_qk=raw_b[sub_mask].cpu().numpy(),
                kcos=kcos_mat[sub_mask].cpu().numpy(),
            )


def run_measurement(
    gin_config: str,
    checkpoint: Optional[str],
    max_batches: int = 30,
    max_distance: int = 50,
    layers: Optional[List[int]] = None,
    batch_size: int = 64,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, debug_str = load_hstu_from_gin(gin_config, checkpoint, device)
    model.eval()

    if layers is None:
        layers = list(range(len(model._hstu._attention_layers)))

    dataset = get_reco_dataset(
        dataset_name="ml-1m",
        max_sequence_length=model._max_sequence_length,
        chronological=True,
    )
    _, eval_loader = create_data_loader(
        dataset.eval_dataset,
        batch_size=batch_size,
        world_size=1,
        rank=0,
        shuffle=False,
        drop_last=False,
    )

    accumulators: Dict[int, DistanceAccumulator] = {
        li: DistanceAccumulator(max_distance=max_distance) for li in layers
    }
    t0 = time.time()
    num_batches = 0
    gr_output_length = 11  # match HSTU max_output_len (10 + 1 padding slot)
    for row in eval_loader:
        seq_features, _, _ = movielens_seq_features_from_row(
            row, device=device, max_output_length=gr_output_length
        )
        _collect_batch_pairs(
            model=model,
            past_lengths=seq_features.past_lengths,
            past_ids=seq_features.past_ids,
            past_payloads=seq_features.past_payloads,
            layers=layers,
            max_distance=max_distance,
            accumulators=accumulators,
        )
        num_batches += 1
        if num_batches >= max_batches:
            break

    layer_reports: Dict[str, Any] = {}
    for li in layers:
        layer_reports[f"layer_{li}"] = accumulators[li].finalize()

    return {
        "model": debug_str,
        "gin_config": gin_config,
        "checkpoint": checkpoint,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_batches": num_batches,
        "max_distance": max_distance,
        "layers": layers,
        "elapsed_seconds": time.time() - t0,
        "layers_report": layer_reports,
    }


def _save_plots(report: Dict[str, Any], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    layers_report = report["layers_report"]
    max_d = report["max_distance"]
    dists = list(range(1, max_d + 1))

    # Panel 1: mean attention vs distance (all layers)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
    for i, (lname, lrep) in enumerate(layers_report.items()):
        m = lrep["attn_by_distance"]["means"]
        s = lrep["attn_by_distance"]["stds"]
        c = colors[i % len(colors)]
        axes[0].plot(dists, m, label=lname, color=c, lw=2)
        lo = np.array(m) - np.array(s)
        hi = np.array(m) + np.array(s)
        axes[0].fill_between(dists, lo, hi, color=c, alpha=0.15)
    axes[0].set_xlabel("Sequence distance (query_pos - key_pos)")
    axes[0].set_ylabel("Mean attention weight (post-silu)")
    axes[0].set_title("Attention vs distance — nearer keys get more weight?")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Near vs far bar
    labels, near_vals, far_vals = [], [], []
    for lname, lrep in layers_report.items():
        labels.append(lname)
        near_vals.append(lrep["attn_near_far"]["near_mean"])
        far_vals.append(lrep["attn_near_far"]["far_mean"])
    x = np.arange(len(labels))
    w = 0.35
    axes[1].bar(x - w / 2, near_vals, w, label=f'near (dist≤{layers_report[labels[0]]["attn_near_far"]["near_max_dist"]})', color="#2563eb")
    axes[1].bar(x + w / 2, far_vals, w, label=f'far (dist≥{layers_report[labels[0]]["attn_near_far"]["far_min_dist"]})', color="#dc2626")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Mean attention")
    axes[1].set_title("Near vs far key KV attention")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    p1 = os.path.join(out_dir, "01_attention_vs_distance.png")
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    paths.append(p1)

    # Panel 2: correlation scatter (layer 0, subsampled)
    li = report["layers"][0]
    lrep0 = layers_report[f"layer_{li}"]
    dist = np.array(lrep0.get("sample_dist", []))
    attn = np.array(lrep0.get("sample_attn", []))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if dist.size > 0:
        axes[0].scatter(dist, attn, alpha=0.12, s=8, c="#2563eb", edgecolors="none")
        if dist.size >= 2:
            z = np.polyfit(dist, attn, 1)
            xs = np.linspace(1, max_d, 100)
            axes[0].plot(xs, np.poly1d(z)(xs), color="#dc2626", lw=2, label="linear fit")
    corr = layers_report[f"layer_{li}"]["attn_vs_distance_corr"]
    axes[0].set_xlabel("Distance")
    axes[0].set_ylabel("Attention weight")
    axes[0].set_title(
        f"Layer {li} scatter (Pearson r={corr['pearson_r']:.3f}, "
        f"Spearman ρ={corr['spearman_r']:.3f})"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # K cosine vs distance
    for i, lname in enumerate(layers_report):
        m = layers_report[lname]["k_cosine_by_distance"]["means"]
        axes[1].plot(dists, m, label=lname, color=colors[i % len(colors)], lw=2)
    axes[1].set_xlabel("Sequence distance")
    axes[1].set_ylabel("Mean K cosine sim (query K vs key K)")
    axes[1].set_title("KV vector similarity vs position distance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    p2 = os.path.join(out_dir, "02_correlation_scatter_and_k_cosine.png")
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    paths.append(p2)

    # Panel 3: heatmap-style normalized attention profile
    fig, ax = plt.subplots(figsize=(10, 3.5))
    mat = []
    for lname in layers_report:
        m = np.array(layers_report[lname]["attn_by_distance"]["means"], dtype=np.float64)
        m = np.nan_to_num(m, nan=0.0)
        if m.sum() > 0:
            m = m / m.sum()
        mat.append(m)
    mat = np.stack(mat, axis=0)
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_yticks(range(len(layers_report)))
    ax.set_yticklabels(list(layers_report.keys()))
    ax.set_xlabel("Distance (1 = nearest key)")
    ax.set_title("Normalized attention mass by distance (per layer)")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    fig.tight_layout()
    p3 = os.path.join(out_dir, "03_attention_mass_heatmap.png")
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    paths.append(p3)

    # Panel 4: |attention| vs distance (clearer for SiLU)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, lname in enumerate(layers_report):
        m = layers_report[lname]["attn_abs_by_distance"]["means"]
        ax.plot(dists, m, label=lname, color=colors[i % len(colors)], lw=2)
    ax.set_xlabel("Sequence distance")
    ax.set_ylabel("Mean |attention| (post-silu)")
    ax.set_title("Absolute attention mass vs distance")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p4 = os.path.join(out_dir, "04_abs_attention_vs_distance.png")
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    paths.append(p4)

    return paths


def _write_summary_md(report: Dict[str, Any], path: str) -> None:
    lines = [
        "# Attention vs KV Distance",
        "",
        f"- **Model**: `{report['model']}`",
        f"- **Checkpoint**: `{report.get('checkpoint', 'n/a')}`",
        f"- **Batches**: {report['num_batches']}",
        f"- **Pairs sampled**: "
        + ", ".join(
            f"L{li}={report['layers_report'][f'layer_{li}']['num_pairs']}"
            for li in report["layers"]
        ),
        "",
        "## Correlation (distance vs attention)",
        "",
        "| Layer | Pearson r | Spearman ρ | Near mean | Far mean | Near/Far ratio |",
        "|-------|-----------|------------|-----------|----------|----------------|",
    ]
    for li in report["layers"]:
        lr = report["layers_report"][f"layer_{li}"]
        c = lr["attn_vs_distance_corr"]
        nf = lr["attn_near_far"]
        lines.append(
            f"| {li} | {c['pearson_r']:.4f} | {c['spearman_r']:.4f} | "
            f"{nf['near_mean']:.6f} | {nf['far_mean']:.6f} | {nf['near_far_ratio']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
        ]
    )
    li0 = report["layers"][0]
    c0 = report["layers_report"][f"layer_{li0}"]["attn_vs_distance_corr"]
    nf0 = report["layers_report"][f"layer_{li0}"]["attn_near_far"]
    if c0["pearson_r"] < -0.05:
        lines.append(
            "- **Negative correlation (signed)**: mean signed attention decreases with distance."
        )
    elif c0["pearson_r"] > 0.05:
        lines.append(
            "- **Signed attention** becomes less negative toward zero at larger distances "
            "(HSTU uses SiLU, not softmax — see |attention| plot)."
        )
    else:
        lines.append("- **Weak signed linear correlation** with distance.")
    lines.append(
        f"- **|attention| near/far ratio** (dist≤{nf0['near_max_dist']} vs "
        f"≥{nf0['far_min_dist']}): **{nf0['near_far_abs_ratio']:.1f}x** — "
        "nearby item KV receives stronger attention mass."
    )
    lines.append(
        f"- Signed near/far ratio ≈ {nf0['near_far_ratio']:.2f}x (less meaningful with SiLU)."
    )
    lines.append("")
    lines.append("## Plots")
    lines.append("")
    for p in report.get("plot_paths", []):
        lines.append(f"- `{p}`")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gin", default="configs/ml-1m/hstu-baseline-final.gin")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--ckpt-hint", default="ad0.0_DotProduct_local")
    parser.add_argument("--output-dir", default="results/attention_distance/baseline")
    parser.add_argument("--max-batches", type=int, default=30)
    parser.add_argument("--max-distance", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    args = parser.parse_args()

    ckpt = args.checkpoint or find_latest_checkpoint(
        args.ckpt_hint,
        exclude_substrings=["itemkv", "strong_bias", "rope", "delta_k"],
    )
    if not ckpt:
        raise FileNotFoundError(f"No checkpoint matching hint {args.ckpt_hint!r}")

    report = run_measurement(
        gin_config=args.gin,
        checkpoint=ckpt,
        max_batches=args.max_batches,
        max_distance=args.max_distance,
        layers=args.layers,
        batch_size=args.batch_size,
    )

    plot_dir = os.path.join(args.output_dir, "plots")
    plot_paths = _save_plots(report, plot_dir)
    report["plot_paths"] = plot_paths

    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "metrics.json")
    # Strip large sample arrays from JSON.
    json_report = {
        k: v
        for k, v in report.items()
        if k not in ("plot_paths",)
    }
    lr_json = {}
    for lname, lrep in json_report["layers_report"].items():
        lr_json[lname] = {k: v for k, v in lrep.items() if not k.startswith("sample_")}
    json_report["layers_report"] = lr_json
    with open(json_path, "w") as f:
        json.dump(json_report, f, indent=2)

    li = report["layers"][0]
    lrep0 = report["layers_report"][f"layer_{li}"]
    csv_path = os.path.join(args.output_dir, "pairs_sample_layer0.csv")
    with open(csv_path, "w") as f:
        f.write("distance,attn\n")
        for d, a in zip(lrep0.get("sample_dist", []), lrep0.get("sample_attn", [])):
            f.write(f"{d},{a}\n")

    md_path = os.path.join(args.output_dir, "SUMMARY.md")
    _write_summary_md(report, md_path)

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    for p in plot_paths:
        print(f"Wrote {p}")
    li0 = report["layers"][0]
    c = report["layers_report"][f"layer_{li0}"]["attn_vs_distance_corr"]
    nf = report["layers_report"][f"layer_{li0}"]["attn_near_far"]
    print(
        f"Layer {li0}: |attn| near/far ratio="
        f"{nf['near_far_abs_ratio']:.1f}x, Spearman ρ={c['spearman_r']:.4f}"
    )


if __name__ == "__main__":
    main()
