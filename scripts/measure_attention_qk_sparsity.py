#!/usr/bin/env python3
"""
Extract HSTU Q·K attention maps and measure Attention Sparsity.

Outputs under --output-dir:
  - metrics.json          sparsity stats per layer
  - plots/heatmap_layer{L}_sample{i}.png   Q×K heatmap (x=key, y=query)
  - plots/heatmap_layer{L}_mean_abs.png    mean |A| over sequences
  - plots/sparsity_summary.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import gin
import fbgemm_gpu  # noqa: F401

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    LocalEmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.hstu import (
    HSTU,
    SequentialTransductionUnitJagged,
)
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)


def load_hstu(gin_config: str, checkpoint: str, device: torch.device) -> Tuple[HSTU, str]:
    gin.clear_config()
    gin.parse_config_file(gin_config)
    dataset_name = gin.query_parameter("train_fn.dataset_name") or "ml-1m"
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    item_dim = gin.query_parameter("train_fn.item_embedding_dim") or 50
    dropout = gin.query_parameter("train_fn.dropout_rate") or 0.2
    gr_output_length = 10

    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_seq,
        chronological=True,
    )
    emb = LocalEmbeddingModule(num_items=dataset.max_item_id, item_embedding_dim=item_dim)
    interaction_module, _ = get_similarity_function(
        module_type=gin.query_parameter("train_fn.interaction_module_type") or "DotProduct",
        query_embedding_dim=item_dim,
        item_embedding_dim=item_dim,
    )
    preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
        max_sequence_len=max_seq + gr_output_length + 1,
        embedding_dim=item_dim,
        dropout_rate=dropout,
    )
    postproc = L2NormEmbeddingPostprocessor(embedding_dim=item_dim, eps=1e-6)
    model = get_sequential_encoder(
        module_type="HSTU",
        max_sequence_length=max_seq,
        max_output_length=gr_output_length + 1,
        embedding_module=emb,
        interaction_module=interaction_module,
        input_preproc_module=preproc,
        output_postproc_module=postproc,
        verbose=False,
    )
    assert isinstance(model, HSTU)
    model = model.to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, model.debug_str()


def extract_layer_attn(
    layer: SequentialTransductionUnitJagged,
    x: torch.Tensor,
    x_offsets: torch.Tensor,
    invalid_attn_mask: torch.Tensor,
    all_timestamps: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (attn [B,H,N,N], raw_qk [B,H,N,N]). attn = silu(qk[+RAB])/N * mask."""
    n = invalid_attn_mask.size(-1)
    B = x_offsets.size(0) - 1
    num_heads = layer._num_heads
    attn_dim = layer._attention_dim

    normed_x = layer._norm_input(x)
    mm = torch.mm(normed_x, layer._uvqk)
    if layer._linear_activation == "silu":
        mm = F.silu(mm)
    _, _, q, k = torch.split(
        mm,
        [
            layer._linear_dim * num_heads,
            layer._linear_dim * num_heads,
            attn_dim * num_heads,
            attn_dim * num_heads,
        ],
        dim=1,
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
    qk = raw_qk
    if layer._rel_attn_bias is not None and all_timestamps is not None:
        qk = qk + layer._rel_attn_bias(all_timestamps).unsqueeze(1)
    attn = F.silu(qk) / float(n)
    # research path: invalid_attn_mask == 1 on visible (causal) positions
    attn = attn * invalid_attn_mask.unsqueeze(0).unsqueeze(0)
    return attn.detach(), raw_qk.detach()


def row_sparsity_stats(abs_row: np.ndarray) -> Dict[str, float]:
    """Sparsity stats on one query's |attention| over valid keys."""
    a = abs_row.astype(np.float64)
    a = a[a > 0] if False else a  # keep zeros for length; filter tiny later
    n = a.size
    if n == 0 or a.sum() <= 0:
        return {
            "entropy": 0.0,
            "normalized_entropy": 0.0,
            "sparsity_1_minus_norm_entropy": 1.0,
            "hoyer": 1.0,
            "gini": 1.0,
            "top10pct_mass": 1.0,
            "top1_mass": 1.0,
            "effective_n": 0.0,
            "n_keys": float(n),
        }
    p = a / a.sum()
    # entropy / effective n
    logp = np.where(p > 0, np.log(p + 1e-12), 0.0)
    ent = float(-(p * logp).sum())
    max_ent = float(np.log(n)) if n > 1 else 1.0
    norm_ent = ent / max_ent if max_ent > 0 else 0.0
    eff_n = float(np.exp(ent))
    # Hoyer sparsity in [0,1]
    l1 = float(np.abs(a).sum())
    l2 = float(np.sqrt((a * a).sum()))
    if l2 <= 0 or n <= 1:
        hoyer = 1.0
    else:
        hoyer = (np.sqrt(n) - l1 / l2) / (np.sqrt(n) - 1.0)
    # Gini
    sorted_a = np.sort(a)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2 * (idx * sorted_a).sum()) / (n * sorted_a.sum()) - (n + 1) / n)
    # top mass
    k10 = max(1, int(np.ceil(0.1 * n)))
    top = np.sort(a)[::-1]
    top10 = float(top[:k10].sum() / a.sum())
    top1 = float(top[0] / a.sum())
    return {
        "entropy": ent,
        "normalized_entropy": norm_ent,
        "sparsity_1_minus_norm_entropy": 1.0 - norm_ent,
        "hoyer": float(hoyer),
        "gini": gini,
        "top10pct_mass": top10,
        "top1_mass": top1,
        "effective_n": eff_n,
        "n_keys": float(n),
    }


def plot_heatmap(
    mat: np.ndarray,
    path: str,
    title: str,
    cmap: str = "Blues",
    use_abs: bool = True,
) -> None:
    """White = low influence, dark blue = high influence."""
    data = np.abs(mat).astype(np.float64) if use_abs else mat.astype(np.float64)
    # mask causal-invalid (future) keys as white
    L = data.shape[0]
    masked = data.copy()
    triu = np.triu_indices(L, k=1)
    masked[triu] = np.nan
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="white")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(
        masked,
        aspect="equal",
        origin="upper",
        cmap=cmap_obj,
        interpolation="nearest",
    )
    ax.set_xlabel("Key position")
    ax.set_ylabel("Query position")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    plt.close("all")


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device} host={os.uname().nodename}", flush=True)
    model, debug_str = load_hstu(args.gin, args.checkpoint, device)
    print(f"model={debug_str}", flush=True)

    gin.clear_config()
    gin.parse_config_file(args.gin)
    dataset_name = gin.query_parameter("train_fn.dataset_name") or "ml-1m"
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_seq,
        chronological=True,
    )
    loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    layers = args.layers
    if layers is None:
        layers = list(range(len(model._hstu._attention_layers)))

    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Accumulators — keep memory bounded
    sparsity_sum: Dict[int, Dict[str, float]] = {li: {} for li in layers}
    sparsity_sumsq: Dict[int, Dict[str, float]] = {li: {} for li in layers}
    sparsity_count: Dict[int, int] = {li: 0 for li in layers}
    W = args.heatmap_size
    mean_abs_sum = {li: np.zeros((W, W), dtype=np.float64) for li in layers}
    mean_abs_cnt = {li: np.zeros((W, W), dtype=np.float64) for li in layers}
    sample_heatmaps: Dict[int, List[bool]] = {li: [] for li in layers}
    n_users = 0
    n_batches = 0
    sparsity_stride = max(1, int(args.sparsity_stride))
    max_sparsity_rows = int(args.max_sparsity_rows)
    max_sample_len = int(args.max_sample_len)

    for row in loader:
        if n_batches >= args.max_batches:
            break
        seq_features, _, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        past_lengths = seq_features.past_lengths
        past_ids = seq_features.past_ids
        B, N = past_ids.size()
        float_dtype = model.get_item_embeddings(past_ids[:, :1]).dtype

        past_embeddings = model.get_item_embeddings(past_ids)
        past_lengths, user_emb, _ = model._input_features_preproc(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=seq_features.past_payloads,
        )
        x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths)
        invalid_attn_mask = (1.0 - model._attn_mask.to(device=device, dtype=float_dtype))[
            :N, :N
        ]
        timestamps = seq_features.past_payloads.get("timestamps")
        x = torch.ops.fbgemm.dense_to_jagged(user_emb, [x_offsets])[0]
        lengths = past_lengths.detach().cpu().tolist()
        hstu_layers = model._hstu._attention_layers
        layer_set = set(layers)
        x_cur = x
        for li, layer in enumerate(hstu_layers):
            if li in layer_set:
                attn, _raw = extract_layer_attn(
                    layer=layer,
                    x=x_cur,
                    x_offsets=x_offsets,
                    invalid_attn_mask=invalid_attn_mask,
                    all_timestamps=timestamps,
                )  # [B,H,N,N]
                # only head 0; keep on GPU, move per-sample crops
                attn_h = attn[:, 0]
                for b in range(B):
                    L = int(lengths[b])
                    if L < 4:
                        continue
                    if li == layers[0]:
                        n_users += 1
                    L2 = min(L, W)
                    A_w = attn_h[b, :L2, :L2].detach().float().cpu().numpy()
                    mean_abs_sum[li][:L2, :L2] += np.abs(A_w)
                    for q in range(L2):
                        mean_abs_cnt[li][q, : q + 1] += 1.0

                    # sparsity: subsample queries to bound memory/CPU
                    if sparsity_count[li] < max_sparsity_rows:
                        A_full = None
                        for q in range(1, L, sparsity_stride):
                            if sparsity_count[li] >= max_sparsity_rows:
                                break
                            if A_full is None:
                                # only fetch needed rows lazily
                                A_full = (
                                    attn_h[b, :L, :L].detach().float().cpu().numpy()
                                )
                            st = row_sparsity_stats(np.abs(A_full[q, : q + 1]))
                            for k, v in st.items():
                                sparsity_sum[li][k] = sparsity_sum[li].get(k, 0.0) + v
                                sparsity_sumsq[li][k] = (
                                    sparsity_sumsq[li].get(k, 0.0) + v * v
                                )
                            sparsity_count[li] += 1
                        del A_full

                    if (
                        L >= args.min_sample_len
                        and len(sample_heatmaps[li]) < args.num_sample_heatmaps
                    ):
                        Ls = min(L, max_sample_len)
                        mat = (
                            attn_h[b, :Ls, :Ls]
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                        i = len(sample_heatmaps[li])
                        # plot immediately to avoid holding many large matrices
                        plot_heatmap(
                            mat,
                            os.path.join(
                                plot_dir, f"heatmap_layer{li}_sample{i}_abs.png"
                            ),
                            title=f"Layer {li} |A|  (sample {i}, L={mat.shape[0]})",
                            use_abs=True,
                        )
                        plot_heatmap(
                            mat,
                            os.path.join(
                                plot_dir, f"heatmap_layer{li}_sample{i}_signed.png"
                            ),
                            title=f"Layer {li} A=silu(QK)/N  (sample {i}, L={mat.shape[0]})",
                            cmap="RdBu_r",
                            use_abs=False,
                        )
                        sample_heatmaps[li].append(True)  # placeholder count only
                        del mat
                        plt.close("all")
                del attn, attn_h, _raw

            # advance hidden state for next layer
            x_cur, _ = layer(
                x=x_cur,
                x_offsets=x_offsets,
                all_timestamps=timestamps,
                invalid_attn_mask=invalid_attn_mask,
            )

        del x, x_cur, user_emb, past_embeddings
        n_batches += 1
        if n_batches % 5 == 0:
            print(f"  batch {n_batches}/{args.max_batches}, users={n_users}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate sparsity + mean heatmaps (samples already written)
    layers_report: Dict[str, Any] = {}
    layer_mean_abs: Dict[int, np.ndarray] = {}
    for li in layers:
        n = sparsity_count[li]
        if n == 0:
            continue
        agg = {k: sparsity_sum[li][k] / n for k in sparsity_sum[li]}
        agg_std = {
            f"{k}_std": float(
                np.sqrt(
                    max(
                        sparsity_sumsq[li][k] / n - (sparsity_sum[li][k] / n) ** 2,
                        0.0,
                    )
                )
            )
            for k in sparsity_sum[li]
        }
        layers_report[f"layer_{li}"] = {
            "num_query_rows": n,
            "mean": agg,
            "std": agg_std,
        }

        # mean |A| heatmap — white=low, dark blue=high
        cnt = np.maximum(mean_abs_cnt[li], 1.0)
        mean_abs = mean_abs_sum[li] / cnt
        triu = np.triu_indices(W, k=1)
        mean_abs[triu] = np.nan
        blues = plt.get_cmap("Blues").copy()
        blues.set_bad(color="white")
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        im = ax.imshow(
            mean_abs,
            aspect="equal",
            origin="upper",
            cmap=blues,
            interpolation="nearest",
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_title(f"Layer {li} mean |attention| (first {W} positions)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, f"heatmap_layer{li}_mean_abs.png"), dpi=120
        )
        plt.close(fig)
        np.save(os.path.join(plot_dir, f"heatmap_layer{li}_mean_abs.npy"), mean_abs)
        layer_mean_abs[li] = mean_abs

    # All-layers panel (shared + per-layer scale) and cross-layer mean
    if layer_mean_abs:
        blues = plt.get_cmap("Blues").copy()
        blues.set_bad(color="white")
        stack = np.stack([layer_mean_abs[li] for li in layers if li in layer_mean_abs], axis=0)
        # shared vmax over finite values
        finite = stack[np.isfinite(stack)]
        shared_vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
        shared_vmax = max(shared_vmax, 1e-12)

        n_show = stack.shape[0]
        fig, axes = plt.subplots(1, n_show, figsize=(3.4 * n_show, 3.6))
        if n_show == 1:
            axes = [axes]
        for ax, li, mat in zip(axes, [li for li in layers if li in layer_mean_abs], stack):
            im = ax.imshow(
                mat,
                aspect="equal",
                origin="upper",
                cmap=blues,
                interpolation="nearest",
                vmin=0.0,
                vmax=shared_vmax,
            )
            ax.set_title(f"L{li}")
            ax.set_xlabel("Key")
            ax.set_ylabel("Query")
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
        fig.suptitle(
            f"All layers mean |A| (shared scale, vmax=p99={shared_vmax:.4g})",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_all_layers_mean_abs_shared.png"), dpi=140
        )
        plt.close(fig)

        # per-layer own scale (pattern compare)
        fig, axes = plt.subplots(1, n_show, figsize=(3.4 * n_show, 3.6))
        if n_show == 1:
            axes = [axes]
        for ax, li, mat in zip(axes, [li for li in layers if li in layer_mean_abs], stack):
            m = mat[np.isfinite(mat)]
            vmax = float(np.percentile(m, 99)) if m.size else 1.0
            im = ax.imshow(
                mat,
                aspect="equal",
                origin="upper",
                cmap=blues,
                interpolation="nearest",
                vmin=0.0,
                vmax=max(vmax, 1e-12),
            )
            ax.set_title(f"L{li}")
            ax.set_xlabel("Key")
            ax.set_ylabel("Query")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("All layers mean |A| (per-layer scale)", fontsize=11)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_all_layers_mean_abs_panel.png"), dpi=140
        )
        plt.close(fig)

        # cross-layer mean of |A|
        cross = np.nanmean(stack, axis=0)
        np.save(os.path.join(plot_dir, "heatmap_cross_layer_mean_abs.npy"), cross)
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        im = ax.imshow(
            cross,
            aspect="equal",
            origin="upper",
            cmap=blues,
            interpolation="nearest",
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_title(f"Cross-layer mean |A| over L{layers[0]}–L{layers[-1]} (first {W})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_cross_layer_mean_abs.png"), dpi=140
        )
        plt.close(fig)

        # row-normalized then cross-layer mean (position pattern, scale-invariant)
        row_normed = []
        for mat in stack:
            rn = mat.copy()
            row_sum = np.nansum(np.abs(rn), axis=1, keepdims=True)
            row_sum = np.maximum(row_sum, 1e-12)
            rn = np.abs(rn) / row_sum
            rn[~np.isfinite(mat)] = np.nan
            row_normed.append(rn)
        cross_rn = np.nanmean(np.stack(row_normed, axis=0), axis=0)
        np.save(
            os.path.join(plot_dir, "heatmap_cross_layer_mean_abs_rownorm.npy"),
            cross_rn,
        )
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        im = ax.imshow(
            cross_rn,
            aspect="equal",
            origin="upper",
            cmap=blues,
            interpolation="nearest",
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_title("Cross-layer mean of row-normalized |A| (pattern)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_cross_layer_mean_abs_rownorm.png"),
            dpi=140,
        )
        plt.close(fig)

    # free mean accumulators
    del mean_abs_sum, mean_abs_cnt, sample_heatmaps, layer_mean_abs
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # sparsity summary bar plot
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    metrics_show = [
        ("sparsity_1_minus_norm_entropy", "1 - H/log(n)"),
        ("hoyer", "Hoyer sparsity"),
        ("top10pct_mass", "Top-10% key mass"),
    ]
    for ax, (key, label) in zip(axes, metrics_show):
        names, vals, errs = [], [], []
        for li in layers:
            rep = layers_report.get(f"layer_{li}")
            if not rep:
                continue
            names.append(f"L{li}")
            vals.append(rep["mean"][key])
            errs.append(rep["std"].get(f"{key}_std", 0.0))
        ax.bar(
            names,
            vals,
            yerr=errs,
            color=["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"][
                : len(names)
            ],
            alpha=0.85,
            capsize=4,
        )
        ax.set_ylim(0, 1.05)
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(
        "Attention Sparsity (higher = more concentrated on few keys)", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "sparsity_summary.png"), dpi=120)
    plt.close(fig)

    metrics = {
        "model": debug_str,
        "gin_config": args.gin,
        "checkpoint": args.checkpoint,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_batches": n_batches,
        "approx_user_layer_pairs": n_users,
        "layers": layers,
        "heatmap_size": W,
        "attn_definition": "A = silu(Q·K + RAB) / N * causal_mask; heatmap x=key, y=query",
        "sparsity_definition": {
            "normalized_entropy": "H(|A|_row)/log(n_keys); lower = sparser",
            "sparsity_1_minus_norm_entropy": "1 - normalized_entropy; higher = sparser",
            "hoyer": "(|a|_1/|a|_2 based); higher = sparser",
            "top10pct_mass": "fraction of |A| mass in top 10% keys of each query row",
        },
        "layers_report": layers_report,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Attention Sparsity ===", flush=True)
    for li in layers:
        rep = layers_report.get(f"layer_{li}")
        if not rep:
            continue
        m = rep["mean"]
        print(
            f"layer_{li}: sparsity(1-H/logn)={m['sparsity_1_minus_norm_entropy']:.3f}  "
            f"hoyer={m['hoyer']:.3f}  top10%mass={m['top10pct_mass']:.3f}  "
            f"eff_n={m['effective_n']:.2f}/{m['n_keys']:.1f}",
            flush=True,
        )
    print(f"wrote {args.output_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gin", default="configs/ml-1m/hstu-sampled-softmax-n128-final.gin")
    p.add_argument(
        "--checkpoint",
        default=(
            "ckpts/ml-1m-l200/"
            "HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_"
            "local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100"
        ),
    )
    p.add_argument("--output-dir", default="results/attention_qk_heatmap/baseline")
    p.add_argument("--max-batches", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--num-sample-heatmaps", type=int, default=4)
    p.add_argument("--min-sample-len", type=int, default=40)
    p.add_argument("--max-sample-len", type=int, default=96)
    p.add_argument("--sparsity-stride", type=int, default=4)
    p.add_argument("--max-sparsity-rows", type=int, default=20000)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
