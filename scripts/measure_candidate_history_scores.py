#!/usr/bin/env python3
"""
Measure scores between the candidate (next-item / target) and each previous
history item — the quantity relevant to ranking, not sequence-internal attention.

For each user sample:
  candidate = target_ids
  history   = past_ids[0 .. L-1]
  score[j]  = L2(cand_emb) · L2(hist_emb[j])   # same emb space as DotProduct ranking
  distance  = (L-1) - j                        # 1 = most recent history item

Also records the model ranking score:
  rank_score = L2(user_emb) · L2(cand_emb)     # user_emb = encode(history) last pos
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
import gin
import fbgemm_gpu  # noqa: F401 — registers jagged / cumsum ops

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
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)
def load_hstu(
    gin_config: str,
    checkpoint: str,
    device: torch.device,
) -> Tuple[HSTU, str]:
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
    emb = LocalEmbeddingModule(
        num_items=dataset.max_item_id,
        item_embedding_dim=item_dim,
    )
    interaction_module, _ = get_similarity_function(
        module_type=gin.query_parameter("train_fn.interaction_module_type")
        or "DotProduct",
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


def l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True).clamp_min(eps))


@torch.no_grad()
def collect_scores(
    model: HSTU,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int,
    max_distance: int,
    l2_eps: float,
) -> Dict[str, Any]:
    # Per-distance accumulators for cand·hist
    count = np.zeros(max_distance + 1, dtype=np.int64)
    score_sum = np.zeros(max_distance + 1, dtype=np.float64)
    score_sq = np.zeros(max_distance + 1, dtype=np.float64)
    abs_sum = np.zeros(max_distance + 1, dtype=np.float64)

    rank_scores: List[float] = []
    sample_rows: List[Tuple[float, float]] = []  # (distance, score)
    sample_cap = 8000
    n_users = 0

    for batch_idx, row in enumerate(data_loader):
        if batch_idx >= max_batches:
            break
        seq_features, target_ids, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        # target_ids: [B, 1]
        past_lengths = seq_features.past_lengths  # [B]
        past_ids = seq_features.past_ids  # [B, N]
        B = past_lengths.size(0)

        # Item embeddings (raw), then L2 like ranking path
        hist_emb = model.get_item_embeddings(past_ids)  # [B, N, D]
        cand_emb = model.get_item_embeddings(target_ids.view(-1))  # [B, D]
        hist_emb = l2_normalize(hist_emb, l2_eps)
        cand_emb = l2_normalize(cand_emb, l2_eps)

        # Candidate vs each history item: [B, N]
        pair_scores = (hist_emb * cand_emb.unsqueeze(1)).sum(dim=-1)

        # Model ranking score: encode(history) last pos · cand
        user_emb = model.encode(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=model.get_item_embeddings(past_ids),
            past_payloads=seq_features.past_payloads,
        )  # [B, D] — already L2-postprocessed typically
        user_emb = l2_normalize(user_emb, l2_eps)
        rank = (user_emb * cand_emb).sum(dim=-1)  # [B]
        rank_scores.extend(rank.detach().cpu().tolist())

        lengths = past_lengths.cpu().numpy()
        scores_np = pair_scores.detach().cpu().numpy()
        for b in range(B):
            L = int(lengths[b])
            if L < 2:
                continue
            n_users += 1
            # valid history positions 0 .. L-1
            for j in range(L):
                dist = (L - 1) - j  # 0 = last hist item itself vs cand? 
                # User wants candidate vs *previous* items — exclude? 
                # last hist is still a previous item relative to candidate (next item).
                # distance 0 would mean "same position as last" — use 1-based from end:
                # most recent history = distance 1
                dist = L - j  # 1 = most recent, L = oldest
                if dist < 1 or dist > max_distance:
                    continue
                s = float(scores_np[b, j])
                count[dist] += 1
                score_sum[dist] += s
                score_sq[dist] += s * s
                abs_sum[dist] += abs(s)
                if len(sample_rows) < sample_cap:
                    sample_rows.append((float(dist), s))

        if (batch_idx + 1) % 5 == 0:
            print(f"  batch {batch_idx + 1}/{max_batches}, users={n_users}", flush=True)

    distances = np.arange(1, max_distance + 1)
    means = np.zeros(max_distance, dtype=np.float64)
    stds = np.zeros(max_distance, dtype=np.float64)
    abs_means = np.zeros(max_distance, dtype=np.float64)
    for d in distances:
        if count[d] == 0:
            continue
        means[d - 1] = score_sum[d] / count[d]
        abs_means[d - 1] = abs_sum[d] / count[d]
        var = max(score_sq[d] / count[d] - means[d - 1] ** 2, 0.0)
        stds[d - 1] = float(np.sqrt(var))

    near = distances <= 5
    far = distances >= 20
    near_mass = abs_means[near - 1].sum() if near.any() else 0.0
    # fix indexing
    near_idx = distances <= 5
    far_idx = distances >= 20
    near_abs = float(abs_means[near_idx].mean()) if near_idx.any() else 0.0
    far_abs = float(abs_means[far_idx].mean()) if far_idx.any() else 0.0
    total_abs = float(abs_means.sum())
    cum = np.cumsum(abs_means) / max(total_abs, 1e-12)

    return {
        "n_users": n_users,
        "distances": distances.tolist(),
        "counts": count[1:].tolist(),
        "means": means.tolist(),
        "stds": stds.tolist(),
        "abs_means": abs_means.tolist(),
        "cumulative_abs_share": cum.tolist(),
        "near_abs_mean_dist_le5": near_abs,
        "far_abs_mean_dist_ge20": far_abs,
        "near_far_abs_ratio": near_abs / max(far_abs, 1e-12),
        "rank_score_mean": float(np.mean(rank_scores)) if rank_scores else 0.0,
        "rank_score_std": float(np.std(rank_scores)) if rank_scores else 0.0,
        "sample_pairs": sample_rows,
    }


def make_plots(report: Dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    d = np.array(report["distances"])
    means = np.array(report["means"])
    stds = np.array(report["stds"])
    abs_means = np.array(report["abs_means"])
    cum = np.array(report["cumulative_abs_share"])

    # 01: cand·hist vs distance
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(d, means, color="#1f77b4", lw=2, label="mean cand·hist")
    ax.fill_between(d, means - stds, means + stds, color="#1f77b4", alpha=0.2, label="±1 std")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel("Distance from candidate (1 = most recent history item)")
    ax.set_ylabel("DotProduct score (L2 item emb)")
    ax.set_title("Candidate vs previous history items")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_candidate_vs_history_score.png"), dpi=150)
    plt.close(fig)

    # 02: |score| + cumulative
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(d, abs_means, color="#d62728", lw=2)
    ax.set_xlabel("Distance from candidate (1 = most recent)")
    ax.set_ylabel("Mean |cand · hist|")
    ax.set_title("|score| magnitude by history distance")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(d, cum, color="#2ca02c", lw=2)
    ax.axhline(0.8, color="gray", ls="--", lw=1)
    ax.axhline(0.9, color="gray", ls=":", lw=1)
    ax.set_xlabel("Max distance included (from most recent)")
    ax.set_ylabel("Cumulative |score| mass share")
    ax.set_title("How much mass is in recent history?")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.suptitle("Candidate–history similarity concentration", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_abs_and_cumulative.png"), dpi=150)
    plt.close(fig)

    # 03: scatter sample
    pairs = report.get("sample_pairs") or []
    if pairs:
        arr = np.array(pairs)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.scatter(arr[:, 0], arr[:, 1], s=4, alpha=0.25, c="#1f77b4")
        ax.set_xlabel("Distance from candidate")
        ax.set_ylabel("cand · hist score")
        ax.set_title("Sample of (distance, candidate–history score) pairs")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "03_scatter_sample.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gin",
        default="configs/ml-1m/hstu-sampled-softmax-n128-final.gin",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "ckpts/ml-1m-l200/"
            "HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_"
            "local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="results/candidate_history_scores/baseline",
    )
    parser.add_argument("--max-batches", type=int, default=30)
    parser.add_argument("--max-distance", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(f"loading {args.checkpoint}")
    model, debug_str = load_hstu(args.gin, args.checkpoint, device)
    print(f"model={debug_str}")

    gin.clear_config()
    gin.parse_config_file(args.gin)
    dataset_name = gin.query_parameter("train_fn.dataset_name") or "ml-1m"
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    l2_eps = float(gin.query_parameter("train_fn.l2_norm_eps") or 1e-6)

    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_seq,
        chronological=True,
    )
    # eval set: full history for predicting target
    eval_dataset = dataset.eval_dataset
    loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    print(f"collecting candidate–history scores (max_batches={args.max_batches})...")
    report = collect_scores(
        model=model,
        data_loader=loader,
        device=device,
        max_batches=args.max_batches,
        max_distance=args.max_distance,
        l2_eps=l2_eps,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    metrics = {
        "model": debug_str,
        "gin_config": args.gin,
        "checkpoint": args.checkpoint,
        "max_batches": args.max_batches,
        "max_distance": args.max_distance,
        "score_definition": "L2(cand_emb) · L2(hist_emb[j]); distance = L - j (1=most recent)",
        "ranking_score_definition": "L2(user_emb=encode(history)) · L2(cand_emb)",
        **{k: v for k, v in report.items() if k != "sample_pairs"},
    }
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {metrics_path}")

    # sample csv
    import csv

    csv_path = os.path.join(args.output_dir, "pairs_sample.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["distance", "cand_hist_score"])
        for dist, score in report["sample_pairs"]:
            w.writerow([dist, score])
    print(f"wrote {csv_path}")

    plot_dir = os.path.join(args.output_dir, "plots")
    make_plots(report, plot_dir)
    print(f"wrote plots under {plot_dir}")

    print("\n=== summary ===")
    print(f"users={report['n_users']}")
    print(f"near(|d|<=5) abs mean={report['near_abs_mean_dist_le5']:.4f}")
    print(f"far(|d|>=20) abs mean={report['far_abs_mean_dist_ge20']:.4f}")
    print(f"near/far ratio={report['near_far_abs_ratio']:.2f}x")
    print(
        f"rank_score mean±std = {report['rank_score_mean']:.4f} ± {report['rank_score_std']:.4f}"
    )
    # 80% mass cutoff
    cum = np.array(report["cumulative_abs_share"])
    d = np.array(report["distances"])
    for thr in (0.5, 0.8, 0.9):
        idx = int(np.searchsorted(cum, thr))
        idx = min(idx, len(d) - 1)
        print(f"  {thr*100:.0f}% |score| mass within nearest {int(d[idx])} history items")


if __name__ == "__main__":
    main()
