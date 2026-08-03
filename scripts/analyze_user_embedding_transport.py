#!/usr/bin/env python3
"""
Test whether user-embedding changes caused by item-embedding refreshes are
low-rank and predictable while keeping all HSTU dense parameters fixed.

The dense checkpoint supplies theta. Only the item embedding table is swapped:

    u_old = F(E_old(history); theta_dense)
    u_new = F(E_new(history); theta_dense)

The experiment reports:
  1. Singular-value spectrum / effective rank of the sphere log-map delta u.
  2. Global orthogonal Procrustes transport predictability.
  3. Low-rank ridge prediction from old u plus history item-delta sketches.
  4. Candidate ranking agreement and HR/NDCG on sampled candidates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import gin
import fbgemm_gpu  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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


EMBEDDING_KEY_SUFFIX = "_embedding_module._item_emb.weight"


def normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def torch_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def checkpoint_state(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    return {k.removeprefix("module."): v for k, v in state.items()}


def checkpoint_embedding(path: str) -> torch.Tensor:
    state = checkpoint_state(path)
    matches = [v for k, v in state.items() if k.endswith(EMBEDDING_KEY_SUFFIX)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one item embedding in {path}, found {len(matches)}"
        )
    return matches[0].detach().float().cpu()


def load_hstu(
    gin_config: str, dense_checkpoint: str, device: torch.device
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
        num_items=dataset.max_item_id, item_embedding_dim=item_dim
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
    model.load_state_dict(checkpoint_state(dense_checkpoint), strict=True)
    model = model.to(device)
    model.eval()
    return model, model.debug_str()


def sphere_log_map(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Log_u(v) on the unit sphere, represented in ambient coordinates."""
    dot = np.sum(u * v, axis=-1, keepdims=True)
    dot = np.clip(dot, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = np.arccos(dot)
    tangent = v - dot * u
    sin_theta = np.sin(theta)
    scale = np.where(sin_theta > 1e-7, theta / sin_theta, 1.0)
    return scale * tangent


def sphere_exp_map(
    u: np.ndarray, tangent: np.ndarray, max_norm: float | None = None
) -> np.ndarray:
    tangent = tangent - np.sum(tangent * u, axis=-1, keepdims=True) * u
    norm = np.linalg.norm(tangent, axis=-1, keepdims=True)
    if max_norm is not None:
        scale = np.minimum(1.0, max_norm / np.maximum(norm, 1e-12))
        tangent = tangent * scale
        norm = norm * scale
    out = np.cos(norm) * u + np.sin(norm) * tangent / np.maximum(norm, 1e-12)
    small = norm[:, 0] < 1e-8
    out[small] = u[small]
    return normalize(out)


def history_delta_features(
    delta: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """
    Build fixed-size update features from per-position embedding deltas.

    Features contain:
      - mean delta in recency buckets [0,5), [5,20), [20,50), [50,+inf)
      - global valid-position mean delta
      - most recent item delta
      - largest-norm item delta
      - scalar bucket fractions and mean/max delta norms
    """
    batch_size, seq_len, dim = delta.shape
    positions = torch.arange(seq_len, device=delta.device).unsqueeze(0)
    valid = positions < lengths.unsqueeze(1)
    recency = lengths.unsqueeze(1) - 1 - positions
    buckets = ((0, 5), (5, 20), (20, 50), (50, 1_000_000))

    vector_features: List[torch.Tensor] = []
    scalar_features: List[torch.Tensor] = []
    for lo, hi in buckets:
        mask = valid & (recency >= lo) & (recency < hi)
        count = mask.sum(dim=1, keepdim=True)
        mean = (delta * mask.unsqueeze(-1)).sum(dim=1) / count.clamp_min(1)
        vector_features.append(mean)
        scalar_features.append(count.float() / lengths.unsqueeze(1).clamp_min(1))

    valid_count = valid.sum(dim=1, keepdim=True)
    global_mean = (delta * valid.unsqueeze(-1)).sum(dim=1) / valid_count.clamp_min(1)
    vector_features.append(global_mean)

    last_index = (lengths - 1).clamp_min(0)
    recent = delta[torch.arange(batch_size, device=delta.device), last_index]
    vector_features.append(recent)

    delta_norm = delta.norm(dim=-1).masked_fill(~valid, -1.0)
    max_index = delta_norm.argmax(dim=1)
    max_delta = delta[torch.arange(batch_size, device=delta.device), max_index]
    vector_features.append(max_delta)

    valid_norm = delta.norm(dim=-1) * valid
    scalar_features.extend(
        [
            valid_norm.sum(dim=1, keepdim=True) / valid_count.clamp_min(1),
            valid_norm.max(dim=1, keepdim=True).values,
            lengths.float().unsqueeze(1) / float(seq_len),
        ]
    )
    return torch.cat(vector_features + scalar_features, dim=1)


@dataclass
class Collected:
    user_old: np.ndarray
    user_new: np.ndarray
    update_features: np.ndarray
    target_ids: np.ndarray
    sequence_lengths: np.ndarray
    mean_history_drift: np.ndarray


@torch.no_grad()
def collect_user_pairs(
    model: HSTU,
    old_embedding: torch.Tensor,
    new_embedding: torch.Tensor,
    loader: Iterable[Any],
    device: torch.device,
    max_batches: int,
) -> Collected:
    old_embedding = old_embedding.to(device)
    new_embedding = new_embedding.to(device)
    users_old: List[np.ndarray] = []
    users_new: List[np.ndarray] = []
    features: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    lengths_all: List[np.ndarray] = []
    drifts: List[np.ndarray] = []

    for batch_idx, row in enumerate(loader):
        if batch_idx >= max_batches:
            break
        seq_features, target_ids, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        past_ids = seq_features.past_ids
        lengths = seq_features.past_lengths
        past_old = old_embedding[past_ids]
        past_new = new_embedding[past_ids]

        u_old = model.encode(
            past_lengths=lengths,
            past_ids=past_ids,
            past_embeddings=past_old,
            past_payloads=seq_features.past_payloads,
        )
        u_new = model.encode(
            past_lengths=lengths,
            past_ids=past_ids,
            past_embeddings=past_new,
            past_payloads=seq_features.past_payloads,
        )
        u_old = torch_normalize(u_old.float())
        u_new = torch_normalize(u_new.float())

        delta = past_new - past_old
        update = history_delta_features(delta, lengths)
        positions = torch.arange(past_ids.shape[1], device=device).unsqueeze(0)
        valid = positions < lengths.unsqueeze(1)
        mean_drift = (delta.norm(dim=-1) * valid).sum(dim=1) / valid.sum(
            dim=1
        ).clamp_min(1)

        users_old.append(u_old.cpu().numpy())
        users_new.append(u_new.cpu().numpy())
        features.append(update.float().cpu().numpy())
        targets.append(target_ids.view(-1).cpu().numpy())
        lengths_all.append(lengths.cpu().numpy())
        drifts.append(mean_drift.cpu().numpy())

        if (batch_idx + 1) % 5 == 0:
            seen = sum(x.shape[0] for x in users_old)
            print(f"  batch {batch_idx + 1}/{max_batches}, users={seen}", flush=True)

    return Collected(
        user_old=np.concatenate(users_old),
        user_new=np.concatenate(users_new),
        update_features=np.concatenate(features),
        target_ids=np.concatenate(targets),
        sequence_lengths=np.concatenate(lengths_all),
        mean_history_drift=np.concatenate(drifts),
    )


def split_indices(
    n: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = max(1, int(0.6 * n))
    n_val = max(1, int(0.2 * n))
    return (
        order[:n_train],
        order[n_train : n_train + n_val],
        order[n_train + n_val :],
    )


def fit_standardizer(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return mean, np.maximum(std, 1e-6)


def ridge_fit(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    eye = np.eye(x.shape[1], dtype=np.float64)
    return np.linalg.solve(x.T @ x + ridge * eye, x.T @ y)


def cosine_stats(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred = normalize(pred)
    target = normalize(target)
    cosine = np.clip(np.sum(pred * target, axis=1), -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    return {
        "cosine_mean": float(cosine.mean()),
        "cosine_p10": float(np.percentile(cosine, 10)),
        "angle_deg_mean": float(angle.mean()),
        "angle_deg_p90": float(np.percentile(angle, 90)),
    }


def fit_procrustes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    left, _, right_t = np.linalg.svd(x.T @ y, full_matrices=False)
    return left @ right_t


def choose_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    u_val: np.ndarray,
    max_tangent_norm: float,
) -> Tuple[float, np.ndarray]:
    best_ridge = 0.0
    best_coef: np.ndarray | None = None
    best_cosine = -float("inf")
    for ridge in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        coef = ridge_fit(x_train, y_train, ridge)
        pred = sphere_exp_map(u_val, x_val @ coef, max_tangent_norm)
        target = sphere_exp_map(u_val, y_val, max_norm=None)
        cosine = float(np.mean(np.sum(pred * target, axis=1)))
        if cosine > best_cosine:
            best_cosine = cosine
            best_ridge = ridge
            best_coef = coef
    assert best_coef is not None
    return best_ridge, best_coef


def rank_energy(singular_values: np.ndarray) -> Dict[str, Any]:
    energy = singular_values**2
    share = energy / max(float(energy.sum()), 1e-12)
    cumulative = np.cumsum(share)
    entropy = -float(np.sum(share * np.log(np.maximum(share, 1e-12))))
    result: Dict[str, Any] = {
        "effective_rank": float(np.exp(entropy)),
        "stable_rank": float(energy.sum() / max(energy[0], 1e-12)),
        "singular_values": singular_values.tolist(),
        "cumulative_energy": cumulative.tolist(),
    }
    for threshold in (0.8, 0.9, 0.95, 0.99):
        result[f"rank_at_{int(threshold * 100)}pct_energy"] = int(
            np.searchsorted(cumulative, threshold) + 1
        )
    return result


def candidate_metrics(
    users: Dict[str, np.ndarray],
    oracle_users: np.ndarray,
    target_ids: np.ndarray,
    item_embedding: np.ndarray,
    seed: int,
    num_negatives: int,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = target_ids.shape[0]
    num_items = item_embedding.shape[0]
    negatives = rng.integers(1, num_items, size=(n, num_negatives))
    duplicate = negatives == target_ids[:, None]
    negatives[duplicate] = (negatives[duplicate] % (num_items - 1)) + 1
    candidate_ids = np.concatenate([target_ids[:, None], negatives], axis=1)
    candidate_vectors = normalize(item_embedding[candidate_ids])

    oracle_scores = np.einsum("nd,nkd->nk", oracle_users, candidate_vectors)
    oracle_top10 = np.argpartition(-oracle_scores, kth=9, axis=1)[:, :10]
    output: Dict[str, Dict[str, float]] = {}
    for name, user in users.items():
        scores = np.einsum("nd,nkd->nk", normalize(user), candidate_vectors)
        rank = 1 + np.sum(scores[:, 1:] >= scores[:, :1], axis=1)
        hr10 = np.mean(rank <= 10)
        ndcg10 = np.mean(np.where(rank <= 10, 1.0 / np.log2(rank + 1), 0.0))
        top10 = np.argpartition(-scores, kth=9, axis=1)[:, :10]
        overlap = np.mean(
            [
                len(set(top10[i].tolist()) & set(oracle_top10[i].tolist())) / 10.0
                for i in range(n)
            ]
        )
        output[name] = {
            "hr_at_10_sampled": float(hr10),
            "ndcg_at_10_sampled": float(ndcg10),
            "oracle_top10_overlap": float(overlap),
            "score_rmse_vs_oracle": float(
                np.sqrt(np.mean((scores - oracle_scores) ** 2))
            ),
            "target_score_rmse_vs_oracle": float(
                np.sqrt(np.mean((scores[:, 0] - oracle_scores[:, 0]) ** 2))
            ),
        }
    return output


def make_plots(
    output_dir: str,
    spectrum: Dict[str, Any],
    method_stats: Dict[str, Dict[str, float]],
    ranking: Dict[str, Dict[str, float]],
    drift: np.ndarray,
    stale_cosine: np.ndarray,
) -> None:
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    singular = np.asarray(spectrum["singular_values"])
    cumulative = np.asarray(spectrum["cumulative_energy"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ranks = np.arange(1, len(singular) + 1)
    axes[0].semilogy(ranks, singular / max(singular[0], 1e-12), marker="o")
    axes[0].set_xlabel("Rank")
    axes[0].set_ylabel("Singular value / top singular value")
    axes[0].set_title("Centered sphere-log Δu spectrum")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(ranks, cumulative, marker="o")
    for threshold in (0.8, 0.9, 0.95):
        axes[1].axhline(threshold, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Rank")
    axes[1].set_ylabel("Cumulative energy")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Low-rank reconstruction ceiling")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_delta_u_spectrum.png"), dpi=150)
    plt.close(fig)

    names = list(method_stats)
    cosines = [method_stats[name]["cosine_mean"] for name in names]
    angles = [method_stats[name]["angle_deg_mean"] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].bar(names, cosines)
    axes[0].set_ylabel("Mean cosine with latest u")
    axes[0].set_ylim(min(cosines) - 0.01, 1.0)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(names, angles)
    axes[1].set_ylabel("Mean angular error (degrees)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("User-state transport predictability")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "02_transport_predictability.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(drift, 1.0 - stale_cosine, s=8, alpha=0.25)
    ax.set_xlabel("Mean raw item-embedding drift in history")
    ax.set_ylabel("1 - cosine(u_old, u_new)")
    ax.set_title("Input embedding drift vs user-state drift")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_input_vs_user_drift.png"), dpi=150)
    plt.close(fig)

    names = list(ranking)
    overlap = [ranking[name]["oracle_top10_overlap"] for name in names]
    rmse = [ranking[name]["score_rmse_vs_oracle"] for name in names]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].bar(names, overlap)
    axes[0].set_ylabel("Top-10 overlap with latest oracle")
    axes[0].set_ylim(0, 1.02)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(names, rmse)
    axes[1].set_ylabel("Candidate score RMSE vs latest oracle")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Sampled-candidate ranking agreement")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "04_candidate_ranking.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gin", default="configs/ml-1m/hstu-b5-sampled-softmax-n128.gin"
    )
    parser.add_argument("--dense-checkpoint", required=True)
    parser.add_argument("--old-embedding-checkpoint", required=True)
    parser.add_argument("--new-embedding-checkpoint", required=True)
    parser.add_argument(
        "--output-dir", default="results/user_embedding_transport/b5"
    )
    parser.add_argument("--max-batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-negatives", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument(
        "--updated-item-ids",
        default="",
        help=(
            "Optional comma-separated item ids. When set, only these rows are "
            "updated from old to new and analysis keeps affected users only."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    model, debug_str = load_hstu(args.gin, args.dense_checkpoint, device)
    print(f"model={debug_str}")

    old_embedding = checkpoint_embedding(args.old_embedding_checkpoint)
    new_embedding = checkpoint_embedding(args.new_embedding_checkpoint)
    if old_embedding.shape != new_embedding.shape:
        raise ValueError(
            f"Embedding shape mismatch: {old_embedding.shape} vs {new_embedding.shape}"
        )
    updated_item_ids = [
        int(value)
        for value in args.updated_item_ids.split(",")
        if value.strip()
    ]
    if updated_item_ids:
        if min(updated_item_ids) < 0 or max(updated_item_ids) >= len(new_embedding):
            raise ValueError("updated-item-ids contains an out-of-range id")
        effective_new = old_embedding.clone()
        effective_new[updated_item_ids] = new_embedding[updated_item_ids]
        new_embedding = effective_new
        print(f"restricting refresh to item ids: {updated_item_ids}")
    table_delta = new_embedding - old_embedding
    updated_mask = table_delta.norm(dim=1) > 1e-12
    updated_delta_norm = table_delta.norm(dim=1)[updated_mask]
    print(
        "item table drift: "
        f"mean={table_delta.norm(dim=1).mean():.6f}, "
        f"p95={torch.quantile(table_delta.norm(dim=1), 0.95):.6f}, "
        f"updated_rows={int(updated_mask.sum())}"
    )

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
    print("collecting fixed-dense old/new user embeddings...")
    data = collect_user_pairs(
        model=model,
        old_embedding=old_embedding,
        new_embedding=new_embedding,
        loader=loader,
        device=device,
        max_batches=args.max_batches,
    )

    total_users_collected = len(data.user_old)
    affected = data.mean_history_drift > 1e-12
    if updated_item_ids:
        if int(affected.sum()) < 20:
            raise ValueError(
                f"Only {int(affected.sum())} affected users; need at least 20"
            )
        data = Collected(
            user_old=data.user_old[affected],
            user_new=data.user_new[affected],
            update_features=data.update_features[affected],
            target_ids=data.target_ids[affected],
            sequence_lengths=data.sequence_lengths[affected],
            mean_history_drift=data.mean_history_drift[affected],
        )
        print(
            f"keeping affected users only: {len(data.user_old)}/"
            f"{total_users_collected}"
        )

    u_old = normalize(data.user_old.astype(np.float64))
    u_new = normalize(data.user_new.astype(np.float64))
    tangent = sphere_log_map(u_old, u_new)
    train_idx, val_idx, test_idx = split_indices(len(u_old), args.seed)
    tangent_mean = tangent[train_idx].mean(axis=0, keepdims=True)
    tangent_centered = tangent[train_idx] - tangent_mean
    _, singular, right_t = np.linalg.svd(tangent_centered, full_matrices=False)
    spectrum = rank_energy(singular)
    max_tangent_norm = float(np.percentile(np.linalg.norm(tangent[train_idx], axis=1), 99))

    method_predictions: Dict[str, np.ndarray] = {"stale": u_old[test_idx]}

    rotation = fit_procrustes(u_old[train_idx], u_new[train_idx])
    method_predictions["procrustes"] = normalize(u_old[test_idx] @ rotation)

    # A user-only tangent ridge isolates how much is predictable from old u alone.
    user_mean, user_std = fit_standardizer(u_old[train_idx])
    user_train = (u_old[train_idx] - user_mean) / user_std
    user_val = (u_old[val_idx] - user_mean) / user_std
    user_test = (u_old[test_idx] - user_mean) / user_std
    user_train = np.concatenate(
        [user_train, np.ones((len(train_idx), 1))], axis=1
    )
    user_val = np.concatenate([user_val, np.ones((len(val_idx), 1))], axis=1)
    user_test = np.concatenate([user_test, np.ones((len(test_idx), 1))], axis=1)
    user_ridge, user_coef = choose_ridge(
        user_train,
        tangent[train_idx],
        user_val,
        tangent[val_idx],
        u_old[val_idx],
        max_tangent_norm,
    )
    method_predictions["user_only_ridge"] = sphere_exp_map(
        u_old[test_idx], user_test @ user_coef, max_tangent_norm
    )

    # Update-aware low-rank transport.
    x = np.concatenate([u_old, data.update_features.astype(np.float64)], axis=1)
    x_mean, x_std = fit_standardizer(x[train_idx])
    x_standard = (x - x_mean) / x_std
    x_standard = np.concatenate(
        [x_standard, np.ones((len(x_standard), 1))], axis=1
    )
    ranks = [r for r in (1, 2, 4, 8, 16, 32, 50) if r <= tangent.shape[1]]
    low_rank_results: Dict[str, Dict[str, float]] = {}
    best_rank = ranks[0]
    best_val_cosine = -float("inf")
    best_prediction: np.ndarray | None = None
    best_ridge = 0.0

    for rank in ranks:
        basis = right_t[:rank].T
        train_coeff = (tangent[train_idx] - tangent_mean) @ basis
        ridge = 0.0
        coef: np.ndarray | None = None
        rank_val_cosine = -float("inf")
        for candidate_ridge in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            candidate_coef = ridge_fit(
                x_standard[train_idx], train_coeff, candidate_ridge
            )
            candidate_tangent = (
                tangent_mean
                + (x_standard[val_idx] @ candidate_coef) @ basis.T
            )
            candidate_prediction = sphere_exp_map(
                u_old[val_idx], candidate_tangent, max_tangent_norm
            )
            candidate_cosine = float(
                np.mean(np.sum(candidate_prediction * u_new[val_idx], axis=1))
            )
            if candidate_cosine > rank_val_cosine:
                rank_val_cosine = candidate_cosine
                ridge = candidate_ridge
                coef = candidate_coef
        assert coef is not None
        val_tangent = tangent_mean + (x_standard[val_idx] @ coef) @ basis.T
        val_pred = sphere_exp_map(
            u_old[val_idx], val_tangent, max_tangent_norm
        )
        val_cosine = float(np.mean(np.sum(val_pred * u_new[val_idx], axis=1)))

        # Oracle projection is the representation ceiling at this rank.
        oracle_tangent = (
            tangent_mean
            + ((tangent[test_idx] - tangent_mean) @ basis) @ basis.T
        )
        oracle_pred = sphere_exp_map(
            u_old[test_idx], oracle_tangent, max_norm=None
        )
        test_tangent = tangent_mean + (x_standard[test_idx] @ coef) @ basis.T
        test_pred = sphere_exp_map(
            u_old[test_idx], test_tangent, max_tangent_norm
        )
        low_rank_results[str(rank)] = {
            "ridge": ridge,
            "validation_cosine": val_cosine,
            "test_cosine": cosine_stats(test_pred, u_new[test_idx])[
                "cosine_mean"
            ],
            "oracle_pca_test_cosine": cosine_stats(
                oracle_pred, u_new[test_idx]
            )["cosine_mean"],
        }
        if val_cosine > best_val_cosine:
            best_val_cosine = val_cosine
            best_rank = rank
            best_prediction = test_pred
            best_ridge = ridge

    assert best_prediction is not None
    method_predictions[f"update_transport_r{best_rank}"] = best_prediction

    method_stats = {
        name: cosine_stats(pred, u_new[test_idx])
        for name, pred in method_predictions.items()
    }
    stale_error = 1.0 - method_stats["stale"]["cosine_mean"]
    for name, stats in method_stats.items():
        error = 1.0 - stats["cosine_mean"]
        stats["stale_cosine_error_recovery"] = float(
            1.0 - error / max(stale_error, 1e-12)
        )

    item_new_np = new_embedding.numpy().astype(np.float64)
    ranking = candidate_metrics(
        users=method_predictions,
        oracle_users=u_new[test_idx],
        target_ids=data.target_ids[test_idx],
        item_embedding=item_new_np,
        seed=args.seed,
        num_negatives=args.num_negatives,
    )
    ranking["latest_oracle"] = candidate_metrics(
        users={"latest_oracle": u_new[test_idx]},
        oracle_users=u_new[test_idx],
        target_ids=data.target_ids[test_idx],
        item_embedding=item_new_np,
        seed=args.seed,
        num_negatives=args.num_negatives,
    )["latest_oracle"]

    stale_cosine_all = np.sum(u_old * u_new, axis=1)
    metrics: Dict[str, Any] = {
        "model": debug_str,
        "dense_checkpoint": args.dense_checkpoint,
        "old_embedding_checkpoint": args.old_embedding_checkpoint,
        "new_embedding_checkpoint": args.new_embedding_checkpoint,
        "fixed_dense": True,
        "updated_item_ids": updated_item_ids,
        "num_updated_item_rows": int(updated_mask.sum()),
        "num_users_collected": int(total_users_collected),
        "num_users": int(len(u_old)),
        "split_sizes": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "item_embedding_drift": {
            "raw_l2_mean": float(table_delta.norm(dim=1).mean()),
            "raw_l2_p95": float(
                torch.quantile(table_delta.norm(dim=1), 0.95)
            ),
            "updated_rows_raw_l2_mean": float(
                updated_delta_norm.mean() if len(updated_delta_norm) else 0.0
            ),
            "relative_l2_mean": float(
                (
                    table_delta.norm(dim=1)
                    / old_embedding.norm(dim=1).clamp_min(1e-12)
                ).mean()
            ),
        },
        "user_drift": {
            "old_new_cosine_mean": float(stale_cosine_all.mean()),
            "old_new_cosine_p10": float(np.percentile(stale_cosine_all, 10)),
            "angle_deg_mean": float(
                np.degrees(np.arccos(np.clip(stale_cosine_all, -1, 1))).mean()
            ),
            "sphere_log_norm_mean": float(
                np.linalg.norm(tangent, axis=1).mean()
            ),
            "input_user_drift_pearson": float(
                np.corrcoef(
                    data.mean_history_drift,
                    1.0 - stale_cosine_all,
                )[0, 1]
            ),
        },
        "delta_u_spectrum": spectrum,
        "predictors": {
            "user_only_ridge": user_ridge,
            "best_update_transport_rank": best_rank,
            "best_update_transport_ridge": best_ridge,
            "low_rank_sweep": low_rank_results,
            "test_metrics": method_stats,
        },
        "sampled_candidate_ranking": ranking,
        "definitions": {
            "delta_u": "sphere Log_{u_old}(u_new), dense theta fixed",
            "procrustes": "global orthogonal mapping fitted on train users",
            "update_transport": (
                "PCA-low-rank tangent target predicted by ridge from "
                "u_old + recency-bucketed history embedding deltas"
            ),
        },
    }

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(
        os.path.join(args.output_dir, "user_transport_arrays.npz"),
        user_old=u_old,
        user_new=u_new,
        tangent=tangent,
        update_features=data.update_features,
        target_ids=data.target_ids,
        test_indices=test_idx,
        **{f"prediction_{k}": v for k, v in method_predictions.items()},
    )
    make_plots(
        output_dir=args.output_dir,
        spectrum=spectrum,
        method_stats=method_stats,
        ranking=ranking,
        drift=data.mean_history_drift,
        stale_cosine=stale_cosine_all,
    )

    print("\n=== fixed-dense user transport ===")
    print(f"users={len(u_old)}")
    print(
        f"u_old/u_new cosine={metrics['user_drift']['old_new_cosine_mean']:.6f}, "
        f"mean angle={metrics['user_drift']['angle_deg_mean']:.3f} deg"
    )
    print(
        f"effective rank={spectrum['effective_rank']:.2f}, "
        f"rank@90%={spectrum['rank_at_90pct_energy']}, "
        f"rank@95%={spectrum['rank_at_95pct_energy']}"
    )
    for name, stats in method_stats.items():
        print(
            f"{name}: cosine={stats['cosine_mean']:.6f}, "
            f"angle={stats['angle_deg_mean']:.3f} deg, "
            f"stale-error recovery={stats['stale_cosine_error_recovery']:.1%}"
        )
    print(f"wrote {metrics_path}")
    print(f"wrote plots under {os.path.join(args.output_dir, 'plots')}")


if __name__ == "__main__":
    main()
