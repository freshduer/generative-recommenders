#!/usr/bin/env python3
"""
Freshness sidecar v2 on existing emb-only snapshots:

1) Train MLP with cosine + sampled ranking loss (vs stale).
2) Drift gate: skip correction when history-delta energy is below threshold.
3) Sweep gate thresholds -> quality / compute Pareto.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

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
import torch.nn as nn
import torch.nn.functional as F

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

# Reuse helpers from v1 pipeline module.
import importlib.util

_v1_path = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_spec = importlib.util.spec_from_file_location("freshness_sidecar_v1", _v1_path)
assert _spec is not None and _spec.loader is not None
_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v1)
MLPSidecar = _v1.MLPSidecar
apply_correction = _v1.apply_correction
checkpoint_state = _v1.checkpoint_state
encode_with_embedding = _v1.encode_with_embedding
history_delta_features = _v1.history_delta_features
load_embedding_table = _v1.load_embedding_table
normalize_t = _v1.normalize_t


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hstu(gin_config: str, checkpoint: str, device: torch.device) -> Tuple[HSTU, Any]:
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
    model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    return model.to(device), dataset


@dataclass
class TransitionBatch:
    u_old: torch.Tensor
    u_new: torch.Tensor
    feat: torch.Tensor
    delta: torch.Tensor
    lengths: torch.Tensor
    target_ids: torch.Tensor
    drift_score: torch.Tensor  # [N] history-delta energy


def compute_drift_score(delta: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean L2 of per-position Δe over valid history (cheap online signal)."""
    B, N, _ = delta.shape
    positions = torch.arange(N, device=delta.device).unsqueeze(0)
    valid = positions < lengths.unsqueeze(1)
    norms = delta.norm(dim=-1) * valid.float()
    return norms.sum(dim=1) / lengths.clamp_min(1).float()


@torch.no_grad()
def collect_transition(
    model: HSTU,
    emb_old: torch.Tensor,
    emb_new: torch.Tensor,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int,
) -> TransitionBatch:
    chunks = {
        "u_old": [],
        "u_new": [],
        "feat": [],
        "delta": [],
        "lengths": [],
        "target_ids": [],
        "drift": [],
    }
    emb_old = emb_old.to(device)
    emb_new = emb_new.to(device)
    model.eval()
    for i, row in enumerate(loader):
        if i >= max_batches:
            break
        seq_features, target_ids, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        past_ids = seq_features.past_ids
        lengths = seq_features.past_lengths
        u_old = encode_with_embedding(
            model, emb_old, past_ids, lengths, seq_features.past_payloads
        )
        u_new = encode_with_embedding(
            model, emb_new, past_ids, lengths, seq_features.past_payloads
        )
        delta = emb_new[past_ids] - emb_old[past_ids]
        feat = history_delta_features(delta, lengths)
        drift = compute_drift_score(delta, lengths)
        chunks["u_old"].append(u_old.cpu())
        chunks["u_new"].append(u_new.cpu())
        chunks["feat"].append(feat.cpu())
        chunks["delta"].append(delta.cpu())
        chunks["lengths"].append(lengths.cpu())
        chunks["target_ids"].append(target_ids.view(-1).cpu())
        chunks["drift"].append(drift.cpu())
    return TransitionBatch(
        u_old=torch.cat(chunks["u_old"]),
        u_new=torch.cat(chunks["u_new"]),
        feat=torch.cat(chunks["feat"]),
        delta=torch.cat(chunks["delta"]),
        lengths=torch.cat(chunks["lengths"]),
        target_ids=torch.cat(chunks["target_ids"]),
        drift_score=torch.cat(chunks["drift"]),
    )


def cat_batches(chunks: Sequence[TransitionBatch]) -> TransitionBatch:
    return TransitionBatch(
        u_old=torch.cat([c.u_old for c in chunks]),
        u_new=torch.cat([c.u_new for c in chunks]),
        feat=torch.cat([c.feat for c in chunks]),
        delta=torch.cat([c.delta for c in chunks]),
        lengths=torch.cat([c.lengths for c in chunks]),
        target_ids=torch.cat([c.target_ids for c in chunks]),
        drift_score=torch.cat([c.drift_score for c in chunks]),
    )


def sampled_rank_metrics(
    users: torch.Tensor,
    oracle_users: torch.Tensor,
    target_ids: torch.Tensor,
    item_emb: torch.Tensor,
    num_negatives: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = target_ids.shape[0]
    num_items = item_emb.shape[0]
    negatives = rng.integers(1, num_items, size=(n, num_negatives))
    tid = target_ids.numpy()
    dup = negatives == tid[:, None]
    negatives[dup] = (negatives[dup] % (num_items - 1)) + 1
    cand_ids = np.concatenate([tid[:, None], negatives], axis=1)
    cand = normalize_t(item_emb[torch.as_tensor(cand_ids)])
    users = normalize_t(users)
    oracle_users = normalize_t(oracle_users)
    scores = torch.einsum("nd,nkd->nk", users, cand)
    oracle = torch.einsum("nd,nkd->nk", oracle_users, cand)
    rank = 1 + (scores[:, 1:] >= scores[:, :1]).sum(dim=1)
    hr10 = (rank <= 10).float().mean().item()
    ndcg = torch.where(
        rank <= 10, 1.0 / torch.log2(rank.float() + 1), torch.zeros_like(rank.float())
    ).mean().item()
    top10 = torch.topk(scores, k=10, dim=1).indices
    otop10 = torch.topk(oracle, k=10, dim=1).indices
    overlap = [
        len(set(top10[i].tolist()) & set(otop10[i].tolist())) / 10.0 for i in range(n)
    ]
    return {
        "hr_at_10_sampled": float(hr10),
        "ndcg_at_10_sampled": float(ndcg),
        "oracle_top10_overlap": float(np.mean(overlap)),
        "score_rmse_vs_oracle": float(
            torch.sqrt(torch.mean((scores - oracle) ** 2)).item()
        ),
        "user_cosine_vs_oracle": float((users * oracle_users).sum(dim=-1).mean().item()),
    }


def ranking_loss(
    u_hat: torch.Tensor,
    u_stale: torch.Tensor,
    target_ids: torch.Tensor,
    item_emb: torch.Tensor,
    num_neg: int,
) -> torch.Tensor:
    """Push corrected user to rank target above negatives better than stale."""
    B = target_ids.shape[0]
    num_items = item_emb.shape[0]
    neg = torch.randint(1, num_items, (B, num_neg), device=u_hat.device)
    tid = target_ids
    neg = torch.where(neg == tid.unsqueeze(1), (neg % (num_items - 1)) + 1, neg)
    cand_ids = torch.cat([tid.unsqueeze(1), neg], dim=1)
    cand = normalize_t(item_emb[cand_ids])
    logits_hat = torch.einsum("bd,bkd->bk", normalize_t(u_hat), cand) / 0.05
    logits_stale = torch.einsum("bd,bkd->bk", normalize_t(u_stale), cand) / 0.05
    # Softmax CE on positive at index 0
    loss_ce = F.cross_entropy(logits_hat, torch.zeros(B, dtype=torch.long, device=u_hat.device))
    # Prefer corrected CE better than stale CE (margin on -log p)
    p_hat = torch.softmax(logits_hat, dim=1)[:, 0]
    p_stale = torch.softmax(logits_stale, dim=1)[:, 0]
    loss_better = F.relu(0.02 - (p_hat - p_stale)).mean()
    return loss_ce + 0.5 * loss_better


def train_mlp_rank(
    in_dim: int,
    out_dim: int,
    hidden: int,
    train_data: TransitionBatch,
    val_data: TransitionBatch,
    item_emb_new: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    num_neg: int,
) -> nn.Module:
    model = MLPSidecar(in_dim, out_dim, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    item_emb_new = item_emb_new.to(device)
    best_state = None
    best_val = -1.0
    for ep in range(epochs):
        model.train()
        n = train_data.u_old.shape[0]
        idx = torch.randperm(n)
        losses = []
        for start in range(0, n, 256):
            b = idx[start : start + 256]
            u_old = train_data.u_old[b].to(device)
            u_new = train_data.u_new[b].to(device)
            feat = train_data.feat[b].to(device)
            tid = train_data.target_ids[b].to(device)
            residual = model(u_old, feat)
            u_hat = apply_correction(u_old, residual)
            loss_cos = 1.0 - (u_hat * u_new).sum(dim=-1).mean()
            # Weak ranking auxiliary: keep user close to oracle first.
            loss_rank = ranking_loss(u_hat, u_old, tid, item_emb_new, num_neg)
            loss = loss_cos + 0.05 * loss_rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            u_old = val_data.u_old.to(device)
            u_new = val_data.u_new.to(device)
            u_hat = apply_correction(u_old, model(u_old, val_data.feat.to(device)))
            val_cos = float((u_hat * u_new).sum(dim=-1).mean().item())
            # Cheap overlap proxy on val: agreement of top1 target score order vs oracle
            # Use cosine as primary early-stop (stable).
        print(
            f"  [mlp_rank] epoch {ep+1}/{epochs} loss={np.mean(losses):.4f} "
            f"val_cos={val_cos:.6f}",
            flush=True,
        )
        if val_cos > best_val:
            best_val = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model


def train_mlp_cosine(
    in_dim: int,
    out_dim: int,
    hidden: int,
    train_data: TransitionBatch,
    val_data: TransitionBatch,
    device: torch.device,
    epochs: int,
    lr: float,
) -> nn.Module:
    model = MLPSidecar(in_dim, out_dim, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best_state = None
    best_val = -1.0
    for ep in range(epochs):
        model.train()
        n = train_data.u_old.shape[0]
        idx = torch.randperm(n)
        losses = []
        for start in range(0, n, 256):
            b = idx[start : start + 256]
            u_old = train_data.u_old[b].to(device)
            u_new = train_data.u_new[b].to(device)
            feat = train_data.feat[b].to(device)
            u_hat = apply_correction(u_old, model(u_old, feat))
            loss = 1.0 - (u_hat * u_new).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            u_old = val_data.u_old.to(device)
            u_new = val_data.u_new.to(device)
            u_hat = apply_correction(u_old, model(u_old, val_data.feat.to(device)))
            val_cos = float((u_hat * u_new).sum(dim=-1).mean().item())
        print(
            f"  [mlp_cos] epoch {ep+1}/{epochs} loss={np.mean(losses):.4f} "
            f"val_cos={val_cos:.6f}",
            flush=True,
        )
        if val_cos > best_val:
            best_val = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model


def evaluate_gate_sweep(
    u_stale: torch.Tensor,
    u_corrected: torch.Tensor,
    u_oracle: torch.Tensor,
    drift: torch.Tensor,
    target_ids: torch.Tensor,
    item_emb: torch.Tensor,
    thresholds: Sequence[float],
    num_neg: int,
    seed: int,
    full_encode_ms: float,
    correct_ms: float,
) -> List[Dict[str, Any]]:
    rows = []
    for thr in thresholds:
        apply_mask = drift >= thr
        frac = float(apply_mask.float().mean().item())
        u = u_stale.clone()
        u[apply_mask] = u_corrected[apply_mask]
        m = sampled_rank_metrics(u, u_oracle, target_ids, item_emb, num_neg, seed)
        # Expected latency: always pay stale=0; pay correct_ms * frac; no full encode
        exp_ms = correct_ms * frac
        rows.append(
            {
                "gate_threshold": float(thr),
                "apply_fraction": frac,
                "skip_fraction": 1.0 - frac,
                "expected_correct_ms_per_user": exp_ms,
                "full_encode_ms_per_user": full_encode_ms,
                "speedup_vs_full": full_encode_ms / max(exp_ms, 1e-9),
                **m,
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gin", default="configs/ml-1m/hstu-b5-sampled-softmax-n128.gin")
    p.add_argument(
        "--anchor-checkpoint",
        default=(
            "ckpts/ml-1m-l200/"
            "HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_"
            "local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100"
        ),
    )
    p.add_argument(
        "--snapshot-dir",
        default="results/freshness_sidecar/b5_embonly_strong/emb_snapshots",
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/b5_embonly_strong/v2_gate_rank",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=20)
    p.add_argument("--sidecar-epochs", type=int, default=12)
    p.add_argument("--sidecar-lr", type=float, default=1e-3)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument("--num-negatives-train", type=int, default=64)
    p.add_argument("--num-negatives-eval", type=int, default=200)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    snaps = sorted(
        [
            os.path.join(args.snapshot_dir, f)
            for f in os.listdir(args.snapshot_dir)
            if f.startswith("E") and f.endswith(".pt")
        ]
    )
    print("snapshots:", [os.path.basename(s) for s in snaps], flush=True)
    anchor, later = snaps[0], snaps[1:]
    train_pairs = [(anchor, later[i]) for i in range(0, max(1, len(later) - 2))]
    val_pairs = [(anchor, later[-2])]
    test_pairs = [(anchor, later[-1]), (snaps[1], snaps[-1])]
    # Mixed-drift held-out: short consecutive + long span (for gate motivation).
    mixed_pairs = [(snaps[-2], snaps[-1]), (anchor, later[-1])]
    print(
        f"train={len(train_pairs)} val={len(val_pairs)} test={len(test_pairs)} "
        f"mixed={len(mixed_pairs)}",
        flush=True,
    )

    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    model.eval()
    for pp in model.parameters():
        pp.requires_grad = False
    eval_loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    def gather(pairs):
        return cat_batches(
            [
                collect_transition(
                    model,
                    load_embedding_table(a),
                    load_embedding_table(b),
                    eval_loader,
                    device,
                    args.max_batches,
                )
                for a, b in pairs
            ]
        )

    print("collecting transitions...", flush=True)
    train_data = gather(train_pairs)
    val_data = gather(val_pairs)
    test_data = gather(test_pairs)
    mixed_data = gather(mixed_pairs)
    print(
        f"sizes train/val/test/mixed = "
        f"{train_data.u_old.shape[0]}/{val_data.u_old.shape[0]}/"
        f"{test_data.u_old.shape[0]}/{mixed_data.u_old.shape[0]}",
        flush=True,
    )
    print(
        f"test drift: mean={float(test_data.drift_score.mean()):.5f} "
        f"p50={float(test_data.drift_score.median()):.5f} "
        f"p90={float(test_data.drift_score.quantile(0.9)):.5f}",
        flush=True,
    )

    # Item emb for ranking loss: use first test pair's new table as proxy;
    # for training use last train pair's new emb (closer to mid timeline).
    item_train = load_embedding_table(train_pairs[-1][1]).float()
    item_test = load_embedding_table(test_pairs[0][1]).float()

    dim = train_data.u_old.shape[1]
    in_dim = dim + train_data.feat.shape[1]

    mlp_cos = train_mlp_cosine(
        in_dim,
        dim,
        args.mlp_hidden,
        train_data,
        val_data,
        device,
        args.sidecar_epochs,
        args.sidecar_lr,
    )
    mlp_rank = train_mlp_rank(
        in_dim,
        dim,
        args.mlp_hidden,
        train_data,
        val_data,
        item_train,
        device,
        args.sidecar_epochs,
        args.sidecar_lr,
        args.num_negatives_train,
    )

    # Corrections on test
    with torch.no_grad():
        u_old = test_data.u_old.to(device)
        feat = test_data.feat.to(device)
        t0 = time.time()
        u_cos = apply_correction(u_old, mlp_cos(u_old, feat)).cpu()
        t_cos = time.time() - t0
        t0 = time.time()
        u_rank = apply_correction(u_old, mlp_rank(u_old, feat)).cpu()
        t_rank = time.time() - t0

    n_test = test_data.u_old.shape[0]
    correct_ms_cos = 1000.0 * t_cos / n_test
    correct_ms_rank = 1000.0 * t_rank / n_test

    # Full encode latency
    emb_new = item_test.to(device)
    t0 = time.time()
    n_full = 0
    for i, row in enumerate(eval_loader):
        if i >= min(5, args.max_batches):
            break
        seq_features, _, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        _ = encode_with_embedding(
            model,
            emb_new,
            seq_features.past_ids,
            seq_features.past_lengths,
            seq_features.past_payloads,
        )
        n_full += seq_features.past_ids.size(0)
    full_ms = 1000.0 * (time.time() - t0) / max(n_full, 1)

    base_methods = {
        "stale": test_data.u_old,
        "mlp_cosine": u_cos,
        "mlp_rank": u_rank,
        "latest_oracle": test_data.u_new,
    }
    ranking = {
        name: sampled_rank_metrics(
            users,
            test_data.u_new,
            test_data.target_ids,
            item_test,
            args.num_negatives_eval,
            args.seed,
        )
        for name, users in base_methods.items()
    }
    for name, m in ranking.items():
        stale = ranking["stale"]
        denom = max(1.0 - stale["user_cosine_vs_oracle"], 1e-8)
        m["cosine_error_recovery"] = float(
            1.0 - (1.0 - m["user_cosine_vs_oracle"]) / denom
        )
        # overlap lift toward 1.0
        denom_o = max(1.0 - stale["oracle_top10_overlap"], 1e-8)
        m["overlap_gap_recovery"] = float(
            (m["oracle_top10_overlap"] - stale["oracle_top10_overlap"]) / denom_o
        )

    # Gate sweep on mlp_rank (best expected for ranking)
    drift = test_data.drift_score
    qs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    thresholds = [0.0] + [float(drift.quantile(q)) for q in qs[1:-1]] + [float(drift.max()) + 1.0]
    # unique sorted
    thresholds = sorted(set(round(t, 8) for t in thresholds))

    gate_cos = evaluate_gate_sweep(
        test_data.u_old,
        u_cos,
        test_data.u_new,
        drift,
        test_data.target_ids,
        item_test,
        thresholds,
        args.num_negatives_eval,
        args.seed,
        full_ms,
        correct_ms_cos,
    )
    gate_rank = evaluate_gate_sweep(
        test_data.u_old,
        u_rank,
        test_data.u_new,
        drift,
        test_data.target_ids,
        item_test,
        thresholds,
        args.num_negatives_eval,
        args.seed,
        full_ms,
        correct_ms_rank,
    )

    # Oracle upper bound: gate by true user-angle error (cheating diagnostic)
    true_err = 1.0 - (test_data.u_old * test_data.u_new).sum(dim=-1)
    true_thrs = sorted(
        set(
            [0.0]
            + [float(true_err.quantile(q)) for q in [0.2, 0.4, 0.6, 0.8, 0.9]]
            + [float(true_err.max()) + 1.0]
        )
    )
    gate_oracle_err = evaluate_gate_sweep(
        test_data.u_old,
        u_rank,
        test_data.u_new,
        true_err,
        test_data.target_ids,
        item_test,
        true_thrs,
        args.num_negatives_eval,
        args.seed,
        full_ms,
        correct_ms_rank,
    )

    # Mixed-drift gate sweep with mlp_cosine (primary method).
    with torch.no_grad():
        u_old_m = mixed_data.u_old.to(device)
        feat_m = mixed_data.feat.to(device)
        u_cos_m = apply_correction(u_old_m, mlp_cos(u_old_m, feat_m)).cpu()
        u_rank_m = apply_correction(u_old_m, mlp_rank(u_old_m, feat_m)).cpu()
    item_mixed = load_embedding_table(mixed_pairs[-1][1]).float()
    drift_m = mixed_data.drift_score
    thr_m = sorted(
        set(
            [0.0]
            + [float(drift_m.quantile(q)) for q in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
            + [float(drift_m.max()) + 1.0]
        )
    )
    gate_mixed_cos = evaluate_gate_sweep(
        mixed_data.u_old,
        u_cos_m,
        mixed_data.u_new,
        drift_m,
        mixed_data.target_ids,
        item_mixed,
        thr_m,
        args.num_negatives_eval,
        args.seed,
        full_ms,
        correct_ms_cos,
    )
    ranking_mixed = {
        "stale": sampled_rank_metrics(
            mixed_data.u_old,
            mixed_data.u_new,
            mixed_data.target_ids,
            item_mixed,
            args.num_negatives_eval,
            args.seed,
        ),
        "mlp_cosine": sampled_rank_metrics(
            u_cos_m,
            mixed_data.u_new,
            mixed_data.target_ids,
            item_mixed,
            args.num_negatives_eval,
            args.seed,
        ),
        "latest_oracle": sampled_rank_metrics(
            mixed_data.u_new,
            mixed_data.u_new,
            mixed_data.target_ids,
            item_mixed,
            args.num_negatives_eval,
            args.seed,
        ),
    }

    out = {
        "snapshot_dir": args.snapshot_dir,
        "train_pairs": [[os.path.basename(a), os.path.basename(b)] for a, b in train_pairs],
        "val_pairs": [[os.path.basename(a), os.path.basename(b)] for a, b in val_pairs],
        "test_pairs": [[os.path.basename(a), os.path.basename(b)] for a, b in test_pairs],
        "num_users_test": int(n_test),
        "drift_stats": {
            "mean": float(drift.mean()),
            "p50": float(drift.median()),
            "p90": float(drift.quantile(0.9)),
            "p99": float(drift.quantile(0.99)),
        },
        "latency_ms_per_user": {
            "mlp_cosine": correct_ms_cos,
            "mlp_rank": correct_ms_rank,
            "full_encode": full_ms,
        },
        "ungated_ranking": ranking,
        "gate_sweep_mlp_cosine": gate_cos,
        "gate_sweep_mlp_rank": gate_rank,
        "gate_sweep_by_true_user_error_diagnostic": gate_oracle_err,
        "mixed_pairs": [[os.path.basename(a), os.path.basename(b)] for a, b in mixed_pairs],
        "mixed_ungated_ranking": ranking_mixed,
        "gate_sweep_mixed_mlp_cosine": gate_mixed_cos,
        "notes": {
            "drift_score": "mean ||Δe|| over valid history positions",
            "gate": "apply sidecar iff drift_score >= threshold else keep stale",
            "primary_metrics": "oracle_top10_overlap, user_cosine_vs_oracle, score_rmse",
        },
    }
    out_json = os.path.join(args.output_dir, "v2_metrics.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_json}", flush=True)

    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Ungated bar
    names = ["stale", "mlp_cosine", "mlp_rank", "latest_oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(names, [ranking[n]["oracle_top10_overlap"] for n in names])
    axes[0].set_title("Top-10 overlap vs oracle")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(names, [ranking[n]["user_cosine_vs_oracle"] for n in names])
    axes[1].set_title("User cosine vs oracle")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Ungated sidecar: cosine loss vs ranking loss")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_ungated.png"), dpi=150)
    plt.close(fig)

    # Pareto: apply_fraction vs overlap
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(
        [r["apply_fraction"] for r in gate_rank],
        [r["oracle_top10_overlap"] for r in gate_rank],
        "o-",
        label="gate by Δe energy (mlp_rank)",
    )
    ax.plot(
        [r["apply_fraction"] for r in gate_cos],
        [r["oracle_top10_overlap"] for r in gate_cos],
        "s--",
        label="gate by Δe energy (mlp_cos)",
    )
    ax.plot(
        [r["apply_fraction"] for r in gate_oracle_err],
        [r["oracle_top10_overlap"] for r in gate_oracle_err],
        "^:",
        label="oracle gate by true user error (diag)",
    )
    ax.axhline(ranking["stale"]["oracle_top10_overlap"], color="gray", ls=":", label="stale")
    ax.axhline(ranking["latest_oracle"]["oracle_top10_overlap"], color="black", ls="--", label="oracle")
    ax.set_xlabel("Fraction of users applying sidecar")
    ax.set_ylabel("Top-10 overlap vs full-encode oracle")
    ax.set_title("Drift gate Pareto (quality vs compute)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "02_gate_pareto_overlap.png"), dpi=150)
    plt.close(fig)

    # Latency–quality
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(
        [r["expected_correct_ms_per_user"] for r in gate_rank],
        [r["oracle_top10_overlap"] for r in gate_rank],
        "o-",
        label="gated mlp_rank",
    )
    ax.scatter([0.0], [ranking["stale"]["oracle_top10_overlap"]], s=70, label="stale")
    ax.scatter([full_ms], [ranking["latest_oracle"]["oracle_top10_overlap"]], s=70, label="full encode")
    ax.scatter([correct_ms_rank], [ranking["mlp_rank"]["oracle_top10_overlap"]], s=70, label="always mlp_rank")
    ax.set_xlabel("Expected ms / user")
    ax.set_ylabel("Top-10 overlap vs oracle")
    ax.set_title("Quality–latency Pareto")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_latency_pareto.png"), dpi=150)
    plt.close(fig)

    # Drift vs true error scatter
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(drift.numpy(), true_err.numpy(), s=4, alpha=0.25)
    ax.set_xlabel("drift_score = mean ||Δe||")
    ax.set_ylabel("1 - cos(u_stale, u_oracle)")
    corr = float(np.corrcoef(drift.numpy(), true_err.numpy())[0, 1])
    ax.set_title(f"Gate signal vs true user error (corr={corr:.3f})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "04_drift_vs_true_error.png"), dpi=150)
    plt.close(fig)

    # Mixed-drift gate pareto
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(
        [r["apply_fraction"] for r in gate_mixed_cos],
        [r["oracle_top10_overlap"] for r in gate_mixed_cos],
        "o-",
        label="mixed: short+long (mlp_cos gated)",
    )
    ax.plot(
        [r["apply_fraction"] for r in gate_cos],
        [r["oracle_top10_overlap"] for r in gate_cos],
        "s--",
        label="long-only (mlp_cos gated)",
    )
    ax.axhline(
        ranking_mixed["stale"]["oracle_top10_overlap"],
        color="gray",
        ls=":",
        label="mixed stale",
    )
    ax.set_xlabel("Fraction applying sidecar")
    ax.set_ylabel("Top-10 overlap vs oracle")
    ax.set_title("Gate helps more when drift is heterogeneous")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "05_mixed_gate_pareto.png"), dpi=150)
    plt.close(fig)

    print("\n=== ungated ===")
    for n in names:
        m = ranking[n]
        print(
            f"{n}: overlap={m['oracle_top10_overlap']:.4f} "
            f"cos={m['user_cosine_vs_oracle']:.6f} "
            f"cos_rec={m['cosine_error_recovery']:.1%} "
            f"ov_rec={m['overlap_gap_recovery']:.1%}"
        )
    best_gate = max(gate_cos, key=lambda r: r["oracle_top10_overlap"])
    print("\n=== best gate (long-only, mlp_cos) ===")
    print(
        f"thr={best_gate['gate_threshold']:.5f} apply={best_gate['apply_fraction']:.2f} "
        f"overlap={best_gate['oracle_top10_overlap']:.4f} "
        f"cos={best_gate['user_cosine_vs_oracle']:.6f} "
        f"ms={best_gate['expected_correct_ms_per_user']:.4f}"
    )
    best_mixed = max(gate_mixed_cos, key=lambda r: r["oracle_top10_overlap"])
    print("=== best gate (mixed, mlp_cos) ===")
    print(
        f"thr={best_mixed['gate_threshold']:.5f} apply={best_mixed['apply_fraction']:.2f} "
        f"overlap={best_mixed['oracle_top10_overlap']:.4f} "
        f"(stale={ranking_mixed['stale']['oracle_top10_overlap']:.4f}, "
        f"always={ranking_mixed['mlp_cosine']['oracle_top10_overlap']:.4f})"
    )
    print(f"drift_vs_true_err_corr={corr:.3f}")
    print(f"latency full={full_ms:.4f}ms always_rank={correct_ms_rank:.4f}ms")


if __name__ == "__main__":
    main()
