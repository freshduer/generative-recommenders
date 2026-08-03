#!/usr/bin/env python3
"""
Formal motivation pipeline for Freshness Sidecar:

Stage A (emb-only):
  Load HSTU dense+emb from anchor ckpt, freeze all non-embedding params,
  continue training ONLY item embeddings, save embedding tables every N epochs.

Stage B (sidecar):
  Using frozen dense + saved emb snapshots E0..Ek:
    - train transitions: early E_i -> E_{i+1}
    - test transitions: later unseen E_j -> E_{j+1}
  Compare:
    stale / linear / mlp / attention-sidecar / full-latest oracle
  Metrics: user cosine, sampled HR@10/NDCG@10, recovery rate, latency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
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
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)


EMBEDDING_KEY = "_embedding_module._item_emb.weight"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def normalize_t(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def checkpoint_state(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    return {k.removeprefix("module."): v for k, v in state.items()}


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
    model = model.to(device)
    return model, dataset


def freeze_non_embedding(model: HSTU) -> int:
    n_train = 0
    for name, p in model.named_parameters():
        if name.endswith(EMBEDDING_KEY) or name.endswith("_item_emb.weight"):
            p.requires_grad = True
            n_train += p.numel()
        else:
            p.requires_grad = False
    return n_train


def save_embedding_table(model: HSTU, path: str, meta: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    weight = model._embedding_module._item_emb.weight.detach().cpu()
    payload = {"item_emb.weight": weight, "meta": meta}
    torch.save(payload, path)


def load_embedding_table(path: str) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "item_emb.weight" in obj:
        return obj["item_emb.weight"].float()
    if isinstance(obj, dict):
        # support raw state-dict style
        for k, v in obj.items():
            if str(k).endswith("item_emb.weight"):
                return v.float()
    raise ValueError(f"Unrecognized embedding snapshot: {path}")


@torch.no_grad()
def encode_with_embedding(
    model: HSTU,
    emb_table: torch.Tensor,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
) -> torch.Tensor:
    past_emb = emb_table.to(past_ids.device)[past_ids]
    u = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_emb,
        past_payloads=past_payloads,
    )
    return normalize_t(u.float())


def run_emb_only(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    n_train = freeze_non_embedding(model)
    print(f"model={model.debug_str()} trainable_params={n_train}", flush=True)

    # Only optimize embedding.
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=0.0,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.temperature,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=dataset.max_item_id,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=dataset.all_item_ids,
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)

    gin.clear_config()
    gin.parse_config_file(args.gin)
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    train_loader = torch.utils.data.DataLoader(
        dataset.train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    out_dir = os.path.join(args.output_dir, "emb_snapshots")
    os.makedirs(out_dir, exist_ok=True)
    save_embedding_table(
        model,
        os.path.join(out_dir, "E000.pt"),
        {"epoch": 0, "source": "anchor", "checkpoint": args.anchor_checkpoint},
    )
    print(f"saved {out_dir}/E000.pt", flush=True)

    timeline: List[Dict[str, Any]] = []
    t0 = time.time()
    for epoch in range(1, args.emb_epochs + 1):
        # Keep whole model in eval so HSTU dropout stays off; emb still gets grads.
        model.eval()
        losses = []
        for row in train_loader:
            seq_features, target_ids, _ = movielens_seq_features_from_row(
                row,
                device=device.index if device.type == "cuda" else device,
                max_output_length=11,
            )
            B, N = seq_features.past_ids.shape
            seq_features.past_ids.scatter_(
                dim=1,
                index=seq_features.past_lengths.view(-1, 1),
                src=target_ids.view(-1, 1),
            )
            opt.zero_grad(set_to_none=True)
            input_embeddings = model.get_item_embeddings(seq_features.past_ids)
            seq_embeddings = model(
                past_lengths=seq_features.past_lengths,
                past_ids=seq_features.past_ids,
                past_embeddings=input_embeddings,
                past_payloads=seq_features.past_payloads,
            )
            supervision_ids = seq_features.past_ids
            negatives._item_emb = model._embedding_module._item_emb
            ar_mask = supervision_ids[:, 1:] != 0
            loss, _ = ar_loss(
                lengths=seq_features.past_lengths,
                output_embeddings=seq_embeddings[:, :-1, :],
                supervision_ids=supervision_ids[:, 1:],
                supervision_embeddings=input_embeddings[:, 1:, :],
                supervision_weights=ar_mask.float(),
                negatives_sampler=negatives,
                **seq_features.past_payloads,
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else 0.0
        rec = {
            "epoch": epoch,
            "loss": mean_loss,
            "elapsed_s": time.time() - t0,
        }
        timeline.append(rec)
        print(
            f"[emb-only] epoch={epoch}/{args.emb_epochs} loss={mean_loss:.6f} "
            f"elapsed={rec['elapsed_s']:.1f}s",
            flush=True,
        )
        if epoch % args.save_every == 0 or epoch == args.emb_epochs:
            path = os.path.join(out_dir, f"E{epoch:03d}.pt")
            save_embedding_table(
                model,
                path,
                {"epoch": epoch, "loss": mean_loss, "elapsed_s": rec["elapsed_s"]},
            )
            print(f"saved {path}", flush=True)

    with open(os.path.join(args.output_dir, "emb_only_timeline.json"), "w") as f:
        json.dump(timeline, f, indent=2)


def history_delta_features(
    delta: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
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


def history_delta_features_compact(
    delta: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """
    Slim Δe summary for high-d models: global mean, recent, max-Δe, 3 scalars.
    Dim = 3*d + 3 (vs full 7*d + 7).
    """
    batch_size, seq_len, dim = delta.shape
    positions = torch.arange(seq_len, device=delta.device).unsqueeze(0)
    valid = positions < lengths.unsqueeze(1)
    valid_count = valid.sum(dim=1, keepdim=True).clamp_min(1)
    global_mean = (delta * valid.unsqueeze(-1)).sum(dim=1) / valid_count.float()
    last_index = (lengths - 1).clamp_min(0)
    recent = delta[torch.arange(batch_size, device=delta.device), last_index]
    delta_norm = delta.norm(dim=-1).masked_fill(~valid, -1.0)
    max_index = delta_norm.argmax(dim=1)
    max_delta = delta[torch.arange(batch_size, device=delta.device), max_index]
    valid_norm = delta.norm(dim=-1) * valid.float()
    scalars = torch.cat(
        [
            valid_norm.sum(dim=1, keepdim=True) / valid_count.float(),
            valid_norm.max(dim=1, keepdim=True).values,
            lengths.float().unsqueeze(1) / float(max(seq_len, 1)),
        ],
        dim=1,
    )
    return torch.cat([global_mean, recent, max_delta, scalars], dim=1)


class LinearSidecar(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, u_old: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([u_old, feat], dim=-1))


class MLPSidecar(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, u_old: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([u_old, feat], dim=-1))


class BottleneckMLPSidecar(nn.Module):
    """Project Δe features to a small bottleneck before concat with u."""

    def __init__(
        self,
        u_dim: int,
        feat_dim: int,
        out_dim: int,
        hidden: int = 256,
        feat_bottleneck: int = 64,
    ):
        super().__init__()
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_bottleneck),
            nn.ReLU(),
            nn.LayerNorm(feat_bottleneck),
        )
        self.net = nn.Sequential(
            nn.Linear(u_dim + feat_bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, u_old: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([u_old, self.feat_proj(feat)], dim=-1))


class AttentionSidecar(nn.Module):
    """Single-query attention over history positions using Δe as value."""

    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.q = nn.Linear(dim, hidden, bias=False)
        self.k = nn.Linear(dim + 2, hidden, bias=False)  # delta + recency + valid
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(
        self,
        u_old: torch.Tensor,
        delta: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        # u_old: [B,D], delta: [B,N,D]
        B, N, D = delta.shape
        positions = torch.arange(N, device=delta.device).unsqueeze(0)
        valid = (positions < lengths.unsqueeze(1)).float()
        recency = (lengths.unsqueeze(1) - 1 - positions).clamp_min(0).float()
        recency = recency / lengths.unsqueeze(1).clamp_min(1).float()
        aux = torch.stack([recency, valid], dim=-1)  # [B,N,2]
        q = self.q(u_old).unsqueeze(1)  # [B,1,H]
        k = self.k(torch.cat([delta, aux], dim=-1))  # [B,N,H]
        v = self.v(delta)  # [B,N,D]
        logits = (q * k).sum(dim=-1) / (k.size(-1) ** 0.5)  # [B,N]
        logits = logits.masked_fill(valid <= 0, -1e4)
        alpha = torch.softmax(logits, dim=-1)
        r = (alpha.unsqueeze(-1) * v).sum(dim=1)
        g = self.gate(torch.cat([u_old, r], dim=-1))
        return self.out(g * r)


class HybridSidecar(nn.Module):
    """
    Attention over per-position Δe + MLP on (u, f(Δe)).
    Stronger inductive bias for deeper HSTU / higher-d residuals.
    """

    def __init__(
        self,
        dim: int,
        feat_dim: int,
        hidden: int = 512,
        attn_hidden: int = 64,
        feat_bottleneck: int = 64,
    ):
        super().__init__()
        self.attn = AttentionSidecar(dim, hidden=attn_hidden)
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_bottleneck),
            nn.ReLU(),
            nn.LayerNorm(feat_bottleneck),
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim + feat_bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )
        self.mix = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        with torch.no_grad():
            self.mix[-1].weight.normal_(0.0, 1e-3)
            self.mix[-1].bias.zero_()
            self.mlp[-1].weight.normal_(0.0, 1e-3)
            self.mlp[-1].bias.zero_()

    def forward(
        self,
        u_old: torch.Tensor,
        feat: torch.Tensor,
        delta: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        r_attn = self.attn(u_old, delta, lengths)
        r_mlp = self.mlp(torch.cat([u_old, self.feat_proj(feat)], dim=-1))
        return self.mix(torch.cat([r_attn, r_mlp], dim=-1))


@dataclass
class TransitionBatch:
    u_old: torch.Tensor
    u_new: torch.Tensor
    feat: torch.Tensor
    delta: torch.Tensor
    lengths: torch.Tensor
    target_ids: torch.Tensor


@torch.no_grad()
def collect_transition(
    model: HSTU,
    emb_old: torch.Tensor,
    emb_new: torch.Tensor,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int,
) -> TransitionBatch:
    us_old: List[torch.Tensor] = []
    us_new: List[torch.Tensor] = []
    feats: List[torch.Tensor] = []
    deltas: List[torch.Tensor] = []
    lens: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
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
        us_old.append(u_old.cpu())
        us_new.append(u_new.cpu())
        feats.append(feat.cpu())
        deltas.append(delta.cpu())
        lens.append(lengths.cpu())
        targets.append(target_ids.view(-1).cpu())
    return TransitionBatch(
        u_old=torch.cat(us_old),
        u_new=torch.cat(us_new),
        feat=torch.cat(feats),
        delta=torch.cat(deltas),
        lengths=torch.cat(lens),
        target_ids=torch.cat(targets),
    )


def apply_correction(
    u_old: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    # Project residual to tangent then exp-map-ish via ambient add + renorm.
    parallel = (residual * u_old).sum(dim=-1, keepdim=True) * u_old
    tangent = residual - parallel
    return normalize_t(u_old + tangent)


def sampled_ranking_metrics(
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
    overlap = []
    for i in range(n):
        a = set(top10[i].tolist())
        b = set(otop10[i].tolist())
        overlap.append(len(a & b) / 10.0)
    return {
        "hr_at_10_sampled": float(hr10),
        "ndcg_at_10_sampled": float(ndcg),
        "oracle_top10_overlap": float(np.mean(overlap)),
        "score_rmse_vs_oracle": float(
            torch.sqrt(torch.mean((scores - oracle) ** 2)).item()
        ),
        "user_cosine_vs_oracle": float((users * oracle_users).sum(dim=-1).mean().item()),
    }


def train_sidecar_model(
    name: str,
    model: nn.Module,
    train_data: TransitionBatch,
    val_data: TransitionBatch,
    device: torch.device,
    epochs: int,
    lr: float,
    use_attention: bool,
) -> nn.Module:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best_state = None
    best_val = -1.0
    for ep in range(epochs):
        model.train()
        # mini-batch over CPU tensors
        n = train_data.u_old.shape[0]
        idx = torch.randperm(n)
        losses = []
        for start in range(0, n, 256):
            b = idx[start : start + 256]
            u_old = train_data.u_old[b].to(device)
            u_new = train_data.u_new[b].to(device)
            feat = train_data.feat[b].to(device)
            if use_attention:
                residual = model(
                    u_old,
                    train_data.delta[b].to(device),
                    train_data.lengths[b].to(device),
                )
            else:
                residual = model(u_old, feat)
            u_hat = apply_correction(u_old, residual)
            loss_dir = 1.0 - (u_hat * u_new).sum(dim=-1).mean()
            # ranking-ish: push corrected closer than stale
            stale_cos = (u_old * u_new).sum(dim=-1)
            hat_cos = (u_hat * u_new).sum(dim=-1)
            loss_margin = F.relu(0.01 - (hat_cos - stale_cos)).mean()
            loss = loss_dir + 0.2 * loss_margin
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            u_old = val_data.u_old.to(device)
            u_new = val_data.u_new.to(device)
            if use_attention:
                residual = model(
                    u_old, val_data.delta.to(device), val_data.lengths.to(device)
                )
            else:
                residual = model(u_old, val_data.feat.to(device))
            u_hat = apply_correction(u_old, residual)
            val_cos = float((u_hat * u_new).sum(dim=-1).mean().item())
        print(
            f"  [{name}] epoch {ep+1}/{epochs} train_loss={np.mean(losses):.4f} "
            f"val_cos={val_cos:.6f}",
            flush=True,
        )
        if val_cos > best_val:
            best_val = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    return model


def run_sidecar(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    snap_dir = os.path.join(args.output_dir, "emb_snapshots")
    snaps = sorted(
        [
            os.path.join(snap_dir, f)
            for f in os.listdir(snap_dir)
            if f.startswith("E") and f.endswith(".pt")
        ]
    )
    if len(snaps) < 4:
        raise RuntimeError(f"Need >=4 embedding snapshots in {snap_dir}, found {len(snaps)}")
    print(f"found snapshots: {[os.path.basename(s) for s in snaps]}", flush=True)

    # Transitions.
    if args.pair_mode == "consecutive":
        pairs = [(snaps[i], snaps[i + 1]) for i in range(len(snaps) - 1)]
        n_train = max(1, int(0.6 * len(pairs)))
        n_val = max(1, int(0.2 * len(pairs)))
        train_pairs = pairs[:n_train]
        val_pairs = pairs[n_train : n_train + n_val]
        test_pairs = pairs[n_train + n_val :]
        if not test_pairs:
            test_pairs = [pairs[-1]]
            train_pairs = [p for p in train_pairs if p != pairs[-1]]
            val_pairs = [p for p in val_pairs if p != pairs[-1]] or val_pairs
    elif args.pair_mode == "anchor-to-later":
        # Stronger ranking gap: E0 -> Et for increasing t; hold out longest spans.
        anchor = snaps[0]
        later = snaps[1:]
        if len(later) < 3:
            raise RuntimeError("Need >=3 later snapshots for anchor-to-later")
        # train on shorter/medium spans, val mid, test longest
        train_pairs = [(anchor, later[i]) for i in range(0, max(1, len(later) - 2))]
        val_pairs = [(anchor, later[-2])]
        test_pairs = [(anchor, later[-1])]
        # also add a second long held-out if available (e.g. E002->last)
        if len(snaps) >= 4:
            test_pairs.append((snaps[1], snaps[-1]))
    else:
        raise ValueError(f"Unknown pair_mode={args.pair_mode}")
    print(
        f"pair_mode={args.pair_mode} train_pairs={len(train_pairs)} "
        f"val_pairs={len(val_pairs)} test_pairs={len(test_pairs)}",
        flush=True,
    )

    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    gin.clear_config()
    gin.parse_config_file(args.gin)
    eval_loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    def gather_pairs(pair_list: Sequence[Tuple[str, str]]) -> TransitionBatch:
        chunks: List[TransitionBatch] = []
        for a, b in pair_list:
            print(f"collect {os.path.basename(a)} -> {os.path.basename(b)}", flush=True)
            chunks.append(
                collect_transition(
                    model=model,
                    emb_old=load_embedding_table(a),
                    emb_new=load_embedding_table(b),
                    loader=eval_loader,
                    device=device,
                    max_batches=args.max_batches,
                )
            )
        return TransitionBatch(
            u_old=torch.cat([c.u_old for c in chunks]),
            u_new=torch.cat([c.u_new for c in chunks]),
            feat=torch.cat([c.feat for c in chunks]),
            delta=torch.cat([c.delta for c in chunks]),
            lengths=torch.cat([c.lengths for c in chunks]),
            target_ids=torch.cat([c.target_ids for c in chunks]),
        )

    train_data = gather_pairs(train_pairs)
    val_data = gather_pairs(val_pairs)
    test_data = gather_pairs(test_pairs)
    print(
        f"sizes train/val/test users = "
        f"{train_data.u_old.shape[0]}/{val_data.u_old.shape[0]}/{test_data.u_old.shape[0]}",
        flush=True,
    )

    dim = train_data.u_old.shape[1]
    feat_dim = train_data.feat.shape[1]
    in_dim = dim + feat_dim

    linear = train_sidecar_model(
        "linear",
        LinearSidecar(in_dim, dim),
        train_data,
        val_data,
        device,
        args.sidecar_epochs,
        args.sidecar_lr,
        use_attention=False,
    )
    mlp = train_sidecar_model(
        "mlp",
        MLPSidecar(in_dim, dim, hidden=args.mlp_hidden),
        train_data,
        val_data,
        device,
        args.sidecar_epochs,
        args.sidecar_lr,
        use_attention=False,
    )
    attn = train_sidecar_model(
        "attention",
        AttentionSidecar(dim, hidden=args.attn_hidden),
        train_data,
        val_data,
        device,
        args.sidecar_epochs,
        args.sidecar_lr,
        use_attention=True,
    )

    # Evaluate on held-out transitions.
    item_new = None
    # Use the "new" emb of first test pair for candidate table ranking.
    item_new = load_embedding_table(test_pairs[0][1]).float()

    methods: Dict[str, torch.Tensor] = {"stale": test_data.u_old}
    with torch.no_grad():
        u_old = test_data.u_old.to(device)
        feat = test_data.feat.to(device)
        delta = test_data.delta.to(device)
        lengths = test_data.lengths.to(device)

        t0 = time.time()
        r = linear(u_old, feat)
        methods["linear"] = apply_correction(u_old, r).cpu()
        t_linear = time.time() - t0

        t0 = time.time()
        r = mlp(u_old, feat)
        methods["mlp"] = apply_correction(u_old, r).cpu()
        t_mlp = time.time() - t0

        t0 = time.time()
        r = attn(u_old, delta, lengths)
        methods["attention"] = apply_correction(u_old, r).cpu()
        t_attn = time.time() - t0

        # Full latest oracle timing: re-encode with new emb on same users.
        # Approximate by already-available u_new; measure encode cost separately on one batch.
        methods["latest_oracle"] = test_data.u_new

    # Measure full encode cost on a few batches.
    emb_new = item_new.to(device)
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
    t_full = (time.time() - t0) / max(n_full, 1)
    # Sidecar latency per user
    n_test = test_data.u_old.shape[0]
    latency = {
        "stale_ms_per_user": 0.0,
        "linear_ms_per_user": 1000.0 * t_linear / n_test,
        "mlp_ms_per_user": 1000.0 * t_mlp / n_test,
        "attention_ms_per_user": 1000.0 * t_attn / n_test,
        "full_encode_ms_per_user": 1000.0 * t_full,
    }

    ranking: Dict[str, Dict[str, float]] = {}
    for name, users in methods.items():
        ranking[name] = sampled_ranking_metrics(
            users=users,
            oracle_users=test_data.u_new,
            target_ids=test_data.target_ids,
            item_emb=item_new,
            num_negatives=args.num_negatives_eval,
            seed=args.seed,
        )

    stale = ranking["stale"]
    oracle = ranking["latest_oracle"]
    for name, m in ranking.items():
        denom = max(oracle["hr_at_10_sampled"] - stale["hr_at_10_sampled"], 1e-8)
        m["hr_gap_recovery"] = float(
            (m["hr_at_10_sampled"] - stale["hr_at_10_sampled"]) / denom
        )
        denom = max(oracle["ndcg_at_10_sampled"] - stale["ndcg_at_10_sampled"], 1e-8)
        m["ndcg_gap_recovery"] = float(
            (m["ndcg_at_10_sampled"] - stale["ndcg_at_10_sampled"]) / denom
        )
        denom = max(1.0 - stale["user_cosine_vs_oracle"], 1e-8)
        m["cosine_error_recovery"] = float(
            1.0 - (1.0 - m["user_cosine_vs_oracle"]) / denom
        )

    metrics = {
        "anchor_checkpoint": args.anchor_checkpoint,
        "snapshots": [os.path.basename(s) for s in snaps],
        "train_pairs": [
            [os.path.basename(a), os.path.basename(b)] for a, b in train_pairs
        ],
        "val_pairs": [[os.path.basename(a), os.path.basename(b)] for a, b in val_pairs],
        "test_pairs": [
            [os.path.basename(a), os.path.basename(b)] for a, b in test_pairs
        ],
        "num_users_test": int(n_test),
        "latency_ms_per_user": latency,
        "ranking": ranking,
        "definitions": {
            "stale": "u from old emb, score vs new candidate emb",
            "sidecar": "u_hat = normalize(u_old + tangent(residual(u_old, updates)))",
            "latest_oracle": "full HSTU encode with new emb under frozen dense",
        },
    }
    metrics_name = (
        "sidecar_metrics.json"
        if args.pair_mode == "consecutive"
        else f"sidecar_metrics_{args.pair_mode.replace('-', '_')}.json"
    )
    out_json = os.path.join(args.output_dir, metrics_name)
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {out_json}", flush=True)

    # Plots
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    names = ["stale", "linear", "mlp", "attention", "latest_oracle"]
    hr = [ranking[n]["hr_at_10_sampled"] for n in names]
    ndcg = [ranking[n]["ndcg_at_10_sampled"] for n in names]
    overlap = [ranking[n]["oracle_top10_overlap"] for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].bar(names, hr)
    axes[0].set_title("Sampled HR@10")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(names, ndcg)
    axes[1].set_title("Sampled NDCG@10")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[2].bar(names, overlap)
    axes[2].set_title("Top-10 overlap vs oracle")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(True, axis="y", alpha=0.3)
    fig.suptitle(
        f"Freshness sidecar ({args.pair_mode}) on held-out emb-only transitions"
    )
    fig.tight_layout()
    suffix = "" if args.pair_mode == "consecutive" else f"_{args.pair_mode.replace('-', '_')}"
    fig.savefig(os.path.join(plot_dir, f"01_ranking_quality{suffix}.png"), dpi=150)
    plt.close(fig)

    lat_names = ["stale", "linear", "mlp", "attention", "full_encode"]
    lat_vals = [
        latency["stale_ms_per_user"],
        latency["linear_ms_per_user"],
        latency["mlp_ms_per_user"],
        latency["attention_ms_per_user"],
        latency["full_encode_ms_per_user"],
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(lat_names, lat_vals)
    ax.set_ylabel("ms / user")
    ax.set_title("Latency: sidecar correction vs full HSTU encode")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"02_latency{suffix}.png"), dpi=150)
    plt.close(fig)

    # Pareto-ish scatter: latency vs HR
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for n, x, y in zip(
        ["stale", "linear", "mlp", "attention", "full_encode"],
        lat_vals,
        [
            ranking["stale"]["hr_at_10_sampled"],
            ranking["linear"]["hr_at_10_sampled"],
            ranking["mlp"]["hr_at_10_sampled"],
            ranking["attention"]["hr_at_10_sampled"],
            ranking["latest_oracle"]["hr_at_10_sampled"],
        ],
    ):
        ax.scatter([x], [y], s=60)
        ax.text(x, y, " " + n, fontsize=9)
    ax.set_xlabel("Latency (ms / user)")
    ax.set_ylabel("Sampled HR@10")
    ax.set_title(f"Quality–latency Pareto ({args.pair_mode})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"03_pareto{suffix}.png"), dpi=150)
    plt.close(fig)

    print("\n=== sidecar summary ===")
    for n in names:
        m = ranking[n]
        print(
            f"{n}: HR={m['hr_at_10_sampled']:.4f} "
            f"NDCG={m['ndcg_at_10_sampled']:.4f} "
            f"overlap={m['oracle_top10_overlap']:.4f} "
            f"HR_recovery={m['hr_gap_recovery']:.1%} "
            f"cos={m['user_cosine_vs_oracle']:.6f}"
        )
    print("latency_ms_per_user:", latency)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["emb-only", "sidecar", "all"],
        default="all",
    )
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
        "--output-dir",
        default="results/freshness_sidecar/b5_embonly",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--emb-epochs", type=int, default=12)
    p.add_argument("--save-every", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-batches", type=int, default=20)
    p.add_argument("--sidecar-epochs", type=int, default=8)
    p.add_argument("--sidecar-lr", type=float, default=1e-3)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument("--attn-hidden", type=int, default=64)
    p.add_argument("--num-negatives-eval", type=int, default=200)
    p.add_argument(
        "--pair-mode",
        choices=["consecutive", "anchor-to-later"],
        default="consecutive",
        help="consecutive: Ei->Ei+1; anchor-to-later: E0->Et with longest held out",
    )
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.stage in ("emb-only", "all"):
        run_emb_only(args)
    if args.stage in ("sidecar", "all"):
        run_sidecar(args)


if __name__ == "__main__":
    main()
