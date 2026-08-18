"""Stronger recency-delta sidecar: multi-head, current tokens, drift sampling."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sidecar import TransitionBatch, apply_correction, normalize


def attach_tokens(
    batch: TransitionBatch,
    samples: Sequence[Dict[str, torch.Tensor]],
) -> TransitionBatch:
    if samples and "tokens" in samples[0]:
        batch.tokens = torch.stack([row["tokens"] for row in samples]).to(torch.float16)
    else:
        batch.tokens = None
    return batch


def index_with_tokens(batch: TransitionBatch, indices: torch.Tensor) -> TransitionBatch:
    out = batch.index(indices)
    tokens = getattr(batch, "tokens", None)
    if tokens is not None:
        out.tokens = tokens[indices]
    else:
        out.tokens = None
    return out


def _stale_angles(batch: TransitionBatch, indices: torch.Tensor) -> torch.Tensor:
    user = normalize(batch.u_stale[indices].float())
    oracle = normalize(batch.u_oracle[indices].float())
    cosine = (user * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def drift_order(batch: TransitionBatch, indices: torch.Tensor) -> torch.Tensor:
    """Gumbel-top-k permutation that oversamples high-angle / late visits."""
    angles = _stale_angles(batch, indices)
    visits = batch.interaction_indices[indices].float()
    visit_scale = visits.max().clamp_min(1.0)
    weights = 0.15 + angles / 20.0 + 0.35 * (visits / visit_scale)
    logits = weights.clamp_min(1e-4).log()
    keys = logits - torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-8)))
    return indices[torch.argsort(keys, descending=True)]


class RecencyDeltaAttentionV2(nn.Module):
    """Two-query multi-head attention over delta and current item embeddings."""

    def __init__(
        self,
        dim: int,
        hidden: int = 128,
        n_heads: int = 4,
        max_residual: float = 1.5,
    ) -> None:
        super().__init__()
        if hidden % n_heads != 0:
            raise ValueError("hidden must be divisible by n_heads")
        self.dim = dim
        self.hidden = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.max_residual = max_residual
        age_dim = 4
        self.user_query = nn.Linear(dim, hidden, bias=False)
        self.drift_query = nn.Linear(dim, hidden, bias=False)
        self.key = nn.Linear(dim * 2 + age_dim, hidden, bias=False)
        self.value = nn.Linear(dim * 2, dim, bias=False)
        self.output = nn.Sequential(
            nn.Linear(dim * 2, dim, bias=False),
            nn.GELU(),
            nn.Linear(dim, dim, bias=False),
        )
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.raw_recency_decay = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.output[-1].weight)

    def _age(self, delta: torch.Tensor, age_features: torch.Tensor) -> torch.Tensor:
        delta_norm = torch.log1p(delta.float().norm(dim=-1, keepdim=True))
        return torch.cat([age_features, delta_norm], dim=-1)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, width, _ = tensor.shape
        return tensor.view(batch, width, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
        tokens: Optional[torch.Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch, width, _ = delta.shape
        positions = torch.arange(width, device=delta.device).view(1, -1)
        valid = positions < lengths.view(-1, 1)
        if tokens is None:
            tokens = torch.zeros_like(delta)
        content = torch.cat([delta, tokens], dim=-1)
        ages = self._age(delta, age_features)
        queries = torch.stack(
            [
                self.user_query(user),
                self.drift_query(normalize(delta.abs().mean(dim=1))),
            ],
            dim=1,
        )
        keys = self._split_heads(self.key(torch.cat([content, ages], dim=-1)))
        queries = queries.view(batch, 2, self.n_heads, self.head_dim).transpose(1, 2)
        logits = torch.einsum("bhqd,bhtd->bhqt", queries, keys) / math.sqrt(self.head_dim)
        decay = F.softplus(self.raw_recency_decay)
        logits = logits - decay * age_features[..., 0].view(batch, 1, 1, width)
        logits = logits.masked_fill(~valid.view(batch, 1, 1, width), -1e4)
        attention = torch.softmax(logits, dim=-1)
        values = self.value(content)
        pooled_heads = torch.einsum("bhqt,btd->bhqd", attention, values)
        pooled = pooled_heads.mean(dim=1).reshape(batch, -1)
        gated = self.gate(torch.cat([user, pooled[:, : self.dim]], dim=-1))
        residual = self.output(pooled)
        residual = residual * gated
        norms = residual.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        residual = residual * (self.max_residual / norms).clamp(max=1.0)
        if return_attention:
            return residual, attention.mean(dim=1).mean(dim=1)
        return residual


def model_forward_v2(
    model: nn.Module,
    batch: TransitionBatch,
    indices: torch.Tensor,
    device: torch.device,
    *,
    return_attention: bool = False,
):
    user = batch.u_stale[indices].to(device)
    delta = batch.delta[indices].float().to(device)
    ages = batch.age_features[indices].float().to(device)
    lengths = batch.lengths[indices].to(device)
    tokens = getattr(batch, "tokens", None)
    if tokens is not None:
        tokens = tokens[indices].float().to(device)
    return model(
        user,
        delta,
        ages,
        lengths,
        tokens=tokens,
        return_attention=return_attention,
    )


def _loss_v2(
    model: nn.Module,
    data: TransitionBatch,
    indices: torch.Tensor,
    device: torch.device,
    score_weight: float,
    target_weight: float,
    angle_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    user = data.u_stale[indices].to(device)
    oracle = normalize(data.u_oracle[indices].to(device))
    residual = model_forward_v2(model, data, indices, device)
    corrected = apply_correction(user, residual)
    candidates = normalize(data.candidates[indices].float().to(device))
    predicted_scores = torch.einsum("bd,bcd->bc", corrected, candidates)
    oracle_scores = torch.einsum("bd,bcd->bc", oracle, candidates)
    cosine = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    cosine_loss = (1.0 - cosine).mean()
    angle_rad = torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    angle_loss = angle_rad.mean()
    score_loss = F.mse_loss(predicted_scores, oracle_scores)
    target_losses = F.cross_entropy(
        predicted_scores / 0.07,
        torch.zeros(predicted_scores.shape[0], dtype=torch.long, device=device),
        reduction="none",
    )
    evaluable = data.evaluable[indices].to(device)
    target_loss = (
        target_losses[evaluable].mean()
        if bool(evaluable.any())
        else target_losses.sum() * 0.0
    )
    user_oracle_cosine = (normalize(user) * oracle).sum(dim=-1, keepdim=True).clamp_min(0.1)
    desired_tangent = oracle / user_oracle_cosine - normalize(user)
    predicted_tangent = residual - (residual * normalize(user)).sum(
        dim=-1, keepdim=True
    ) * normalize(user)
    vector_loss = (predicted_tangent - desired_tangent).pow(2).sum(dim=-1).mean()
    total = (
        cosine_loss
        + angle_weight * angle_loss
        + vector_loss
        + score_weight * score_loss
        + target_weight * target_loss
    )
    stats = {
        "loss": float(total.detach()),
        "vector_loss": float(vector_loss.detach()),
        "target_loss": float(target_loss.detach()),
        "cosine": float(cosine.mean().detach()),
        "angle_deg": float(torch.rad2deg(angle_rad).mean().detach()),
    }
    return total, stats


def train_sidecar_v2(
    model: nn.Module,
    data: TransitionBatch,
    train_indices: torch.Tensor,
    val_indices: torch.Tensor,
    device: torch.device,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 8e-4,
    score_weight: float = 0.5,
    target_weight: float = 0.05,
    angle_weight: float = 0.5,
    patience: int = 8,
) -> Tuple[nn.Module, Dict[str, Any]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_state = copy.deepcopy(model.state_dict())
    best_cosine = -float("inf")
    bad_epochs = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = drift_order(data, train_indices)
        train_stats = []
        for start in range(0, order.numel(), batch_size):
            indices = order[start : start + batch_size]
            loss, stats = _loss_v2(
                model,
                data,
                indices,
                device,
                score_weight,
                target_weight,
                angle_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_stats.append(stats)
        model.eval()
        with torch.no_grad():
            _, val_stats = _loss_v2(
                model,
                data,
                val_indices,
                device,
                score_weight,
                target_weight,
                angle_weight,
            )
        row = {
            "epoch": float(epoch),
            "train_loss": float(np.mean([x["loss"] for x in train_stats])),
            "val_cosine": val_stats["cosine"],
            "val_angle_deg": val_stats["angle_deg"],
        }
        history.append(row)
        if val_stats["cosine"] > best_cosine + 1e-6:
            best_cosine = val_stats["cosine"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 5 == 0 or bad_epochs == 0:
            print(
                f"  sidecar_v2 ep={epoch:02d} train={row['train_loss']:.4f} "
                f"val_cos={row['val_cosine']:.6f} "
                f"val_angle={row['val_angle_deg']:.3f}",
                flush=True,
            )
        if bad_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return model, {
        "best_val_cosine": best_cosine,
        "epochs_ran": len(history),
        "history": history,
    }


@torch.no_grad()
def apply_sidecar_v2(
    sidecar: nn.Module,
    data: TransitionBatch,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[List[Dict[str, Any]], torch.Tensor]:
    sidecar.eval()
    rows: List[Dict[str, Any]] = []
    corrected_chunks: List[torch.Tensor] = []
    for start in range(0, len(data), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(data)))
        user = data.u_stale[indices].to(device)
        oracle = normalize(data.u_oracle[indices].to(device))
        residual = model_forward_v2(sidecar, data, indices, device)
        corrected = apply_correction(user, residual)
        stale_cos = (normalize(user) * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        corr_cos = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        stale_angle = torch.rad2deg(torch.acos(stale_cos))
        corr_angle = torch.rad2deg(torch.acos(corr_cos))
        residual_norm = residual.float().norm(dim=-1)
        corrected_chunks.append(corrected.detach().cpu())
        for offset, index in enumerate(indices.tolist()):
            rows.append(
                {
                    "user_id": int(data.user_ids[index]),
                    "visit": int(data.interaction_indices[index]),
                    "stale_angle_deg": float(stale_angle[offset]),
                    "sidecar_angle_deg": float(corr_angle[offset]),
                    "residual_l2": float(residual_norm[offset]),
                }
            )
    return rows, torch.cat(corrected_chunks, dim=0)
