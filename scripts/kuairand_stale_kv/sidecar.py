"""Recency-aware delta-embedding sidecars and calibration utilities."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def apply_correction(user: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    user = normalize(user.float())
    residual = residual.float()
    tangent = residual - (residual * user).sum(dim=-1, keepdim=True) * user
    return normalize(user + tangent)


@dataclass
class TransitionBatch:
    u_stale: torch.Tensor
    u_oracle: torch.Tensor
    delta: torch.Tensor
    age_features: torch.Tensor
    lengths: torch.Tensor
    candidates: torch.Tensor
    evaluable: torch.Tensor
    timestamps: torch.Tensor
    user_ids: torch.Tensor
    interaction_indices: torch.Tensor

    def __len__(self) -> int:
        return int(self.u_stale.shape[0])

    def index(self, indices: torch.Tensor) -> "TransitionBatch":
        return TransitionBatch(
            **{
                field: getattr(self, field)[indices]
                for field in self.__dataclass_fields__
            }
        )

    def to_dict(self) -> Dict[str, torch.Tensor]:
        return {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, torch.Tensor]) -> "TransitionBatch":
        return cls(
            **{field: payload[field] for field in cls.__dataclass_fields__}
        )


def stack_transition_samples(samples: Iterable[Dict[str, torch.Tensor]]) -> TransitionBatch:
    rows = list(samples)
    if not rows:
        raise RuntimeError("no transition samples were collected")
    return TransitionBatch(
        u_stale=torch.stack([row["u_stale"] for row in rows]).float(),
        u_oracle=torch.stack([row["u_oracle"] for row in rows]).float(),
        delta=torch.stack([row["delta"] for row in rows]).to(torch.float16),
        age_features=torch.stack([row["age_features"] for row in rows]).to(
            torch.float16
        ),
        lengths=torch.tensor(
            [int(row["length"]) for row in rows], dtype=torch.long
        ),
        candidates=torch.stack([row["candidates"] for row in rows]).to(
            torch.float16
        ),
        evaluable=torch.tensor(
            [bool(row["evaluable"]) for row in rows], dtype=torch.bool
        ),
        timestamps=torch.tensor(
            [int(row["timestamp"]) for row in rows], dtype=torch.long
        ),
        user_ids=torch.tensor(
            [int(row["user_id"]) for row in rows], dtype=torch.long
        ),
        interaction_indices=torch.tensor(
            [int(row["interaction_index"]) for row in rows], dtype=torch.long
        ),
    )


@torch.no_grad()
def make_transition_sample(
    *,
    user_id: int,
    interaction_index: int,
    timestamp: int,
    ids: torch.Tensor,
    timestamps: torch.Tensor,
    length: int,
    birth_embeddings: torch.Tensor,
    current_embedding_table: torch.Tensor,
    u_stale: torch.Tensor,
    u_oracle: torch.Tensor,
    candidate_ids: torch.Tensor,
    evaluable: bool,
    recency_divisor: float = 3_600_000.0,
) -> Dict[str, torch.Tensor]:
    ids_cpu = ids[0].detach().cpu()
    timestamps_cpu = timestamps[0].detach().cpu()
    current = current_embedding_table.detach()[ids_cpu.to(current_embedding_table.device)]
    current = current.float().cpu()
    tokens = torch.zeros_like(birth_embeddings, dtype=torch.float32)
    tokens[:length] = current[:length]
    delta = torch.zeros_like(birth_embeddings, dtype=torch.float32)
    delta[:length] = current[:length] - birth_embeddings[:length].float()

    positions = torch.arange(ids_cpu.numel(), dtype=torch.float32)
    position_age = (float(length - 1) - positions).clamp_min(0)
    position_age /= max(float(length - 1), 1.0)
    last_timestamp = float(timestamps_cpu[max(length - 1, 0)])
    hours = (
        (last_timestamp - timestamps_cpu.float()) / float(recency_divisor)
    ).clamp_min(0)
    hours = torch.log1p(hours) / math.log1p(24.0 * 31.0)
    valid = positions < length
    age_features = torch.stack(
        [position_age, hours.clamp(max=4.0), valid.float()], dim=-1
    )

    candidate_embeddings = current_embedding_table.detach()[
        candidate_ids.to(current_embedding_table.device)
    ].float().cpu()
    return {
        "u_stale": normalize(u_stale.detach().float()).view(-1).cpu(),
        "u_oracle": normalize(u_oracle.detach().float()).view(-1).cpu(),
        "delta": delta,
        "tokens": tokens,
        "age_features": age_features,
        "length": torch.tensor(length),
        "candidates": candidate_embeddings,
        "evaluable": torch.tensor(bool(evaluable)),
        "timestamp": torch.tensor(timestamp),
        "user_id": torch.tensor(user_id),
        "interaction_index": torch.tensor(interaction_index),
    }


class RecencyDeltaAttention(nn.Module):
    """Single stale-user query over per-position delta embeddings."""

    def __init__(
        self,
        dim: int,
        hidden: int = 64,
        use_recency: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_recency = use_recency
        age_dim = 3 if use_recency else 1
        self.query = nn.Linear(dim, hidden, bias=False)
        self.key = nn.Linear(dim + age_dim, hidden, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.GELU(),
            nn.Linear(dim, dim, bias=False),
        )
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.raw_recency_decay = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.output[-1].weight)

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch, width, _ = delta.shape
        positions = torch.arange(width, device=delta.device).view(1, -1)
        valid = positions < lengths.view(-1, 1)
        age_input = (
            age_features
            if self.use_recency
            else age_features[..., 2:3]
        )
        query = self.query(user).unsqueeze(1)
        keys = self.key(torch.cat([delta, age_input], dim=-1))
        logits = (query * keys).sum(dim=-1) / math.sqrt(keys.shape[-1])
        if self.use_recency:
            decay = F.softplus(self.raw_recency_decay)
            logits = logits - decay * age_features[..., 0]
        logits = logits.masked_fill(~valid, -1e4)
        attention = torch.softmax(logits, dim=-1)
        pooled = (
            attention.unsqueeze(-1) * self.value(delta)
        ).sum(dim=1)
        gated = self.gate(torch.cat([user, pooled], dim=-1)) * pooled
        residual = self.output(gated)
        if return_attention:
            return residual, attention
        return residual


def pooled_delta(
    delta: torch.Tensor,
    age_features: torch.Tensor,
    lengths: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    width = delta.shape[1]
    positions = torch.arange(width, device=delta.device).view(1, -1)
    valid = (positions < lengths.view(-1, 1)).float()
    if mode == "uniform":
        weights = valid
    elif mode == "decay":
        weights = torch.exp(-3.0 * age_features[..., 0]) * valid
    else:
        raise ValueError(mode)
    weights /= weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return (weights.unsqueeze(-1) * delta).sum(dim=1)


class PooledSidecar(nn.Module):
    def __init__(self, dim: int, mode: str, hidden: int = 128) -> None:
        super().__init__()
        self.mode = mode
        self.delta_net = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, dim, bias=False),
        )
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        nn.init.zeros_(self.delta_net[-1].weight)

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        pooled = pooled_delta(delta, age_features, lengths, self.mode)
        return (
            self.gate(torch.cat([user, pooled], dim=-1))
            * self.delta_net(pooled)
        )


class FeatureMLPSidecar(nn.Module):
    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 4, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, dim, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        uniform = pooled_delta(delta, age_features, lengths, "uniform")
        decay = pooled_delta(delta, age_features, lengths, "decay")
        width = delta.shape[1]
        positions = torch.arange(width, device=delta.device).view(1, -1)
        valid = positions < lengths.view(-1, 1)
        masked_abs = delta.abs().masked_fill(~valid.unsqueeze(-1), -1.0)
        max_abs = masked_abs.amax(dim=1).clamp_min(0.0)
        last_indices = (lengths - 1).clamp_min(0)
        last = delta[
            torch.arange(delta.shape[0], device=delta.device), last_indices
        ]
        features = torch.cat([uniform, decay, max_abs, last], dim=-1)
        return self.net(features)


def model_forward(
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
    if isinstance(model, RecencyDeltaAttention):
        return model(
            user,
            delta,
            ages,
            lengths,
            return_attention=return_attention,
        )
    return model(user, delta, ages, lengths)


def _loss(
    model: nn.Module,
    data: TransitionBatch,
    indices: torch.Tensor,
    device: torch.device,
    score_weight: float,
    target_weight: float,
    residual_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    user = data.u_stale[indices].to(device)
    oracle = data.u_oracle[indices].to(device)
    residual = model_forward(model, data, indices, device)
    corrected = apply_correction(user, residual)
    candidates = normalize(data.candidates[indices].float().to(device))
    predicted_scores = torch.einsum("bd,bcd->bc", corrected, candidates)
    oracle_scores = torch.einsum("bd,bcd->bc", oracle, candidates)
    cosine_loss = (1.0 - (corrected * oracle).sum(dim=-1)).mean()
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
    # Exact tangent that maps unit `user` onto unit `oracle` under
    # apply_correction(user, tangent), provided their cosine is positive.
    user_oracle_cosine = (user * oracle).sum(dim=-1, keepdim=True).clamp_min(0.1)
    desired_tangent = oracle / user_oracle_cosine - user
    predicted_tangent = residual - (
        residual * user
    ).sum(dim=-1, keepdim=True) * user
    vector_loss = (
        predicted_tangent - desired_tangent
    ).pow(2).sum(dim=-1).mean()
    residual_loss = residual.pow(2).mean()
    total = (
        cosine_loss
        + score_weight * score_loss
        + target_weight * target_loss
        + vector_loss
        + residual_weight * residual_loss
    )
    stats = {
        "loss": float(total.detach()),
        "vector_loss": float(vector_loss.detach()),
        "target_loss": float(target_loss.detach()),
        "cosine": float((corrected * oracle).sum(dim=-1).mean().detach()),
        "angle_deg": float(
            torch.rad2deg(
                torch.acos((corrected * oracle).sum(dim=-1).clamp(-1, 1))
            ).mean().detach()
        ),
    }
    return total, stats


def train_sidecar(
    model: nn.Module,
    data: TransitionBatch,
    train_indices: torch.Tensor,
    val_indices: torch.Tensor,
    device: torch.device,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    score_weight: float = 0.5,
    target_weight: float = 0.05,
    residual_weight: float = 1e-3,
    patience: int = 6,
) -> Tuple[nn.Module, Dict[str, Any]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_state = copy.deepcopy(model.state_dict())
    best_cosine = -float("inf")
    bad_epochs = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_indices[torch.randperm(train_indices.numel())]
        train_stats = []
        for start in range(0, order.numel(), batch_size):
            indices = order[start : start + batch_size]
            loss, stats = _loss(
                model,
                data,
                indices,
                device,
                score_weight,
                target_weight,
                residual_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_stats.append(stats)
        model.eval()
        with torch.no_grad():
            _, val_stats = _loss(
                model,
                data,
                val_indices,
                device,
                score_weight,
                target_weight,
                residual_weight,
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
                f"  sidecar ep={epoch:02d} train={row['train_loss']:.4f} "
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


def train_sidecar_suite(
    data: TransitionBatch,
    device: torch.device,
    *,
    val_start_timestamp: int,
    hidden: int = 128,
    epochs: int = 30,
    lr: float = 1e-3,
) -> Tuple[Dict[str, nn.Module], Dict[str, Any]]:
    train_indices = torch.where(data.timestamps < val_start_timestamp)[0]
    val_indices = torch.where(data.timestamps >= val_start_timestamp)[0]
    if train_indices.numel() < 16 or val_indices.numel() < 8:
        order = torch.argsort(data.timestamps)
        split = max(1, int(order.numel() * 0.8))
        train_indices, val_indices = order[:split], order[split:]
    if train_indices.numel() == 0 or val_indices.numel() == 0:
        raise RuntimeError("calibration needs non-empty train and validation samples")
    dim = int(data.u_stale.shape[-1])
    constructors = sidecar_constructors(dim, hidden)
    models: Dict[str, nn.Module] = {}
    reports: Dict[str, Any] = {
        "n_train": int(train_indices.numel()),
        "n_val": int(val_indices.numel()),
        "val_start_timestamp": int(val_start_timestamp),
        "models": {},
    }
    for name, constructor in constructors.items():
        print(f"training sidecar: {name}", flush=True)
        model, report = train_sidecar(
            constructor(),
            data,
            train_indices,
            val_indices,
            device,
            epochs=epochs,
            lr=lr,
        )
        models[name] = model.eval()
        reports["models"][name] = report
    return models, reports


def sidecar_constructors(dim: int, hidden: int) -> Dict[str, Any]:
    return {
        "attention": lambda: RecencyDeltaAttention(
            dim, hidden=min(hidden, 128), use_recency=True
        ),
        "attention_no_recency": lambda: RecencyDeltaAttention(
            dim, hidden=min(hidden, 128), use_recency=False
        ),
        "mlp": lambda: FeatureMLPSidecar(dim, hidden=max(hidden, 128)),
        "uniform": lambda: PooledSidecar(dim, "uniform", hidden=hidden),
        "fixed_decay": lambda: PooledSidecar(dim, "decay", hidden=hidden),
    }


@torch.no_grad()
def predict_one(
    model: nn.Module,
    sample: TransitionBatch,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    indices = torch.tensor([0], dtype=torch.long)
    if isinstance(model, RecencyDeltaAttention):
        residual, attention = model_forward(
            model,
            sample,
            indices,
            device,
            return_attention=True,
        )
    else:
        residual = model_forward(model, sample, indices, device)
        attention = None
    corrected = apply_correction(sample.u_stale.to(device), residual)
    return corrected.cpu(), attention.cpu() if attention is not None else None


def sidecar_staleness_score(
    sample: TransitionBatch,
    attention: torch.Tensor | None,
) -> float:
    return sidecar_staleness_components(sample, attention)["score"]


def sidecar_staleness_components(
    sample: TransitionBatch,
    attention: torch.Tensor | None,
) -> Dict[str, float]:
    length = int(sample.lengths[0])
    norms = sample.delta[0, :length].float().norm(dim=-1)
    if attention is None:
        ages = sample.age_features[0, :length, 0].float()
        weights = torch.exp(-3.0 * ages)
        weights /= weights.sum().clamp_min(1e-8)
    else:
        weights = attention[0, :length].float()
    weighted_drift = float((weights * norms).sum())
    changed_fraction = float((norms > 1e-8).float().mean())
    normalized_age = float(
        sample.age_features[0, :length, 0].float().mean()
    )
    entropy = float(
        -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum()
    )
    normalized_entropy = entropy / max(math.log(max(length, 2)), 1e-8)
    # Multiplicative form keeps the score exactly zero when embeddings do not
    # drift, while age/coverage/uncertainty refine how much measured drift matters.
    score = weighted_drift * (
        1.0
        + 0.25 * normalized_age
        + 0.25 * changed_fraction
        + 0.10 * normalized_entropy
    )
    return {
        "score": score,
        "attention_weighted_drift": weighted_drift,
        "changed_token_fraction": changed_fraction,
        "mean_normalized_cache_age": normalized_age,
        "attention_entropy_normalized": normalized_entropy,
    }


@torch.no_grad()
def calibrate_staleness_monitor(
    data: TransitionBatch,
    attention_model: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    scores: List[float] = []
    stale_angles: List[float] = []
    corrected_angles: List[float] = []
    for index in range(len(data)):
        one = data.index(torch.tensor([index], dtype=torch.long))
        corrected, attention = predict_one(attention_model, one, device)
        components = sidecar_staleness_components(one, attention)
        stale_cosine = float(
            (normalize(one.u_stale) * normalize(one.u_oracle)).sum()
        )
        corrected_cosine = float(
            (normalize(corrected) * normalize(one.u_oracle)).sum()
        )
        scores.append(components["score"])
        stale_angles.append(
            math.degrees(math.acos(min(max(stale_cosine, -1.0), 1.0)))
        )
        corrected_angles.append(
            math.degrees(math.acos(min(max(corrected_cosine, -1.0), 1.0)))
        )
    score_array = np.asarray(scores, dtype=np.float64)
    angle_array = np.asarray(stale_angles, dtype=np.float64)
    if np.std(score_array) > 0 and np.std(angle_array) > 0:
        pearson = float(np.corrcoef(score_array, angle_array)[0, 1])
        score_ranks = np.argsort(np.argsort(score_array))
        angle_ranks = np.argsort(np.argsort(angle_array))
        spearman = float(np.corrcoef(score_ranks, angle_ranks)[0, 1])
        slope, intercept = np.polyfit(score_array, angle_array, 1)
    else:
        pearson = spearman = 0.0
        slope, intercept = 0.0, float(angle_array.mean())
    return {
        "n": len(scores),
        "score_quantiles": {
            str(quantile): float(np.quantile(score_array, quantile))
            for quantile in (0.25, 0.5, 0.75, 0.9)
        },
        "stale_angle_mean": float(angle_array.mean()),
        "corrected_angle_mean": float(np.mean(corrected_angles)),
        "score_angle_pearson": pearson,
        "score_angle_spearman": spearman,
        "angle_from_score_linear": {
            "slope": float(slope),
            "intercept": float(intercept),
        },
        "production_note": (
            "The score measures cache-accumulated drift since each token's KV "
            "birth or the last rebuild because delta=current_embedding-"
            "birth_embedding. It is a current cumulative state, not a per-click "
            "increment to sum again. Only score and its cheap components are "
            "available online; angle is used solely for calibration."
        ),
    }

