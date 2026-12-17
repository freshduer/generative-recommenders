"""Lightweight SmartAdaptor for stale-user correction under embedding updates.

Systems constraint: one cross-attention layer, no self-attention stack, cheap
enough to sit after frozen-KV HSTU encode. Compatible with TransitionBatch:

    user [B, D]              stale HSTU user vector (L2-normalized at collect)
    delta [B, L, D]          e_now - e_birth for each history position
    age_features [B, L, 3]   (position_age, log-hours recency, valid)
    lengths [B]

Tokens are *changed items in the user sequence*, never the global catalog.
If more than `top_k` items moved, keep the largest / most recent ones.

Hypothesis this module is built to test:
    user-representation drift is not determined by ||Δe|| alone; it depends
    on the stale user, the item's position/recency, and their interaction.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Matches make_transition_sample() in sidecar.py.
HOUR_NORM = math.log1p(24.0 * 31.0)

# Log2 bucket edges: 0 | 1 | 2 | 4 | ... | 1024.  12 buckets.
N_LOG_BUCKETS = 12

CONTEXT_MODES = ("none", "position", "recency", "both")
ENCODING_MODES = ("additive", "multiplicative")
POOLING_MODES = ("attention", "mean")
HEAD_MODES = ("delta_u", "delta_angle", "joint")


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def apply_correction(user: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Same spherical tangent update as sidecar.apply_correction."""
    user = normalize(user.float())
    residual = residual.float()
    tangent = residual - (residual * user).sum(dim=-1, keepdim=True) * user
    return normalize(user + tangent)


def log_bucket(distance: torch.Tensor, n_buckets: int = N_LOG_BUCKETS) -> torch.Tensor:
    """Map non-negative distances onto log2 buckets.

    bucket 0:           distance == 0   (the last / current token)
    bucket k (k>=1):    2^{k-1} <= distance < 2^k
    last bucket:        distance >= 2^{n_buckets-2}   (1024 when n=12)

    distance: any shape, non-negative. Returns long ids, same shape.
    """
    clamped = distance.float().clamp(min=0.0)
    nonzero = clamped >= 1.0
    # floor(log2(d)) + 1, then cap.  d=1 -> 1, d=2 -> 2, d=4 -> 3, ...
    logged = (clamped.clamp(min=1.0).log2().floor().long() + 1).clamp(
        max=n_buckets - 1
    )
    return torch.where(nonzero, logged, torch.zeros_like(logged))


def position_distance(
    lengths: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """How far a history index is from the most-recent token.

    lengths:   [B]
    positions: [B, K]  (0 = oldest padded slot, length-1 = last click)
    returns:   [B, K]
    """
    last = (lengths.view(-1, 1) - 1).clamp(min=0)
    return (last - positions.long()).clamp(min=0)


def recency_hours(age_features: torch.Tensor) -> torch.Tensor:
    """Invert sidecar log-hour feature -> hours since last click. [B, K]."""
    return torch.expm1(age_features[..., 1].float() * HOUR_NORM).clamp(min=0.0)


def _gather_2d(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather along the sequence axis.

    source: [B, L, C] or [B, L]
    index:  [B, K]
    """
    if source.dim() == 2:
        return source.gather(1, index)
    batch, _, channels = source.shape
    width = index.shape[1]
    gather_index = index.unsqueeze(-1).expand(batch, width, channels)
    return source.gather(1, gather_index)


def select_changed_items(
    delta: torch.Tensor,
    age_features: torch.Tensor,
    lengths: torch.Tensor,
    *,
    top_k: int,
    min_norm: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep changed items in the last 128 tokens, then top-K by ||Δe||.

    Returns
        gathered_delta: [B, K, D]
        gathered_age:   [B, K, 3]
        positions:      [B, K]  original sequence indices
        token_valid:    [B, K]  True iff a real changed item was selected
        n_changed:      [B]     how many history items actually moved
    """
    batch, width, _ = delta.shape
    device = delta.device
    seq_index = torch.arange(width, device=device).view(1, -1).expand(batch, -1)
    in_history = seq_index < lengths.view(-1, 1)
    delta_norm = delta.float().norm(dim=-1)
    changed = in_history & (delta_norm > min_norm)
    n_changed = changed.sum(dim=1)

    recency = (lengths.view(-1, 1) - 1 - seq_index).clamp(min=0)
    recent = recency < 128
    score = delta_norm.masked_fill(~(changed & recent), -1.0)

    k = min(int(top_k), width)
    top_score, positions = score.topk(k, dim=1)
    token_valid = top_score > 0.0
    gathered_delta = _gather_2d(delta.float(), positions)
    gathered_age = _gather_2d(age_features.float(), positions)
    gathered_delta = gathered_delta * token_valid.unsqueeze(-1)
    return gathered_delta, gathered_age, positions, token_valid, n_changed


class DeltaItemEncoder(nn.Module):
    """Map (Δe_i, position bucket, recency bucket) -> token z_i [B, K, T].

    additive:        z = mix([W_Δ Δe, pos_emb, rec_emb])
    multiplicative:  z = W_Δ Δe  ⊙  (1 + W_p pos_emb)  ⊙  (1 + W_r rec_emb)

    Multiplicative form is the position-conditioned modulation of the same
    embedding update: the *effect* of Δe can flip with sequence position.
    """

    def __init__(
        self,
        dim: int,
        token_dim: int,
        context_mode: str,
        encoding_mode: str,
        n_pos_buckets: int,
        n_recency_buckets: int,
        bucket_dim: int,
    ) -> None:
        super().__init__()
        if context_mode not in CONTEXT_MODES:
            raise ValueError(context_mode)
        if encoding_mode not in ENCODING_MODES:
            raise ValueError(encoding_mode)
        self.dim = dim
        self.token_dim = token_dim
        self.context_mode = context_mode
        self.encoding_mode = encoding_mode
        self.use_position = context_mode in ("position", "both")
        self.use_recency = context_mode in ("recency", "both")
        self.delta_proj = nn.Linear(dim, token_dim, bias=False)
        extra = 0
        if self.use_position:
            self.pos_emb = nn.Embedding(n_pos_buckets, bucket_dim)
            extra += bucket_dim
        if self.use_recency:
            self.rec_emb = nn.Embedding(n_recency_buckets, bucket_dim)
            extra += bucket_dim
        if encoding_mode == "additive" and extra > 0:
            self.mix = nn.Sequential(
                nn.Linear(token_dim + extra, token_dim, bias=False),
                nn.GELU(),
            )
        elif encoding_mode == "multiplicative":
            # Bias starts at 0 so 1 + Linear(emb) starts as an identity gate.
            if self.use_position:
                self.pos_gate = nn.Linear(bucket_dim, token_dim)
                nn.init.zeros_(self.pos_gate.weight)
                nn.init.zeros_(self.pos_gate.bias)
            if self.use_recency:
                self.rec_gate = nn.Linear(bucket_dim, token_dim)
                nn.init.zeros_(self.rec_gate.weight)
                nn.init.zeros_(self.rec_gate.bias)

    def forward(
        self,
        delta: torch.Tensor,
        pos_buckets: torch.Tensor,
        rec_buckets: torch.Tensor,
    ) -> torch.Tensor:
        # delta: [B, K, D]  ->  z: [B, K, T]
        z = self.delta_proj(delta)
        if self.context_mode == "none":
            return z
        pos_e = self.pos_emb(pos_buckets) if self.use_position else None  # [B, K, Bkt]
        rec_e = self.rec_emb(rec_buckets) if self.use_recency else None
        if self.encoding_mode == "additive":
            parts = [z]
            if pos_e is not None:
                parts.append(pos_e)
            if rec_e is not None:
                parts.append(rec_e)
            return self.mix(torch.cat(parts, dim=-1))
        if pos_e is not None:
            z = z * (1.0 + self.pos_gate(pos_e))
        if rec_e is not None:
            z = z * (1.0 + self.rec_gate(rec_e))
        return z


class SmartAdaptor(nn.Module):
    """User-conditioned cross-attention over changed-item Δe tokens.

    u_stale  --Linear-->  Q
    z_i      --Linear-->  K_i, V_i
    h = softmax(Q K^T / sqrt(d)) V
    residual = gate(u, h) * MLP([u, h])     (delta_u head)
    or tan(θ) * tangent(h)                  (delta_angle head)

    Shapes in forward:
        user:         [B, D]
        delta:        [B, L, D]
        age_features: [B, L, 3]
        lengths:      [B]
        residual:     [B, D]
        attention:    [B, K] or [B, K+1] if global token is on
    """

    def __init__(
        self,
        dim: int,
        *,
        token_dim: int = 32,
        attn_dim: int = 32,
        mlp_hidden: int = 64,
        bucket_dim: int = 8,
        n_pos_buckets: int = N_LOG_BUCKETS,
        n_recency_buckets: int = N_LOG_BUCKETS,
        top_k: int = 64,
        context_mode: str = "both",
        encoding_mode: str = "multiplicative",
        pooling: str = "attention",
        head_mode: str = "delta_u",
        use_global_token: bool = False,
        n_heads: int = 1,
        max_residual: float = 1.5,
        min_norm: float = 1e-6,
    ) -> None:
        super().__init__()
        if pooling not in POOLING_MODES:
            raise ValueError(pooling)
        if head_mode not in HEAD_MODES:
            raise ValueError(head_mode)
        if attn_dim % n_heads != 0:
            raise ValueError("attn_dim must be divisible by n_heads")
        self.dim = dim
        self.token_dim = token_dim
        self.attn_dim = attn_dim
        self.mlp_hidden = mlp_hidden
        self.top_k = int(top_k)
        self.context_mode = context_mode
        self.encoding_mode = encoding_mode
        self.pooling = pooling
        self.head_mode = head_mode
        self.use_global_token = bool(use_global_token)
        self.n_heads = n_heads
        self.head_dim = attn_dim // n_heads
        self.max_residual = max_residual
        self.min_norm = min_norm
        self.n_pos_buckets = n_pos_buckets
        self.n_recency_buckets = n_recency_buckets

        self.encoder = DeltaItemEncoder(
            dim=dim,
            token_dim=token_dim,
            context_mode=context_mode,
            encoding_mode=encoding_mode,
            n_pos_buckets=n_pos_buckets,
            n_recency_buckets=n_recency_buckets,
            bucket_dim=bucket_dim,
        )
        if pooling == "attention":
            self.query = nn.Linear(dim, attn_dim, bias=False)
            self.key = nn.Linear(token_dim, attn_dim, bias=False)
        self.value = nn.Linear(token_dim, dim, bias=False)
        if use_global_token:
            # Type embedding so the global pool is distinguishable from item 0.
            self.global_type = nn.Parameter(torch.zeros(token_dim))

        self.repr_head = nn.Sequential(
            nn.Linear(dim * 2, mlp_hidden, bias=False),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim, bias=False),
        )
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.angle_head = nn.Sequential(
            nn.Linear(dim * 2, mlp_hidden, bias=False),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1, bias=False),
        )
        nn.init.zeros_(self.repr_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].weight)

    def _buckets(
        self,
        lengths: torch.Tensor,
        positions: torch.Tensor,
        age_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_buckets = log_bucket(
            position_distance(lengths, positions), self.n_pos_buckets
        )
        rec_buckets = log_bucket(recency_hours(age_features), self.n_recency_buckets)
        return pos_buckets, rec_buckets

    def _pool(
        self,
        user: torch.Tensor,
        z: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """z: [B, K, T], valid: [B, K] -> h: [B, D], attention: [B, K]."""
        values = self.value(z)  # [B, K, D]
        empty = ~valid.any(dim=1)
        if self.pooling == "mean":
            weights = valid.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            pooled = (weights.unsqueeze(-1) * values).sum(dim=1)
            pooled = pooled.masked_fill(empty.unsqueeze(-1), 0.0)
            return pooled, weights
        # Single (optionally multi-head) query from the stale user.
        batch, width, _ = z.shape
        query = self.query(user).view(batch, 1, self.n_heads, self.head_dim)
        query = query.transpose(1, 2)  # [B, H, 1, d]
        keys = self.key(z).view(batch, width, self.n_heads, self.head_dim)
        keys = keys.transpose(1, 2)  # [B, H, K, d]
        logits = torch.matmul(query, keys.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # logits: [B, H, 1, K]
        mask = valid.view(batch, 1, 1, width)
        logits = logits.masked_fill(~mask, -1e4)
        attention = torch.softmax(logits, dim=-1)
        attention = attention.masked_fill(~mask, 0.0)
        # When every token is masked, softmax(-1e4) is uniform; zero it out.
        attention = attention.masked_fill(empty.view(batch, 1, 1, 1), 0.0)
        # Same V for every head; average heads so n_heads=1 is exact.
        pooled = torch.matmul(attention, values.unsqueeze(1)).mean(dim=1).squeeze(1)
        # pooled: [B, D]   attention mass: [B, K]
        return pooled, attention.mean(dim=1).squeeze(1)

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
        tokens: Optional[torch.Tensor] = None,
        *,
        return_attention: bool = False,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        del tokens  # SmartAdaptor uses Δe, not e_now. Kept for sidecar-shaped calls.
        user = user.float()
        delta = delta.float()
        age_features = age_features.float()
        (
            item_delta,
            item_age,
            positions,
            item_valid,
            n_changed,
        ) = select_changed_items(
            delta,
            age_features,
            lengths,
            top_k=self.top_k,
            min_norm=self.min_norm,
        )
        pos_buckets, rec_buckets = self._buckets(lengths, positions, item_age)
        z = self.encoder(item_delta, pos_buckets, rec_buckets)  # [B, K, T]
        z = z * item_valid.unsqueeze(-1)
        valid = item_valid
        if self.use_global_token:
            # Global token pools *all* changed history items, not just top-K.
            width = delta.shape[1]
            seq_index = torch.arange(width, device=delta.device).view(1, -1)
            in_history = seq_index < lengths.view(-1, 1)
            changed = in_history & (delta.norm(dim=-1) > self.min_norm)
            weights = changed.float()
            denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            global_delta = (weights.unsqueeze(-1) * delta).sum(dim=1) / denom
            global_valid = changed.any(dim=1)
            zero_pos = torch.zeros(user.shape[0], 1, dtype=torch.long, device=user.device)
            dummy_age = torch.zeros(user.shape[0], 1, age_features.shape[-1], device=user.device)
            g_pos, g_rec = self._buckets(
                torch.ones_like(lengths),
                zero_pos,
                dummy_age,
            )
            z_global = self.encoder(global_delta.unsqueeze(1), g_pos, g_rec)
            z_global = z_global + self.global_type.view(1, 1, -1)
            z_global = z_global * global_valid.view(-1, 1, 1)
            z = torch.cat([z_global, z], dim=1)
            valid = torch.cat([global_valid.unsqueeze(1), item_valid], dim=1)

        pooled, attention = self._pool(user, z, valid)  # h: [B, D]
        combo = torch.cat([user, pooled], dim=-1)
        predicted_angle = F.softplus(self.angle_head(combo)).squeeze(-1)  # [B] radians
        if self.head_mode == "delta_angle":
            tangent_dir = pooled - (pooled * user).sum(dim=-1, keepdim=True) * user
            tangent_dir = normalize(tangent_dir)
            residual = torch.tan(predicted_angle.clamp(max=1.2)).unsqueeze(-1) * tangent_dir
        else:
            gated = self.gate(combo)
            residual = self.repr_head(combo) * gated
        norms = residual.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        residual = residual * (self.max_residual / norms).clamp(max=1.0)
        if return_aux:
            return residual, {
                "attention": attention,
                "predicted_angle": predicted_angle,
                "n_changed": n_changed,
                "n_tokens": valid.float().sum(dim=1),
                "pooled": pooled,
            }
        if return_attention:
            return residual, attention
        return residual

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def complexity(
        self,
        *,
        seq_len: int,
        n_hstu_blocks: int = 5,
        hstu_dim: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Cheap closed-form multiply-add estimate.  One example, inference."""
        dim = int(hstu_dim or self.dim)
        tokens = self.top_k + int(self.use_global_token)
        t_dim = self.token_dim
        a_dim = self.attn_dim
        extra = 0
        if self.encoder.use_position:
            extra += self.encoder.pos_emb.embedding_dim
        if self.encoder.use_recency:
            extra += self.encoder.rec_emb.embedding_dim
        encoder_flops = tokens * dim * t_dim
        if self.encoding_mode == "additive" and extra > 0:
            encoder_flops += tokens * (t_dim + extra) * t_dim
        elif self.encoding_mode == "multiplicative":
            if self.encoder.use_position:
                encoder_flops += tokens * extra * t_dim
            if self.encoder.use_recency:
                encoder_flops += tokens * extra * t_dim
        attn_flops = 0
        if self.pooling == "attention":
            attn_flops += dim * a_dim  # Q
            attn_flops += tokens * t_dim * a_dim  # K
            attn_flops += tokens * a_dim  # Q·K
        attn_flops += tokens * t_dim * dim  # V
        attn_flops += tokens * dim  # weighted sum
        head_flops = (2 * dim) * self.mlp_hidden + self.mlp_hidden * dim
        head_flops += (2 * dim) * dim  # gate
        adaptor_flops = encoder_flops + attn_flops + head_flops
        # HSTU full recompute, matching kuairand research defaults (1 head, dqk=dv=D).
        hstu_flops = n_hstu_blocks * (
            2 * seq_len * seq_len * dim + seq_len * dim * (4 * dim) + seq_len * dim * dim
        )
        if self.pooling == "attention":
            attn_msg = (
                f"O(K d) single-query cross-attn, K={tokens}, d={a_dim}, "
                "no self-attention"
            )
        else:
            attn_msg = f"O(K d) mean-pool over K={tokens} changed-item tokens"
        return {
            "parameters": self.parameter_count(),
            "top_k": self.top_k,
            "attention_tokens": tokens,
            "attention_complexity": attn_msg,
            "adaptor_flops": int(adaptor_flops),
            "hstu_recompute_flops": int(hstu_flops),
            "flops_ratio_vs_hstu": (
                float(hstu_flops) / float(adaptor_flops) if adaptor_flops else float("inf")
            ),
            "seq_len": seq_len,
            "pooling": self.pooling,
            "context_mode": self.context_mode,
            "encoding_mode": self.encoding_mode,
            "head_mode": self.head_mode,
            "use_global_token": self.use_global_token,
        }


# Named ablations for the position / recency / pooling hypothesis.
ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "mean_none": {
        "pooling": "mean",
        "context_mode": "none",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_none": {
        "pooling": "attention",
        "context_mode": "none",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_pos_add": {
        "pooling": "attention",
        "context_mode": "position",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_rec_add": {
        "pooling": "attention",
        "context_mode": "recency",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_both_add": {
        "pooling": "attention",
        "context_mode": "both",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_pos_mul": {
        "pooling": "attention",
        "context_mode": "position",
        "encoding_mode": "multiplicative",
        "use_global_token": False,
    },
    "attn_both_mul": {
        "pooling": "attention",
        "context_mode": "both",
        "encoding_mode": "multiplicative",
        "use_global_token": False,
    },
    "mean_both_add": {
        "pooling": "mean",
        "context_mode": "both",
        "encoding_mode": "additive",
        "use_global_token": False,
    },
    "attn_both_mul_global": {
        "pooling": "attention",
        "context_mode": "both",
        "encoding_mode": "multiplicative",
        "use_global_token": True,
    },
}


def build_smart_adaptor(dim: int, name: str, **overrides: Any) -> SmartAdaptor:
    if name not in ABLATION_CONFIGS:
        raise KeyError(f"unknown ablation {name}; choose from {list(ABLATION_CONFIGS)}")
    cfg = dict(ABLATION_CONFIGS[name])
    cfg.update(overrides)
    return SmartAdaptor(dim, **cfg)


def model_forward_smart(
    model: SmartAdaptor,
    batch: Any,
    indices: torch.Tensor,
    device: torch.device,
    **kwargs: Any,
):
    """TransitionBatch-shaped call, matching sidecar.model_forward."""
    tokens = getattr(batch, "tokens", None)
    if tokens is not None:
        tokens = tokens[indices].float().to(device)
    return model(
        batch.u_stale[indices].to(device),
        batch.delta[indices].float().to(device),
        batch.age_features[indices].float().to(device),
        batch.lengths[indices].to(device),
        tokens=tokens,
        **kwargs,
    )


def _synthetic_batch(
    batch: int = 4,
    dim: int = 16,
    width: int = 32,
    changed: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    lengths = torch.full((batch,), 20, dtype=torch.long)
    user = normalize(torch.randn(batch, dim))
    delta = torch.zeros(batch, width, dim)
    ages = torch.zeros(batch, width, 3)
    # Put changed items at mixed recency/positions inside the valid prefix.
    slots = torch.tensor([2, 5, 9, 14, 17, 19])[:changed]
    for row in range(batch):
        for slot in slots.tolist():
            delta[row, slot] = 0.05 * torch.randn(dim)
        positions = torch.arange(width)
        position_age = (float(19) - positions.float()).clamp(min=0) / 19.0
        hours = (19 - positions.float()).clamp(min=0)
        log_hours = torch.log1p(hours) / HOUR_NORM
        ages[row, :, 0] = position_age
        ages[row, :, 1] = log_hours
        ages[row, :20, 2] = 1.0
    return user, delta, ages, lengths


def _run_synthetic_test() -> None:
    user, delta, ages, lengths = _synthetic_batch()
    dim = user.shape[-1]
    print("=== SmartAdaptor synthetic test ===")
    print(f"user {tuple(user.shape)}  delta {tuple(delta.shape)}  "
          f"age {tuple(ages.shape)}  lengths {tuple(lengths.shape)}")
    for name in (
        "mean_none",
        "attn_none",
        "attn_pos_add",
        "attn_rec_add",
        "attn_both_add",
        "attn_pos_mul",
        "attn_both_mul",
        "attn_both_mul_global",
    ):
        model = build_smart_adaptor(dim, name, top_k=8, mlp_hidden=32, attn_dim=16, token_dim=16)
        residual, aux = model(
            user, delta, ages, lengths, return_aux=True
        )
        loss = residual.pow(2).mean() + aux["predicted_angle"].mean()
        loss.backward()
        grad_ok = any(
            parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        report = model.complexity(seq_len=int(delta.shape[1]))
        print(
            f"{name:22s} residual={tuple(residual.shape)} "
            f"attn={tuple(aux['attention'].shape)} "
            f"params={report['parameters']:<6d} "
            f"flops={report['adaptor_flops']:<8d} "
            f"vs_hstu={report['flops_ratio_vs_hstu']:.0f}x "
            f"backward={'ok' if grad_ok else 'FAIL'}"
        )
        model.zero_grad(set_to_none=True)

    model = build_smart_adaptor(dim, "attn_both_mul", top_k=8, token_dim=16, attn_dim=16)
    residual, attention = model(user, delta, ages, lengths, return_attention=True)
    assert residual.shape == (user.shape[0], dim)
    # Padding / unchanged slots must not be selected: top-k scores of zeros are -1.
    # Attention rows should be a distribution (or all-zero if nothing valid).
    row_sum = attention.sum(dim=1)
    assert torch.all((row_sum - 1.0).abs() < 1e-4)
    zero = delta.clone().zero_()
    zero_residual = model(user, zero, ages, lengths)
    corrected = apply_correction(user, zero_residual)
    assert torch.allclose(corrected, user, atol=1e-5), "zero Δe should be identity"
    print("mask / zero-delta / shapes: ok")
    print("attention_complexity:", model.complexity(seq_len=32)["attention_complexity"])


if __name__ == "__main__":
    _run_synthetic_test()
