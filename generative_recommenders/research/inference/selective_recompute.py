# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Selective token recomputation (RcLLM §III-C2, Eq. 3 simplified for HSTU).

from __future__ import annotations

from typing import Optional, Tuple

import torch


def heavy_hitter_mask(
    attn_importance: torch.Tensor,
    kv_drift: Optional[torch.Tensor] = None,
    recompute_ratio: float = 0.1,
    min_tokens: int = 1,
    lambda_drift: float = 0.5,
) -> torch.Tensor:
    """
    Return a boolean mask of tokens to recompute exactly.

    Args:
        attn_importance: (B, N) non-negative attention mass per token
        kv_drift: optional (B, N) L1 drift between cached and fresh KV
        recompute_ratio: fraction of tokens to recompute (per batch row)
        min_tokens: always recompute at least this many tokens per row
        lambda_drift: weight for drift term (review-like tokens); item tokens
            often use attn-only (drift=None).

    Returns:
        (B, N) bool mask, True = recompute
    """
    if attn_importance.dim() != 2:
        raise ValueError(f"attn_importance must be (B, N), got {attn_importance.shape}")

    b, n = attn_importance.shape
    if kv_drift is None:
        score = attn_importance
    else:
        score = (1.0 - lambda_drift) * attn_importance + lambda_drift * kv_drift

    k = max(min_tokens, int(n * recompute_ratio))
    k = min(k, n)
    _, top_idx = torch.topk(score, k=k, dim=1)
    mask = torch.zeros(b, n, dtype=torch.bool, device=score.device)
    mask.scatter_(1, top_idx, True)
    return mask


def split_gather_recompute(
    past_ids: torch.Tensor,
    recompute_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split sequence indices into cache-gather vs fresh-compute sets.

    Returns:
        gather_mask, recompute_mask (both bool, shape (B, N))
    """
    return ~recompute_mask, recompute_mask
