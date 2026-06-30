# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Position alignment for reused KV blocks (RcLLM §III-C2 Alignment).

from __future__ import annotations

import torch

from generative_recommenders.research.modeling.sequential.rope import apply_rotary_emb


def realign_rope_kv(
    k: torch.Tensor,
    from_positions: torch.Tensor,
    to_positions: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Rotate cached K from ``from_positions`` to ``to_positions``.

    For RoPE, R(n) @ x = R(n-m) @ (R(m) @ x). We apply relative rotation
    ``to - from`` on K that was computed at ``from_positions`` (RcLLM-style
    block assembly).

    Args:
        k: (L, num_heads * head_dim) or (B, N, num_heads * head_dim)
        from_positions: same leading shape as k without last dim
        to_positions: same shape as from_positions
    """
    rel = (to_positions - from_positions).to(dtype=k.dtype, device=k.device)
    if k.dim() == 3:
        b, n, d = k.shape
        flat_k = k.reshape(b * n, d)
        flat_rel = rel.reshape(b * n)
        out = apply_rotary_emb(flat_k, flat_rel, num_heads, head_dim)
        return out.reshape(b, n, d)
    return apply_rotary_emb(k, rel, num_heads, head_dim)
