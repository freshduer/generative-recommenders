"""Pack per-layer K/V into the GPU page layout: [T, layers, 2, H, D]."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch


def pack_kv_blob(
    keys: Sequence[torch.Tensor],
    values: Sequence[torch.Tensor],
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """keys/values[layer] are [T, H, D]. Result is token-major and contiguous."""
    if len(keys) != len(values) or not keys:
        raise ValueError("keys/values must be non-empty and aligned")
    first = keys[0]
    tokens, heads, dim = first.shape
    layers = len(keys)
    out_dtype = dtype or first.dtype
    out = torch.empty(tokens, layers, 2, heads, dim, dtype=out_dtype)
    for index, (key, value) in enumerate(zip(keys, values)):
        if key.shape != first.shape or value.shape != first.shape:
            raise ValueError("all K/V layers must share [T, H, D]")
        out[:, index, 0].copy_(key.to(dtype=out_dtype))
        out[:, index, 1].copy_(value.to(dtype=out_dtype))
    return out.contiguous()


def unpack_kv_blob(
    blob: torch.Tensor,
    shapes: Sequence[torch.Size],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Inverse of :func:`pack_kv_blob`. `shapes` is the per-layer K shape."""
    if blob.dim() == 1:
        raise ValueError("flat blobs are no longer supported; expected [T, L, 2, H, D]")
    if blob.dim() != 5:
        raise ValueError(f"blob must be [T, L, 2, H, D], got {tuple(blob.shape)}")
    keys: List[torch.Tensor] = []
    values: List[torch.Tensor] = []
    for index, shape in enumerate(shapes):
        key = blob[:, index, 0].contiguous().view(*shape)
        value = blob[:, index, 1].contiguous().view(*shape)
        keys.append(key)
        values.append(value)
    return keys, values


def as_token_major(blob: torch.Tensor) -> torch.Tensor:
    """View a packed blob as [T, width] for page-sized memcpy."""
    if blob.dim() == 2:
        return blob.contiguous()
    if blob.dim() != 5:
        raise ValueError(f"expected [T, L, 2, H, D] or [T, width], got {tuple(blob.shape)}")
    tokens = blob.shape[0]
    return blob.reshape(tokens, -1).contiguous()


def kv_nbytes(length: int, layers: int, heads: int, head_dim: int, elem: int = 2) -> int:
    return int(layers) * 2 * int(length) * int(heads) * int(head_dim) * int(elem)


def page_count(length: int, page_tokens: int) -> int:
    page = max(int(page_tokens), 1)
    return (max(int(length), 0) + page - 1) // page
