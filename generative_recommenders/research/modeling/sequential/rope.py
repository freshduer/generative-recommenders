# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

"""Rotary position embeddings for research HSTU (jagged / flat tokens)."""

from __future__ import annotations

import torch


def jagged_token_positions(x_offsets: torch.Tensor) -> torch.Tensor:
    """Per-token absolute position within each sequence, shape (total_tokens,)."""
    total = int(x_offsets[-1].item())
    positions = torch.empty(total, dtype=torch.long, device=x_offsets.device)
    for b in range(x_offsets.size(0) - 1):
        start = int(x_offsets[b].item())
        end = int(x_offsets[b + 1].item())
        positions[start:end] = torch.arange(end - start, device=x_offsets.device)
    return positions


def apply_rotary_emb(
    x: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Apply RoPE to the last dimension grouped as (num_heads, head_dim).

    Args:
        x: (L, num_heads * head_dim)
        positions: (L,) int64 positions within sequence
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    x = x.view(-1, num_heads, head_dim)
    half = head_dim // 2
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half)
    )
    pos = positions.to(dtype=x.dtype).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    cos = torch.cos(freqs).unsqueeze(1)
    sin = torch.sin(freqs).unsqueeze(1)
    x1, x2 = x[..., :half], x[..., half:]
    x_rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rot.reshape(-1, num_heads * head_dim)


def content_kv_modes() -> frozenset:
    return frozenset({"itemkv", "rope", "delta_k", "strong_bias"})
