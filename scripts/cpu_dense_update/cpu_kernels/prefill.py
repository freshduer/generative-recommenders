"""CPU HSTU prefill that writes Green K/V in the GPU page layout.

GEMM uses oneDNN/MKL through torch.addmm (bf16 when requested). Attention
is the fused tiled kernel. The last layer only projects K/V — the cache
does not need U, Q, attention, or the output projection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import sys

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ModelConfig
from .attention_tiled import tiled_hstu_attn
from .pack import pack_kv_blob


def set_cpu_threads(n: int) -> None:
    n = max(int(n), 1)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


@dataclass
class CpuHstuLayer:
    uvqk_weight: torch.Tensor
    uvqk_bias: torch.Tensor
    in_norm_w: torch.Tensor
    in_norm_b: torch.Tensor
    out_weight: torch.Tensor
    out_norm_w: torch.Tensor
    out_norm_b: torch.Tensor
    num_heads: int
    hidden_dim: int
    attn_dim: int
    alpha: float
    max_attn_len: int = 0
    contextual_seq_len: int = 0

    @classmethod
    def from_stu(cls, layer) -> "CpuHstuLayer":
        return cls(
            uvqk_weight=layer._uvqk_weight.detach().float().cpu().contiguous(),
            uvqk_bias=layer._uvqk_beta.detach().float().cpu().contiguous(),
            in_norm_w=layer._input_norm_weight.detach().float().cpu().contiguous(),
            in_norm_b=layer._input_norm_bias.detach().float().cpu().contiguous(),
            out_weight=layer._output_weight.detach().float().cpu().contiguous(),
            out_norm_w=layer._output_norm_weight.detach().float().cpu().contiguous(),
            out_norm_b=layer._output_norm_bias.detach().float().cpu().contiguous(),
            num_heads=int(layer._num_heads),
            hidden_dim=int(layer._hidden_dim),
            attn_dim=int(layer._attention_dim),
            alpha=float(layer._attn_alpha),
            max_attn_len=int(getattr(layer, "_max_attn_len", 0) or 0),
            contextual_seq_len=int(getattr(layer, "_contextual_seq_len", 0) or 0),
        )

    @classmethod
    def random(cls, cfg: ModelConfig, seed: int) -> "CpuHstuLayer":
        g = torch.Generator().manual_seed(seed)
        width = cfg.heads * cfg.head_dim
        uvqk = torch.empty(cfg.embedding_dim, 4 * width)
        torch.nn.init.xavier_uniform_(uvqk, generator=g)
        out_w = torch.empty(3 * width, cfg.embedding_dim)
        torch.nn.init.xavier_uniform_(out_w, generator=g)
        return cls(
            uvqk_weight=uvqk.contiguous(),
            uvqk_bias=torch.zeros(4 * width),
            in_norm_w=torch.ones(cfg.embedding_dim),
            in_norm_b=torch.zeros(cfg.embedding_dim),
            out_weight=out_w.contiguous(),
            out_norm_w=torch.ones(width),
            out_norm_b=torch.zeros(width),
            num_heads=cfg.heads,
            hidden_dim=cfg.head_dim,
            attn_dim=cfg.head_dim,
            alpha=cfg.attn_alpha,
            max_attn_len=cfg.max_attn_len,
            contextual_seq_len=cfg.contextual_seq_len,
        )

    def to_compute_dtype(self, dtype: torch.dtype) -> "CpuHstuLayer":
        return CpuHstuLayer(
            uvqk_weight=self.uvqk_weight.to(dtype=dtype),
            uvqk_bias=self.uvqk_bias.to(dtype=dtype),
            in_norm_w=self.in_norm_w.to(dtype=dtype),
            in_norm_b=self.in_norm_b.to(dtype=dtype),
            out_weight=self.out_weight.to(dtype=dtype),
            out_norm_w=self.out_norm_w.to(dtype=dtype),
            out_norm_b=self.out_norm_b.to(dtype=dtype),
            num_heads=self.num_heads,
            hidden_dim=self.hidden_dim,
            attn_dim=self.attn_dim,
            alpha=self.alpha,
            max_attn_len=self.max_attn_len,
            contextual_seq_len=self.contextual_seq_len,
        )


class CpuHstuStack:
    def __init__(self, layers: Sequence[CpuHstuLayer], compute_dtype: torch.dtype = torch.float32) -> None:
        self.layers = list(layers)
        self.compute_dtype = compute_dtype

    @classmethod
    def random(cls, cfg: ModelConfig, seed: int = 2, compute_dtype: torch.dtype = torch.float32) -> "CpuHstuStack":
        layers = [CpuHstuLayer.random(cfg, seed + i) for i in range(cfg.layers)]
        if compute_dtype != torch.float32:
            layers = [layer.to_compute_dtype(compute_dtype) for layer in layers]
        return cls(layers, compute_dtype=compute_dtype)

    @classmethod
    def from_stu_stack(cls, stack, compute_dtype: torch.dtype = torch.float32) -> "CpuHstuStack":
        layers = getattr(stack, "_stu_layers", None) or list(stack)
        built = [CpuHstuLayer.from_stu(layer) for layer in layers]
        if compute_dtype != torch.float32:
            built = [layer.to_compute_dtype(compute_dtype) for layer in built]
        return cls(built, compute_dtype=compute_dtype)

    @torch.inference_mode()
    def prefill(
        self,
        x: torch.Tensor,
        lengths: Sequence[int],
        *,
        prefer: str = "auto",
        num_targets: Optional[Sequence[int]] = None,
        last_layer_kv_only: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """x: [T, D] packed. Returns (y, keys, values) with K/V as [T, H, D]."""
        if x.dim() != 2:
            raise ValueError("x must be packed [T, D]")
        lengths = [int(v) for v in lengths]
        offsets = torch.tensor([0] + lengths, dtype=torch.int64)
        offsets = torch.cumsum(offsets, dim=0)
        max_len = max(lengths) if lengths else 0
        tgt = None
        if num_targets is not None:
            tgt = torch.tensor([int(v) for v in num_targets], dtype=torch.int64)
        state = x.to(dtype=self.compute_dtype).contiguous()
        keys: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        last = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            kv_only = bool(last_layer_kv_only and index == last)
            state, key, value = _layer_forward(
                layer, state, offsets, max_len, prefer, tgt, kv_only=kv_only
            )
            keys.append(key)
            values.append(value)
        return state, keys, values

    def prefill_blob(
        self,
        x: torch.Tensor,
        lengths: Sequence[int],
        *,
        prefer: str = "auto",
        dtype: Optional[torch.dtype] = None,
        last_layer_kv_only: bool = False,
        num_targets: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y, keys, values = self.prefill(
            x,
            lengths,
            prefer=prefer,
            num_targets=num_targets,
            last_layer_kv_only=last_layer_kv_only,
        )
        return y, pack_kv_blob(keys, values, dtype=dtype)

    def prefill_into(
        self,
        x: torch.Tensor,
        lengths: Sequence[int],
        dest: torch.Tensor,
        *,
        prefer: str = "auto",
        last_layer_kv_only: bool = True,
        num_targets: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Write packed K/V into dest.

        dest is [T, width] or [T, layers, 2, H, D].
        """
        y, blob = self.prefill_blob(
            x,
            lengths,
            prefer=prefer,
            dtype=dest.dtype,
            last_layer_kv_only=last_layer_kv_only,
            num_targets=num_targets,
        )
        tokens = int(x.shape[0])
        if dest.dim() == 2:
            dest[:tokens].copy_(blob.reshape(tokens, -1))
        elif dest.dim() == 5:
            dest[:tokens].copy_(blob)
        else:
            dest.view(-1)[: blob.numel()].copy_(blob.reshape(-1))
        return y

    def prefill_batch(
        self,
        xs: Sequence[torch.Tensor],
        *,
        prefer: str = "auto",
        last_layer_kv_only: bool = True,
        dests: Optional[Sequence[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        """Jagged multi-user prefill. Short sequences share one GEMM."""
        if not xs:
            return []
        lengths = [int(x.shape[0]) for x in xs]
        packed = torch.cat([x.reshape(x.shape[0], -1) for x in xs], dim=0)
        y, blob = self.prefill_blob(
            packed, lengths, prefer=prefer, last_layer_kv_only=last_layer_kv_only
        )
        out = []
        cursor = 0
        for index, length in enumerate(lengths):
            piece = blob[cursor : cursor + length]
            if dests is not None:
                dest = dests[index]
                if dest.dim() == 2:
                    dest[:length].copy_(piece.reshape(length, -1).to(dtype=dest.dtype))
                else:
                    dest[:length].copy_(piece.to(dtype=dest.dtype))
            out.append(piece)
            cursor += length
        return out


def _layer_forward(
    layer: CpuHstuLayer,
    x: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
    prefer: str,
    num_targets: Optional[torch.Tensor],
    kv_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = layer.num_heads
    hid = layer.hidden_dim
    attn_dim = layer.attn_dim
    compute = x.dtype
    normed = F.layer_norm(
        x.float(),
        (x.shape[-1],),
        layer.in_norm_w.float(),
        layer.in_norm_b.float(),
        1e-6,
    ).to(dtype=compute)
    if kv_only:
        width = hid * heads
        # uvqk columns: [U | V | Q | K]
        w = layer.uvqk_weight
        b = layer.uvqk_bias
        v = torch.addmm(b[width : 2 * width], normed, w[:, width : 2 * width])
        k = torch.addmm(b[3 * width : 4 * width], normed, w[:, 3 * width : 4 * width])
        k = k.view(-1, heads, attn_dim).float()
        v = v.view(-1, heads, hid).float()
        return x, k, v

    uvqk = torch.addmm(layer.uvqk_bias, normed, layer.uvqk_weight)
    split = [hid * heads, hid * heads, attn_dim * heads, attn_dim * heads]
    u, v, q, k = torch.split(uvqk, split, dim=1)
    u = F.silu(u.float()).to(dtype=compute)
    q = q.view(-1, heads, attn_dim).float()
    k = k.view(-1, heads, attn_dim).float()
    v = v.view(-1, heads, hid).float()
    attn = tiled_hstu_attn(
        q,
        k,
        v,
        offsets,
        layer.alpha,
        max_len,
        prefer=prefer,
        max_attn_len=layer.max_attn_len,
        contextual_seq_len=layer.contextual_seq_len,
        num_targets=num_targets,
    )
    attn_flat = attn.reshape(x.shape[0], heads * hid)
    gated = u.float() * F.layer_norm(
        attn_flat,
        (attn_flat.shape[-1],),
        layer.out_norm_w.float(),
        layer.out_norm_b.float(),
        1e-6,
    )
    y = torch.cat([u.float(), attn_flat, gated], dim=1).to(dtype=compute)
    out = torch.addmm(x, y, layer.out_weight)
    return out, k, v


def cpu_prefill(
    stack: CpuHstuStack,
    x: torch.Tensor,
    lengths: Sequence[int],
    *,
    prefer: str = "auto",
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
    return stack.prefill(x, lengths, prefer=prefer)
