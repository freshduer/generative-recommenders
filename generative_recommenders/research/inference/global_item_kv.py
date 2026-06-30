# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Global per-item Layer-0 K/V table (RcLLM candidate-item pool adapted for HSTU).

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from generative_recommenders.research.inference.position_align import realign_rope_kv
from generative_recommenders.research.inference.selective_recompute import (
    heavy_hitter_mask,
    layer_attn_importance,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU, TIMESTAMPS_KEY
from generative_recommenders.research.modeling.sequential.rope import (
    apply_rotary_emb,
    content_kv_modes,
    jagged_token_positions,
)
from generative_recommenders.research.modeling.sequential.utils import (
    get_current_embeddings,
)
from generative_recommenders.research.modeling.similarity_module import (
    SequentialEncoderWithLearnedSimilarityModule,
)


@dataclass
class GlobalItemKVMetadata:
    num_items: int
    k_dim: int
    v_dim: int
    kv_cache_mode: str
    canonical_position: int = 0
    embedding_dim: int = 0
    model_desc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GlobalItemKVTable:
    """
    Sharded-ready global table: ``table[item_id] -> (K0, V0)``.

  For ``itemkv`` / ``strong_bias`` / ``delta_k`` (K from content): K/V are
  position-independent and can be gathered directly.

  For ``rope``: store pre-RoPE K_content; apply RoPE at gather time.

  For ``baseline`` (``none``): store K/V at ``canonical_position``; use
  ``gather_k`` with ``positions`` and optional ``realign_rope_kv`` is N/A —
  caller should use selective recompute (approximation) or delta_k.
    """

    def __init__(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        metadata: GlobalItemKVMetadata,
    ) -> None:
        self.keys = keys
        self.values = values
        self.metadata = metadata

    @property
    def device(self) -> torch.device:
        return self.keys.device

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        torch.save(self.keys.cpu(), os.path.join(directory, "layer0_keys.pt"))
        torch.save(self.values.cpu(), os.path.join(directory, "layer0_values.pt"))
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump(self.metadata.to_dict(), f, indent=2)

    @classmethod
    def load(cls, directory: str, map_location: str = "cpu") -> "GlobalItemKVTable":
        with open(os.path.join(directory, "metadata.json")) as f:
            meta_dict = json.load(f)
        metadata = GlobalItemKVMetadata(**meta_dict)
        keys = torch.load(
            os.path.join(directory, "layer0_keys.pt"), map_location=map_location
        )
        values = torch.load(
            os.path.join(directory, "layer0_values.pt"), map_location=map_location
        )
        return cls(keys=keys, values=values, metadata=metadata)

    def gather(
        self,
        item_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather K/V for ``item_ids`` of shape (B, N). Returns (B, N, Dk), (B, N, Dv)."""
        k = self.keys[item_ids]
        v = self.values[item_ids]
        return k, v

    def gather_k(
        self,
        item_ids: torch.Tensor,
        positions: torch.Tensor,
        num_heads: int,
        head_dim: int,
        from_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Gather K and apply position alignment when needed (RcLLM Alignment).

        Args:
            item_ids: (B, N)
            positions: (B, N) target absolute positions in sequence
            from_positions: cached positions; default = canonical_position
        """
        k = self.keys[item_ids]
        mode = self.metadata.kv_cache_mode

        if mode == "rope":
            pos = positions.reshape(-1)
            flat_k = k.reshape(-1, k.size(-1))
            return apply_rotary_emb(
                flat_k, pos, num_heads, head_dim
            ).reshape_as(k)

        if mode in content_kv_modes() and mode != "rope":
            if mode == "delta_k":
                pass
            return k

        if from_positions is None:
            from_positions = torch.full_like(positions, self.metadata.canonical_position)
        return realign_rope_kv(
            k,
            from_positions=from_positions,
            to_positions=positions,
            num_heads=num_heads,
            head_dim=head_dim,
        )

    def memory_bytes(self) -> int:
        return (self.keys.numel() + self.values.numel()) * self.keys.element_size()


@torch.no_grad()
def _build_layer_kv_table(
    model: HSTU,
    layer_idx: int,
    batch_size: int = 512,
    canonical_position: int = 0,
    device: Optional[torch.device] = None,
) -> GlobalItemKVTable:
    """Offline materialization of Layer-``layer_idx`` K/V for every item."""
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    kv_mode = model._hstu._attention_layers[layer_idx]._kv_cache_mode
    if kv_mode not in content_kv_modes():
        raise ValueError(
            f"Layer {layer_idx} kv_cache_mode={kv_mode!r} cannot build item KV table"
        )

    layer = model._hstu._attention_layers[layer_idx]
    num_heads = model._num_heads
    head_dim = layer._attention_dim
    emb_module = model._embedding_module
    num_items = emb_module._item_emb.num_embeddings - 1
    d = model._embedding_dim

    k_dim = num_heads * head_dim
    v_dim = num_heads * layer._linear_dim

    keys = torch.zeros(num_items + 1, k_dim, device=device, dtype=torch.float32)
    values = torch.zeros(num_items + 1, v_dim, device=device, dtype=torch.float32)

    pos_emb_module = getattr(model._input_features_preproc, "_pos_emb", None)

    for start in range(1, num_items + 1, batch_size):
        end = min(start + batch_size, num_items + 1)
        ids = torch.arange(start, end, device=device, dtype=torch.long)
        item_emb = emb_module.get_item_embeddings(ids)
        content = item_emb * math.sqrt(d)

        dummy_full = content
        if kv_mode not in ("rope",) and pos_emb_module is not None:
            pos_idx = torch.full((ids.size(0),), canonical_position, device=device)
            dummy_full = content + pos_emb_module(pos_idx)
        elif pos_emb_module is not None and kv_mode == "delta_k":
            pos_idx = torch.full((ids.size(0),), canonical_position, device=device)
            dummy_full = content + pos_emb_module(pos_idx)

        _, v_jag, _, k_jag = layer._compute_uvqk(
            x=dummy_full,
            x_content=content,
            kv_cache_mode=kv_mode,
        )

        if kv_mode == "delta_k" and layer._delta_k is not None:
            pos_idx = torch.full((ids.size(0),), canonical_position, device=device)
            k_jag = k_jag + layer._delta_k(pos_idx)

        keys[ids] = k_jag.to(torch.float32)
        values[ids] = v_jag.to(torch.float32)

    meta = GlobalItemKVMetadata(
        num_items=num_items,
        k_dim=k_dim,
        v_dim=v_dim,
        kv_cache_mode=kv_mode,
        canonical_position=canonical_position,
        embedding_dim=d,
        model_desc=f"{model.debug_str()}-L{layer_idx}",
    )
    return GlobalItemKVTable(keys=keys, values=values, metadata=meta)


@torch.no_grad()
def build_layer0_kv_table(
    model: HSTU,
    batch_size: int = 512,
    canonical_position: int = 0,
    device: Optional[torch.device] = None,
) -> GlobalItemKVTable:
    """
    Offline materialization of Layer-0 K/V for every item (RcLLM offline phase).

    Uses the model's item embedding table and Layer-0 ``_compute_uvqk``.
    """
    return _build_layer_kv_table(
        model,
        layer_idx=0,
        batch_size=batch_size,
        canonical_position=canonical_position,
        device=device,
    )


@torch.no_grad()
def build_all_layer_kv_tables(
    model: HSTU,
    batch_size: int = 512,
    canonical_position: int = 0,
    device: Optional[torch.device] = None,
) -> List[GlobalItemKVTable]:
    """
    RcLLM candidate-item pool: layer-wise K/V for every item at each content-KV layer.
    """
    tables: List[Optional[GlobalItemKVTable]] = []
    for i, layer in enumerate(model._hstu._attention_layers):
        if layer._kv_cache_mode in content_kv_modes():
            tables.append(
                _build_layer_kv_table(
                    model,
                    layer_idx=i,
                    batch_size=batch_size,
                    canonical_position=canonical_position,
                    device=device,
                )
            )
        else:
            tables.append(None)
    return tables


def table_k_consistency_report(
    model: HSTU,
    table: GlobalItemKVTable,
    item_ids: torch.Tensor,
    positions: torch.Tensor,
) -> Dict[str, float]:
    """Max cosine / L2 between table gather and fresh Layer-0 K (sanity check)."""
    model.eval()
    device = item_ids.device
    layer0 = model._hstu._attention_layers[0]
    d = model._embedding_dim
    num_heads = model._num_heads
    head_dim = layer0._attention_dim
    kv_mode = model._kv_cache_mode

    emb = model._embedding_module.get_item_embeddings(item_ids.reshape(-1))
    content = emb * math.sqrt(d)
    pos_emb_module = getattr(model._input_features_preproc, "_pos_emb", None)

    fresh_ks = []
    for i, pos in enumerate(positions.reshape(-1).tolist()):
        c = content[i : i + 1]
        if pos_emb_module is not None and kv_mode not in ("rope",):
            full = c + pos_emb_module(torch.tensor([pos], device=device))
        else:
            full = c
        _, _, _, k = layer0._compute_uvqk(
            x=full,
            x_content=c if kv_mode in content_kv_modes() else None,
            kv_cache_mode=kv_mode,
        )
        if kv_mode == "rope":
            k = apply_rotary_emb(
                k, torch.tensor([pos], device=device), num_heads, head_dim
            )
        if kv_mode == "delta_k" and layer0._delta_k is not None:
            k = k + layer0._delta_k(torch.tensor([pos], device=device))
        fresh_ks.append(k.squeeze(0))
    fresh_k = torch.stack(fresh_ks, dim=0)

    gathered_k = table.gather_k(
        item_ids.reshape(1, -1),
        positions.reshape(1, -1),
        num_heads=num_heads,
        head_dim=head_dim,
    ).reshape(-1, fresh_k.size(-1))

    cos = F.cosine_similarity(fresh_k, gathered_k, dim=-1)
    l2 = (fresh_k - gathered_k).norm(dim=-1)
    return {
        "cosine_mean": float(cos.mean().item()),
        "cosine_min": float(cos.min().item()),
        "l2_mean": float(l2.mean().item()),
        "l2_max": float(l2.max().item()),
    }


@torch.inference_mode()
def compute_layer0_attn_importance(
    model: HSTU,
    tables: List[Optional["GlobalItemKVTable"]],
    past_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_embeddings: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Layer-0 incoming attention mass per token, shape (B, N)."""
    model.eval()
    past_lengths, user_embeddings, _valid_mask, *rest = model._input_features_preproc(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_embeddings,
        past_payloads=past_payloads,
    )
    content = rest[0] if rest else None
    float_dtype = user_embeddings.dtype
    x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths)
    invalid_attn_mask = 1.0 - model._attn_mask.to(float_dtype)
    n = invalid_attn_mask.size(-1)

    x = torch.ops.fbgemm.dense_to_jagged(user_embeddings, [x_offsets])[0]
    x_content = (
        torch.ops.fbgemm.dense_to_jagged(content, [x_offsets])[0]
        if content is not None
        else None
    )
    token_item_ids = torch.ops.fbgemm.dense_to_jagged(
        past_ids.unsqueeze(-1).to(torch.int64),
        [x_offsets],
    )[0].squeeze(-1)

    layer0 = model._hstu._attention_layers[0]
    kv_mode = model._kv_cache_mode if model._kv_cache_mode in content_kv_modes() else "none"
    prev_table = layer0._global_item_kv_table
    layer0._global_item_kv_table = tables[0] if tables and tables[0] is not None else None

    _u, _v, q, k = layer0._compute_uvqk(
        x=x,
        x_content=x_content if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode,
    )
    if (
        layer0._global_item_kv_table is not None
        and kv_mode in content_kv_modes()
    ):
        k, v = layer0._lookup_kv_from_table(
            layer0._global_item_kv_table,
            token_item_ids,
            x_offsets,
            kv_mode,
        )
        k = k.to(dtype=x.dtype)
        v = v.to(dtype=x.dtype)
    else:
        del v

    if kv_mode == "delta_k" and layer0._delta_k is not None:
        positions = jagged_token_positions(x_offsets)
        k = k + layer0._delta_k(positions)

    if kv_mode == "rope":
        positions = jagged_token_positions(x_offsets)
        q = apply_rotary_emb(q, positions, layer0._num_heads, layer0._attention_dim)
        k = apply_rotary_emb(k, positions, layer0._num_heads, layer0._attention_dim)

    padded_q = torch.ops.fbgemm.jagged_to_padded_dense(
        values=q, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
    )
    padded_k = torch.ops.fbgemm.jagged_to_padded_dense(
        values=k, offsets=[x_offsets], max_lengths=[n], padding_value=0.0
    )
    timestamps = (
        past_payloads[TIMESTAMPS_KEY] if TIMESTAMPS_KEY in past_payloads else None
    )
    importance = layer_attn_importance(
        padded_q,
        padded_k,
        invalid_attn_mask,
        layer0._num_heads,
        layer0._attention_dim,
        layer0._rel_attn_bias,
        timestamps,
        layer0._rel_bias_scale,
    )
    layer0._global_item_kv_table = prev_table
    return importance * (past_ids != 0).to(importance.dtype)


@torch.inference_mode()
def encode_with_global_item_kv(
    model: HSTU,
    table: Union[GlobalItemKVTable, List[Optional[GlobalItemKVTable]]],
    past_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_embeddings: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
    verify_table: bool = True,
    recompute_ratio: float = 0.0,
    recompute_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    RcLLM-style encode: per-layer K/V served from global item tables (online assembly).

    ``recompute_ratio`` in [0, 1]: fraction of tokens to recompute exactly (RcLLM §III-C).
    At 1.0, tables are disabled and full encode is used.
    """
    model.eval()
    if isinstance(table, GlobalItemKVTable):
        tables: List[Optional[GlobalItemKVTable]] = [table]
    else:
        tables = table

    if recompute_ratio >= 1.0:
        model.set_global_item_kv_tables(None)
        return model.encode(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
        )

    if (
        verify_table
        and tables
        and tables[0] is not None
        and model._kv_cache_mode in content_kv_modes()
    ):
        b, n = past_ids.shape
        positions = torch.arange(n, device=past_ids.device).unsqueeze(0).expand(b, -1)
        valid = past_ids != 0
        if valid.any():
            stats = table_k_consistency_report(
                model,
                tables[0],
                item_ids=past_ids[valid],
                positions=positions[valid],
            )
            if stats["cosine_min"] < 0.99:
                raise RuntimeError(
                    f"Global item KV table mismatch: {stats}"
                )

    if len(tables) == 1 and tables[0] is not None:
        model.set_global_item_kv_table(tables[0])
    else:
        model.set_global_item_kv_tables(tables)

    mask = recompute_mask
    if mask is None and recompute_ratio > 0.0:
        importance = compute_layer0_attn_importance(
            model,
            tables,
            past_lengths,
            past_ids,
            past_embeddings,
            past_payloads,
        )
        mask = heavy_hitter_mask(importance, recompute_ratio=recompute_ratio)

    try:
        encoded_seq, _ = model.generate_user_embeddings(
            past_lengths=past_lengths,
            past_ids=past_ids,
            past_embeddings=past_embeddings,
            past_payloads=past_payloads,
            recompute_mask=mask,
        )
        return get_current_embeddings(
            lengths=past_lengths,
            encoded_embeddings=encoded_seq,
        )
    finally:
        model.set_global_item_kv_tables(None)


class RcLLMInferenceModule(SequentialEncoderWithLearnedSimilarityModule):
    """Thin wrapper so ``eval_metrics_v2_from_tensors`` can call RcLLM encode."""

    def __init__(
        self,
        model: HSTU,
        table: Union[GlobalItemKVTable, List[Optional[GlobalItemKVTable]]],
        recompute_ratio: float = 0.0,
    ) -> None:
        super().__init__(ndp_module=model._ndp_module)
        self._model = model
        self._table = table
        self._recompute_ratio = recompute_ratio

    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self._model.get_item_embeddings(item_ids)

    def encode(
        self,
        past_lengths: torch.Tensor,
        past_ids: torch.Tensor,
        past_embeddings: torch.Tensor,
        past_payloads: Dict[str, torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        return encode_with_global_item_kv(
            self._model,
            self._table,
            past_lengths,
            past_ids,
            past_embeddings,
            past_payloads,
            verify_table=False,
            recompute_ratio=self._recompute_ratio,
        )

    def debug_str(self) -> str:
        suffix = f"-rcllm_r{self._recompute_ratio:.2f}"
        return self._model.debug_str() + suffix
