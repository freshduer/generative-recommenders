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
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.rope import (
    apply_rotary_emb,
    content_kv_modes,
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
def encode_with_global_item_kv(
    model: HSTU,
    table: Union[GlobalItemKVTable, List[Optional[GlobalItemKVTable]]],
    past_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_embeddings: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
    verify_table: bool = True,
) -> torch.Tensor:
    """
    RcLLM-style encode: per-layer K/V served from global item tables (online assembly).

    For itemkv, output matches ``model.encode()`` when tables are built from
    the same weights. Optional ``verify_table`` checks Layer-0 K gather parity.
    """
    model.eval()
    if isinstance(table, GlobalItemKVTable):
        tables: List[Optional[GlobalItemKVTable]] = [table]
    else:
        tables = table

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
    out = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_embeddings,
        past_payloads=past_payloads,
    )
    model.set_global_item_kv_tables(None)
    return out


class RcLLMInferenceModule(SequentialEncoderWithLearnedSimilarityModule):
    """Thin wrapper so ``eval_metrics_v2_from_tensors`` can call RcLLM encode."""

    def __init__(
        self,
        model: HSTU,
        table: Union[GlobalItemKVTable, List[Optional[GlobalItemKVTable]]],
    ) -> None:
        super().__init__(ndp_module=model._ndp_module)
        self._model = model
        self._table = table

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
        )

    def debug_str(self) -> str:
        return self._model.debug_str() + "-rcllm_infer"
