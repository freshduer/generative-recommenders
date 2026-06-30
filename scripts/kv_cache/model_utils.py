"""Shared model load / checkpoint helpers for KV-cache scripts."""

from __future__ import annotations

import glob
import os
import re
from typing import List, Optional, Tuple

import gin
import torch

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    LocalEmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)


def load_hstu_from_gin(
    gin_config: str,
    checkpoint: Optional[str],
    device: torch.device,
) -> Tuple[HSTU, str]:
    gin.clear_config()
    gin.parse_config_file(gin_config)

    dataset_name = gin.query_parameter("train_fn.dataset_name") or "ml-1m"
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    item_dim = gin.query_parameter("train_fn.item_embedding_dim") or 50
    dropout = gin.query_parameter("train_fn.dropout_rate") or 0.2
    kv_mode = gin.query_parameter("train_fn.kv_cache_mode") or "none"

    def _gin_bool(scope: str, name: str) -> bool:
        try:
            return bool(gin.query_parameter(f"{scope}.{name}"))
        except ValueError:
            return False

    kv_all_layers = _gin_bool("train_fn", "kv_cache_all_layers") or _gin_bool(
        "hstu_encoder", "kv_cache_all_layers"
    )
    gr_output_length = 10

    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_seq,
        chronological=True,
    )
    emb = LocalEmbeddingModule(
        num_items=dataset.max_item_id,
        item_embedding_dim=item_dim,
    )
    interaction_module, _ = get_similarity_function(
        module_type=gin.query_parameter("train_fn.interaction_module_type")
        or "DotProduct",
        query_embedding_dim=item_dim,
        item_embedding_dim=item_dim,
    )
    preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
        max_sequence_len=max_seq + gr_output_length + 1,
        embedding_dim=item_dim,
        dropout_rate=dropout,
        kv_cache_mode=kv_mode,
    )
    postproc = L2NormEmbeddingPostprocessor(embedding_dim=item_dim, eps=1e-6)

    model = get_sequential_encoder(
        module_type="HSTU",
        max_sequence_length=max_seq,
        max_output_length=gr_output_length + 1,
        embedding_module=emb,
        interaction_module=interaction_module,
        input_preproc_module=preproc,
        output_postproc_module=postproc,
        verbose=False,
        kv_cache_mode=kv_mode,
        kv_cache_all_layers=kv_all_layers,
    )
    assert isinstance(model, HSTU)
    model = model.to(device)

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if any(k.startswith("module.") for k in state):
            state = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)

    return model, model.debug_str()


def find_latest_checkpoint(
    hint: str,
    ckpt_root: str = "ckpts",
    exclude: str = "",
    exclude_substrings: Optional[List[str]] = None,
) -> Optional[str]:
    """Find highest-epoch checkpoint whose path contains ``hint``."""
    pattern = os.path.join(ckpt_root, "**", f"*{hint}*")
    excludes = list(exclude_substrings or [])
    if exclude:
        excludes.append(exclude)
    cands = []
    for p in glob.glob(pattern, recursive=True):
        if not os.path.isfile(p):
            continue
        base = os.path.basename(p)
        if any(ex in base for ex in excludes):
            continue
        cands.append(p)
    if not cands:
        return None

    def _epoch(path: str) -> int:
        m = re.search(r"_ep(\d+)$", path)
        return int(m.group(1)) if m else -1

    return max(cands, key=_epoch)
