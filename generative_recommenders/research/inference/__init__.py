# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# RcLLM-inspired global item KV table and inference helpers (research HSTU).

from generative_recommenders.research.inference.global_item_kv import (
    GlobalItemKVTable,
    RcLLMInferenceModule,
    build_layer0_kv_table,
    build_all_layer_kv_tables,
    encode_with_global_item_kv,
)
from generative_recommenders.research.inference.position_align import (
    realign_rope_kv,
)
from generative_recommenders.research.inference.selective_recompute import (
    heavy_hitter_mask,
)

__all__ = [
    "GlobalItemKVTable",
    "RcLLMInferenceModule",
    "build_layer0_kv_table",
    "build_all_layer_kv_tables",
    "encode_with_global_item_kv",
    "realign_rope_kv",
    "heavy_hitter_mask",
]
