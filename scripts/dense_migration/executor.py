#!/usr/bin/env python3
"""GPU executor for one continuous-batching iteration of a real HSTU stack.

An iteration is a list of sub-batches executed back to back on one stream:

  ("prefill", model, lengths)            full forward, KV written to the pool
  ("append",  model, cached_lengths)     one new token on a cached KV
  ("chunk",   model, prefix_lengths, C)  C new tokens on a cached prefix

Blue and Green are two STU stacks with identical shapes. KV contents are
drawn from a preallocated random arena: values do not change kernel cost,
and the per-user KV store lives in the scheduler/simulator, not here.

Iterations are timed by replaying a captured CUDA graph. Eager Python
launches cost ~1 ms per Triton kernel on a shared host, far above the GPU
work itself; a production engine hides launch cost with graphs or AOT.
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

os.environ.setdefault("ENABLE_TMA", "0")
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "0")

import torch  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

try:
    import torchrec.modules.sorted_index_select  # noqa: F401
except ModuleNotFoundError:
    # Installed torchrec predates this training-only helper; forward is a gather.
    _shim = types.ModuleType("torchrec.modules.sorted_index_select")
    _shim.maybe_sorted_index_select = lambda values, index, use_sorted=False: values.index_select(0, index)
    sys.modules["torchrec.modules.sorted_index_select"] = _shim

import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="Logical operators 'and' and 'or'")

from generative_recommenders.common import HammerKernel  # noqa: E402
from generative_recommenders.modules.stu import STULayer, STULayerConfig, STUStack  # noqa: E402
from generative_recommenders.ops.hstu_attention import delta_hstu_mha  # noqa: E402
from generative_recommenders.ops.hstu_compute import hstu_compute_output, hstu_compute_uqvk  # noqa: E402


def cached_layer_forward(
    layer: STULayer,
    delta_x: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    write_index: torch.Tensor,
    full_offsets: torch.Tensor,
    max_full_len: int,
) -> torch.Tensor:
    """STULayer.cached_forward with an in-place paged-style KV append.

    The upstream path rebuilds every user's full K/V with a dense-padded
    PyTorch concat on each call. A serving KV pool instead writes the new
    tokens into the user's slot and attends over it directly.
    """
    kernel = HammerKernel.TRITON
    delta_u, delta_q, delta_k, delta_v = hstu_compute_uqvk(
        x=delta_x,
        norm_weight=layer._input_norm_weight.to(delta_x.dtype),
        norm_bias=layer._input_norm_bias.to(delta_x.dtype),
        norm_eps=1e-6,
        num_heads=layer._num_heads,
        attn_dim=layer._attention_dim,
        hidden_dim=layer._hidden_dim,
        uvqk_weight=layer._uvqk_weight.to(delta_x.dtype),
        uvqk_bias=layer._uvqk_beta.to(delta_x.dtype),
        kernel=kernel,
    )
    k_pool.index_copy_(0, write_index, delta_k.flatten(1, 2))
    v_pool.index_copy_(0, write_index, delta_v.flatten(1, 2))
    attn = delta_hstu_mha(
        max_seq_len=max_full_len,
        alpha=layer._attn_alpha,
        delta_q=delta_q,
        k=k_pool.view(-1, layer._num_heads, layer._attention_dim),
        v=v_pool.view(-1, layer._num_heads, layer._hidden_dim),
        seq_offsets=full_offsets,
        kernel=kernel,
    ).view(-1, layer._hidden_dim * layer._num_heads)
    return hstu_compute_output(
        attn=attn,
        u=delta_u,
        x=delta_x,
        norm_weight=layer._output_norm_weight.to(delta_x.dtype),
        norm_bias=layer._output_norm_bias.to(delta_x.dtype),
        norm_eps=1e-6,
        dropout_ratio=0.0,
        output_weight=layer._output_weight.to(delta_x.dtype),
        group_norm=layer._use_group_norm,
        num_heads=layer._num_heads,
        linear_dim=layer._hidden_dim,
        concat_u=True,
        concat_x=True,
        mul_u_activation_type="none",
        training=False,
        kernel=kernel,
        recompute_y_in_backward=False,
    )


@dataclass(frozen=True)
class ModelConfig:
    layers: int = 5
    heads: int = 4
    head_dim: int = 128
    embedding_dim: int = 512
    max_len: int = 8192
    min_len: int = 16

    @property
    def kv_bytes_per_token(self) -> int:
        # K and V, every layer, bf16.
        return self.layers * 2 * self.heads * self.head_dim * 2

    def as_dict(self) -> Dict[str, int]:
        return {
            "layers": self.layers,
            "heads": self.heads,
            "head_dim": self.head_dim,
            "embedding_dim": self.embedding_dim,
            "max_len": self.max_len,
            "min_len": self.min_len,
            "kv_bytes_per_token": self.kv_bytes_per_token,
        }


SubBatch = Tuple  # ("prefill", model, lengths) | ("append", ...) | ("chunk", ...)


def build_stack(cfg: ModelConfig, device: torch.device, dtype: torch.dtype, seed: int) -> STUStack:
    torch.manual_seed(seed)
    layer_cfg = STULayerConfig(
        embedding_dim=cfg.embedding_dim,
        num_heads=cfg.heads,
        hidden_dim=cfg.head_dim,
        attention_dim=cfg.head_dim,
        output_dropout_ratio=0.0,
        causal=True,
        target_aware=False,
        use_group_norm=False,
        sort_by_length=True,
    )
    layers = [STULayer(layer_cfg, is_inference=True) for _ in range(cfg.layers)]
    stack = STUStack(layers, is_inference=True)
    stack.set_use_triton_cc(False)
    stack.eval()
    return stack.to(device=device, dtype=dtype)


def sub_tokens(sub: SubBatch) -> int:
    kind = sub[0]
    if kind == "prefill":
        return int(sum(sub[2]))
    if kind == "append":
        return len(sub[2])
    return len(sub[2]) * int(sub[3])


def sub_cached_tokens(sub: SubBatch) -> int:
    return 0 if sub[0] == "prefill" else int(sum(sub[2]))


class Executor:
    def __init__(
        self,
        cfg: ModelConfig,
        device: str = "cuda:0",
        arena_tokens: int = 1 << 21,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)
        major, _ = torch.cuda.get_device_capability(self.device)
        self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        self.models = {
            "blue": build_stack(cfg, self.device, self.dtype, seed=1),
            "green": build_stack(cfg, self.device, self.dtype, seed=2),
        }
        width = cfg.heads * cfg.head_dim
        self.arena_tokens = int(arena_tokens)

        def arena(cols: int) -> torch.Tensor:
            return torch.empty(self.arena_tokens, cols, device=self.device, dtype=self.dtype).uniform_(-0.1, 0.1)

        self.k_arena = arena(width)
        self.v_arena = arena(width)
        self.x_arena = arena(cfg.embedding_dim)
        self.stream = torch.cuda.Stream(device=self.device)

    def clip(self, length: int) -> int:
        return int(min(self.cfg.max_len, max(self.cfg.min_len, int(length))))

    def clip_sub(self, sub: SubBatch) -> SubBatch:
        return (sub[0], sub[1], [self.clip(v) for v in sub[2]], *sub[3:])

    def _offsets(self, lengths: Sequence[int]) -> torch.Tensor:
        out = [0]
        for value in lengths:
            out.append(out[-1] + int(value))
        return torch.tensor(out, dtype=torch.int64).to(self.device)

    def _check(self, tokens: int, footprint: int = 1) -> None:
        # Prefill writes its KV into [tokens, 2*tokens) of the arena.
        if footprint * tokens > self.arena_tokens:
            raise ValueError(f"{tokens} tokens exceed arena {self.arena_tokens}")

    def prepare(self, subs: Sequence[SubBatch]) -> List[Callable[[], None]]:
        """Build every device input up front; returned closures only launch kernels."""
        calls: List[Callable[[], None]] = []
        for raw in subs:
            if len(raw[2]) == 0:
                continue
            sub = self.clip_sub(raw)
            kind, stack = sub[0], self.models[sub[1]]
            lengths = sub[2]
            if kind == "prefill":
                total = int(sum(lengths))
                self._check(total, footprint=2)
                x_lengths = torch.tensor(lengths, dtype=torch.int64).to(self.device)
                x_offsets = self._offsets(lengths)
                max_len = int(max(lengths))

                def call(stack=stack, total=total, x_lengths=x_lengths, x_offsets=x_offsets, max_len=max_len) -> None:
                    stack(
                        x=self.x_arena[:total],
                        x_lengths=x_lengths,
                        x_offsets=x_offsets,
                        max_seq_len=max_len,
                        num_targets=None,
                    )
                    # STULayer's own cache write is a host-synchronizing jagged
                    # split that cannot be captured; write the same bytes instead.
                    for _ in stack._stu_layers:
                        self.k_arena[total : 2 * total].copy_(self.k_arena[:total])
                        self.v_arena[total : 2 * total].copy_(self.v_arena[:total])

            elif kind in ("append", "chunk"):
                delta = 1 if kind == "append" else int(sub[3])
                full = [int(v) + delta for v in lengths]
                total_full = int(sum(full))
                self._check(total_full)
                full_offsets = self._offsets(full)
                # Each user's slot is [prefix | delta]; the delta rows are written in place.
                write = []
                start = 0
                for prefix, length in zip(lengths, full):
                    write.extend(range(start + prefix, start + length))
                    start += length
                write_index = torch.tensor(write, dtype=torch.int64).to(self.device)
                max_full = int(max(full))
                n_delta = len(lengths) * delta

                def call(
                    stack=stack,
                    total_full=total_full,
                    full_offsets=full_offsets,
                    write_index=write_index,
                    max_full=max_full,
                    n_delta=n_delta,
                ) -> None:
                    x = self.x_arena[:n_delta]
                    k_pool = self.k_arena[:total_full]
                    v_pool = self.v_arena[:total_full]
                    for layer in stack._stu_layers:
                        x = cached_layer_forward(
                            layer, x, k_pool, v_pool, write_index, full_offsets, max_full
                        )

            else:
                raise ValueError(kind)
            calls.append(call)
        return calls

    @torch.no_grad()
    def launch(self, calls: Sequence[Callable[[], None]]) -> None:
        with torch.cuda.stream(self.stream):
            for call in calls:
                call()

    def capture(self, subs: Sequence[SubBatch]) -> torch.cuda.CUDAGraph:
        calls = self.prepare(subs)
        self.launch(calls)  # autotune and warm the allocator outside capture
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.launch(calls)
        return graph

    def time_graph(self, graph: torch.cuda.CUDAGraph, repeats: int = 1) -> List[float]:
        out: List[float] = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.stream):
                start.record(self.stream)
                graph.replay()
                end.record(self.stream)
            end.synchronize()
            out.append(float(start.elapsed_time(end)))
        return out

    def timed_iteration(self, subs: Sequence[SubBatch], repeats: int = 1) -> List[float]:
        """GPU time in ms of one iteration, replayed from a captured graph."""
        if not any(len(sub[2]) for sub in subs):
            return [0.0] * repeats
        graph = self.capture(subs)
        try:
            return self.time_graph(graph, repeats)
        finally:
            del graph

    def gpu_name(self) -> str:
        return torch.cuda.get_device_name(self.device)
