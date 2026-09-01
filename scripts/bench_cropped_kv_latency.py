#!/usr/bin/env python3
"""Fair cropped HSTU body timing: same layers, full L×L vs last-token 1×L.

The research model.encode rematerializes B×L×L relative-bias tensors and
jagged conversions, so always-full wall-clock is dominated by that unfused
path. This sweep times the HSTU block itself (UVQK + attention + output)
with real layer weights, attention cropped to L. Batch is 64 up to L=4096,
then smaller so L=8192/10240 still fit; plot per-request ms.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Callable, List

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
STALE_DIR = os.path.join(SCRIPTS_DIR, "kuairand_stale_kv")
for path in (REPO, SCRIPTS_DIR, STALE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch
import torch.nn.functional as F

from run_kuairand_step_lowrank_monitor import build_hstu

OUT = os.path.join(
    REPO, "results", "paper_figures", "background_motivation", "mot_kv_latency_cropped.json"
)
SWEEP_LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192, 10240)
MAX_SEQ = 10240
DIM = 50
BLOCKS = 5
REPEATS = 50
WARMUP = 20


def batch_for(length: int) -> int:
    if length <= 4096:
        return 64
    if length <= 8192:
        return 16
    return 8


def cuda_median_ms(
    function: Callable[[], None],
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    values: List[float] = []
    for _ in range(repeats):
        start.record()
        function()
        end.record()
        torch.cuda.synchronize(device)
        values.append(float(start.elapsed_time(end)))
    values.sort()
    return float(values[len(values) // 2])


def cuda_graph_median_ms(
    function: Callable[[], None],
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    for _ in range(max(warmup, 8)):
        function()
    torch.cuda.synchronize(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        function()
        torch.cuda.synchronize(device)
        with torch.cuda.graph(graph, stream=stream):
            function()
    torch.cuda.current_stream(device).wait_stream(stream)
    return cuda_median_ms(
        graph.replay, device=device, repeats=repeats, warmup=max(warmup // 2, 4)
    )


def attention_layers(model):
    return list(model._hstu._attention_layers)


@torch.inference_mode()
def hstu_full(layers, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    batch, length, dim = hidden.shape
    tokens = batch * length
    state = hidden
    for layer in layers:
        heads = int(layer._num_heads)
        split = dim * heads
        projected = torch.mm(layer._norm_input(state.reshape(tokens, dim)), layer._uvqk)
        if layer._linear_activation == "silu":
            projected = F.silu(projected)
        gate, value, query, key = torch.split(projected, [split, split, split, split], dim=1)
        query = query.view(batch, length, heads, dim)
        key = key.view(batch, length, heads, dim)
        value = value.view(batch, length, heads, dim)
        attn = torch.einsum("bnhd,bmhd->bhnm", query, key)
        attn = (F.silu(attn) / length) * mask
        context = torch.einsum("bhnm,bmhd->bnhd", attn, value).reshape(tokens, dim)
        state = (
            layer._o(gate * layer._norm_attn_output(context)).view(batch, length, dim)
            + state
        )
    return state


@torch.inference_mode()
def hstu_append(
    layers,
    hidden: torch.Tensor,
    keys: List[torch.Tensor],
    values: List[torch.Tensor],
) -> torch.Tensor:
    batch, dim = hidden.shape
    length = int(keys[0].size(1))
    state = hidden
    for layer, key, value in zip(layers, keys, values):
        heads = int(layer._num_heads)
        split = dim * heads
        projected = torch.mm(layer._norm_input(state), layer._uvqk)
        if layer._linear_activation == "silu":
            projected = F.silu(projected)
        gate, _, query, _ = torch.split(projected, [split, split, split, split], dim=1)
        attn = torch.einsum(
            "bnhd,bmhd->bhnm",
            query.view(batch, 1, heads, dim),
            key,
        )
        attn = F.silu(attn) / length
        context = torch.einsum("bhnm,bmhd->bnhd", attn, value).reshape(batch, dim)
        state = layer._o(gate * layer._norm_attn_output(context)) + state
    return state


def _timed_ms(function, *, device: torch.device, use_graph: bool) -> float:
    if use_graph:
        try:
            return cuda_graph_median_ms(
                function, device=device, repeats=REPEATS, warmup=WARMUP
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return cuda_median_ms(function, device=device, repeats=REPEATS, warmup=WARMUP)


def measure_full(layers, length: int, *, device: torch.device, batch: int) -> float:
    hidden = torch.randn(batch, length, DIM, device=device)
    mask = torch.tril(
        torch.ones(length, length, device=device)
    ).view(1, 1, length, length)
    # L>=2048 is compute-bound; skip CUDA-graph capture to avoid extra workspace.
    return _timed_ms(
        lambda: hstu_full(layers, hidden, mask),
        device=device,
        use_graph=length <= 1024,
    )


def measure_append(layers, length: int, *, device: torch.device, batch: int) -> float:
    hidden = torch.randn(batch, DIM, device=device)
    keys = [
        torch.randn(batch, length, int(layer._num_heads), DIM, device=device)
        for layer in layers
    ]
    values = [
        torch.randn(batch, length, int(layer._num_heads), DIM, device=device)
        for layer in layers
    ]
    return _timed_ms(
        lambda: hstu_append(layers, hidden, keys, values),
        device=device,
        use_graph=True,
    )


def main() -> str:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("cropped KV latency sweep requires CUDA")
    model = build_hstu(
        num_items=4096,
        max_seq=MAX_SEQ,
        dim=DIM,
        n_blocks=BLOCKS,
        dropout=0.0,
    ).to(device)
    model.eval()
    layers = attention_layers(model)
    existing: dict = {}
    if os.path.isfile(OUT):
        with open(OUT) as handle:
            old = json.load(handle)
        default_batch = int(old.get("batch_size") or 64)
        for row in old.get("rows") or []:
            length = int(row["sequence_length"])
            if "batch_size" not in row:
                row = dict(row)
                row["batch_size"] = default_batch
            existing[length] = row
    rows = []
    for length in SWEEP_LENGTHS:
        row = dict(existing[length]) if length in existing else None
        if row is None:
            batch = batch_for(length)
            full_ms = None
            append_ms = None
            while batch >= 1:
                try:
                    full_ms = measure_full(layers, length, device=device, batch=batch)
                    append_ms = measure_append(layers, length, device=device, batch=batch)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    batch //= 2
                    print(f"L={length} OOM, retry batch={batch}", flush=True)
            if full_ms is None or append_ms is None:
                print(f"L={length} OOM, skip", flush=True)
                continue
            row = {
                "sequence_length": int(length),
                "batch_size": int(batch),
                "full_ms": full_ms,
                "append_ms": append_ms,
            }
            print(
                f"L={length} full={full_ms:.3f}ms append={append_ms:.3f}ms "
                f"batch={batch} per_req={full_ms / batch:.3f}ms",
                flush=True,
            )
            torch.cuda.empty_cache()
        else:
            print(
                f"L={length} reuse full={row['full_ms']:.3f}ms "
                f"append={row['append_ms']:.3f}ms batch={row['batch_size']}",
                flush=True,
            )
        if "append_one_ms" not in row:
            row["append_one_ms"] = measure_append(
                layers, length, device=device, batch=1
            )
            print(
                f"L={length} new-visit append={row['append_one_ms']:.3f}ms",
                flush=True,
            )
            torch.cuda.empty_cache()
        rows.append(row)
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "latency_is_batch": True,
        "latency_unit": "ms per batched forward; divide by batch_size for per-request",
        "dim": DIM,
        "blocks": BLOCKS,
        "repeats": REPEATS,
        "warmup": WARMUP,
        "protocol": {
            "full": "same HSTU layers, UVQK + LxL attention + output, CUDA graph",
            "append": (
                "same HSTU layers, last-token UVQK + 1xL attend to cached K/V, "
                "CUDA graph so O(L) cache traffic is not hidden by launch"
            ),
            "append_one": "same append path at batch=1: one new visit against cached K/V",
        },
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(OUT, flush=True)
    return OUT


if __name__ == "__main__":
    main()
