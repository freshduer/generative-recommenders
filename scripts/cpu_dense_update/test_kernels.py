#!/usr/bin/env python3
"""Correctness: tiled attention vs materializing oracle; pack/priority/pages."""

from __future__ import annotations

import os
import sys

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from config import ModelConfig
from cpu_kernels.attention_tiled import (
    backend_name,
    reference_hstu_attn,
    tiled_hstu_attn_dense,
)
from cpu_kernels.pack import pack_kv_blob, unpack_kv_blob
from cpu_kernels.prefill import CpuHstuStack
from commit import AsyncCommitter
from config import IsolationConfig
from controller import AimdController
from kv_pages import BlockTable, UserRecord, VersionTag
from priority import HighValueQueue, TieredQueue, rank_users


def test_attention(prefer: str, schedule: str = "skip") -> None:
    torch.manual_seed(0)
    batch, heads, length, dim = 2, 4, 64, 32
    q = torch.randn(batch, heads, length, dim)
    k = torch.randn(batch, heads, length, dim)
    v = torch.randn(batch, heads, length, dim)
    lengths = torch.tensor([64, 41], dtype=torch.int64)
    alpha = 1.0 / (dim**0.5)
    ref = reference_hstu_attn(q, k, v, lengths, alpha, max_seq_len=length)
    got = tiled_hstu_attn_dense(
        q, k, v, lengths, alpha, max_seq_len=length, prefer=prefer, schedule=schedule
    )
    err = (ref - got).abs()
    for b, lb in enumerate(lengths.tolist()):
        err[b, :, int(lb) :] = 0
    max_err = err.max().item()
    print(f"  attn[{prefer}/{schedule}] max_abs_err={max_err:.3e}")
    if max_err > 3e-3:
        raise AssertionError(f"{prefer}/{schedule} attention mismatch {max_err}")


def test_attention_window(prefer: str, schedule: str = "skip") -> None:
    torch.manual_seed(1)
    batch, heads, length, dim = 1, 2, 48, 16
    q = torch.randn(batch, heads, length, dim)
    k = torch.randn(batch, heads, length, dim)
    v = torch.randn(batch, heads, length, dim)
    lengths = torch.tensor([48], dtype=torch.int64)
    alpha = 1.0 / (dim**0.5)
    ref = reference_hstu_attn(
        q, k, v, lengths, alpha, max_seq_len=length, max_attn_len=8, contextual_seq_len=2
    )
    got = tiled_hstu_attn_dense(
        q,
        k,
        v,
        lengths,
        alpha,
        max_seq_len=length,
        prefer=prefer,
        max_attn_len=8,
        contextual_seq_len=2,
        schedule=schedule,
    )
    err = (ref - got).abs().max().item()
    print(f"  attn-window[{prefer}/{schedule}] max_abs_err={err:.3e}")
    if err > 3e-3:
        raise AssertionError(f"{prefer}/{schedule} window mismatch {err}")


def test_prefill() -> None:
    cfg = ModelConfig(layers=2, heads=2, head_dim=32, embedding_dim=64, max_len=128)
    stack = CpuHstuStack.random(cfg, seed=3)
    x = torch.randn(40, cfg.embedding_dim)
    y, keys, values = stack.prefill(x, [24, 16], prefer="python")
    assert y.shape == x.shape
    assert len(keys) == cfg.layers and keys[0].shape == (40, cfg.heads, cfg.head_dim)
    blob = pack_kv_blob(keys, values)
    assert blob.shape[0] == 40 and blob.shape[1] == cfg.layers
    shapes = [k.shape for k in keys]
    k2, v2 = unpack_kv_blob(blob, shapes)
    assert torch.allclose(k2[0], keys[0])
    assert torch.allclose(v2[0], values[0])
    dest = torch.empty(40, cfg.width)
    stack.prefill_into(x, [24, 16], dest, prefer="python", last_layer_kv_only=True)
    print("  prefill+pack ok", tuple(blob.shape))


def test_priority() -> None:
    cfg = ModelConfig()
    q = HighValueQueue(cfg)
    q.push(1, 4096, rate=0.1, last_seen=0.0, now=2000.0)
    q.push(2, 128, rate=2.0, last_seen=1990.0, now=2000.0)
    first = q.pop()
    assert first is not None and first[0] == 2, first
    ranked = rank_users(
        [10, 11],
        [2048, 256],
        [0.2, 1.5],
        [0.0, 100.0],
        now=200.0,
        model=cfg,
    )
    assert ranked[0][0] == 11
    tiers = TieredQueue(cfg)
    tiers.push(1, 128, 1.0, 100.0, 100.0, tier="gpu")
    tiers.push(2, 128, 1.0, 100.0, 100.0, tier="host")
    got = tiers.pop(copy_backpressured=False)
    assert got is not None and got[3] == "gpu"
    got = tiers.pop(copy_backpressured=True)
    assert got is not None and got[3] == "host"
    print("  priority hot-short first", ranked[0])


def test_pages() -> None:
    cfg = ModelConfig(layers=2, heads=2, head_dim=8, embedding_dim=32, page_tokens=8, max_len=64)
    table = BlockTable(cfg, torch.device("cpu"), torch.float32, hbm_pages=64, host_pages=64)
    pages = table.alloc_pages(20, "host")
    assert pages is not None and len(pages) == 3
    blob = torch.randn(20, cfg.width)
    table.write_host(pages, blob, 20)
    table.submit_flip(
        UserRecord(1, 1, 20, 20, "host", pages, VersionTag(1, 0, 1))
    )
    table.batch_begin()
    assert table.route(1, 1) == "blue"
    table.apply_flips()
    assert table.route(1, 1) == "green"
    extra = table.catchup(1, 24)
    assert extra == 4
    table.batch_end()
    print("  pages flip/catchup ok")


def test_commit_and_controller() -> None:
    cfg = ModelConfig(layers=1, heads=1, head_dim=8, embedding_dim=8, max_len=32, page_tokens=8)
    iso = IsolationConfig(ring_slots=2, pin_numa_node=None)
    pages = BlockTable(cfg, torch.device("cpu"), torch.float32, hbm_pages=32, host_pages=32)
    committer = AsyncCommitter(torch.device("cpu"), cfg, iso, pages, pages=pages, max_len=32)
    blob = torch.randn(16, cfg.width)
    assert committer.submit(1, 1, 16, host_blob=blob)
    assert committer.submit(2, 1, 16, host_blob=blob)
    third = committer.acquire_slot(timeout=0.02)
    assert third is None
    committer.poll()
    pages.apply_flips()
    assert pages.route(1, 1) == "green"
    ctrl = AimdController()
    for _ in range(32):
        ctrl.observe(30.0)
    ctrl.step(2.0)
    assert ctrl.workers <= ctrl.cfg.max_workers
    print("  commit backpressure + controller ok")


def main() -> None:
    print("backend", backend_name())
    test_attention("python")
    test_attention_window("python")
    if backend_name().startswith("cpp"):
        test_attention("auto", "skip")
        test_attention("auto", "dense")
        test_attention_window("auto", "skip")
        test_attention_window("auto", "dense")
    test_prefill()
    test_priority()
    test_pages()
    test_commit_and_controller()
    print("ok")


if __name__ == "__main__":
    main()
