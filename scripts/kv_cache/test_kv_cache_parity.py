#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Phase 1: STULayer full forward vs prefill + cached_forward parity."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import fbgemm_gpu  # noqa: F401
from generative_recommenders.common import HammerKernel, set_dev_mode
from generative_recommenders.modules.stu import STULayer, STULayerConfig, STUStack
from generative_recommenders.ops.jagged_tensors import split_2D_jagged


@dataclass
class ParityCaseResult:
    name: str
    batch_size: int
    seq_len: int
    prefix_len: int
    delta_size: int
    pass_: bool
    max_abs_diff: float
    max_rel_diff: float
    failed_layer: Optional[int] = None
    error: Optional[str] = None


def _diff_stats(ref: torch.Tensor, out: torch.Tensor) -> Tuple[float, float]:
    abs_diff = (ref - out).abs()
    max_abs = float(abs_diff.max().item())
    denom = ref.abs().clamp(min=1e-6)
    max_rel = float((abs_diff / denom).max().item())
    return max_abs, max_rel


def _pick_kernel() -> HammerKernel:
    """Prefer TRITON; fall back to PYTORCH on unsupported GPUs / CUDA versions."""
    if not torch.cuda.is_available():
        return HammerKernel.PYTORCH
    try:
        device = torch.device("cuda")
        layer = STULayer(
            config=STULayerConfig(
                embedding_dim=8,
                num_heads=1,
                hidden_dim=8,
                attention_dim=8,
                output_dropout_ratio=0.0,
                causal=True,
                target_aware=True,
                recompute_normed_x=False,
                recompute_uvqk=False,
                recompute_y=False,
            ),
            is_inference=True,
        ).to(device)
        layer.recursive_setattr("_hammer_kernel", HammerKernel.TRITON)
        layer.eval()
        x_lengths = torch.tensor([4], dtype=torch.int32, device=device)
        x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(x_lengths)
        x = torch.randn(4, 8, device=device)
        num_targets = torch.tensor([0], dtype=torch.int32, device=device)
        layer(
            x=x,
            x_lengths=x_lengths,
            x_offsets=x_offsets,
            max_seq_len=4,
            num_targets=num_targets,
        )
        return HammerKernel.TRITON
    except Exception:
        return HammerKernel.PYTORCH


def _build_stu_stack(
    device: torch.device,
    kernel: HammerKernel,
    num_layers: int = 2,
    embedding_dim: int = 50,
    num_heads: int = 1,
    hidden_dim: int = 50,
    attention_dim: int = 50,
) -> STUStack:
    layers = [
        STULayer(
            config=STULayerConfig(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                attention_dim=attention_dim,
                output_dropout_ratio=0.0,
                causal=True,
                target_aware=True,
                max_attn_len=None,
                attn_alpha=None,
                use_group_norm=False,
                recompute_normed_x=False,
                recompute_uvqk=False,
                recompute_y=False,
                sort_by_length=True,
                contextual_seq_len=0,
            ),
            is_inference=True,
        )
        for _ in range(num_layers)
    ]
    stu = STUStack(stu_list=layers, is_inference=True).to(device)
    stu.recursive_setattr("_hammer_kernel", kernel)
    stu.eval()
    return stu


def _make_inputs(
    device: torch.device,
    batch_size: int,
    seq_len: int,
    embedding_dim: int,
    num_targets: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    x_lengths = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    num_targets_t = torch.full(
        (batch_size,), num_targets, dtype=torch.int32, device=device
    )
    max_seq_len = int(seq_len)
    x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(x_lengths)
    total = int(x_offsets[-1].item())
    x = torch.randn(total, embedding_dim, device=device, dtype=torch.float32)
    return x, x_lengths, x_offsets, num_targets_t, max_seq_len


def _run_split_case(
    stu: STUStack,
    kernel: HammerKernel,
    x: torch.Tensor,
    x_lengths: torch.Tensor,
    x_offsets: torch.Tensor,
    num_targets: torch.Tensor,
    max_seq_len: int,
    delta_size: int,
    name: str,
    atol: float,
    rtol: float,
) -> ParityCaseResult:
    batch_size = int(x_lengths.size(0))
    prefix_lengths = x_lengths - delta_size
    prefix_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(prefix_lengths)

    try:
        stu_layers = stu._stu_layers
        for layer in stu_layers:
            layer.reset_kv_cache()

        ref_y = stu(
            x=x,
            x_lengths=x_lengths,
            x_offsets=x_offsets,
            max_seq_len=max_seq_len,
            num_targets=num_targets,
        )
        _, ref_delta_y = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=ref_y,
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=prefix_offsets,
            offsets_right=None,
            kernel=kernel,
        )

        for layer in stu_layers:
            layer.reset_kv_cache()

        prime_x, delta_x = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=x,
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=prefix_offsets,
            offsets_right=None,
            kernel=kernel,
        )
        _ = stu(
            x=prime_x,
            x_lengths=prefix_lengths,
            x_offsets=prefix_offsets,
            max_seq_len=max_seq_len,
            num_targets=num_targets - delta_size,
            max_kv_caching_len=max_seq_len - delta_size,
            kv_caching_lengths=x_lengths - delta_size,
        )
        delta_y = stu.cached_forward(
            delta_x=delta_x,
            num_targets=num_targets,
        )

        max_abs, max_rel = _diff_stats(ref_delta_y, delta_y)
        passed = torch.allclose(ref_delta_y, delta_y, atol=atol, rtol=rtol)
        return ParityCaseResult(
            name=name,
            batch_size=batch_size,
            seq_len=int(x_lengths[0].item()),
            prefix_len=int(prefix_lengths[0].item()),
            delta_size=delta_size,
            pass_=bool(passed),
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
        )
    except Exception as exc:
        return ParityCaseResult(
            name=name,
            batch_size=batch_size,
            seq_len=int(x_lengths[0].item()),
            prefix_len=int((x_lengths[0] - delta_size).item()),
            delta_size=delta_size,
            pass_=False,
            max_abs_diff=float("nan"),
            max_rel_diff=float("nan"),
            error=str(exc),
        )


def run_parity(
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "status": "skipped",
            "reason": "no_gpu",
            "all_pass": False,
            "cases": [],
        }

    set_dev_mode(True)
    device = torch.device("cuda")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    kernel = _pick_kernel()
    print(f"Using HammerKernel.{kernel.name}")
    stu = _build_stu_stack(device, kernel=kernel)
    batch_size = 2
    seq_len = 32
    embedding_dim = 50
    num_targets = 4

    x, x_lengths, x_offsets, num_targets_t, max_seq_len = _make_inputs(
        device, batch_size, seq_len, embedding_dim, num_targets
    )

    split_specs = [
        ("split_50pct", seq_len // 2),
        ("split_75pct", seq_len // 4),
        ("append_1_token", 1),
    ]

    cases: List[ParityCaseResult] = []
    t0 = time.time()
    for name, delta_size in split_specs:
        result = _run_split_case(
            stu=stu,
            kernel=kernel,
            x=x,
            x_lengths=x_lengths,
            x_offsets=x_offsets,
            num_targets=num_targets_t,
            max_seq_len=max_seq_len,
            delta_size=delta_size,
            name=name,
            atol=atol,
            rtol=rtol,
        )
        cases.append(result)
        status = "PASS" if result.pass_ else "FAIL"
        print(
            f"[{status}] {name}: prefix={result.prefix_len} delta={delta_size} "
            f"max_abs={result.max_abs_diff:.6e} max_rel={result.max_rel_diff:.6e}"
        )
        if not result.pass_:
            if result.error:
                print(f"  error: {result.error}")
            else:
                print(f"  tolerance: atol={atol} rtol={rtol}")

    all_pass = all(c.pass_ for c in cases)
    return {
        "status": "pass" if all_pass else "fail",
        "all_pass": all_pass,
        "hostname": os.uname().nodename,
        "gpu_name": gpu_name,
        "hammer_kernel": kernel.name,
        "atol": atol,
        "rtol": rtol,
        "elapsed_seconds": time.time() - t0,
        "cases": [
            {**{k: v for k, v in asdict(c).items() if k != "pass_"}, "pass": c.pass_}
            for c in cases
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="results/kv_cache_pipeline/phase1_parity.json",
    )
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()

    report = run_parity(atol=args.atol, rtol=args.rtol)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.output}")
    if report.get("status") == "fail":
        sys.exit(1)
    if report.get("status") == "skipped":
        print("Skipped (no GPU); report written.")
        sys.exit(0)


if __name__ == "__main__":
    main()
