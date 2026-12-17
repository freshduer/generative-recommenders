#!/usr/bin/env python3
"""Smoke the publish → high-value rebuild → generation-flip → route path."""

from __future__ import annotations

import os
import sys

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from config import IsolationConfig, ModelConfig, PipelineConfig
from cpu_kernels.attention_tiled import backend_name
from cpu_kernels.prefill import CpuHstuStack, set_cpu_threads
from pipeline import CpuDensePipeline


def main() -> None:
    model = ModelConfig(layers=2, heads=2, head_dim=32, embedding_dim=64, max_len=128)
    cfg = PipelineConfig(model=model, isolation=IsolationConfig(cpu_threads=8, pin_numa_node=None))
    set_cpu_threads(8)
    stack = CpuHstuStack.random(model, seed=7)
    pipe = CpuDensePipeline(cfg, stack=stack, device="cpu")
    now = 0.0
    # A few cold users and one hot short user.
    catalog = [
        (1, 96, 0.1),
        (2, 32, 3.0),
        (3, 80, 0.2),
        (4, 48, 1.2),
    ]
    for user, length, qps in catalog:
        for k in range(int(qps * 10)):
            pipe.observe(user, length, now + 0.1 * k)
        now = 10.0
    n = pipe.publish(now)
    print("backend", backend_name(), "enqueued", n)
    while pipe.step(1, prefer="python"):
        pass
    print("snapshot", pipe.snapshot())
    for user, _, _ in catalog:
        print(f"  user {user} -> {pipe.route(user)}")
    assert pipe.route(2) == "green"
    print("demo ok")


if __name__ == "__main__":
    main()
