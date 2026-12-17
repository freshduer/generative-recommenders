#!/usr/bin/env python3
"""Measure the per-iteration GPU cost table of the HSTU serving executor.

Every point is one captured CUDA graph replayed `--repeats` times; the
median is the iteration cost. Three sub-batch kinds are swept on a grid,
then a held-out set of random jagged and mixed iterations checks the fitted
additive model used by the simulator. Output: cost_model.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Sequence

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
OUT = os.path.join(HERE, "cost_model.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--max-prefill-tokens", type=int, default=262144)
    parser.add_argument("--max-cached-tokens", type=int, default=1 << 20)
    parser.add_argument("--n-random", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=OUT)
    return parser.parse_args()


def grid(args: argparse.Namespace) -> List[tuple]:
    if args.quick:
        ns, lens, chunks = (1, 8, 64), (256, 2048), (256,)
    else:
        ns, lens, chunks = (1, 2, 4, 8, 16, 32, 64, 128, 256), (64, 256, 1024, 2048, 4096, 8192), (64, 128, 256, 512, 1024)
    subs: List[tuple] = []
    for n in ns:
        for length in lens:
            if n * length <= args.max_cached_tokens:
                subs.append(("append", "blue", [length] * n))
            if n <= 64 and n * length <= args.max_prefill_tokens:
                subs.append(("prefill", "blue", [length] * n))
    for n in ns:
        if n > 64:
            continue
        for chunk in chunks:
            for prefix in lens:
                if n * (prefix + chunk) <= args.max_cached_tokens and n * chunk <= args.max_prefill_tokens:
                    subs.append(("chunk", "green", [prefix] * n, chunk))
    return subs


def random_lengths(rng: np.random.Generator, n: int, median: float) -> List[int]:
    return [int(v) for v in np.clip(rng.lognormal(np.log(median), 0.8, n), 16, 8192)]


def random_subs(args: argparse.Namespace, rng: np.random.Generator) -> Dict[str, List[list]]:
    out: Dict[str, List[list]] = {"append": [], "prefill": [], "chunk": [], "mixed": []}
    n_each = 6 if args.quick else args.n_random
    for _ in range(n_each):
        median = float(rng.choice([200.0, 700.0, 2000.0]))
        n = int(rng.integers(1, 200))
        out["append"].append([("append", "blue", random_lengths(rng, n, median))])
        n = int(rng.integers(1, 32))
        lengths = random_lengths(rng, n, median)
        while sum(lengths) > args.max_prefill_tokens:
            lengths = lengths[:-1]
        out["prefill"].append([("prefill", "green", lengths)])
        n = int(rng.integers(1, 32))
        chunk = int(rng.choice([128, 256, 512]))
        out["chunk"].append([("chunk", "green", random_lengths(rng, n, median), chunk)])
        mixed = [
            ("append", "blue", random_lengths(rng, int(rng.integers(1, 128)), median)),
            ("append", "green", random_lengths(rng, int(rng.integers(0, 64)), median)),
            ("prefill", "green", random_lengths(rng, int(rng.integers(0, 6)), median)),
            ("chunk", "green", random_lengths(rng, int(rng.integers(0, 16)), median), 256),
        ]
        out["mixed"].append([s for s in mixed if len(s[2]) > 0])
    return out


def main() -> str:
    args = parse_args()
    import torch

    from costmodel import FEATURES, fit_kind, predict_iteration, sub_features
    from executor import Executor, ModelConfig

    cfg = ModelConfig()
    ex = Executor(cfg, device=args.device, arena_tokens=1 << 21)
    rng = np.random.default_rng(args.seed)

    def measure(subs: Sequence[tuple]) -> Dict[str, object]:
        subs = [ex.clip_sub(s) for s in subs]
        values = ex.timed_iteration(subs, repeats=args.repeats)
        return {
            "subs": [[s[0], s[1], list(map(int, s[2]))] + list(s[3:]) for s in subs],
            "ms": float(np.median(values)),
            "p90_ms": float(np.percentile(values, 90)),
        }

    t0 = time.time()
    grid_rows: Dict[str, List[dict]] = {"append": [], "prefill": [], "chunk": []}
    points = grid(args)
    for i, sub in enumerate(points):
        row = measure([sub])
        grid_rows[sub[0]].append(row)
        if i % 20 == 0:
            print(f"grid {i}/{len(points)} {sub[0]} n={len(sub[2])} L={sub[2][0]} -> {row['ms']:.3f} ms ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    held = random_subs(args, rng)
    held_rows: Dict[str, List[dict]] = {}
    for kind, iterations in held.items():
        held_rows[kind] = [measure(subs) for subs in iterations]
        print(f"held-out {kind}: {len(iterations)} iterations ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    models = {}
    for kind in ("append", "prefill", "chunk"):
        rows = grid_rows[kind] + held_rows[kind][: len(held_rows[kind]) // 2]
        models[kind] = fit_kind(kind, [r["subs"][0] for r in rows], [r["ms"] for r in rows])

    def errors(rows: List[dict]) -> Dict[str, float]:
        rel = np.asarray(
            [predict_iteration(models, r["subs"]) / max(r["ms"], 1e-6) - 1.0 for r in rows],
            dtype=np.float64,
        )
        return {
            "n": int(rel.size),
            "median_abs_rel_err": float(np.median(np.abs(rel))),
            "p90_abs_rel_err": float(np.percentile(np.abs(rel), 90)),
            "mean_rel_err": float(rel.mean()),
        }

    validation = {
        kind: errors(held_rows[kind][len(held_rows[kind]) // 2 :] if kind != "mixed" else held_rows[kind])
        for kind in held_rows
    }
    for kind, stats in validation.items():
        print(
            f"validate {kind:8s} n={stats['n']:3d} |err| p50={100 * stats['median_abs_rel_err']:.1f}% "
            f"p90={100 * stats['p90_abs_rel_err']:.1f}% bias={100 * stats['mean_rel_err']:+.1f}%",
            flush=True,
        )

    payload = {
        "schema": "dense-migration-cost-model-v1",
        "gpu": ex.gpu_name(),
        "host": os.uname().nodename,
        "dtype": str(ex.dtype).replace("torch.", ""),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": cfg.as_dict(),
        "timing": f"median of {args.repeats} CUDA-graph replays per iteration",
        "features": FEATURES,
        "models": models,
        "validation": validation,
        "grid": grid_rows,
        "held_out": held_rows,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    print(args.out, flush=True)
    return args.out


if __name__ == "__main__":
    main()
