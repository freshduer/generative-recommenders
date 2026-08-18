#!/usr/bin/env python3
"""Benchmark deployable frozen-KV and sidecar-v2 serving paths."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Sequence

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from modeling import (  # noqa: E402
    ProbeState,
    append_probe,
    clone_cache,
    encode_prefill_cache,
    initialize_probe,
)
from run_seqcsv_visit_angle_sidecar import (  # noqa: E402
    apply_dataset_defaults,
    build_trainables,
    load_last_window,
    load_setup,
    parser as base_parser,
)
from run_seqcsv_visit_angle_sidecar_v2 import (  # noqa: E402
    _batch_from_cache,
    load_walk_cache,
)
from run_visit_angle import json_dump  # noqa: E402
from sidecar import TransitionBatch, apply_correction  # noqa: E402
from sidecar_v2 import RecencyDeltaAttentionV2, model_forward_v2  # noqa: E402

METHODS = ("full_recompute", "frozen_kv", "sidecar_v2")
LABELS = {
    "full_recompute": "full recompute",
    "frozen_kv": "frozen KV",
    "sidecar_v2": "sidecar v2",
}
COLORS = {
    "full_recompute": "#1f77b4",
    "frozen_kv": "#ff7f0e",
    "sidecar_v2": "#e377c2",
}
MARKERS = {
    "full_recompute": "*",
    "frozen_kv": "o",
    "sidecar_v2": "D",
}


def parser() -> argparse.ArgumentParser:
    result = base_parser()
    result.add_argument("--from-cache", default="")
    result.add_argument("--sidecar-checkpoint", default="")
    result.add_argument("--quality-jsonl", default="")
    result.add_argument("--benchmark-users", type=int, default=5)
    result.add_argument("--visit-points", default="1,50,100,160,200")
    result.add_argument("--repeats", type=int, default=30)
    result.add_argument("--warmup", type=int, default=5)
    result.add_argument("--append-utilization-penalty", type=float, default=4.0)
    return result


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def statistics_ms(values: Sequence[float]) -> Dict[str, float]:
    return {
        "median_ms": float(statistics.median(values)),
        "mean_ms": float(statistics.mean(values)),
        "p90_ms": float(np.quantile(values, 0.9)),
        "std_ms": float(np.std(values)),
    }


def measure(
    function: Callable[[], Any],
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> Dict[str, float]:
    for _ in range(warmup):
        function()
    synchronize(device)
    values: List[float] = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        function()
        synchronize(device)
        values.append((time.perf_counter() - start) * 1000.0)
    return statistics_ms(values)


def clone_state(state: ProbeState) -> ProbeState:
    return ProbeState(
        user_id=state.user_id,
        ids=state.ids.clone(),
        timestamps=state.timestamps.clone(),
        length=state.length.clone(),
        cache=clone_cache(state.cache),
        birth_embeddings=state.birth_embeddings.clone(),
        appends=state.appends,
        last_user_embedding=state.last_user_embedding.clone(),
    )


def measure_append(
    model,
    state: ProbeState,
    item_id: int,
    timestamp: int,
    embedding_table: torch.Tensor,
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> Dict[str, float]:
    values: List[float] = []
    for repeat in range(warmup + repeats):
        copied = clone_state(state)
        synchronize(device)
        start = time.perf_counter()
        append_probe(
            model,
            copied,
            item_id,
            timestamp,
            embedding_table,
        )
        synchronize(device)
        if repeat >= warmup:
            values.append((time.perf_counter() - start) * 1000.0)
    return statistics_ms(values)


def single_batch(
    data: TransitionBatch,
    index: int,
    *,
    device: torch.device | None = None,
) -> TransitionBatch:
    row = data.index(torch.tensor([index], dtype=torch.long))
    row.tokens = data.tokens[index : index + 1]
    if device is not None:
        for field in row.__dataclass_fields__:
            setattr(row, field, getattr(row, field).to(device))
        row.tokens = row.tokens.to(device)
    return row


class SidecarServingWrapper(nn.Module):
    def __init__(self, sidecar: RecencyDeltaAttentionV2) -> None:
        super().__init__()
        self.sidecar = sidecar

    def forward(
        self,
        user: torch.Tensor,
        delta: torch.Tensor,
        age_features: torch.Tensor,
        lengths: torch.Tensor,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        residual = self.sidecar(
            user,
            delta,
            age_features,
            lengths,
            tokens=tokens,
        )
        return apply_correction(user, residual)


def benchmark_sidecar(
    sidecar: RecencyDeltaAttentionV2,
    data: TransitionBatch,
    index: int,
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> Dict[str, Dict[str, float]]:
    host_batch = single_batch(data, index)
    gpu_batch = single_batch(data, index, device=device)
    host_index = torch.tensor([0], dtype=torch.long)
    gpu_index = torch.tensor([0], dtype=torch.long, device=device)
    wrapper = SidecarServingWrapper(sidecar).to(device).eval()
    compiled_wrapper = torch.compile(wrapper, mode="reduce-overhead", fullgraph=False)

    @torch.inference_mode()
    def host_forward() -> torch.Tensor:
        residual = model_forward_v2(sidecar, host_batch, host_index, device)
        return apply_correction(host_batch.u_stale.to(device), residual)

    @torch.inference_mode()
    def gpu_forward() -> torch.Tensor:
        residual = model_forward_v2(sidecar, gpu_batch, gpu_index, device)
        return apply_correction(gpu_batch.u_stale, residual)

    @torch.inference_mode()
    def compiled_forward() -> torch.Tensor:
        return compiled_wrapper(
            gpu_batch.u_stale,
            gpu_batch.delta.float(),
            gpu_batch.age_features.float(),
            gpu_batch.lengths,
            gpu_batch.tokens.float(),
        )

    result = {
        "host_to_gpu": measure(
            host_forward,
            device=device,
            repeats=repeats,
            warmup=warmup,
        ),
        "pure_gpu": measure(
            gpu_forward,
            device=device,
            repeats=repeats,
            warmup=warmup,
        ),
        "compiled_gpu": measure(
            compiled_forward,
            device=device,
            repeats=repeats,
            warmup=max(warmup, 10),
        ),
    }
    if device.type == "cuda":
        try:
            for _ in range(10):
                compiled_forward()
            synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = compiled_forward()

            def graph_forward() -> torch.Tensor:
                graph.replay()
                return graph_output

            result["cuda_graph"] = measure(
                graph_forward,
                device=device,
                repeats=repeats,
                warmup=warmup,
            )
        except RuntimeError as error:
            result["cuda_graph_error"] = {"message": str(error)}
    return result


def load_sidecar(path: str, dim: int, device: torch.device) -> RecencyDeltaAttentionV2:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sidecar = RecencyDeltaAttentionV2(
        dim=dim,
        hidden=int(payload["hidden"]),
        n_heads=int(payload["n_heads"]),
    )
    sidecar.load_state_dict(payload["state_dict"], strict=True)
    return sidecar.to(device).eval()


def mean_fields(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    mapping = {
        "angle_deg": "sidecar_angle_deg",
        "sampled_ndcg50": "sidecar_sampled_ndcg50",
        "ndcg50": "sidecar_ndcg50",
        "fidelity_ndcg50": "sidecar_fidelity_ndcg50",
        "stale_angle_deg": "stale_angle_deg",
        "stale_sampled_ndcg50": "stale_sampled_ndcg50",
        "stale_ndcg50": "stale_ndcg50",
        "stale_fidelity_ndcg50": "stale_fidelity_ndcg50",
        "oracle_sampled_ndcg50": "oracle_sampled_ndcg50",
        "oracle_ndcg50": "oracle_ndcg50",
    }
    return {
        output: float(np.mean([float(row[source]) for row in rows]))
        for output, source in mapping.items()
    }


def load_quality(path: str) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("mode") == "sidecar_v2_eval":
                rows.append(row)
    if not rows:
        raise RuntimeError(f"no sidecar_v2_eval rows in {path}")
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["visit"])].append(row)
    by_visit = {str(visit): mean_fields(grouped[visit]) for visit in sorted(grouped)}
    overall = mean_fields(rows)
    return {"overall": overall, "by_visit": by_visit, "n_rows": len(rows)}


def method_quality(quality: Mapping[str, Any], visit: str) -> Dict[str, Dict[str, float]]:
    row = quality["by_visit"][visit]
    return {
        "full_recompute": {
            "fidelity_ndcg50": 1.0,
            "angle_deg": 0.0,
            "sampled_ndcg50": float(row["oracle_sampled_ndcg50"]),
            "ndcg50": float(row["oracle_ndcg50"]),
        },
        "frozen_kv": {
            "fidelity_ndcg50": float(row["stale_fidelity_ndcg50"]),
            "angle_deg": float(row["stale_angle_deg"]),
            "sampled_ndcg50": float(row["stale_sampled_ndcg50"]),
            "ndcg50": float(row["stale_ndcg50"]),
        },
        "sidecar_v2": {
            "fidelity_ndcg50": float(row["fidelity_ndcg50"]),
            "angle_deg": float(row["angle_deg"]),
            "sampled_ndcg50": float(row["sampled_ndcg50"]),
            "ndcg50": float(row["ndcg50"]),
        },
    }


def pareto_front(
    methods: Mapping[str, Mapping[str, float]],
    *,
    latency_key: str,
    quality_key: str,
) -> List[str]:
    front: List[str] = []
    for name, payload in methods.items():
        latency = float(payload[latency_key])
        quality = float(payload[quality_key])
        dominated = any(
            other != name
            and float(candidate[latency_key]) <= latency
            and float(candidate[quality_key]) >= quality
            and (
                float(candidate[latency_key]) < latency
                or float(candidate[quality_key]) > quality
            )
            for other, candidate in methods.items()
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda name: float(methods[name][latency_key]))


def plot_dashboard(summary: Mapping[str, Any], output_path: str) -> None:
    methods = summary["projection"]["methods"]
    measured = summary["measured"]["methods"]
    quality = summary["quality"]
    visit_points = [int(value) for value in summary["protocol"]["visit_points"]]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0))

    names = list(METHODS)
    left = np.zeros(len(names))
    for field, color, label in (
        ("append_ms", "#4c78a8", "KV append"),
        ("sidecar_ms", "#e45756", "sidecar"),
        ("recompute_ms", "#54a24b", "full recompute"),
    ):
        widths = [float(methods[name].get(field, 0.0)) for name in names]
        axes[0, 0].barh(
            [LABELS[name] for name in names],
            widths,
            left=left,
            color=color,
            label=label,
        )
        left += np.asarray(widths)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("Projected production cost")
    axes[0, 0].set_xlabel("KV-path latency (ms/request)")
    axes[0, 0].grid(True, axis="x", alpha=0.3)
    axes[0, 0].legend(fontsize=7)

    front = summary["projection"]["pareto_front"]
    axes[0, 1].plot(
        [float(methods[name]["speedup_vs_full"]) for name in front],
        [float(methods[name]["fidelity_ndcg50_visit200"]) for name in front],
        color="#1b4f72",
        lw=1.5,
        label="Pareto front",
    )
    for name in names:
        payload = methods[name]
        axes[0, 1].scatter(
            float(payload["speedup_vs_full"]),
            float(payload["fidelity_ndcg50_visit200"]),
            c=COLORS[name],
            marker=MARKERS[name],
            s=76 if name == "full_recompute" else 54,
            edgecolors="black" if name == "sidecar_v2" else None,
            zorder=3,
            label=LABELS[name],
        )
    axes[0, 1].set_title("Speed vs fidelity at visit 200")
    axes[0, 1].set_xlabel("Speedup vs full recompute (×)")
    axes[0, 1].set_ylabel("Fidelity NDCG@50")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=7)

    for name, field in (
        ("full_recompute", "full_recompute_ms"),
        ("frozen_kv", "append_ms"),
        ("sidecar_v2", "sidecar_path_ms"),
    ):
        values = []
        for visit in visit_points:
            rows = summary["operator_by_visit"][str(visit)]
            values.append(float(np.mean([float(row[field]) for row in rows])))
        axes[1, 0].plot(
            visit_points,
            values,
            color=COLORS[name],
            marker=MARKERS[name],
            label=LABELS[name],
        )
    axes[1, 0].set_title("Measured wall-clock latency")
    axes[1, 0].set_xlabel("Visit index after prefill")
    axes[1, 0].set_ylabel("Median latency (ms)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7)

    for name, field in (
        ("frozen_kv", "stale_fidelity_ndcg50"),
        ("sidecar_v2", "fidelity_ndcg50"),
    ):
        axes[1, 1].plot(
            visit_points,
            [float(quality["by_visit"][str(visit)][field]) for visit in visit_points],
            color=COLORS[name],
            marker=MARKERS[name],
            label=LABELS[name],
        )
    axes[1, 1].axhline(
        1.0,
        color=COLORS["full_recompute"],
        linestyle="--",
        label=LABELS["full_recompute"],
    )
    axes[1, 1].set_title("Offline ranking fidelity")
    axes[1, 1].set_xlabel("Visit index after prefill")
    axes[1, 1].set_ylabel("Fidelity NDCG@50")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=7)

    fig.suptitle(
        "KuaiRand27K deployable sidecar serving benchmark · RTX 4090",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def plot_pareto(summary: Mapping[str, Any], output_path: str) -> None:
    methods = summary["projection"]["methods"]
    front = summary["projection"]["pareto_front"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for axis, quality_key, ylabel in (
        (axes[0], "fidelity_ndcg50_visit200", "Fidelity NDCG@50"),
        (axes[1], "sampled_ndcg50_visit200", "Sampled NDCG@50"),
    ):
        axis.plot(
            [float(methods[name]["speedup_vs_full"]) for name in front],
            [float(methods[name][quality_key]) for name in front],
            color="#1b4f72",
            lw=1.5,
            label="Pareto front",
        )
        for name in METHODS:
            axis.scatter(
                float(methods[name]["speedup_vs_full"]),
                float(methods[name][quality_key]),
                c=COLORS[name],
                marker=MARKERS[name],
                s=82 if name == "full_recompute" else 58,
                edgecolors="black" if name == "sidecar_v2" else None,
                zorder=3,
                label=LABELS[name],
            )
        axis.set_xlabel("Speedup vs full recompute (×)")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(
        "Production-projected quality–latency Pareto · visit 200",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def build_methods(
    *,
    full_ms: float,
    append_ms: float,
    sidecar_ms: float,
    quality: Mapping[str, Mapping[str, float]],
) -> Dict[str, Dict[str, float]]:
    costs = {
        "full_recompute": {
            "amortized_ms": full_ms,
            "append_ms": 0.0,
            "sidecar_ms": 0.0,
            "recompute_ms": full_ms,
        },
        "frozen_kv": {
            "amortized_ms": append_ms,
            "append_ms": append_ms,
            "sidecar_ms": 0.0,
            "recompute_ms": 0.0,
        },
        "sidecar_v2": {
            "amortized_ms": append_ms + sidecar_ms,
            "append_ms": append_ms,
            "sidecar_ms": sidecar_ms,
            "recompute_ms": 0.0,
        },
    }
    for name in METHODS:
        costs[name]["speedup_vs_full"] = full_ms / max(
            float(costs[name]["amortized_ms"]), 1e-12
        )
        for field, value in quality[name].items():
            costs[name][f"{field}_visit200"] = float(value)
    return costs


def main() -> None:
    args = parser().parse_args()
    requested_output = args.output_dir
    apply_dataset_defaults(args)
    root = os.path.join(REPO_ROOT, f"results/{args.dataset}_embedding_only_kv")
    sidecar_dir = os.path.join(
        root, "visit_angle_sidecar_v2_u300_e50_v200_shared"
    )
    args.output_dir = requested_output or os.path.join(
        root, "serving_cost_sidecar_v2"
    )
    args.from_cache = args.from_cache or os.path.join(sidecar_dir, "walk_cache.pt")
    args.sidecar_checkpoint = args.sidecar_checkpoint or os.path.join(
        sidecar_dir, "attention_sidecar_v2.pt"
    )
    args.quality_jsonl = args.quality_jsonl or os.path.join(
        sidecar_dir, "per_visit.jsonl"
    )
    visit_points = [int(value) for value in args.visit_points.split(",") if value]
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    cache = load_walk_cache(args.from_cache)
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_users = [int(value) for value in cache["eval_users"]]
    initial_table = cache["initial_table"]
    del cache
    item2id, num_items, _setup_users, _setup_args = load_setup(args.setup_json)
    anchor, online = load_last_window(
        args.seq_csv,
        item2id,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        restrict_users=eval_users,
    )
    model, optimizer, loss_module, sampler = build_trainables(
        args, num_items, int(args.max_seq_len), device
    )
    del optimizer, loss_module, sampler
    model.eval()
    embedding_table = model._embedding_module._item_emb.weight
    with torch.no_grad():
        embedding_table.copy_(initial_table.float().to(device))
    sidecar = load_sidecar(
        args.sidecar_checkpoint,
        int(eval_data.u_stale.shape[-1]),
        device,
    )
    if os.path.isfile(args.quality_jsonl):
        quality = load_quality(args.quality_jsonl)
    else:
        existing_summary = os.path.join(args.output_dir, "summary.json")
        if not os.path.isfile(existing_summary):
            raise FileNotFoundError(args.quality_jsonl)
        with open(existing_summary) as handle:
            quality = json.load(handle)["quality"]
    benchmark_users = [
        uid
        for uid in eval_users
        if uid in anchor and uid in online and len(online[uid]) >= max(visit_points)
    ][: args.benchmark_users]
    if not benchmark_users:
        raise RuntimeError("no eligible benchmark users")

    operator_by_visit: Dict[str, List[Dict[str, float]]] = {
        str(visit): [] for visit in visit_points
    }
    for uid in benchmark_users:
        for visit in visit_points:
            prefix = list(anchor[uid]) + list(online[uid][: visit - 1])
            state = initialize_probe(
                model,
                uid,
                prefix,
                int(args.max_seq_len),
                embedding_table.detach(),
                device,
            )
            item_id, timestamp = online[uid][visit - 1]
            full = measure(
                lambda: encode_prefill_cache(
                    model,
                    state.ids,
                    state.length,
                    state.timestamps,
                    embedding_table.detach(),
                ),
                device=device,
                repeats=args.repeats,
                warmup=args.warmup,
            )
            append = measure_append(
                model,
                state,
                int(item_id),
                int(timestamp),
                embedding_table.detach(),
                device=device,
                repeats=args.repeats,
                warmup=args.warmup,
            )
            matching = torch.where(
                (eval_data.user_ids == uid)
                & (eval_data.interaction_indices == visit)
            )[0]
            if matching.numel() != 1:
                raise RuntimeError(
                    f"expected one eval row for user={uid} visit={visit}"
                )
            sidecar_timing = benchmark_sidecar(
                sidecar,
                eval_data,
                int(matching[0]),
                device=device,
                repeats=args.repeats,
                warmup=args.warmup,
            )
            row = {
                "user_id": uid,
                "sequence_length": int(state.length[0]),
                "full_recompute_ms": full["median_ms"],
                "append_ms": append["median_ms"],
                "sidecar_host_to_gpu_ms": sidecar_timing["host_to_gpu"]["median_ms"],
                "sidecar_pure_gpu_ms": sidecar_timing["pure_gpu"]["median_ms"],
                "sidecar_compiled_gpu_ms": sidecar_timing["compiled_gpu"]["median_ms"],
                "sidecar_cuda_graph_ms": float(
                    sidecar_timing.get("cuda_graph", {}).get("median_ms", np.nan)
                ),
                "sidecar_path_ms": (
                    append["median_ms"]
                    + sidecar_timing["host_to_gpu"]["median_ms"]
                ),
            }
            operator_by_visit[str(visit)].append(row)
            print(
                f"user={uid} visit={visit} len={row['sequence_length']} "
                f"full={row['full_recompute_ms']:.3f}ms "
                f"append={row['append_ms']:.3f}ms "
                f"sidecar_gpu={row['sidecar_pure_gpu_ms']:.3f}ms "
                f"compiled={row['sidecar_compiled_gpu_ms']:.3f}ms "
                f"graph={row['sidecar_cuda_graph_ms']:.3f}ms",
                flush=True,
            )

    observations = [
        row for rows in operator_by_visit.values() for row in rows
    ]
    full_ms = float(np.mean([row["full_recompute_ms"] for row in observations]))
    append_measured_ms = float(np.mean([row["append_ms"] for row in observations]))
    sidecar_host_ms = float(
        np.mean([row["sidecar_host_to_gpu_ms"] for row in observations])
    )
    sidecar_gpu_ms = float(
        np.mean([row["sidecar_pure_gpu_ms"] for row in observations])
    )
    sidecar_compiled_ms = float(
        np.mean([row["sidecar_compiled_gpu_ms"] for row in observations])
    )
    graph_values = [
        row["sidecar_cuda_graph_ms"]
        for row in observations
        if np.isfinite(row["sidecar_cuda_graph_ms"])
    ]
    sidecar_optimized_ms = (
        float(np.mean(graph_values)) if graph_values else sidecar_compiled_ms
    )
    projected_append_values = [
        row["full_recompute_ms"]
        / max(float(row["sequence_length"]), 1.0)
        * args.append_utilization_penalty
        for row in observations
    ]
    append_projected_ms = float(np.mean(projected_append_values))
    last_quality = method_quality(quality, str(max(visit_points)))
    measured_methods = build_methods(
        full_ms=full_ms,
        append_ms=append_measured_ms,
        sidecar_ms=sidecar_host_ms,
        quality=last_quality,
    )
    projected_methods = build_methods(
        full_ms=full_ms,
        append_ms=append_projected_ms,
        sidecar_ms=sidecar_gpu_ms,
        quality=last_quality,
    )
    optimized_methods = build_methods(
        full_ms=full_ms,
        append_ms=append_projected_ms,
        sidecar_ms=sidecar_optimized_ms,
        quality=last_quality,
    )
    front = pareto_front(
        projected_methods,
        latency_key="amortized_ms",
        quality_key="fidelity_ndcg50_visit200",
    )
    summary: Dict[str, Any] = {
        "dataset": args.dataset,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "protocol": {
            "online_inputs_only": True,
            "oracle_used_for_latency": False,
            "oracle_used_for_offline_quality_only": True,
            "batch_size": 1,
            "benchmark_users": benchmark_users,
            "visit_points": visit_points,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "append_utilization_penalty": args.append_utilization_penalty,
            "scope": "KV path only; common candidate scoring excluded.",
        },
        "operator_by_visit": operator_by_visit,
        "quality": quality,
        "measured": {
            "description": "Current Python/HSTU implementation wall-clock.",
            "methods": measured_methods,
        },
        "projection": {
            "description": (
                "Token-work calibrated append plus measured pure-GPU sidecar."
            ),
            "projected_append_ms": append_projected_ms,
            "methods": projected_methods,
            "pareto_front": front,
        },
        "optimized_projection": {
            "description": (
                "Token-work calibrated append plus measured CUDA Graph "
                "(compiled GPU fallback) sidecar."
            ),
            "sidecar_compiled_ms": sidecar_compiled_ms,
            "sidecar_optimized_ms": sidecar_optimized_ms,
            "methods": optimized_methods,
        },
    }
    dashboard_path = os.path.join(
        args.output_dir, "serving_cost_benchmark.png"
    )
    pareto_path = os.path.join(args.output_dir, "serving_cost_pareto.png")
    summary["plots"] = {
        "dashboard": os.path.abspath(dashboard_path),
        "pareto": os.path.abspath(pareto_path),
    }
    plot_dashboard(summary, dashboard_path)
    plot_pareto(summary, pareto_path)
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(
        json.dumps(
            {
                "measured": measured_methods,
                "projection": projected_methods,
                "optimized_projection": optimized_methods,
                "pareto_front": front,
                "plots": summary["plots"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
