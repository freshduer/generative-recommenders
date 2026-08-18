#!/usr/bin/env python3
"""Plot deployable sidecar and periodic-baseline Pareto comparisons."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "full_recompute": "full recompute",
    "frozen_kv": "frozen KV",
    "periodic_32": "periodic KV (K=32)",
    "periodic_64": "periodic KV (K=64)",
    "periodic_128": "periodic KV (K=128)",
    "uniform_pool": "uniform-pool sidecar",
    "fixed_decay": "fixed-decay sidecar",
    "feature_mlp": "feature-MLP sidecar",
    "attention_v2": "attention sidecar (ours)",
}
COLORS = {
    "full_recompute": "#1f77b4",
    "frozen_kv": "#ff7f0e",
    "periodic_32": "#c49c94",
    "periodic_64": "#9c9ede",
    "periodic_128": "#e7cb94",
    "uniform_pool": "#2ca02c",
    "fixed_decay": "#9467bd",
    "feature_mlp": "#8c564b",
    "attention_v2": "#e377c2",
}
MARKERS = {
    "full_recompute": "*",
    "frozen_kv": "o",
    "periodic_32": "P",
    "periodic_64": "P",
    "periodic_128": "P",
    "uniform_pool": "s",
    "fixed_decay": "s",
    "feature_mlp": "s",
    "attention_v2": "D",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--serving-summary", required=True)
    result.add_argument("--baseline-summary", required=True)
    result.add_argument("--output-dir", required=True)
    return result


def load_json(path: str) -> Dict[str, Any]:
    with open(path) as handle:
        return json.load(handle)


def periodic_value(
    quality: Mapping[str, Any],
    visit: int,
    period: int,
    field: str,
) -> float:
    age = ((visit - 1) % period) + 1
    if age == period:
        if "fidelity" in field:
            return 1.0
        if "angle" in field:
            return 0.0
        return float(quality["by_visit"][str(visit)][f"oracle_{field}"])
    source = {
        "fidelity_ndcg50": "stale_fidelity_ndcg50",
        "angle_deg": "stale_angle_deg",
        "sampled_ndcg50": "stale_sampled_ndcg50",
        "ndcg50": "stale_ndcg50",
    }[field]
    return float(quality["by_visit"][str(age)][source])


def window_mean(
    function,
    visits: Iterable[int],
) -> float:
    return float(np.mean([float(function(visit)) for visit in visits]))


def build_methods(
    serving: Mapping[str, Any],
    baselines: Mapping[str, Any],
) -> Dict[str, Dict[str, float]]:
    quality = serving["quality"]
    projection = serving.get("optimized_projection", serving["projection"])
    full_ms = float(projection["methods"]["full_recompute"]["amortized_ms"])
    append_ms = float(
        serving["projection"]["methods"]["frozen_kv"]["amortized_ms"]
    )
    methods: Dict[str, Dict[str, float]] = {
        "full_recompute": {
            "latency_ms": full_ms,
            "peak_ms": full_ms,
            "early_mean_fidelity": 1.0,
            "visit50_fidelity": 1.0,
            "overall_fidelity": 1.0,
            "visit200_fidelity": 1.0,
            "visit200_sampled_ndcg50": float(
                quality["by_visit"]["200"]["oracle_sampled_ndcg50"]
            ),
        },
        "frozen_kv": {
            "latency_ms": append_ms,
            "peak_ms": append_ms,
            "early_mean_fidelity": window_mean(
                lambda visit: quality["by_visit"][str(visit)][
                    "stale_fidelity_ndcg50"
                ],
                range(1, 51),
            ),
            "visit50_fidelity": float(
                quality["by_visit"]["50"]["stale_fidelity_ndcg50"]
            ),
            "overall_fidelity": float(
                quality["overall"]["stale_fidelity_ndcg50"]
            ),
            "visit200_fidelity": float(
                quality["by_visit"]["200"]["stale_fidelity_ndcg50"]
            ),
            "visit200_sampled_ndcg50": float(
                quality["by_visit"]["200"]["stale_sampled_ndcg50"]
            ),
        },
    }
    for period in (32, 64, 128):
        name = f"periodic_{period}"
        methods[name] = {
            "latency_ms": (
                full_ms + (period - 1) * append_ms
            )
            / period,
            "peak_ms": full_ms,
            "early_mean_fidelity": window_mean(
                lambda visit, k=period: periodic_value(
                    quality, visit, k, "fidelity_ndcg50"
                ),
                range(1, 51),
            ),
            "visit50_fidelity": periodic_value(
                quality, 50, period, "fidelity_ndcg50"
            ),
            "overall_fidelity": window_mean(
                lambda visit, k=period: periodic_value(
                    quality, visit, k, "fidelity_ndcg50"
                ),
                range(1, 201),
            ),
            "visit200_fidelity": periodic_value(
                quality, 200, period, "fidelity_ndcg50"
            ),
        }
    for name, payload in baselines["baselines"].items():
        method_name = name
        if name == "attention_v2":
            latency = float(
                projection["methods"]["sidecar_v2"]["amortized_ms"]
            )
        else:
            latency = append_ms + float(payload["pure_gpu_ms"])
        q = payload["quality"]
        methods[method_name] = {
            "latency_ms": latency,
            "peak_ms": latency,
            "early_mean_fidelity": float(
                q["early_1_50"]["sidecar_fidelity_ndcg50"]
            ),
            "visit50_fidelity": float(
                q["by_visit"]["50"]["sidecar_fidelity_ndcg50"]
            ),
            "overall_fidelity": float(
                q["overall"]["sidecar_fidelity_ndcg50"]
            ),
            "visit200_fidelity": float(
                q["by_visit"]["200"]["sidecar_fidelity_ndcg50"]
            ),
            "visit200_sampled_ndcg50": float(
                q["by_visit"]["200"]["sidecar_sampled_ndcg50"]
            ),
        }
    for payload in methods.values():
        payload["speedup"] = full_ms / max(payload["latency_ms"], 1e-12)
    return methods


def front(
    methods: Mapping[str, Mapping[str, float]],
    names: Sequence[str],
    x_key: str,
    y_key: str,
) -> List[str]:
    result = []
    higher_x_is_better = x_key == "speedup"
    for name in names:
        x = float(methods[name][x_key])
        y = float(methods[name][y_key])
        dominated = any(
            other != name
            and (
                float(methods[other][x_key]) >= x
                if higher_x_is_better
                else float(methods[other][x_key]) <= x
            )
            and float(methods[other][y_key]) >= y
            and (
                (
                    float(methods[other][x_key]) > x
                    if higher_x_is_better
                    else float(methods[other][x_key]) < x
                )
                or float(methods[other][y_key]) > y
            )
            for other in names
        )
        if not dominated:
            result.append(name)
    return sorted(result, key=lambda name: float(methods[name][x_key]))


def scatter_pareto(
    axis,
    methods: Mapping[str, Mapping[str, float]],
    names: Sequence[str],
    y_key: str,
    title: str,
    *,
    x_key: str = "speedup",
) -> None:
    pareto = front(methods, names, x_key, y_key)
    axis.plot(
        [methods[name][x_key] for name in pareto],
        [methods[name][y_key] for name in pareto],
        color="#1b4f72",
        lw=1.5,
        label="Pareto front",
    )
    for name in names:
        axis.scatter(
            methods[name][x_key],
            methods[name][y_key],
            c=COLORS[name],
            marker=MARKERS[name],
            s=88 if name == "attention_v2" else 60,
            edgecolors="black" if name == "attention_v2" else None,
            zorder=3,
            label=LABELS[name],
        )
        if name in {"attention_v2", "full_recompute", "frozen_kv"}:
            axis.annotate(
                LABELS[name],
                (methods[name][x_key], methods[name][y_key]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
                color=COLORS[name],
            )
    axis.set_title(title)
    axis.set_xlabel(
        "Speedup vs full recompute (×)"
        if x_key == "speedup"
        else "Worst-case KV-path latency (ms)"
    )
    axis.set_ylabel("Fidelity NDCG@50")
    axis.grid(True, alpha=0.3)


def save_pareto_windows(
    methods: Mapping[str, Mapping[str, float]],
    output_dir: str,
) -> None:
    names = list(methods)
    for filename, left_key, right_key, title in (
        (
            "pareto_early.png",
            "early_mean_fidelity",
            "visit50_fidelity",
            "Early-session quality–latency Pareto",
        ),
        (
            "pareto_longterm.png",
            "overall_fidelity",
            "visit200_fidelity",
            "Long-horizon quality–latency Pareto",
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
        scatter_pareto(
            axes[0],
            methods,
            names,
            left_key,
            f"{title} · window mean",
        )
        scatter_pareto(
            axes[1],
            methods,
            names,
            right_key,
            f"{title} · endpoint",
        )
        axes[1].legend(fontsize=7, ncol=2, loc="lower left")
        fig.suptitle(
            "Production-projected mean latency · all triggers online-visible",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(output_dir, filename), dpi=170)
        plt.close(fig)


def save_fidelity_curve(
    serving: Mapping[str, Any],
    baselines: Mapping[str, Any],
    output_dir: str,
) -> None:
    quality = serving["quality"]
    visits = np.arange(1, 201)
    frozen = np.array(
        [
            quality["by_visit"][str(visit)]["stale_fidelity_ndcg50"]
            for visit in visits
        ]
    )
    sidecar = np.array(
        [
            quality["by_visit"][str(visit)]["fidelity_ndcg50"]
            for visit in visits
        ]
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.5, 7.0),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axes[0].plot(visits, frozen, color=COLORS["frozen_kv"], label="frozen KV")
    axes[0].plot(
        visits,
        sidecar,
        color=COLORS["attention_v2"],
        label="attention sidecar (ours)",
    )
    for name in ("uniform_pool", "fixed_decay", "feature_mlp"):
        rows = baselines["baselines"][name]["quality"]["by_visit"]
        axes[0].plot(
            visits,
            [rows[str(visit)]["sidecar_fidelity_ndcg50"] for visit in visits],
            color=COLORS[name],
            lw=1.0,
            alpha=0.75,
            label=LABELS[name],
        )
    axes[0].axhline(1.0, color=COLORS["full_recompute"], ls="--", label="full recompute")
    axes[0].axhline(0.95, color="0.45", ls=":", label="0.95 fidelity")
    axes[0].set_ylabel("Fidelity NDCG@50")
    axes[0].set_title("Ranking fidelity over all 200 visits")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=3)
    axes[1].fill_between(
        visits,
        sidecar - frozen,
        color=COLORS["attention_v2"],
        alpha=0.3,
    )
    axes[1].plot(visits, sidecar - frozen, color=COLORS["attention_v2"])
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_xlabel("Visit index after prefill")
    axes[1].set_ylabel("Ours − frozen")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fidelity_over_visits.png"), dpi=170)
    plt.close(fig)


def save_architecture_pareto(
    methods: Mapping[str, Mapping[str, float]],
    output_dir: str,
) -> None:
    names = [
        "full_recompute",
        "frozen_kv",
        "uniform_pool",
        "fixed_decay",
        "feature_mlp",
        "attention_v2",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    scatter_pareto(
        axes[0],
        methods,
        names,
        "early_mean_fidelity",
        "Sidecar architecture Pareto · visits 1–50",
    )
    scatter_pareto(
        axes[1],
        methods,
        names,
        "visit200_fidelity",
        "Sidecar architecture Pareto · visit 200",
    )
    axes[1].legend(fontsize=7, ncol=2, loc="lower left")
    fig.suptitle(
        "Attention v2 dominates pooled/MLP corrections in speed–fidelity space",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(
        os.path.join(output_dir, "pareto_sidecar_architectures.png"),
        dpi=170,
    )
    plt.close(fig)


def save_cost_and_tail(
    serving: Mapping[str, Any],
    methods: Mapping[str, Mapping[str, float]],
    output_dir: str,
) -> None:
    measured = serving["measured"]["methods"]
    projected = serving.get("optimized_projection", serving["projection"])["methods"]
    core = ("full_recompute", "frozen_kv", "attention_v2")
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1))
    x = np.arange(len(core))
    measured_values = [
        measured["full_recompute"]["amortized_ms"],
        measured["frozen_kv"]["amortized_ms"],
        measured["sidecar_v2"]["amortized_ms"],
    ]
    projected_values = [
        projected["full_recompute"]["amortized_ms"],
        projected["frozen_kv"]["amortized_ms"],
        projected["sidecar_v2"]["amortized_ms"],
    ]
    axes[0].bar(x - 0.18, measured_values, 0.36, label="prototype measured")
    axes[0].bar(x + 0.18, projected_values, 0.36, label="optimized projection")
    axes[0].set_xticks(x, [LABELS[name] for name in core], rotation=12)
    axes[0].set_ylabel("KV-path latency (ms)")
    axes[0].set_title("Measured vs optimized path")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)

    axes[1].bar(
        [LABELS[name] for name in core],
        [methods[name]["speedup"] for name in core],
        color=[COLORS[name] for name in core],
    )
    axes[1].set_ylabel("Speedup vs full recompute (×)")
    axes[1].set_title("Optimized serving speedup")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", rotation=12)

    names = list(methods)
    scatter_pareto(
        axes[2],
        methods,
        names,
        "overall_fidelity",
        "Quality vs worst-case latency",
        x_key="peak_ms",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "speedup_cost_tail.png"), dpi=170)
    plt.close(fig)


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    serving = load_json(args.serving_summary)
    baselines = load_json(args.baseline_summary)
    methods = build_methods(serving, baselines)
    save_pareto_windows(methods, args.output_dir)
    save_architecture_pareto(methods, args.output_dir)
    save_fidelity_curve(serving, baselines, args.output_dir)
    save_cost_and_tail(serving, methods, args.output_dir)
    payload = {
        "methods": methods,
        "notes": {
            "periodic_quality": (
                "Analytical reset-cycle estimate from the frozen-KV drift curve."
            ),
            "latency": (
                "Optimized projection; prototype measured latency is shown separately."
            ),
            "oracle": "Offline quality reference only; never a serving trigger.",
        },
        "plots": sorted(
            os.path.abspath(os.path.join(args.output_dir, name))
            for name in os.listdir(args.output_dir)
            if name.endswith(".png")
        ),
    }
    with open(os.path.join(args.output_dir, "pareto_summary.json"), "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
