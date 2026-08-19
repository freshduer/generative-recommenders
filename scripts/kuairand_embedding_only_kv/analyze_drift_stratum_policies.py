#!/usr/bin/env python3
"""Run ours vs periodic baselines on low / mid / high embedding-drift slices.

This is the experiment that pairs catalog drift with quality and rebuild
speedup. User tertiles use the paper's first-cycle age-curve replay. Visit
tertiles report never-rebuild skip quality at that measured Δ, plus each
policy's rebuild rate in the bin.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
for path in (PACKAGE_DIR, STALE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze_adaptive_recompute import (
    FEATURE_NAMES,
    PAPER_PERIODS,
    QUALITY_SLO,
    ErrorMonitor,
    always_full_policy,
    extract_features,
    grouped_trace,
    pareto_front,
    policy_replay,
    select_ours,
)

plt.rcParams.update(
    {
        "axes.titlepad": 4.0,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.85",
    }
)

PERIODS = (8, 16) + PAPER_PERIODS
THRESHOLDS = np.linspace(1.5, 14.0, 101)
METHOD_COLORS = {
    "full": "#2ca02c",
    "K=8": "#a50f15",
    "K=16": "#e6550d",
    "K=32": "#6a51a3",
    "ours": "#1769aa",
    "K=64": "#737373",
    "K=128": "#bdbdbd",
    "sidecar": "#17becf",
    "frozen": "#ff7f0e",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--from-cache",
        default=(
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt"
        ),
    )
    result.add_argument(
        "--sidecar-checkpoint",
        default=(
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt"
        ),
    )
    result.add_argument(
        "--monitor-checkpoint",
        default="results/kuairand27k_embedding_only_kv/adaptive_recompute/error_monitor.pt",
    )
    result.add_argument(
        "--output-dir",
        default="results/kuairand27k_embedding_only_kv/adaptive_recompute",
    )
    result.add_argument("--from-rows", default="")
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--min-rebuild-age", type=int, default=8)
    result.add_argument("--horizon", type=int, default=200)
    return result


def json_dump(path: str, payload: Mapping[str, Any]) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def tertile_cuts(values: np.ndarray) -> Tuple[float, float]:
    return float(np.percentile(values, 100.0 / 3.0)), float(
        np.percentile(values, 200.0 / 3.0)
    )


def assign_tertile(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    labels = np.empty(values.shape, dtype=object)
    labels[values <= lo] = "low"
    labels[(values > lo) & (values <= hi)] = "mid"
    labels[values > hi] = "high"
    return labels


def compact_policy(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "mean_fidelity": float(payload["mean_fidelity"]),
        "p05_fidelity": float(payload["p05_fidelity"]),
        "mean_rebuilds_per_user": float(payload["mean_rebuilds_per_user"]),
        "mean_latency_ms": float(payload.get("mean_latency_ms", 0.0)),
        "speedup": float(payload["speedup"]),
        "below_slo": bool(float(payload["mean_fidelity"]) + 1e-12 < QUALITY_SLO),
    }


def load_operator_ms(output_dir: str) -> Tuple[float, float]:
    path = os.path.join(output_dir, "summary.json")
    with open(path) as handle:
        costs = json.load(handle)["costs"]
    return float(costs["full_ms"]), float(costs["attention_sidecar_ms"])


def format_speedup(speedup: float) -> str:
    if abs(speedup - round(speedup)) < 0.08:
        return f"{speedup:.0f}×"
    return f"{speedup:.1f}×"


def predict_monitor(
    features: np.ndarray, checkpoint: str, device: torch.device
) -> np.ndarray:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    names = list(payload.get("feature_names") or FEATURE_NAMES)
    if list(names) != list(FEATURE_NAMES):
        raise RuntimeError(f"monitor features {names} != {FEATURE_NAMES}")
    mean = np.asarray(payload["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(payload["std"], dtype=np.float32).reshape(1, -1)
    std = np.clip(std, 1e-6, None)
    model = ErrorMonitor(features.shape[1]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    x = torch.from_numpy(((features - mean) / std).astype(np.float32))
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), 4096):
            chunks.append(model(x[start : start + 4096].to(device)).cpu())
    return torch.cat(chunks).numpy()


def collect_rows(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    from benchmark_sidecar_v2_serving import load_sidecar
    from run_seqcsv_visit_angle_sidecar_v2 import _batch_from_cache, load_walk_cache
    from run_visit_angle_sidecar import sidecar_ranking

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("loading walk cache", flush=True)
    cache = load_walk_cache(args.from_cache)
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial_table = cache["initial_table"]
    del cache
    sidecar = load_sidecar(
        args.sidecar_checkpoint, int(eval_data.u_stale.shape[-1]), device
    )
    print("extracting held-out monitor features", flush=True)
    features, angles, users, visits, corrected = extract_features(
        sidecar, eval_data, device, args.batch_size, args.horizon
    )
    print("recovering sidecar ranking fidelity", flush=True)
    ranking_rows = sidecar_ranking(
        corrected=corrected,
        eval_data=eval_data,
        rank_payloads=eval_rank,
        sparse_log=sparse_log,
        initial_table=initial_table,
        device=device,
        ndcg_k=50,
        isolated_users=False,
    )
    sidecar_fid = np.asarray(
        [float(row["sidecar_fidelity_ndcg50"]) for row in ranking_rows],
        dtype=np.float64,
    )
    stale_fid = np.asarray(
        [float(payload["stale_fidelity_ndcg50"]) for payload in eval_rank],
        dtype=np.float64,
    )
    for payload, uid, visit in zip(eval_rank, users, visits):
        if int(payload["user_id"]) != int(uid) or int(payload["visit"]) != int(visit):
            raise RuntimeError("eval rank is not aligned with monitor rows")
    print("scoring saved error monitor", flush=True)
    predicted = predict_monitor(features, args.monitor_checkpoint, device)
    mean_delta = features[:, FEATURE_NAMES.index("mean_delta_l2")].astype(np.float64)
    max_delta = features[:, FEATURE_NAMES.index("max_delta_l2")].astype(np.float64)
    return {
        "users": users.astype(np.int64),
        "visits": visits.astype(np.int64),
        "mean_delta": mean_delta,
        "max_delta": max_delta,
        "sidecar_angle": angles.astype(np.float64),
        "predicted_angle": predicted.astype(np.float64),
        "sidecar_fidelity": sidecar_fid,
        "stale_fidelity": stale_fid,
    }


def load_or_collect(args: argparse.Namespace) -> Dict[str, np.ndarray]:
    rows_path = args.from_rows or os.path.join(args.output_dir, "drift_stratum_rows.pt")
    if os.path.isfile(rows_path):
        print(f"loading cached rows {rows_path}", flush=True)
        payload = torch.load(rows_path, map_location="cpu", weights_only=False)
        return {key: np.asarray(value) for key, value in payload.items()}
    rows = collect_rows(args)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(rows, rows_path)
    print(f"saved {rows_path}", flush=True)
    return rows


def filter_trace(
    trace: Mapping[int, Mapping[int, float]], users: Sequence[int]
) -> Dict[int, Dict[int, float]]:
    return {int(uid): dict(trace[int(uid)]) for uid in users if int(uid) in trace}


def replay_suite(
    users: Sequence[int],
    predicted: Mapping[int, Mapping[int, float]],
    sidecar_q: Mapping[int, Mapping[int, float]],
    stale_q: Mapping[int, Mapping[int, float]],
    *,
    ours_threshold: float,
    horizon: int,
    min_age: int,
    full_ms: float,
    sidecar_ms: float,
) -> Dict[str, Dict[str, Any]]:
    dummy = {
        int(uid): {visit: 0.0 for visit in range(1, horizon + 1)} for uid in users
    }
    pred = filter_trace(predicted, users)
    sidecar = filter_trace(sidecar_q, users)
    stale = filter_trace(stale_q, users)

    def replay(
        signal: Mapping[int, Mapping[int, float]],
        quality: Mapping[int, Mapping[int, float]],
        *,
        period: int | None = None,
        threshold: float | None = None,
    ) -> Dict[str, Any]:
        return compact_policy(
            policy_replay(
                signal,
                quality,
                threshold=threshold,
                period=period,
                min_age=min_age,
                full_ms=full_ms,
                sidecar_ms=sidecar_ms,
                horizon=horizon,
            )
        )

    policies: Dict[str, Dict[str, Any]] = {
        "full": compact_policy(always_full_policy(full_ms, horizon)),
        "sidecar": replay(dummy, sidecar),
        "frozen": replay(dummy, stale),
    }
    for period in PERIODS:
        policies[f"K={period}"] = replay(dummy, stale, period=period)
    policies["ours"] = replay(pred, sidecar, threshold=ours_threshold)
    return policies


def trigger_mask(
    users: np.ndarray,
    visits: np.ndarray,
    predicted: Mapping[int, Mapping[int, float]],
    *,
    period: int | None,
    threshold: float | None,
    horizon: int,
    min_age: int,
) -> np.ndarray:
    by_user: Dict[int, List[int]] = defaultdict(list)
    for index, (uid, visit) in enumerate(zip(users, visits)):
        by_user[int(uid)].append(index)
    triggered = np.zeros(len(users), dtype=bool)
    for uid, indices in by_user.items():
        indices = sorted(indices, key=lambda i: int(visits[i]))
        age = 1
        for index in indices:
            fire = False
            if period is not None:
                fire = age >= period
            elif threshold is not None and age >= min_age:
                fire = float(predicted[int(uid)][min(age, horizon)]) >= threshold
            triggered[index] = fire
            age = 1 if fire else age + 1
    return triggered


def visit_bin_report(
    rows: Mapping[str, np.ndarray],
    labels: np.ndarray,
    predicted: Mapping[int, Mapping[int, float]],
    ours_threshold: float,
    horizon: int,
    min_age: int,
) -> Dict[str, Any]:
    ours_fire = trigger_mask(
        rows["users"],
        rows["visits"],
        predicted,
        period=None,
        threshold=ours_threshold,
        horizon=horizon,
        min_age=min_age,
    )
    k8 = trigger_mask(
        rows["users"],
        rows["visits"],
        predicted,
        period=8,
        threshold=None,
        horizon=horizon,
        min_age=min_age,
    )
    k32 = trigger_mask(
        rows["users"],
        rows["visits"],
        predicted,
        period=32,
        threshold=None,
        horizon=horizon,
        min_age=min_age,
    )
    k64 = trigger_mask(
        rows["users"],
        rows["visits"],
        predicted,
        period=64,
        threshold=None,
        horizon=horizon,
        min_age=min_age,
    )
    report = {}
    for name in ("low", "mid", "high"):
        mask = labels == name
        sidecar = rows["sidecar_fidelity"][mask]
        stale = rows["stale_fidelity"][mask]
        report[name] = {
            "n": int(mask.sum()),
            "mean_delta": float(rows["mean_delta"][mask].mean()),
            "skip_sidecar_fidelity": float(sidecar.mean()),
            "skip_frozen_fidelity": float(stale.mean()),
            "ours_rebuild_rate": float(ours_fire[mask].mean()),
            "K8_rebuild_rate": float(k8[mask].mean()),
            "K32_rebuild_rate": float(k32[mask].mean()),
            "K64_rebuild_rate": float(k64[mask].mean()),
            "ours_quality_if_skip_is_never_rebuild": float(
                np.where(ours_fire[mask], 1.0, sidecar).mean()
            ),
            "K8_quality_if_skip_is_never_rebuild": float(
                np.where(k8[mask], 1.0, stale).mean()
            ),
            "K32_quality_if_skip_is_never_rebuild": float(
                np.where(k32[mask], 1.0, stale).mean()
            ),
        }
    return report


def plot_experiment(report: Mapping[str, Any], output_path: str) -> None:
    strata = ["low", "mid", "high"]
    methods = ["full", "K=8", "K=16", "K=32", "ours", "K=64", "K=128"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), layout="constrained")

    axis = axes[0, 0]
    x = np.arange(len(strata))
    width = 0.11
    for offset, method in enumerate(methods):
        ys = [
            report["user_tertiles"][name]["policies"][method]["mean_fidelity"]
            for name in strata
        ]
        bars = axis.bar(
            x + (offset - 3) * width,
            ys,
            width,
            color=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=0.3,
            label=method,
        )
        for bar, y in zip(bars, ys):
            if y + 1e-12 < QUALITY_SLO:
                bar.set_hatch("///")
                bar.set_alpha(0.85)
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.1)
    axis.set_xticks(x, ["low Δ\nusers", "mid Δ\nusers", "high Δ\nusers"])
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_ylim(0.955, 1.004)
    axis.set_title("1. Quality by user embedding-drift tertile")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(ncols=4, fontsize=7.5, loc="lower left")

    axis = axes[0, 1]
    for offset, method in enumerate(methods):
        ys = [
            report["user_tertiles"][name]["policies"][method]["speedup"]
            for name in strata
        ]
        axis.bar(
            x + (offset - 3) * width,
            ys,
            width,
            color=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=0.3,
            label=method,
        )
    axis.set_xticks(x, ["low Δ\nusers", "mid Δ\nusers", "high Δ\nusers"])
    axis.set_ylabel("Serving speedup vs always-full (×)")
    axis.set_title("2. Serving speedup on the same users")
    axis.grid(True, axis="y", alpha=0.25, which="both")

    axis = axes[1, 0]
    sidecar = [report["visit_tertiles"][name]["skip_sidecar_fidelity"] for name in strata]
    frozen = [report["visit_tertiles"][name]["skip_frozen_fidelity"] for name in strata]
    axis.plot(strata, frozen, color=METHOD_COLORS["frozen"], marker="o", lw=2.1, label="skip frozen KV")
    axis.plot(strata, sidecar, color=METHOD_COLORS["sidecar"], marker="s", lw=2.1, label="skip sidecar")
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.1, label="0.99 SLO")
    axis.set_ylabel("Never-rebuild skip NDCG@50")
    axis.set_title("3. If you skip at this Δ, what quality remains")
    axis.set_ylim(0.92, 1.005)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower left")

    axis = axes[1, 1]
    width = 0.18
    series = (
        ("K=8", "K8_rebuild_rate"),
        ("K=32", "K32_rebuild_rate"),
        ("ours", "ours_rebuild_rate"),
        ("K=64", "K64_rebuild_rate"),
    )
    for offset, (method, key) in enumerate(series):
        ys = [100.0 * report["visit_tertiles"][name][key] for name in strata]
        axis.bar(
            x + (offset - 1.5) * width,
            ys,
            width,
            color=METHOD_COLORS[method],
            edgecolor="black",
            linewidth=0.35,
            label=method,
        )
    axis.set_xticks(x, ["low-Δ\nvisits", "mid-Δ\nvisits", "high-Δ\nvisits"])
    axis.set_ylabel("Rebuild rate in bin (%)")
    axis.set_title("4. Who spends rebuilds when embeddings actually move")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Embedding-drift experiment · ours vs periodic K  ·  KuaiRand held-out",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def adaptive_curve(
    users: Sequence[int],
    predicted: Mapping[int, Mapping[int, float]],
    sidecar_q: Mapping[int, Mapping[int, float]],
    *,
    horizon: int,
    min_age: int,
    full_ms: float,
    sidecar_ms: float,
) -> List[Dict[str, float]]:
    pred = filter_trace(predicted, users)
    sidecar = filter_trace(sidecar_q, users)
    points: List[Dict[str, float]] = []
    for threshold in THRESHOLDS:
        payload = policy_replay(
            pred,
            sidecar,
            threshold=float(threshold),
            period=None,
            min_age=min_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=horizon,
        )
        points.append(
            {
                "threshold": float(threshold),
                "speedup": float(payload["speedup"]),
                "mean_fidelity": float(payload["mean_fidelity"]),
                "mean_rebuilds_per_user": float(payload["mean_rebuilds_per_user"]),
            }
        )
    return points


def plot_pareto_panel(
    axis,
    *,
    policies: Mapping[str, Mapping[str, Any]],
    adaptive_points: Sequence[Mapping[str, float]],
    title: str,
    legend: bool,
) -> None:
    period_names = ["full", "K=8", "K=16", "K=32", "K=64", "K=128"]
    px = [float(policies[name]["speedup"]) for name in period_names]
    py = [float(policies[name]["mean_fidelity"]) for name in period_names]
    axis.axhspan(0.955, QUALITY_SLO, color="#ff7f0e", alpha=0.10, zorder=0)
    axis.plot(px, py, color="0.62", lw=1.9, zorder=2, label="periodic K")
    markers = {
        "full": ("D", METHOD_COLORS["full"], 70),
        "K=8": ("P", METHOD_COLORS["K=8"], 62),
        "K=16": ("s", METHOD_COLORS["K=16"], 52),
        "K=32": ("P", METHOD_COLORS["K=32"], 62),
        "K=64": ("o", METHOD_COLORS["K=64"], 52),
        "K=128": ("X", METHOD_COLORS["K=128"], 58),
    }
    for name in period_names:
        marker, color, size = markers[name]
        axis.scatter(
            policies[name]["speedup"],
            policies[name]["mean_fidelity"],
            s=size,
            color=color,
            marker=marker,
            edgecolors="black",
            linewidths=0.55,
            zorder=5,
            label=name,
        )
    ax = [float(row["speedup"]) for row in adaptive_points]
    ay = [float(row["mean_fidelity"]) for row in adaptive_points]
    axis.scatter(ax, ay, s=11, color="#1769aa", alpha=0.28, linewidths=0, zorder=3)
    front_x, front_y = pareto_front(ax, ay)
    axis.plot(front_x, front_y, color="#1769aa", lw=2.2, zorder=4, label="adaptive Pareto")
    axis.scatter(
        policies["ours"]["speedup"],
        policies["ours"]["mean_fidelity"],
        s=160,
        color="#1769aa",
        marker="s",
        edgecolors="black",
        linewidths=0.85,
        zorder=6,
        label="ours",
    )
    axis.scatter(
        policies["sidecar"]["speedup"],
        policies["sidecar"]["mean_fidelity"],
        s=90,
        color=METHOD_COLORS["sidecar"],
        marker="*",
        edgecolors="black",
        linewidths=0.45,
        zorder=5,
        label="sidecar only",
    )
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.1, zorder=1)
    axis.set_xscale("log")
    axis.set_xlim(0.8, 22)
    axis.set_ylim(0.955, 1.004)
    axis.set_xlabel("Serving speedup vs always-full (×)")
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_title(title)
    axis.grid(True, alpha=0.25, which="both")
    if legend:
        handles, labels = axis.get_legend_handles_labels()
        wanted = [
            "periodic K",
            "adaptive Pareto",
            "ours",
            "full",
            "K=8",
            "K=32",
            "K=64",
            "sidecar only",
        ]
        picked = []
        seen = set()
        for handle, label in zip(handles, labels):
            if label in wanted and label not in seen:
                picked.append((handle, label))
                seen.add(label)
        axis.legend(
            [row[0] for row in picked],
            [row[1] for row in picked],
            fontsize=7.4,
            loc="lower left",
            ncol=2,
            framealpha=1.0,
        )


def per_user_walk(
    users: Sequence[int],
    signal_by_user: Mapping[int, Mapping[int, float]],
    quality_by_user: Mapping[int, Mapping[int, float]],
    *,
    period: int | None,
    threshold: float | None,
    min_age: int,
    horizon: int,
) -> Dict[int, Dict[str, float]]:
    result: Dict[int, Dict[str, float]] = {}
    dummy = {visit: 0.0 for visit in range(1, horizon + 1)}
    for uid in users:
        signal = signal_by_user.get(int(uid), dummy)
        quality_map = quality_by_user[int(uid)]
        age = 1
        rebuilds = 0
        qualities: List[float] = []
        for _step in range(horizon):
            fire = False
            if period is not None:
                fire = age >= period
            elif threshold is not None and age >= min_age:
                fire = float(signal[min(age, horizon)]) >= threshold
            if fire:
                qualities.append(1.0)
                rebuilds += 1
                age = 1
            else:
                qualities.append(float(quality_map[min(age, horizon)]))
                age += 1
        result[int(uid)] = {
            "fidelity": float(np.mean(qualities)),
            "rebuilds": float(rebuilds),
        }
    return result


def _polish_axis(axis) -> None:
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color("0.55")
    axis.spines["bottom"].set_color("0.55")
    axis.tick_params(colors="0.25", length=3.5)
    axis.grid(True, axis="y", color="0.88", lw=0.7)


def _grouped_x(n_groups: int, n_series: int, width: float) -> np.ndarray:
    return np.arange(n_groups)[:, None] + (np.arange(n_series) - (n_series - 1) / 2.0) * width


def _mark_failed_bar(bar, failed: bool, method: str) -> None:
    bar.set_edgecolor("black")
    bar.set_linewidth(1.25 if method == "ours" else 0.45)
    if failed:
        bar.set_hatch("///")
        bar.set_alpha(0.72)


def plot_robustness_figure(
    report: Mapping[str, Any],
    output_path: str,
) -> None:
    strata = ["low", "mid", "high"]
    stratum_names = ["low Δ", "mid Δ", "high Δ"]
    methods = ["K=8", "K=16", "K=32", "ours", "K=64"]
    per_user = report["per_user"]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.35), layout="constrained")
    x = np.arange(len(strata))
    width = 0.155
    legend_handles = []

    axis = axes[0, 0]
    axis.axhspan(0.978, QUALITY_SLO, color="#f4c7a1", alpha=0.35, zorder=0)
    axis.axhline(QUALITY_SLO, color="#c0392b", ls="--", lw=1.15, zorder=1)
    axis.text(
        2.42,
        QUALITY_SLO + 0.00035,
        "SLO 0.99",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#c0392b",
    )
    centers = _grouped_x(len(strata), len(methods), width)
    for offset, method in enumerate(methods):
        ys = [
            float(report["user_tertiles"][name]["policies"][method]["mean_fidelity"])
            for name in strata
        ]
        bars = axis.bar(
            centers[:, offset],
            ys,
            width * 0.92,
            color=METHOD_COLORS[method],
            zorder=3,
            label=method,
        )
        legend_handles.append(bars)
        for bar, fidelity in zip(bars, ys):
            failed = fidelity + 1e-12 < QUALITY_SLO
            _mark_failed_bar(bar, failed, method)
            if method == "ours" or failed:
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    fidelity + 0.0007,
                    f"{fidelity:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color="#1769aa" if method == "ours" else "#a50f15",
                    fontweight="bold",
                )
    axis.set_xticks(x, stratum_names)
    axis.set_xlim(-0.62, 2.62)
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_ylim(0.978, 1.005)
    axis.set_title("Quality holds on every user group")
    _polish_axis(axis)

    axis = axes[0, 1]
    fail_matrix = []
    for method in methods:
        rates = []
        for name in strata:
            uids = [int(uid) for uid in report["user_tertiles"][name]["user_ids"]]
            ys = np.asarray(
                [per_user["policies"][method][str(uid)]["fidelity"] for uid in uids]
            )
            rates.append(100.0 * float((ys + 1e-12 < QUALITY_SLO).mean()))
        fail_matrix.append(rates)
    for offset, method in enumerate(methods):
        bars = axis.bar(
            centers[:, offset],
            fail_matrix[offset],
            width * 0.92,
            color=METHOD_COLORS[method],
            zorder=3,
        )
        for bar, rate in zip(bars, fail_matrix[offset]):
            _mark_failed_bar(bar, rate >= 15.0, method)
            if rate > 0:
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    rate + 1.1,
                    f"{rate:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#1769aa" if method == "ours" else "0.2",
                    fontweight="bold" if method == "ours" or rate >= 20 else "normal",
                )
    axis.set_xticks(x, stratum_names)
    axis.set_xlim(-0.62, 2.62)
    axis.set_ylabel("Users below 0.99 SLO (%)")
    axis.set_ylim(0.0, max(max(row) for row in fail_matrix) * 1.22 + 6.0)
    axis.set_title("Fixed K misses users as Δ grows")
    _polish_axis(axis)

    axis = axes[1, 0]
    all_policies = report["pareto"]["all"]["policies"]
    valid = [
        method
        for method in ("full", "K=8", "K=16", "K=32", "ours", "K=64")
        if all(
            float(report["user_tertiles"][name]["policies"][method]["mean_fidelity"])
            + 1e-12
            >= QUALITY_SLO
            for name in strata
        )
    ]
    speedups = np.asarray([float(all_policies[name]["speedup"]) for name in valid])
    fidelities = np.asarray(
        [float(all_policies[name]["mean_fidelity"]) for name in valid]
    )
    xs = np.arange(len(valid))
    ours_index = valid.index("ours")
    axis.axvspan(ours_index - 0.52, ours_index + 0.52, color="#1769aa", alpha=0.08, zorder=0)
    bars = axis.bar(
        xs,
        speedups,
        color=[METHOD_COLORS[name] for name in valid],
        width=0.62,
        zorder=3,
    )
    for index, bar in enumerate(bars):
        _mark_failed_bar(bar, False, valid[index])
    axis.set_xticks(xs, valid)
    axis.get_xticklabels()[ours_index].set_fontweight("bold")
    axis.get_xticklabels()[ours_index].set_color("#1769aa")
    axis.set_ylabel("Serving speedup vs always-full (×)")
    axis.set_ylim(0.0, float(speedups.max()) * 1.32)
    axis.set_title("Fastest policy that still works on every Δ")
    _polish_axis(axis)
    for index, (bar, speedup, fidelity) in enumerate(zip(bars, speedups, fidelities)):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + float(speedups.max()) * 0.035,
            f"{format_speedup(speedup)}\n{fidelity:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold" if index == ours_index else "normal",
            color="#1769aa" if index == ours_index else "0.18",
        )

    axis = axes[1, 1]
    rebuild_methods = ["K=8", "K=16", "K=32", "ours"]
    rebuild_centers = _grouped_x(len(strata), len(rebuild_methods), 0.18)
    for offset, method in enumerate(rebuild_methods):
        ys = [
            float(
                report["user_tertiles"][name]["policies"][method]["mean_rebuilds_per_user"]
            )
            for name in strata
        ]
        bars = axis.bar(
            rebuild_centers[:, offset],
            ys,
            0.18 * 0.92,
            color=METHOD_COLORS[method],
            zorder=3,
        )
        for bar in bars:
            _mark_failed_bar(bar, False, method)
        if method == "ours":
            for bar, value in zip(bars, ys):
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    value + 0.28,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#1769aa",
                    fontweight="bold",
                )
    axis.set_xticks(x, stratum_names)
    axis.set_xlim(-0.62, 2.62)
    axis.set_ylabel("Full recomputes / 200 visits")
    axis.set_title("Fixed K spends the same; ours follows Δ")
    _polish_axis(axis)

    hatch_handle = mpatches.Patch(
        facecolor="#bdbdbd",
        edgecolor="black",
        hatch="///",
        label="below 0.99 SLO",
    )
    fig.legend(
        handles=[*legend_handles, hatch_handle],
        labels=[*methods, "below 0.99 SLO"],
        loc="upper center",
        ncol=6,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle(
        "Fixed K is locked to one regime   ·   ours holds every user group",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)



def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = load_or_collect(args)
    horizon = int(args.horizon)
    predicted = grouped_trace(rows["predicted_angle"], rows["users"], rows["visits"])
    sidecar_q = grouped_trace(rows["sidecar_fidelity"], rows["users"], rows["visits"])
    stale_q = grouped_trace(rows["stale_fidelity"], rows["users"], rows["visits"])
    dummy = {
        int(uid): {visit: 0.0 for visit in range(1, horizon + 1)}
        for uid in np.unique(rows["users"])
    }
    full_ms, sidecar_ms = load_operator_ms(args.output_dir)

    learned = {
        f"T={threshold:.3f}deg": policy_replay(
            predicted,
            sidecar_q,
            threshold=float(threshold),
            period=None,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=horizon,
        )
        for threshold in np.linspace(1.5, 14.0, 101)
    }
    fixed = {
        f"K={period}": policy_replay(
            dummy,
            stale_q,
            threshold=None,
            period=period,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=horizon,
        )
        for period in range(args.min_rebuild_age, horizon + 1)
    }
    ours_name, ours = select_ours(learned, fixed, learned[next(iter(learned))])
    ours_threshold = float(ours_name.removeprefix("T=").removesuffix("deg"))
    print(f"ours operating point {ours_name}", flush=True)

    user_ids = np.unique(rows["users"])
    user_delta = np.asarray(
        [rows["mean_delta"][rows["users"] == uid].mean() for uid in user_ids]
    )
    user_lo, user_hi = tertile_cuts(user_delta)
    user_labels = assign_tertile(user_delta, user_lo, user_hi)
    user_tertiles: Dict[str, Any] = {}
    for name in ("low", "mid", "high"):
        chosen = [int(uid) for uid, label in zip(user_ids, user_labels) if label == name]
        deltas = user_delta[user_labels == name]
        user_tertiles[name] = {
            "n_users": len(chosen),
            "user_ids": chosen,
            "mean_delta": float(deltas.mean()),
            "delta_min": float(deltas.min()),
            "delta_max": float(deltas.max()),
            "policies": replay_suite(
                chosen,
                predicted,
                sidecar_q,
                stale_q,
                ours_threshold=ours_threshold,
                horizon=horizon,
                min_age=args.min_rebuild_age,
                full_ms=full_ms,
                sidecar_ms=sidecar_ms,
            ),
        }

    visit_lo, visit_hi = tertile_cuts(rows["mean_delta"])
    visit_labels = assign_tertile(rows["mean_delta"], visit_lo, visit_hi)
    visit_tertiles = visit_bin_report(
        rows,
        visit_labels,
        predicted,
        ours_threshold,
        horizon,
        args.min_rebuild_age,
    )

    report = {
        "protocol": {
            "held_out_rows": int(len(rows["users"])),
            "users": int(user_ids.size),
            "ours": ours_name,
            "ours_threshold_deg": ours_threshold,
            "ours_all_users": compact_policy(ours),
            "user_split": "tertiles of per-user mean history Δ L2",
            "visit_split": "tertiles of per-visit mean history Δ L2",
            "user_quality": (
                "Paper first-cycle age-curve replay after each rebuild. "
                "Adaptive uses sidecar fidelity; periodic uses frozen-KV fidelity."
            ),
            "visit_skip_quality": (
                "Never-rebuild skip quality at the measured visit. "
                "Pessimistic if a policy already rebuilt earlier in the walk."
            ),
            "speedup": (
                "full_ms / (rebuild_rate * full_ms + (1 - rebuild_rate) * sidecar_ms); "
                "same skip path as sequence_length_impact / summary.json"
            ),
            "full_ms": full_ms,
            "sidecar_ms": sidecar_ms,
        },
        "cuts": {
            "user_mean_delta": {"p33": user_lo, "p67": user_hi},
            "visit_mean_delta": {"p33": visit_lo, "p67": visit_hi},
        },
        "user_tertiles": user_tertiles,
        "visit_tertiles": visit_tertiles,
        "pareto": {},
    }
    all_ids = [int(uid) for uid in user_ids]
    report["pareto"]["all"] = {
        "n_users": len(all_ids),
        "policies": replay_suite(
            all_ids,
            predicted,
            sidecar_q,
            stale_q,
            ours_threshold=ours_threshold,
            horizon=horizon,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
        ),
        "adaptive_curve": [
            {
                "threshold": float(name.removeprefix("T=").removesuffix("deg")),
                "speedup": float(payload["speedup"]),
                "mean_fidelity": float(payload["mean_fidelity"]),
                "mean_rebuilds_per_user": float(payload["mean_rebuilds_per_user"]),
            }
            for name, payload in learned.items()
        ],
    }
    for name, row in user_tertiles.items():
        report["pareto"][name] = {
            "n_users": row["n_users"],
            "policies": row["policies"],
            "adaptive_curve": adaptive_curve(
                row["user_ids"],
                predicted,
                sidecar_q,
                horizon=horizon,
                min_age=args.min_rebuild_age,
                full_ms=full_ms,
                sidecar_ms=sidecar_ms,
            ),
        }
    dummy_all = {
        int(uid): {visit: 0.0 for visit in range(1, horizon + 1)} for uid in all_ids
    }
    report["per_user"] = {
        "user_ids": all_ids,
        "mean_delta": [float(value) for value in user_delta],
        "policies": {
            name: {
                str(uid): stats
                for uid, stats in per_user_walk(
                    all_ids,
                    predicted if name == "ours" else dummy_all,
                    sidecar_q if name == "ours" else stale_q,
                    period=None if name == "ours" else int(name.split("=", 1)[1]),
                    threshold=ours_threshold if name == "ours" else None,
                    min_age=args.min_rebuild_age,
                    horizon=horizon,
                ).items()
            }
            for name in ("K=8", "K=16", "K=32", "K=64", "ours")
        },
    }
    json_path = os.path.join(args.output_dir, "drift_stratum_policies.json")
    plot_path = os.path.join(args.output_dir, "drift_stratum_policies.png")
    pareto_path = os.path.join(args.output_dir, "drift_stratum_pareto.png")
    robust_path = os.path.join(args.output_dir, "drift_robustness.png")
    json_dump(json_path, report)
    plot_experiment(report, plot_path)
    plot_robustness_figure(report, pareto_path)
    plot_robustness_figure(report, robust_path)
    print(json.dumps({
        "ours": ours_name,
        "cuts": report["cuts"],
        "user_tertiles": {
            name: {
                "n_users": row["n_users"],
                "mean_delta": row["mean_delta"],
                "ours": row["policies"]["ours"],
                "K=8": row["policies"]["K=8"],
                "K=32": row["policies"]["K=32"],
                "K=64": row["policies"]["K=64"],
            }
            for name, row in user_tertiles.items()
        },
        "visit_tertiles": visit_tertiles,
    }, indent=2), flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {plot_path}", flush=True)
    print(f"wrote {pareto_path}", flush=True)
    print(f"wrote {robust_path}", flush=True)


if __name__ == "__main__":
    main()
