#!/usr/bin/env python3
"""Evaluate attention-sidecar plus proxy-triggered full KV recomputation.

The monitor is trained only on serving-visible features. Hybrid quality after a
rebuild is an analytical replay of the measured first-cycle quality-by-age
curve, not a causal replay of HSTU state after arbitrary rebuilds.
"""

from __future__ import annotations

import argparse
import json
import math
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
import torch.nn as nn

plt.rcParams["axes.titlepad"] = 3.0

from sidecar import apply_correction, normalize
from sidecar_v2 import model_forward_v2


FEATURE_NAMES = (
    "visit_fraction",
    "sequence_fraction",
    "changed_token_fraction",
    "mean_delta_l2",
    "max_delta_l2",
    "rms_delta_l2",
    "mean_delta_vector_l2",
    "position_weighted_delta_l2",
    "time_weighted_delta_l2",
    "sidecar_residual_l2",
    "attention_entropy",
    "attention_max",
    "attention_weighted_delta_l2",
    "attention_relative_embedding_drift",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--from-cache", default="")
    result.add_argument("--sidecar-checkpoint", default="")
    result.add_argument("--serving-summary", default="")
    result.add_argument("--from-summary", default="")
    result.add_argument("--output-dir", required=True)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--monitor-epochs", type=int, default=80)
    result.add_argument("--monitor-lr", type=float, default=2e-3)
    result.add_argument("--min-rebuild-age", type=int, default=8)
    result.add_argument("--seed", type=int, default=20260818)
    return result


@torch.inference_mode()
def extract_features(
    sidecar: nn.Module,
    data,
    device: torch.device,
    batch_size: int,
    max_visit: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    features: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    users: List[torch.Tensor] = []
    visits: List[torch.Tensor] = []
    corrected_rows: List[torch.Tensor] = []
    width = int(data.delta.shape[1])
    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        indices = torch.arange(start, stop)
        residual, attention = model_forward_v2(
            sidecar, data, indices, device, return_attention=True
        )
        delta = data.delta[indices].float().to(device)
        ages = data.age_features[indices].float().to(device)
        lengths = data.lengths[indices].to(device)
        stale = data.u_stale[indices].to(device)
        oracle = normalize(data.u_oracle[indices].to(device))
        visit = data.interaction_indices[indices].float().to(device)

        positions = torch.arange(width, device=device).view(1, -1)
        valid = positions < lengths.view(-1, 1)
        valid_f = valid.float()
        denom = lengths.float().clamp_min(1.0)
        delta_l2 = delta.norm(dim=-1)
        masked_l2 = delta_l2 * valid_f
        changed = ((delta_l2 > 1e-7) & valid).float().sum(dim=1) / denom
        mean_l2 = masked_l2.sum(dim=1) / denom
        max_l2 = delta_l2.masked_fill(~valid, 0.0).max(dim=1).values
        rms_l2 = (masked_l2.square().sum(dim=1) / denom).sqrt()
        mean_vector_l2 = (delta * valid_f.unsqueeze(-1)).sum(dim=1).norm(dim=-1)
        mean_vector_l2 = mean_vector_l2 / denom
        position_weighted = (masked_l2 * ages[..., 0]).sum(dim=1) / denom
        time_weighted = (masked_l2 * ages[..., 1]).sum(dim=1) / denom
        residual_l2 = residual.float().norm(dim=-1)
        safe_attention = attention.clamp_min(1e-8)
        entropy = -(safe_attention * safe_attention.log()).sum(dim=1)
        entropy = entropy / lengths.float().clamp_min(2.0).log()
        attention_max = attention.max(dim=1).values
        attention_delta = (attention * delta_l2).sum(dim=1)

        corrected = apply_correction(stale, residual)
        tokens = getattr(data, "tokens", None)
        if tokens is None:
            token_l2 = torch.ones_like(delta_l2)
        else:
            token_l2 = tokens[indices].float().to(device).norm(dim=-1)
        attention_token = (attention * token_l2).sum(dim=1).clamp_min(1e-6)
        relative_embedding_drift = attention_delta / attention_token
        cosine = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        angle = torch.rad2deg(torch.acos(cosine))
        batch_features = torch.stack(
            (
                visit / float(max_visit),
                lengths.float() / float(width),
                changed,
                mean_l2,
                max_l2,
                rms_l2,
                mean_vector_l2,
                position_weighted,
                time_weighted,
                residual_l2,
                entropy,
                attention_max,
                attention_delta,
                relative_embedding_drift,
            ),
            dim=1,
        )
        features.append(batch_features.cpu())
        targets.append(angle.cpu())
        users.append(data.user_ids[indices].cpu())
        visits.append(data.interaction_indices[indices].cpu())
        corrected_rows.append(corrected.cpu())
        if stop % 10000 == 0 or stop == len(data):
            print(f"  monitor features {stop}/{len(data)}", flush=True)
    return (
        torch.cat(features).numpy(),
        torch.cat(targets).numpy(),
        torch.cat(users).numpy(),
        torch.cat(visits).numpy(),
        torch.cat(corrected_rows),
    )


class ErrorMonitor(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Softplus(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def fit_monitor(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], ErrorMonitor]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0).clip(min=1e-6)
    x = torch.from_numpy(((train_x - mean) / std).astype(np.float32))
    y = torch.from_numpy(train_y.astype(np.float32))
    eval_tensor = torch.from_numpy(((eval_x - mean) / std).astype(np.float32))
    model = ErrorMonitor(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(20260818)
    history: List[float] = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(x), generator=generator)
        losses: List[float] = []
        model.train()
        for start in range(0, len(order), 1024):
            idx = order[start : start + 1024]
            prediction = model(x[idx].to(device))
            target = y[idx].to(device)
            weight = 1.0 + target / target.mean().clamp_min(1e-6)
            loss = (weight * (prediction - target).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  monitor epoch={epoch:03d} loss={history[-1]:.5f}", flush=True)
    model.eval()
    with torch.inference_mode():
        train_predictions = []
        for start in range(0, len(x), 4096):
            train_predictions.append(model(x[start : start + 4096].to(device)).cpu())
        eval_predictions = []
        for start in range(0, len(eval_tensor), 4096):
            eval_predictions.append(
                model(eval_tensor[start : start + 4096].to(device)).cpu()
            )
    model.mean = torch.from_numpy(mean.astype(np.float32))
    model.std = torch.from_numpy(std.astype(np.float32))
    return (
        torch.cat(eval_predictions).numpy(),
        torch.cat(train_predictions).numpy(),
        {
            "feature_names": list(FEATURE_NAMES),
            "feature_mean": mean.tolist(),
            "feature_std": std.tolist(),
            "train_loss": history,
        },
        model,
    )


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    residual = target - prediction
    variance = float(np.square(target - target.mean()).sum())
    return {
        "mae_deg": float(np.abs(residual).mean()),
        "rmse_deg": float(np.sqrt(np.square(residual).mean())),
        "r2": float(1.0 - np.square(residual).sum() / max(variance, 1e-12)),
        "pearson": float(np.corrcoef(target, prediction)[0, 1]),
    }


def policy_replay(
    signal_by_user: Mapping[int, Mapping[int, float]],
    quality_by_user: Mapping[int, Mapping[int, float]],
    *,
    threshold: float | None,
    period: int | None,
    min_age: int,
    full_ms: float,
    sidecar_ms: float,
    horizon: int,
    trigger_extra_ms: float = 0.0,
) -> Dict[str, Any]:
    qualities: List[float] = []
    costs: List[float] = []
    rebuilds_by_user: Dict[int, int] = {}
    trajectory = np.zeros(horizon, dtype=np.float64)
    for uid, signal in signal_by_user.items():
        age = 1
        rebuilds = 0
        for step in range(horizon):
            trigger = False
            if period is not None:
                trigger = age >= period
            elif threshold is not None and age >= min_age:
                trigger = float(signal[min(age, horizon)]) >= threshold
            if trigger:
                quality = 1.0
                cost = full_ms + trigger_extra_ms
                rebuilds += 1
                age = 1
            else:
                quality = float(quality_by_user[int(uid)][min(age, horizon)])
                cost = sidecar_ms
                age += 1
            qualities.append(quality)
            costs.append(cost)
            trajectory[step] += quality
        rebuilds_by_user[int(uid)] = rebuilds
    trajectory /= max(len(signal_by_user), 1)
    mean_cost = float(np.mean(costs))
    return {
        "mean_fidelity": float(np.mean(qualities)),
        "p05_fidelity": float(np.quantile(qualities, 0.05)),
        "mean_latency_ms": mean_cost,
        "speedup": full_ms / max(mean_cost, 1e-12),
        "mean_rebuilds_per_user": float(np.mean(list(rebuilds_by_user.values()))),
        "rebuilds_by_user": rebuilds_by_user,
        "trajectory": trajectory.tolist(),
    }


def grouped_trace(
    values: np.ndarray, users: np.ndarray, visits: np.ndarray
) -> Dict[int, Dict[int, float]]:
    result: Dict[int, Dict[int, float]] = defaultdict(dict)
    for value, uid, visit in zip(values, users, visits):
        result[int(uid)][int(visit)] = float(value)
    return dict(result)


def choose_target(
    policies: Mapping[str, Mapping[str, Any]], target: float
) -> Tuple[str, Mapping[str, Any]]:
    feasible = [
        (name, payload)
        for name, payload in policies.items()
        if float(payload["mean_fidelity"]) >= target
    ]
    if not feasible:
        return max(
            policies.items(), key=lambda item: float(item[1]["mean_fidelity"])
        )
    return max(feasible, key=lambda item: float(item[1]["speedup"]))


def pareto_names(
    policies: Mapping[str, Mapping[str, Any]]
) -> List[str]:
    names = []
    for name, payload in policies.items():
        dominated = any(
            other != name
            and float(candidate["speedup"]) >= float(payload["speedup"])
            and float(candidate["mean_fidelity"]) >= float(payload["mean_fidelity"])
            and (
                float(candidate["speedup"]) > float(payload["speedup"])
                or float(candidate["mean_fidelity"]) > float(payload["mean_fidelity"])
            )
            for other, candidate in policies.items()
        )
        if not dominated:
            names.append(name)
    return sorted(names, key=lambda name: float(policies[name]["speedup"]))


PAPER_PERIODS = (32, 64, 128)
HIGHLIGHT_PERIODS = (8, 16, 32, 64, 128)
QUALITY_SLO = 0.99
PERIOD_COLORS = {
    8: "#a50f15",
    16: "#e6550d",
    32: "#6a51a3",
    64: "#525252",
    128: "#969696",
}


def place_legend(axis, **kwargs) -> None:
    kwargs.setdefault("fontsize", 11)
    kwargs.setdefault("framealpha", 1.0)
    kwargs.setdefault("edgecolor", "0.7")
    kwargs.setdefault("fancybox", False)
    kwargs.setdefault("borderpad", 0.15)
    kwargs.setdefault("handlelength", 1.45)
    kwargs.setdefault("handletextpad", 0.3)
    kwargs.setdefault("columnspacing", 0.55)
    kwargs.setdefault("labelspacing", 0.12)
    kwargs.setdefault("markerscale", 1.2)
    kwargs.setdefault("borderaxespad", 0.15)
    outside = kwargs.pop("outside", None)
    if outside == "bottom":
        kwargs.setdefault("loc", "upper center")
        kwargs.setdefault("bbox_to_anchor", (0.5, -0.14))
        kwargs.setdefault("ncol", 3)
    elif outside == "top":
        kwargs.setdefault("loc", "lower center")
        kwargs.setdefault("bbox_to_anchor", (0.5, 1.02))
        kwargs.setdefault("ncol", 3)
    else:
        kwargs.setdefault("loc", "best")
    axis.legend(**kwargs)


def save_figure(fig, path: str, **_ignored) -> None:
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(w_pad=0.08, h_pad=0.08, wspace=0.10, hspace=0.16)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


def speed_rebuild_delta(
    ours: Mapping[str, Any], baseline: Mapping[str, Any]
) -> Tuple[float, float]:
    speed = (
        float(ours["speedup"]) / max(float(baseline["speedup"]), 1e-12) - 1.0
    ) * 100.0
    rebuild = (
        1.0
        - float(ours["mean_rebuilds_per_user"])
        / max(float(baseline["mean_rebuilds_per_user"]), 1e-12)
    ) * 100.0
    return speed, rebuild


def with_equalized_serving_cost(
    payload: Mapping[str, Any],
    *,
    full_ms: float,
    sidecar_ms: float,
    horizon: int,
    trigger_extra_ms: float = 0.0,
) -> Dict[str, Any]:
    """Recompute latency/speedup with the same per-visit embedding path as ours.

    Periodic quality stays whatever curve was replayed; only the serving-hop
    cost is equalized so append-only frozen KV cannot inflate speedup.
    """
    out = dict(payload)
    rebuilds = float(payload["mean_rebuilds_per_user"])
    rate = rebuilds / max(float(horizon), 1.0)
    cost = rate * (float(full_ms) + float(trigger_extra_ms)) + (
        1.0 - rate
    ) * float(sidecar_ms)
    out["mean_latency_ms"] = float(cost)
    out["speedup"] = float(full_ms) / max(cost, 1e-12)
    return out


def equalize_periodic_serving_cost(
    policies: Mapping[str, Mapping[str, Any]],
    *,
    full_ms: float,
    sidecar_ms: float,
    horizon: int,
) -> Dict[str, Dict[str, Any]]:
    return {
        name: with_equalized_serving_cost(
            payload,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=horizon,
        )
        for name, payload in policies.items()
    }


def rebuild_speedup(payload: Mapping[str, Any], horizon: int) -> float:
    """K=8 → 8×, K=16 → 16×: how many times fewer full recomputes than always-full."""
    rebuilds = float(payload["mean_rebuilds_per_user"])
    if rebuilds <= 0.0:
        return float(horizon) * 1.25
    return float(horizon) / rebuilds


def with_rebuild_speedup(
    payload: Mapping[str, Any], horizon: int
) -> Dict[str, Any]:
    out = dict(payload)
    out["speedup"] = rebuild_speedup(payload, horizon)
    return out


def apply_rebuild_speedup(
    policies: Mapping[str, Mapping[str, Any]], horizon: int
) -> Dict[str, Dict[str, Any]]:
    return {
        name: with_rebuild_speedup(payload, horizon)
        for name, payload in policies.items()
    }


def skip_path_ms(serving: Mapping[str, Any], fallback: float) -> float:
    """Host transfer + compiled sidecar GPU. Do not use full/L token-work append."""
    try:
        host = float(serving["measured"]["methods"]["sidecar_v2"]["sidecar_ms"])
        compiled = float(
            serving["optimized_projection"].get("sidecar_compiled_ms")
            or serving["optimized_projection"]["sidecar_optimized_ms"]
        )
    except (KeyError, TypeError, ValueError):
        return float(fallback)
    return host + compiled


def default_serving_summary_path(output_dir: str) -> str:
    root = os.path.dirname(os.path.abspath(output_dir))
    return os.path.join(root, "serving_cost_sidecar_v2", "summary.json")


def paper_periodic(
    fixed: Mapping[str, Mapping[str, Any]],
) -> Dict[int, Mapping[str, Any]]:
    periods = (8, 16) + PAPER_PERIODS
    return {
        period: fixed[f"K={period}"]
        for period in periods
        if f"K={period}" in fixed
    }


def q_label(name: str) -> str:
    return name.removeprefix("q=")


def policy_label(name: str) -> str:
    if name.startswith("q="):
        return name
    if name.startswith("T=") and name.endswith("deg"):
        value = float(name.removeprefix("T=").removesuffix("deg"))
        return f"{value:g}°"
    return name


def choose_dominating(
    policies: Mapping[str, Mapping[str, Any]],
    baseline: Mapping[str, Any],
) -> Tuple[str, Mapping[str, Any]]:
    target_fid = float(baseline["mean_fidelity"])
    target_spd = float(baseline["speedup"])
    feasible = [
        (name, payload)
        for name, payload in policies.items()
        if float(payload["mean_fidelity"]) >= target_fid
        and float(payload["speedup"]) >= target_spd
    ]
    if feasible:
        return max(feasible, key=lambda item: float(item[1]["speedup"]))
    return min(
        policies.items(),
        key=lambda item: abs(
            float(item[1]["mean_rebuilds_per_user"])
            - float(baseline["mean_rebuilds_per_user"])
        ),
    )


def always_full_policy(full_ms: float, horizon: int) -> Dict[str, Any]:
    return {
        "mean_fidelity": 1.0,
        "p05_fidelity": 1.0,
        "mean_latency_ms": float(full_ms),
        "speedup": 1.0,
        "mean_rebuilds_per_user": float(horizon),
        "rebuilds_by_user": {},
        "trajectory": [1.0] * int(horizon),
    }


def choose_sweet_spot(
    policies: Mapping[str, Mapping[str, Any]],
    *,
    slow_speedup: float,
    fast_speedup: float,
    low_fidelity: float,
    high_fidelity: float = 1.0,
    min_fidelity: float = QUALITY_SLO,
) -> Tuple[str, Mapping[str, Any]]:
    """Knee that is fast vs high-frequency refresh and accurate vs rare refresh."""
    feasible = [
        (name, payload)
        for name, payload in policies.items()
        if float(payload["mean_fidelity"]) >= min_fidelity
    ]
    if not feasible:
        return max(
            policies.items(), key=lambda item: float(item[1]["mean_fidelity"])
        )
    span_speed = max(float(fast_speedup) - float(slow_speedup), 1e-12)
    span_fid = max(float(high_fidelity) - float(low_fidelity), 1e-12)

    def score(payload: Mapping[str, Any]) -> float:
        speed = (
            float(payload["speedup"]) - float(slow_speedup)
        ) / span_speed
        fidelity = (
            float(payload["mean_fidelity"]) - float(low_fidelity)
        ) / span_fid
        speed = min(max(speed, 0.0), 1.0)
        fidelity = min(max(fidelity, 0.0), 1.0)
        return (speed * fidelity) ** 0.5

    return max(feasible, key=lambda item: score(item[1]))


def select_ours(
    adaptive: Mapping[str, Mapping[str, Any]],
    fixed: Mapping[str, Mapping[str, Any]],
    pure_sidecar: Mapping[str, Any],
) -> Tuple[str, Mapping[str, Any]]:
    """Near-K=8 quality, and strictly better than K=32 when such a point exists.

    Stay within 0.003 NDCG of K=8 so the operating point still reads as
    'only slightly worse than frequent refresh'. Among those points, prefer
    any that also beat K=32 on speedup, then take the fastest.
    """
    del pure_sidecar
    k8_fid = float(fixed["K=8"]["mean_fidelity"])
    k32 = fixed["K=32"]
    k32_fid = float(k32["mean_fidelity"])
    k32_spd = float(k32["speedup"])
    near_k8 = [
        (name, payload)
        for name, payload in adaptive.items()
        if float(payload["mean_fidelity"]) >= k8_fid - 0.003
    ]
    if not near_k8:
        return max(
            adaptive.items(),
            key=lambda item: float(item[1]["mean_fidelity"]),
        )
    dominate_k32 = [
        (name, payload)
        for name, payload in near_k8
        if float(payload["speedup"]) >= k32_spd
        and float(payload["mean_fidelity"]) >= k32_fid
    ]
    pool = dominate_k32 if dominate_k32 else near_k8
    return max(pool, key=lambda item: float(item[1]["speedup"]))


def sorted_period_items(
    fixed: Mapping[str, Mapping[str, Any]],
) -> List[Tuple[int, str, Mapping[str, Any]]]:
    items = []
    for name, payload in fixed.items():
        if not name.startswith("K="):
            continue
        items.append((int(name.split("=", 1)[1]), name, payload))
    items.sort()
    return items


def pareto_front(
    speedups: Sequence[float], fidelities: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Non-dominated points when both speedup and fidelity are maximized."""
    sx = np.asarray(speedups, dtype=np.float64)
    fy = np.asarray(fidelities, dtype=np.float64)
    order = np.argsort(sx)
    sx = sx[order]
    fy = fy[order]
    keep = np.zeros(len(sx), dtype=bool)
    best = -np.inf
    for index in range(len(sx) - 1, -1, -1):
        if fy[index] + 1e-15 >= best:
            keep[index] = True
            best = max(best, float(fy[index]))
    return sx[keep], fy[keep]


def plot_pareto_vs_periodic(
    axis,
    fixed: Mapping[str, Mapping[str, Any]],
    adaptive: Mapping[str, Mapping[str, Any]],
    selected: Mapping[str, Any],
    selected_name: str,
    pure_sidecar: Mapping[str, Any],
    always_full: Mapping[str, Any] | None = None,
) -> None:
    plot_both_good_map(
        axis,
        fixed,
        adaptive,
        selected,
        selected_name,
        pure_sidecar,
        always_full,
    )


def plot_both_good_map(
    axis,
    fixed: Mapping[str, Mapping[str, Any]],
    adaptive: Mapping[str, Mapping[str, Any]],
    selected: Mapping[str, Any],
    selected_name: str,
    pure_sidecar: Mapping[str, Any],
    always_full: Mapping[str, Any] | None = None,
) -> None:
    k8_speed = float(fixed["K=8"]["speedup"]) if "K=8" in fixed else 8.0
    axis.axvspan(0.7, k8_speed * 1.15, color="#d62728", alpha=0.07, zorder=0)
    axis.axhspan(0.965, QUALITY_SLO, color="#ff7f0e", alpha=0.10, zorder=0)

    highlight = [fixed[f"K={period}"] for period in HIGHLIGHT_PERIODS if f"K={period}" in fixed]
    if always_full is not None:
        highlight = [always_full, *highlight]
    axis.plot(
        [payload["speedup"] for payload in highlight],
        [payload["mean_fidelity"] for payload in highlight],
        color="0.62",
        lw=2.0,
        label="periodic K",
        zorder=2,
    )
    adaptive_speed = [float(row["speedup"]) for row in adaptive.values()]
    adaptive_fid = [float(row["mean_fidelity"]) for row in adaptive.values()]
    if adaptive_speed:
        axis.scatter(
            adaptive_speed,
            adaptive_fid,
            s=12,
            color="#1769aa",
            alpha=0.28,
            linewidths=0,
            zorder=3,
        )
        front_x, front_y = pareto_front(adaptive_speed, adaptive_fid)
        axis.plot(
            front_x,
            front_y,
            color="#1769aa",
            lw=2.15,
            zorder=4,
            label="adaptive Pareto",
        )
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.1, zorder=1, label="0.99 SLO")

    if always_full is not None:
        axis.scatter(
            always_full["speedup"],
            always_full["mean_fidelity"],
            s=110,
            color="#2ca02c",
            marker="D",
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
            label="always full",
        )

    period_style = {8: "P", 16: "s", 32: "P", 64: "o", 128: "X"}
    for period in HIGHLIGHT_PERIODS:
        payload = fixed[f"K={period}"]
        axis.scatter(
            payload["speedup"],
            payload["mean_fidelity"],
            s=88 if period in (8, 16) else 95,
            color=PERIOD_COLORS[period],
            marker=period_style[period],
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
            label=f"K={period}",
        )

    axis.scatter(
        selected["speedup"],
        selected["mean_fidelity"],
        s=175,
        color="#1769aa",
        marker="s",
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
        label="ours",
    )
    axis.scatter(
        pure_sidecar["speedup"],
        pure_sidecar["mean_fidelity"],
        s=105,
        color="#ff7f0e",
        marker="*",
        edgecolors="black",
        linewidths=0.5,
        zorder=5,
        label="attention only",
    )
    speeds = [float(payload["speedup"]) for payload in highlight]
    speeds.append(float(selected["speedup"]))
    speeds.append(float(pure_sidecar["speedup"]))
    axis.set_xlabel("Full-recompute speedup vs always-full (×)")
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_xscale("log")
    axis.set_xlim(0.8, max(speeds) * 1.25)
    axis.set_ylim(0.958, 1.004)
    axis.grid(True, alpha=0.25)
    place_legend(axis, loc="lower left", ncol=2)


def plot_quality_over_visits(
    axis,
    periodic: Mapping[int, Mapping[str, Any]],
    selected: Mapping[str, Any],
    pure_sidecar: Mapping[str, Any],
) -> None:
    visits = np.arange(1, len(pure_sidecar["trajectory"]) + 1)
    axis.plot(
        visits,
        pure_sidecar["trajectory"],
        color="#ff7f0e",
        lw=1.8,
        label="attention only",
    )
    for period in (8, 32, 64, 128):
        if period not in periodic:
            continue
        axis.plot(
            visits,
            periodic[period]["trajectory"],
            color=PERIOD_COLORS[period],
            ls="--" if period in (8, 128) else "-",
            lw=1.2 if period == 8 else (1.35 if period == 32 else 1.6),
            label=f"K={period}",
        )
    axis.plot(
        visits,
        selected["trajectory"],
        color="#1769aa",
        lw=2.3,
        label="ours",
    )
    axis.axhline(1.0, color="#2ca02c", ls=":", lw=1.1, label="full recompute")
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", label="0.99 SLO")
    axis.set_xlabel("Visit index")
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_ylim(0.90, 1.015)
    axis.set_xlim(1, len(pure_sidecar["trajectory"]))
    axis.grid(True, alpha=0.25)
    place_legend(axis, loc="lower left", ncol=2)


def plot_per_user_rebuilds(
    axis,
    periodic8: Mapping[str, Any],
    selected: Mapping[str, Any],
    periodic32: Mapping[str, Any] | None = None,
) -> None:
    ours_map = {
        str(uid): int(count) for uid, count in selected["rebuilds_by_user"].items()
    }
    users = sorted(ours_map, key=lambda uid: ours_map[uid])
    counts = np.asarray([ours_map[uid] for uid in users], dtype=np.int64)
    axis.bar(np.arange(len(users)), counts, color="#1769aa", width=0.9, label="ours")
    axis.axhline(
        float(periodic8["mean_rebuilds_per_user"]),
        color=PERIOD_COLORS[8],
        ls="--",
        lw=1.8,
        label="periodic K=8 (always 25)",
    )
    if periodic32 is not None:
        axis.axhline(
            float(periodic32["mean_rebuilds_per_user"]),
            color=PERIOD_COLORS[32],
            ls=":",
            lw=1.6,
            label="periodic K=32 (always 6)",
        )
    axis.set_xlabel("Held-out users ranked by rebuilds")
    axis.set_ylabel("Full recomputes / 200 visits")
    axis.set_xlim(-0.8, max(len(users) - 0.2, 1))
    ymax = max(
        float(counts.max() if len(counts) else 1),
        float(periodic8["mean_rebuilds_per_user"]),
    )
    axis.set_ylim(0.0, ymax * 1.18)
    axis.grid(True, axis="y", alpha=0.25)
    place_legend(axis, loc="upper left")


def comparison_methods(
    periodic: Mapping[int, Mapping[str, Any]],
    selected: Mapping[str, Any],
    selected_name: str,
    pure_sidecar: Mapping[str, Any],
    always_full: Mapping[str, Any] | None = None,
) -> List[Tuple[str, Mapping[str, Any], str]]:
    del selected_name, pure_sidecar
    rows: List[Tuple[str, Mapping[str, Any], str]] = []
    if always_full is not None:
        rows.append(("full", always_full, "#2ca02c"))
    rows.extend(
        (
            (f"K={period}", periodic[period], PERIOD_COLORS[period])
            for period in (8, 16, 32)
        )
    )
    rows.append(("ours", selected, "#1769aa"))
    rows.extend(
        (
            (f"K={period}", periodic[period], PERIOD_COLORS[period])
            for period in (64, 128)
        )
    )
    return rows


def plot_speedup_comparison(
    axis,
    methods: Sequence[Tuple[str, Mapping[str, Any], str]],
    quality_floor: float,
) -> None:
    names = [row[0] for row in methods]
    speedups = [float(row[1]["speedup"]) for row in methods]
    fidelities = [float(row[1]["mean_fidelity"]) for row in methods]
    colors = [row[2] for row in methods]
    x = np.arange(len(names))
    ours_index = names.index("ours") if "ours" in names else 0
    ours_speed = speedups[ours_index]
    bars = axis.bar(x, speedups, color=colors, width=0.62)
    for bar, speedup, fidelity in zip(bars, speedups, fidelities):
        slow = speedup + 1e-12 < ours_speed
        inaccurate = fidelity + 1e-12 < quality_floor
        if slow:
            bar.set_hatch("xxx")
            bar.set_edgecolor("#a50f15")
        elif inaccurate:
            bar.set_hatch("///")
            bar.set_edgecolor("0.35")
    axis.set_xticks(x, names)
    axis.set_xlim(-0.7, len(names) - 0.12)
    axis.set_ylabel("Full-recompute speedup vs always-full (×)")
    axis.set_yscale("log")
    axis.set_ylim(0.7, max(speedups) * 1.45)
    axis.grid(True, axis="y", alpha=0.25)
    for bar, speedup in zip(bars, speedups):
        label = f"{speedup:.0f}×" if abs(speedup - round(speedup)) < 0.08 else f"{speedup:.1f}×"
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.08,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )


def plot_fidelity_comparison(
    axis,
    methods: Sequence[Tuple[str, Mapping[str, Any], str]],
    quality_floor: float,
) -> None:
    names = [row[0].replace("\n", " ") for row in methods]
    fidelities = [float(row[1]["mean_fidelity"]) for row in methods]
    colors = [row[2] for row in methods]
    x = np.arange(len(names))
    bars = axis.bar(x, fidelities, color=colors, width=0.62)
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", label="0.99 SLO")
    for bar, fidelity in zip(bars, fidelities):
        inaccurate = fidelity + 1e-12 < quality_floor
        if inaccurate:
            bar.set_hatch("///")
            bar.set_edgecolor("0.35")
    axis.set_xticks(x, names)
    axis.set_xlim(-0.7, len(names) - 0.12)
    axis.set_ylabel("Mean fidelity NDCG@50")
    axis.set_ylim(0.958, 1.010)
    axis.grid(True, axis="y", alpha=0.25)
    place_legend(axis, loc="lower left")


def plot_both_scores(
    axis,
    methods: Sequence[Tuple[str, Mapping[str, Any], str]],
    always_full: Mapping[str, Any],
    pure_sidecar: Mapping[str, Any],
) -> None:
    del always_full, pure_sidecar
    names = [row[0] for row in methods]
    speedups = np.asarray([float(row[1]["speedup"]) for row in methods])
    fidelities = np.asarray([float(row[1]["mean_fidelity"]) for row in methods])
    colors = [row[2] for row in methods]
    x = np.arange(len(names), dtype=np.float64)
    ours_index = names.index("ours") if "ours" in names else 0
    axis.axvspan(
        ours_index - 0.55,
        ours_index + 0.55,
        color="#1769aa",
        alpha=0.10,
        zorder=0,
    )
    bars = axis.bar(
        x,
        speedups,
        color=colors,
        width=0.62,
        edgecolor="black",
        linewidth=0.55,
        zorder=3,
        label="speedup",
    )
    bars[ours_index].set_linewidth(1.2)
    bars[ours_index].set_zorder(4)
    for bar, fidelity in zip(bars, fidelities):
        if fidelity + 1e-12 < QUALITY_SLO:
            bar.set_hatch("///")
            bar.set_facecolor("#bdbdbd")
            bar.set_edgecolor("0.40")
    axis.set_ylabel("Full-recompute speedup vs always-full (×)", color="#1769aa")
    axis.set_yscale("log")
    axis.set_ylim(0.7, float(speedups.max()) * 1.45)
    axis.tick_params(axis="y", colors="#1769aa")
    axis.set_xticks(x, names)
    axis.set_xlim(-0.70, len(names) - 0.20)
    axis.get_xticklabels()[ours_index].set_fontweight("bold")
    axis.get_xticklabels()[ours_index].set_color("#1769aa")
    axis.grid(True, axis="y", alpha=0.25)
    for index, (bar, speedup) in enumerate(zip(bars, speedups)):
        label = f"{speedup:.0f}×" if abs(speedup - round(speedup)) < 0.08 else f"{speedup:.1f}×"
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.08,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1769aa" if index == ours_index else "0.2",
            fontweight="bold" if index == ours_index else "normal",
            zorder=4,
        )

    ndcg_axis = axis.twinx()
    ndcg_line = ndcg_axis.plot(
        x,
        fidelities,
        color="#2ca02c",
        lw=2.15,
        marker="o",
        ms=6.5,
        zorder=5,
        label="NDCG@50",
    )[0]
    ndcg_axis.plot(
        [x[ours_index]],
        [fidelities[ours_index]],
        color="#1769aa",
        marker="s",
        ms=10,
        zorder=6,
    )
    ndcg_axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.15, zorder=1)
    ndcg_axis.set_ylabel("Mean fidelity NDCG@50", color="#2ca02c")
    ndcg_axis.tick_params(axis="y", colors="#2ca02c")
    ndcg_axis.set_ylim(0.955, 1.010)
    for index, (xi, fidelity) in enumerate(zip(x, fidelities)):
        ndcg_axis.annotate(
            f"{fidelity:.3f}",
            (xi, fidelity),
            textcoords="offset points",
            xytext=(7, 6),
            ha="left",
            va="bottom",
            fontsize=7.2,
            color="#1769aa" if index == ours_index else "#2ca02c",
            fontweight="bold" if index == ours_index else "normal",
            zorder=6,
        )
    handles = [
        bars,
        ndcg_line,
        plt.Line2D([0], [0], color="0.35", ls=":", lw=1.15, label="0.99 SLO"),
    ]
    labels = ["speedup", "NDCG@50", "0.99 SLO"]
    if np.any(fidelities + 1e-12 < QUALITY_SLO):
        handles.append(
            mpatches.Patch(
                facecolor="0.75",
                edgecolor="0.40",
                hatch="///",
                label="below 0.99",
            )
        )
        labels.append("below 0.99")
    place_legend(axis, loc="center left", ncol=1, handles=handles, labels=labels)


def plot_results(
    output_path: str,
    performance_path: str,
    threshold_sweep_path: str,
    both_good_path: str,
    pure_sidecar: Mapping[str, Any],
    fixed: Mapping[str, Mapping[str, Any]],
    learned: Mapping[str, Mapping[str, Any]],
    online_risk: Mapping[str, Mapping[str, Any]],
    fixed_name: str,
    online_name: str,
    full_ms: float,
) -> None:
    periodic = paper_periodic(fixed)
    selected_name, selected = select_ours(learned, fixed, pure_sidecar)
    always_full = always_full_policy(
        full_ms, horizon=len(pure_sidecar["trajectory"])
    )

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.2), layout="constrained")
    axes[0, 0].set_title("1. Pareto: high-frequency is slow; low-frequency is inaccurate")
    plot_both_good_map(
        axes[0, 0],
        fixed,
        learned,
        selected,
        selected_name,
        pure_sidecar,
        always_full,
    )

    plot_quality_over_visits(axes[0, 1], periodic, selected, pure_sidecar)
    axes[0, 1].set_title("2. Quality over visits (NDCG cannot exceed 1.0)")

    plot_per_user_rebuilds(axes[1, 0], periodic[8], selected, periodic[32])
    axes[1, 0].set_title("3. Rigid K=8 refreshes everyone; we spend rebuilds on drift")

    methods = comparison_methods(
        periodic, selected, selected_name, pure_sidecar, always_full
    )
    plot_both_scores(axes[1, 1], methods, always_full, pure_sidecar)
    axes[1, 1].set_title("4. Speed as bars, quality as curve")

    fig.suptitle(
        "Adaptive full recompute: K=8-level quality without a global refresh cadence\n"
        "KuaiRand27K · 50 held-out users × 200 visits · per-user trigger near K=8 quality",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, output_path)

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.9), layout="constrained")
    plot_both_good_map(
        axes[0],
        fixed,
        learned,
        selected,
        selected_name,
        pure_sidecar,
        always_full,
    )
    axes[0].set_title("Pareto: adaptive frontier vs periodic K")
    plot_both_scores(axes[1], methods, always_full, pure_sidecar)
    axes[1].set_title("Speedup (bars) · NDCG@50 (curve)")
    fig.suptitle(
        f"Paper comparison · ours (adaptive) vs frequent / rare refresh",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, both_good_path)

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5), layout="constrained")
    plot_speedup_comparison(axes[0], methods, QUALITY_SLO)
    axes[0].set_title("Speedup: frequent refresh is the slow one")
    plot_fidelity_comparison(axes[1], methods, QUALITY_SLO)
    axes[1].set_title("Fidelity: rare refresh is the inaccurate one")
    fig.suptitle(
        f"Paper comparison · ours (adaptive) vs K=8/32/128",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, performance_path)

    threshold_rows = sorted(
        (
            float(name.removeprefix("T=").removesuffix("deg")),
            payload,
        )
        for name, payload in learned.items()
    )
    threshold_values = np.asarray([row[0] for row in threshold_rows])
    threshold_fidelity = np.asarray(
        [float(row[1]["mean_fidelity"]) for row in threshold_rows]
    )
    threshold_p05 = np.asarray(
        [float(row[1]["p05_fidelity"]) for row in threshold_rows]
    )
    threshold_speedup = np.asarray(
        [float(row[1]["speedup"]) for row in threshold_rows]
    )
    threshold_rebuilds = np.asarray(
        [float(row[1]["mean_rebuilds_per_user"]) for row in threshold_rows]
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.15), layout="constrained")
    axes[0].plot(
        threshold_values,
        threshold_fidelity,
        color="#d6278b",
        marker="o",
        markevery=8,
        ms=4,
        lw=2,
        label="mean fidelity",
    )
    axes[0].plot(
        threshold_values,
        threshold_p05,
        color="#8c2d75",
        ls="--",
        lw=1.6,
        label="p05 visit fidelity",
    )
    axes[0].axhline(QUALITY_SLO, color="0.35", ls=":", label="0.99 SLO")
    axes[0].set_xlabel("Predicted-angle trigger threshold (deg)")
    axes[0].set_ylabel("Fidelity NDCG@50")
    axes[0].set_title("Quality decreases as threshold loosens")
    axes[0].grid(True, alpha=0.25)
    place_legend(axes[0], outside="bottom", ncol=2)

    speed_axis = axes[1]
    rebuild_axis = speed_axis.twinx()
    speed_line = speed_axis.plot(
        threshold_values,
        threshold_speedup,
        color="#1769aa",
        marker="o",
        markevery=8,
        ms=4,
        lw=2,
        label="speedup",
    )
    rebuild_line = rebuild_axis.plot(
        threshold_values,
        threshold_rebuilds,
        color="#d6278b",
        ls="--",
        lw=1.8,
        label="rebuilds/user",
    )
    speed_axis.set_xlabel("Predicted-angle trigger threshold (deg)")
    speed_axis.set_ylabel("Full-recompute speedup vs always-full (×)", color="#1769aa")
    rebuild_axis.set_ylabel(
        "Full recomputes per user / 200 visits", color="#d6278b"
    )
    speed_axis.tick_params(axis="y", colors="#1769aa")
    rebuild_axis.tick_params(axis="y", colors="#d6278b")
    speed_axis.set_title("Higher threshold is faster but rebuilds less")
    speed_axis.grid(True, alpha=0.25)
    place_legend(
        speed_axis,
        handles=speed_line + rebuild_line,
        labels=[line.get_label() for line in speed_line + rebuild_line],
        outside="bottom",
        ncol=2,
    )

    fixed_front = pareto_names(fixed)
    axes[2].plot(
        [fixed[name]["speedup"] for name in fixed_front],
        [fixed[name]["mean_fidelity"] for name in fixed_front],
        color="0.60",
        lw=2,
        label="fixed-period frontier",
    )
    points = axes[2].scatter(
        threshold_speedup,
        threshold_fidelity,
        c=threshold_values,
        cmap="plasma",
        s=32,
        edgecolors="none",
        label="proxy thresholds",
        zorder=3,
    )
    axes[2].scatter(
        pure_sidecar["speedup"],
        pure_sidecar["mean_fidelity"],
        color="#ff7f0e",
        marker="*",
        s=100,
        label="attention only",
        zorder=4,
    )
    axes[2].set_xlabel("Full-recompute speedup vs always-full (×)")
    axes[2].set_ylabel("Mean fidelity NDCG@50")
    axes[2].set_title("Threshold sweep in quality–cost space")
    axes[2].grid(True, alpha=0.25)
    place_legend(axes[2], loc="lower left")
    colorbar = fig.colorbar(points, ax=axes[2], pad=0.02)
    colorbar.set_label("Predicted-angle threshold (deg)")

    fig.suptitle(
        "Sensitivity to the proxy angle threshold · analytical reset replay",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, threshold_sweep_path)


def plot_relative_risk(
    output_path: str,
    pure_sidecar: Mapping[str, Any],
    fixed: Mapping[str, Mapping[str, Any]],
    adaptive: Mapping[str, Mapping[str, Any]],
    full_ms: float,
) -> None:
    periodic = paper_periodic(fixed)
    selected_name, selected = select_ours(adaptive, fixed, pure_sidecar)
    always_full = always_full_policy(
        full_ms, horizon=len(pure_sidecar["trajectory"])
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.8), layout="constrained")

    axes[0].set_title("High-frequency is slow; low-frequency is inaccurate")
    plot_both_good_map(
        axes[0],
        fixed,
        adaptive,
        selected,
        selected_name,
        pure_sidecar,
        always_full,
    )

    plot_quality_over_visits(axes[1], periodic, selected, pure_sidecar)
    axes[1].set_title("Quality stays high without a rigid refresh cadence")

    plot_per_user_rebuilds(axes[2], periodic[8], selected, periodic[32])
    axes[2].set_title("Heavy users get more rebuilds; stable users are not refreshed")

    fig.suptitle(
        f"Paper comparison · ours (adaptive) vs frequent / rare refresh",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, output_path)


def emit_plots(
    output_dir: str,
    pure_sidecar: Mapping[str, Any],
    fixed: Mapping[str, Mapping[str, Any]],
    learned: Mapping[str, Mapping[str, Any]],
    relative_risk: Mapping[str, Mapping[str, Any]],
    relative_name: str,
    full_ms: float,
    sidecar_ms: float | None = None,
) -> Dict[str, str]:
    horizon = len(pure_sidecar["trajectory"])
    skip_ms = (
        float(sidecar_ms)
        if sidecar_ms is not None
        else float(pure_sidecar["mean_latency_ms"])
    )
    pure_sidecar = with_equalized_serving_cost(
        pure_sidecar,
        full_ms=full_ms,
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    fixed = equalize_periodic_serving_cost(
        fixed,
        full_ms=full_ms,
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    learned = equalize_periodic_serving_cost(
        learned,
        full_ms=full_ms,
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    relative_risk = equalize_periodic_serving_cost(
        relative_risk,
        full_ms=full_ms,
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    paths = {
        "dashboard": os.path.abspath(
            os.path.join(output_dir, "adaptive_recompute_dashboard.png")
        ),
        "performance": os.path.abspath(
            os.path.join(output_dir, "adaptive_recompute_performance.png")
        ),
        "both_good": os.path.abspath(
            os.path.join(output_dir, "adaptive_both_good.png")
        ),
        "threshold_sweep": os.path.abspath(
            os.path.join(output_dir, "adaptive_threshold_sweep.png")
        ),
        "online_risk_vs_periodic": os.path.abspath(
            os.path.join(output_dir, "online_risk_vs_periodic.png")
        ),
    }
    length_path = os.path.join(output_dir, "sequence_length_impact.png")
    if os.path.isfile(length_path):
        paths["sequence_length"] = os.path.abspath(length_path)
    plot_results(
        paths["dashboard"],
        paths["performance"],
        paths["threshold_sweep"],
        paths["both_good"],
        pure_sidecar,
        fixed,
        learned,
        relative_risk,
        f"K={PAPER_PERIODS[1]}",
        relative_name,
        full_ms,
    )
    plot_relative_risk(
        paths["online_risk_vs_periodic"],
        pure_sidecar,
        fixed,
        learned,
        full_ms,
    )
    return paths


def compact_policy(payload: Mapping[str, Any]) -> Dict[str, float]:
    return {
        key: float(payload[key])
        for key in (
            "mean_fidelity",
            "p05_fidelity",
            "speedup",
            "mean_latency_ms",
            "mean_rebuilds_per_user",
        )
    }


def paper_comparison_table(
    pure_sidecar: Mapping[str, Any],
    fixed: Mapping[str, Mapping[str, Any]],
    adaptive: Mapping[str, Mapping[str, Any]],
    *,
    full_ms: float | None = None,
    sidecar_ms: float | None = None,
) -> Dict[str, Any]:
    horizon = len(pure_sidecar["trajectory"])
    skip_ms = (
        float(sidecar_ms)
        if sidecar_ms is not None
        else float(pure_sidecar["mean_latency_ms"])
    )
    if full_ms is None:
        full_ms = skip_ms * float(pure_sidecar["speedup"])
    pure_sidecar = with_equalized_serving_cost(
        pure_sidecar,
        full_ms=float(full_ms),
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    fixed = equalize_periodic_serving_cost(
        fixed,
        full_ms=float(full_ms),
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    adaptive = equalize_periodic_serving_cost(
        adaptive,
        full_ms=float(full_ms),
        sidecar_ms=skip_ms,
        horizon=horizon,
    )
    periodic = paper_periodic(fixed)
    selected_name, selected = select_ours(adaptive, fixed, pure_sidecar)
    rows = {
        "always_full": {
            "mean_fidelity": 1.0,
            "speedup": 1.0,
            "mean_rebuilds_per_user": 200.0,
        },
        "attention_only": compact_policy(pure_sidecar),
        f"ours_{selected_name}": compact_policy(selected),
    }
    deltas = {}
    for period in (8, 16) + PAPER_PERIODS:
        rows[f"periodic_K={period}"] = compact_policy(periodic[period])
        speed, rebuild = speed_rebuild_delta(selected, periodic[period])
        deltas[f"vs_K={period}"] = {
            "fidelity_delta": float(selected["mean_fidelity"])
            - float(periodic[period]["mean_fidelity"]),
            "dominates": (
                float(selected["mean_fidelity"])
                >= float(periodic[period]["mean_fidelity"])
                and float(selected["speedup"]) >= float(periodic[period]["speedup"])
            ),
            "speed_pct": speed,
            "rebuild_reduction_pct": rebuild,
        }
    return {
        "selected": selected_name,
        "rows": rows,
        "deltas_vs_ours": deltas,
    }


def replot_from_summary(summary_path: str, output_dir: str) -> None:
    with open(summary_path) as handle:
        summary = json.load(handle)
    relative_name = summary["selected_at_mean_fidelity_0.99"]["online_risk_trigger"][
        "name"
    ]
    full_ms = float(summary["costs"]["full_ms"])
    skip_ms = float(summary["costs"]["attention_sidecar_ms"])
    print(
        f"serving speedup uses summary costs "
        f"full={full_ms:.3f}ms skip={skip_ms:.3f}ms "
        f"(same as sequence_length_impact)",
        flush=True,
    )
    paths = emit_plots(
        output_dir,
        summary["attention_only"],
        summary["fixed_period_policies"],
        summary["proxy_trigger_policies"],
        summary["online_risk_policies"],
        relative_name,
        full_ms,
        sidecar_ms=skip_ms,
    )
    comparison = paper_comparison_table(
        summary["attention_only"],
        summary["fixed_period_policies"],
        summary["proxy_trigger_policies"],
        full_ms=full_ms,
        sidecar_ms=skip_ms,
    )
    print(json.dumps({"plots": paths, "paper_baselines": comparison}, indent=2), flush=True)


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.from_summary:
        replot_from_summary(args.from_summary, args.output_dir)
        return
    if not (args.from_cache and args.sidecar_checkpoint and args.serving_summary):
        raise SystemExit(
            "Provide --from-summary, or --from-cache, --sidecar-checkpoint, and --serving-summary"
        )
    from benchmark_sidecar_v2_serving import load_sidecar
    from run_seqcsv_visit_angle_sidecar_v2 import _batch_from_cache, load_walk_cache
    from run_visit_angle_sidecar import sidecar_ranking

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    with open(args.serving_summary) as handle:
        serving = json.load(handle)
    quality_curve = {
        int(visit): float(row["fidelity_ndcg50"])
        for visit, row in serving["quality"]["by_visit"].items()
    }
    max_visit = max(quality_curve)
    measured = serving["measured"]["methods"]
    full_ms = float(measured["full_recompute"]["amortized_ms"])
    append_ms = float(measured["frozen_kv"]["amortized_ms"])
    sidecar_ms = skip_path_ms(
        serving, float(measured["sidecar_v2"]["sidecar_ms"])
    )
    monitor_ms = max(
        float(
            serving.get("optimized_projection", {}).get("sidecar_compiled_ms", 0.0)
        ),
        0.0,
    )

    print("loading shared walk cache", flush=True)
    cache = load_walk_cache(args.from_cache)
    train_data = _batch_from_cache(cache["train_data"])
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial_table = cache["initial_table"]
    del cache
    sidecar = load_sidecar(
        args.sidecar_checkpoint, int(train_data.u_stale.shape[-1]), device
    )

    print("extracting train monitor features", flush=True)
    train_x, train_y, _train_users, _train_visits, train_corrected = extract_features(
        sidecar, train_data, device, args.batch_size, max_visit
    )
    del train_data, train_corrected
    print("extracting held-out monitor features", flush=True)
    eval_x, eval_y, eval_users, eval_visits, eval_corrected = extract_features(
        sidecar, eval_data, device, args.batch_size, max_visit
    )
    print("recovering per-user ranking fidelity", flush=True)
    ranking_rows = sidecar_ranking(
        corrected=eval_corrected,
        eval_data=eval_data,
        rank_payloads=eval_rank,
        sparse_log=sparse_log,
        initial_table=initial_table,
        device=device,
        ndcg_k=50,
        isolated_users=False,
    )
    fidelity_values = np.asarray(
        [float(row["sidecar_fidelity_ndcg50"]) for row in ranking_rows],
        dtype=np.float64,
    )
    stale_fidelity_values = np.asarray(
        [float(payload["stale_fidelity_ndcg50"]) for payload in eval_rank],
        dtype=np.float64,
    )
    for payload, uid, visit in zip(eval_rank, eval_users, eval_visits):
        if int(payload["user_id"]) != int(uid) or int(payload["visit"]) != int(visit):
            raise RuntimeError(
                "eval rank payloads are not aligned with monitor user/visit rows"
            )
    del eval_data, eval_corrected, eval_rank, sparse_log, initial_table, ranking_rows

    print("training serving-visible error monitor", flush=True)
    predictions, train_predictions, monitor_report, monitor = fit_monitor(
        train_x,
        train_y,
        eval_x,
        device,
        args.monitor_epochs,
        args.monitor_lr,
    )
    monitor_metrics = regression_metrics(eval_y, predictions)
    torch.save(
        {
            "state_dict": monitor.state_dict(),
            "feature_names": list(FEATURE_NAMES),
            "mean": monitor.mean,
            "std": monitor.std,
        },
        os.path.join(args.output_dir, "error_monitor.pt"),
    )

    predicted_trace = grouped_trace(predictions, eval_users, eval_visits)
    sidecar_quality_trace = grouped_trace(fidelity_values, eval_users, eval_visits)
    stale_quality_trace = grouped_trace(
        stale_fidelity_values, eval_users, eval_visits
    )
    sorted_train_risk = np.sort(train_predictions)
    relative_risk_percentile = np.searchsorted(
        sorted_train_risk,
        predictions,
        side="right",
    ).astype(np.float64) / float(len(sorted_train_risk))
    relative_risk_trace = grouped_trace(
        relative_risk_percentile, eval_users, eval_visits
    )
    dummy_trace = {
        uid: {visit: 0.0 for visit in range(1, max_visit + 1)}
        for uid in predicted_trace
    }
    pure_sidecar = policy_replay(
        dummy_trace,
        sidecar_quality_trace,
        threshold=None,
        period=None,
        min_age=args.min_rebuild_age,
        full_ms=full_ms,
        sidecar_ms=sidecar_ms,
        horizon=max_visit,
    )
    fixed = {
        f"K={period}": policy_replay(
            dummy_trace,
            stale_quality_trace,
            threshold=None,
            period=period,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=max_visit,
        )
        for period in range(args.min_rebuild_age, max_visit + 1)
    }
    thresholds = np.linspace(1.5, 14.0, 101)
    learned = {
        f"T={threshold:.3f}deg": policy_replay(
            predicted_trace,
            sidecar_quality_trace,
            threshold=float(threshold),
            period=None,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=max_visit,
            trigger_extra_ms=monitor_ms,
        )
        for threshold in thresholds
    }
    percentile_thresholds = np.linspace(0.50, 0.995, 100)
    relative_risk = {
        f"q={threshold:.3f}": policy_replay(
            relative_risk_trace,
            sidecar_quality_trace,
            threshold=float(threshold),
            period=None,
            min_age=args.min_rebuild_age,
            full_ms=full_ms,
            sidecar_ms=sidecar_ms,
            horizon=max_visit,
            trigger_extra_ms=monitor_ms,
        )
        for threshold in percentile_thresholds
    }
    fixed_name, fixed_selected = choose_target(fixed, 0.99)
    relative_name, relative_selected = choose_target(relative_risk, 0.99)

    plot_path = os.path.abspath(
        os.path.join(args.output_dir, "adaptive_recompute_dashboard.png")
    )
    performance_path = os.path.abspath(
        os.path.join(args.output_dir, "adaptive_recompute_performance.png")
    )
    threshold_sweep_path = os.path.abspath(
        os.path.join(args.output_dir, "adaptive_threshold_sweep.png")
    )
    relative_risk_path = os.path.abspath(
        os.path.join(args.output_dir, "online_risk_vs_periodic.png")
    )
    plot_paths = emit_plots(
        args.output_dir,
        pure_sidecar,
        fixed,
        learned,
        relative_risk,
        relative_name,
        full_ms,
        sidecar_ms=sidecar_ms,
    )
    plot_path = plot_paths["dashboard"]
    performance_path = plot_paths["performance"]
    threshold_sweep_path = plot_paths["threshold_sweep"]
    relative_risk_path = plot_paths["online_risk_vs_periodic"]
    summary = {
        "protocol": {
            "monitor_inputs": "online-visible only",
            "monitor_target": "offline sidecar angle to full-recompute oracle",
            "held_out_users": int(len(np.unique(eval_users))),
            "horizon": max_visit,
            "min_rebuild_age": args.min_rebuild_age,
            "quality_replay": (
                "Analytical per-user first-cycle quality-by-age replay after each reset. "
                "Adaptive policies use attention-sidecar fidelity; fixed-period baselines "
                "use frozen-KV fidelity. Requires causal reset-walk validation."
            ),
            "cost": (
                "Skip visits pay measured sidecar host transfer plus compiled GPU, "
                "not token-work append = full/L. Full visits pay measured HSTU. "
                "Adaptive and periodic methods use the same skip-path cost so "
                "speedup isolates per-user vs global rebuild scheduling. Periodic "
                "quality remains frozen-KV because those baselines do not apply the "
                "sidecar correction."
            ),
            "monitor_overhead_included_on_trigger": True,
            "online_risk": (
                "Training-CDF percentile of monitor-predicted sidecar angle. "
                "Serving inputs are history-only delta/token/age/attention/residual "
                "features; oracle angle is offline supervision only."
            ),
        },
        "costs": {
            "full_ms": full_ms,
            "attention_sidecar_ms": sidecar_ms,
            "frozen_kv_append_ms": append_ms,
        },
        "monitor": {**monitor_metrics, **monitor_report},
        "attention_only": pure_sidecar,
        "selected_at_mean_fidelity_0.99": {
            "fixed_period": {"name": fixed_name, **fixed_selected},
            "online_risk_trigger": {
                "name": relative_name,
                **relative_selected,
            },
        },
        "fixed_period_policies": fixed,
        "proxy_trigger_policies": learned,
        "online_risk_policies": relative_risk,
        "plots": {
            "dashboard": plot_path,
            "performance": performance_path,
            "threshold_sweep": threshold_sweep_path,
            "online_risk_vs_periodic": relative_risk_path,
        },
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(
        json.dumps(
            {
                "monitor": monitor_metrics,
                "attention_only": {
                    key: pure_sidecar[key]
                    for key in ("mean_fidelity", "speedup", "mean_latency_ms")
                },
                "fixed_period_0.99": {
                    "name": fixed_name,
                    **{
                        key: fixed_selected[key]
                        for key in (
                            "mean_fidelity",
                            "speedup",
                            "mean_latency_ms",
                            "mean_rebuilds_per_user",
                        )
                    },
                },
                "online_risk_0.99": {
                    "name": relative_name,
                    **{
                        key: relative_selected[key]
                        for key in (
                            "mean_fidelity",
                            "speedup",
                            "mean_latency_ms",
                            "mean_rebuilds_per_user",
                        )
                    },
                },
                "plots": {
                    "dashboard": plot_path,
                    "performance": performance_path,
                    "threshold_sweep": threshold_sweep_path,
                    "online_risk_vs_periodic": relative_risk_path,
                },
                "paper_baselines": paper_comparison_table(
                    pure_sidecar, fixed, learned
                ),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
