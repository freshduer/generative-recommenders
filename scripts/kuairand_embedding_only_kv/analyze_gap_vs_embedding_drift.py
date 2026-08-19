#!/usr/bin/env python3
"""User/token access interval is not the same thing as item-embedding drift.

Fixed K counts this user's visits. KV staleness comes from the item table being
updated by everyone else. A long gap can still have cold items (tiny delta);
a short gap can still have hot items (large delta). This script measures that
decoupling on the held-out walk cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
for path in (PACKAGE_DIR, STALE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sidecar import normalize

plt.rcParams.update(
    {
        "axes.titlepad": 4.0,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "0.85",
        "grid.linewidth": 0.6,
    }
)

HOUR_NORM = math.log1p(24.0 * 31.0)
MS_PER_HOUR = 3_600_000.0
VISIT_BOXES = (8, 16, 32, 64, 128, 200)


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
        "--output-dir",
        default="results/kuairand27k_embedding_only_kv/adaptive_recompute",
    )
    return result


def hours_from_age(age_hours: np.ndarray) -> np.ndarray:
    return np.expm1(np.clip(age_hours.astype(np.float64), 0.0, 4.0) * HOUR_NORM)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def summarize(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def quadrant_masks(
    gap: np.ndarray, drift: np.ndarray
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    gap_cut = float(np.median(gap))
    drift_cut = float(np.median(drift))
    masks = {
        "short_gap_low_drift": (gap <= gap_cut) & (drift <= drift_cut),
        "short_gap_high_drift": (gap <= gap_cut) & (drift > drift_cut),
        "long_gap_low_drift": (gap > gap_cut) & (drift <= drift_cut),
        "long_gap_high_drift": (gap > gap_cut) & (drift > drift_cut),
    }
    return masks, {"gap_median": gap_cut, "drift_median": drift_cut}


def load_eval(path: str) -> Dict[str, torch.Tensor]:
    print(f"loading walk cache {path}", flush=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    payload = cache["eval_data"]
    keep = {
        key: payload[key]
        for key in (
            "delta",
            "age_features",
            "lengths",
            "timestamps",
            "user_ids",
            "interaction_indices",
            "u_stale",
            "u_oracle",
            "tokens",
        )
        if key in payload and payload[key] is not None
    }
    del cache
    return keep


def per_sample_metrics(data: Mapping[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    delta = data["delta"].float()
    ages = data["age_features"].float()
    lengths = data["lengths"].long()
    tokens = data.get("tokens")
    n, width, _ = delta.shape
    positions = torch.arange(width).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    valid_f = valid.float()
    denom = lengths.float().clamp_min(1.0)
    delta_l2 = delta.norm(dim=-1)
    mean_delta = (delta_l2 * valid_f).sum(dim=1) / denom
    max_delta = delta_l2.masked_fill(~valid, 0.0).max(dim=1).values
    mean_hours = hours_from_age((ages[..., 1] * valid_f).sum(dim=1).numpy() / denom.numpy())
    token_hours_raw = hours_from_age(ages[..., 1].numpy())
    if tokens is not None:
        token_l2 = tokens.float().norm(dim=-1).clamp_min(1e-6)
        relative = (delta_l2 / token_l2) * valid_f
        mean_relative = relative.sum(dim=1) / denom
    else:
        mean_relative = torch.zeros_like(mean_delta)

    stale = normalize(data["u_stale"].float())
    oracle = normalize(data["u_oracle"].float())
    cosine = (stale * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    stale_angle = torch.rad2deg(torch.acos(cosine))

    users = data["user_ids"].numpy().astype(np.int64)
    visits = data["interaction_indices"].numpy().astype(np.int64)
    timestamps = data["timestamps"].numpy().astype(np.int64)
    order = np.lexsort((visits, users))
    gap_hours = np.full(n, np.nan, dtype=np.float64)
    prev_user = None
    prev_ts = None
    for index in order:
        user = int(users[index])
        ts = int(timestamps[index])
        if prev_user == user and prev_ts is not None:
            gap_hours[index] = max(ts - prev_ts, 0) / MS_PER_HOUR
        prev_user = user
        prev_ts = ts

    return {
        "users": users,
        "visits": visits,
        "timestamps": timestamps,
        "lengths": lengths.numpy().astype(np.int64),
        "mean_delta": mean_delta.numpy().astype(np.float64),
        "max_delta": max_delta.numpy().astype(np.float64),
        "mean_relative": mean_relative.numpy().astype(np.float64),
        "mean_token_hours": mean_hours.astype(np.float64),
        "stale_angle": stale_angle.numpy().astype(np.float64),
        "gap_hours": gap_hours,
        "valid": valid.numpy(),
        "delta_l2": delta_l2.numpy().astype(np.float32),
        "token_hours": token_hours_raw.astype(np.float32),
    }


def flatten_tokens(metrics: Mapping[str, np.ndarray], cap: int = 800_000) -> Dict[str, np.ndarray]:
    valid = metrics["valid"]
    hours = metrics["token_hours"][valid]
    delta = metrics["delta_l2"][valid]
    rng = np.random.default_rng(20260819)
    if hours.size > cap:
        pick = rng.choice(hours.size, size=cap, replace=False)
        hours = hours[pick]
        delta = delta[pick]
    return {
        "hours": hours.astype(np.float64),
        "delta": delta.astype(np.float64),
    }


def quadrant_table(
    gap: np.ndarray,
    drift: np.ndarray,
    angle: np.ndarray,
    masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    rows = {}
    for name, mask in masks.items():
        if not np.any(mask):
            continue
        rows[name] = {
            "fraction": float(mask.mean()),
            "n": int(mask.sum()),
            "mean_gap_hours": float(gap[mask].mean()),
            "mean_delta": float(drift[mask].mean()),
            "mean_stale_angle_deg": float(angle[mask].mean()),
            "p90_stale_angle_deg": float(np.percentile(angle[mask], 90)),
        }
    return rows


def json_dump(path: str, payload: Mapping[str, Any]) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def plot_dashboard(report: Mapping[str, Any], output_path: str) -> None:
    token = report["_token"]
    sample = report["_sample"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.2), layout="constrained")

    axis = axes[0, 0]
    hours = np.clip(token["hours"], 1e-3, None)
    hb = axis.hexbin(
        hours,
        token["delta"],
        gridsize=42,
        bins="log",
        xscale="log",
        cmap="Blues",
        mincnt=3,
        linewidths=0.0,
    )
    fig.colorbar(hb, ax=axis, label="log token count")
    hour_cut = report["token"]["cuts"]["gap_median"]
    drift_cut = report["token"]["cuts"]["drift_median"]
    axis.axvline(max(hour_cut, 1e-3), color="#d62728", ls="--", lw=1.1)
    axis.axhline(drift_cut, color="#d62728", ls="--", lw=1.1)
    axis.set_xlabel("Hours since this user last touched the item")
    axis.set_ylabel("Item embedding Δ L2 since KV write")
    axis.set_title("1. Token: long interval can still mean huge Δ")
    axis.grid(True, alpha=0.22, which="both")

    axis = axes[0, 1]
    ok = np.isfinite(sample["gap_hours"])
    hb = axis.hexbin(
        np.clip(sample["gap_hours"][ok], 1e-4, None),
        sample["mean_delta"][ok],
        gridsize=36,
        bins="log",
        xscale="log",
        cmap="Greens",
        mincnt=2,
        linewidths=0.0,
    )
    fig.colorbar(hb, ax=axis, label="log visit count")
    axis.axvline(
        max(report["user_visit"]["cuts"]["gap_median"], 1e-4),
        color="#d62728",
        ls="--",
        lw=1.1,
    )
    axis.axhline(report["user_visit"]["cuts"]["drift_median"], color="#d62728", ls="--", lw=1.1)
    axis.set_xlabel("This user's inter-visit gap (hours)")
    axis.set_ylabel("Mean history embedding Δ L2")
    axis.set_title("2. User clock ≠ catalog drift")
    axis.grid(True, alpha=0.22, which="both")

    axis = axes[1, 0]
    names = [
        "short gap\nlow Δ",
        "short gap\nhigh Δ",
        "long gap\nlow Δ",
        "long gap\nhigh Δ",
    ]
    keys = [
        "short_gap_low_drift",
        "short_gap_high_drift",
        "long_gap_low_drift",
        "long_gap_high_drift",
    ]
    angles = [report["user_visit"]["quadrants"][key]["mean_stale_angle_deg"] for key in keys]
    fracs = [report["user_visit"]["quadrants"][key]["fraction"] for key in keys]
    colors = ["#9ecae1", "#d62728", "#74c476", "#6a51a3"]
    bars = axis.bar(np.arange(4), angles, color=colors, edgecolor="black", linewidth=0.45)
    axis.set_xticks(np.arange(4), names)
    axis.set_ylabel("Frozen-KV angle to oracle (deg)")
    axis.set_title("3. High Δ hurts even when the user just came back")
    axis.grid(True, axis="y", alpha=0.25)
    for bar, angle, frac in zip(bars, angles, fracs):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.15,
            f"{angle:.1f}°\n{100 * frac:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.set_ylim(0.0, max(angles) * 1.28)

    axis = axes[1, 1]
    by_visit = report["_delta_at_visit"]
    labels = [str(v) for v in VISIT_BOXES]
    data = [by_visit[str(v)]["values"] for v in VISIT_BOXES]
    box = axis.boxplot(
        data,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#d62728", "lw": 1.6},
        whiskerprops={"color": "0.35"},
        capprops={"color": "0.35"},
        boxprops={"facecolor": "#c6dbef", "edgecolor": "0.2"},
    )
    del box
    axis.set_xlabel("This user's visit index (the K clock)")
    axis.set_ylabel("Mean history embedding Δ L2")
    axis.set_title("4. Same K, very different embedding change")
    axis.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Access interval vs own-item embedding drift  ·  KuaiRand held-out walk",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def plot_mismatch(report: Mapping[str, Any], output_path: str) -> None:
    sample = report["_sample"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), layout="constrained")

    axis = axes[0]
    ok = np.isfinite(sample["gap_hours"])
    sc = axis.scatter(
        np.clip(sample["gap_hours"][ok], 1e-4, None),
        sample["mean_delta"][ok],
        c=sample["stale_angle"][ok],
        s=8,
        cmap="magma",
        alpha=0.55,
        linewidths=0,
        vmin=0.0,
        vmax=float(np.percentile(sample["stale_angle"][ok], 95)),
    )
    fig.colorbar(sc, ax=axis, label="Frozen-KV angle (deg)")
    axis.set_xscale("log")
    axis.set_xlabel("User inter-visit gap (hours)")
    axis.set_ylabel("Mean history embedding Δ L2")
    axis.set_title("Quality tracks Δ more than gap")
    axis.grid(True, alpha=0.22, which="both")

    axis = axes[1]
    visits = sample["visits"]
    drift = sample["mean_delta"]
    angle = sample["stale_angle"]
    bins = np.array([1, 8, 16, 32, 64, 128, 201])
    xs = []
    low = []
    high = []
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (visits >= left) & (visits < right)
        if not np.any(mask):
            continue
        cut = np.median(drift[mask])
        xs.append(0.5 * (left + right - 1))
        low.append(float(angle[mask & (drift <= cut)].mean()))
        high.append(float(angle[mask & (drift > cut)].mean()))
    axis.plot(xs, low, color="#74c476", marker="o", lw=2.0, label="low-Δ half at this visit")
    axis.plot(xs, high, color="#d62728", marker="s", lw=2.0, label="high-Δ half at this visit")
    axis.set_xlabel("Visit index")
    axis.set_ylabel("Frozen-KV angle to oracle (deg)")
    axis.set_title("At the same visit, hot-item users are already worse")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Why a per-user visit K cannot stand in for embedding updates",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def build_report(metrics: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    token = flatten_tokens(metrics)
    token_masks, token_cuts = quadrant_masks(token["hours"], token["delta"])
    ok = np.isfinite(metrics["gap_hours"])
    gap = metrics["gap_hours"][ok]
    drift = metrics["mean_delta"][ok]
    angle = metrics["stale_angle"][ok]
    mean_hours = metrics["mean_token_hours"][ok]
    user_masks, user_cuts = quadrant_masks(gap, drift)
    hour_masks, hour_cuts = quadrant_masks(mean_hours, drift)

    delta_at_visit = {}
    for visit in VISIT_BOXES:
        mask = metrics["visits"] == visit
        values = metrics["mean_delta"][mask]
        delta_at_visit[str(visit)] = {
            **summarize(values),
            "stale_angle": summarize(metrics["stale_angle"][mask]),
            "p90_over_p10": float(
                np.percentile(values, 90) / max(np.percentile(values, 10), 1e-8)
            ),
            "values": values.tolist(),
        }

    mismatch = {
        "long_gap_high_drift_frac": float(user_masks["long_gap_high_drift"].mean()),
        "short_gap_high_drift_frac": float(user_masks["short_gap_high_drift"].mean()),
        "long_gap_low_drift_frac": float(user_masks["long_gap_low_drift"].mean()),
        "among_longest_gaps_high_drift": float(
            user_masks["long_gap_high_drift"].sum()
            / max(user_masks["long_gap_high_drift"].sum() + user_masks["long_gap_low_drift"].sum(), 1)
        ),
        "among_highest_drift_short_gap": float(
            user_masks["short_gap_high_drift"].sum()
            / max(
                user_masks["short_gap_high_drift"].sum() + user_masks["long_gap_high_drift"].sum(),
                1,
            )
        ),
    }

    visit_bins = np.array([1, 8, 16, 32, 64, 128, 201])
    visit_split: List[Dict[str, float]] = []
    for left, right in zip(visit_bins[:-1], visit_bins[1:]):
        mask = (metrics["visits"] >= left) & (metrics["visits"] < right)
        if not np.any(mask):
            continue
        cut = float(np.median(metrics["mean_delta"][mask]))
        low = mask & (metrics["mean_delta"] <= cut)
        high = mask & (metrics["mean_delta"] > cut)
        visit_split.append(
            {
                "visit_lo": int(left),
                "visit_hi": int(right - 1),
                "visit_mid": float(0.5 * (left + right - 1)),
                "delta_cut": cut,
                "low_delta_angle": float(metrics["stale_angle"][low].mean()),
                "high_delta_angle": float(metrics["stale_angle"][high].mean()),
                "n": int(mask.sum()),
            }
        )

    report = {
        "protocol": {
            "held_out_rows": int(metrics["visits"].size),
            "users": int(np.unique(metrics["users"]).size),
            "note": (
                "Gap is this user's wall-clock interval. Drift is L2 change of "
                "items already in the user's history since their KV was written. "
                "Other users can move those embeddings during the gap."
            ),
        },
        "correlations": {
            "user_gap_vs_mean_delta_spearman": spearman(gap, drift),
            "user_gap_vs_mean_delta_pearson": pearson(gap, drift),
            "user_gap_vs_stale_angle_spearman": spearman(gap, angle),
            "mean_delta_vs_stale_angle_spearman": spearman(drift, angle),
            "mean_token_hours_vs_mean_delta_spearman": spearman(mean_hours, drift),
            "mean_token_hours_vs_stale_angle_spearman": spearman(mean_hours, angle),
            "token_hours_vs_delta_spearman": spearman(token["hours"], token["delta"]),
            "token_hours_vs_delta_pearson": pearson(token["hours"], token["delta"]),
        },
        "user_visit": {
            "gap_hours": summarize(gap),
            "mean_delta": summarize(drift),
            "stale_angle": summarize(angle),
            "cuts": user_cuts,
            "quadrants": quadrant_table(gap, drift, angle, user_masks),
            "mismatch": mismatch,
        },
        "history_hours": {
            "mean_token_hours": summarize(mean_hours),
            "cuts": hour_cuts,
            "quadrants": quadrant_table(mean_hours, drift, angle, hour_masks),
        },
        "token": {
            "hours": summarize(token["hours"]),
            "delta": summarize(token["delta"]),
            "cuts": token_cuts,
            "quadrants": quadrant_table(
                token["hours"],
                token["delta"],
                token["delta"],
                token_masks,
            ),
        },
        "delta_at_fixed_visit": {
            key: {k: v for k, v in row.items() if k != "values"}
            for key, row in delta_at_visit.items()
        },
        "visit_bin_delta_split": visit_split,
        "_token": token,
        "_sample": {
            "gap_hours": metrics["gap_hours"],
            "mean_delta": metrics["mean_delta"],
            "stale_angle": metrics["stale_angle"],
            "visits": metrics["visits"],
        },
        "_delta_at_visit": delta_at_visit,
    }
    return report


def public_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in report.items() if not key.startswith("_")}


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    data = load_eval(args.from_cache)
    print(
        f"eval rows={len(data['user_ids'])} "
        f"delta={tuple(data['delta'].shape)}",
        flush=True,
    )
    metrics = per_sample_metrics(data)
    del data
    report = build_report(metrics)
    json_path = os.path.join(args.output_dir, "gap_vs_embedding_drift.json")
    json_dump(json_path, public_report(report))
    dash = os.path.join(args.output_dir, "gap_vs_embedding_drift.png")
    mismatch = os.path.join(args.output_dir, "gap_vs_embedding_drift_quality.png")
    plot_dashboard(report, dash)
    plot_mismatch(report, mismatch)
    corr = report["correlations"]
    quad = report["user_visit"]["quadrants"]
    print(json.dumps(corr, indent=2), flush=True)
    print("user-visit quadrants", json.dumps(quad, indent=2), flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {dash}", flush=True)
    print(f"wrote {mismatch}", flush=True)


if __name__ == "__main__":
    main()
