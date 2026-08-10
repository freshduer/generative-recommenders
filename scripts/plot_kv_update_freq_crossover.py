#!/usr/bin/env python3
"""
KV update-frequency crossover: quality vs latency tradeoff.

Uses measured true-KV angle-sidecar per-visit curves. For rebuild period K
(update every K visits):

  quality(K) = mean quality over ages 1..K
               age K is a rebuild step → oracle (=1.0 on overlap / target metric)
               ages 1..K-1 use stale or sidecar curve at that visit
  latency(K) = (1/K) * T_rebuild + ((K-1)/K) * T_between

Plots:
  1) Dual-axis crossover (normalized quality & latency vs update frequency)
  2) SpecEE-style quality–speedup operating curve
  3) Utility / knee marker for the balance point
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_angle_curve(path: str, metric: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path) as source:
        payload = json.load(source)
    visits = sorted(payload["per_visit"], key=lambda row: int(row["visit"]))
    ages = np.array([int(row["visit"]) for row in visits], dtype=np.int64)
    stale = np.array([float(row["stale"][metric]) for row in visits], dtype=np.float64)
    corr = np.array(
        [float(row["corrected"][metric]) for row in visits], dtype=np.float64
    )
    return ages, stale, corr


def policy_curve(
    ages: np.ndarray,
    between: np.ndarray,
    periods: Sequence[int],
    oracle: float,
) -> List[Dict[str, float]]:
    """Average quality when rebuilding every K visits."""
    age_to_q = {int(a): float(q) for a, q in zip(ages, between)}
    max_age = int(ages.max())
    rows: List[Dict[str, float]] = []
    for period in periods:
        if period < 1:
            raise ValueError(period)
        qs: List[float] = []
        for age in range(1, period + 1):
            if age == period:
                qs.append(oracle)
            else:
                # clamp to last measured age if period exceeds curve length
                key = min(age, max_age)
                qs.append(age_to_q[key])
        rows.append(
            {
                "rebuild_period_K": float(period),
                "update_freq": 1.0 / period,
                "mean_quality": float(np.mean(qs)),
                "min_quality": float(np.min(qs)),
            }
        )
    return rows


def attach_latency(
    rows: List[Dict[str, float]],
    t_rebuild: float,
    t_between: float,
) -> List[Dict[str, float]]:
    out = []
    for row in rows:
        freq = row["update_freq"]
        latency = freq * t_rebuild + (1.0 - freq) * t_between
        speedup = t_rebuild / max(latency, 1e-12)
        out.append({**row, "latency_ms": latency, "speedup_vs_always_rebuild": speedup})
    return out


def normalize(values: Sequence[float], higher_better: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.ones_like(arr)
    norm = (arr - lo) / (hi - lo)
    return norm if higher_better else 1.0 - norm


def find_crossover(xs: np.ndarray, y_quality: np.ndarray, y_latency: np.ndarray) -> Dict[str, float]:
    """Linear-interpolate first crossing of normalized quality and latency."""
    diff = y_quality - y_latency
    for i in range(len(diff) - 1):
        if diff[i] == 0:
            return {
                "x": float(xs[i]),
                "y": float(y_quality[i]),
                "index": float(i),
            }
        if diff[i] * diff[i + 1] < 0:
            t = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
            x = float(xs[i] + t * (xs[i + 1] - xs[i]))
            y = float(y_quality[i] + t * (y_quality[i + 1] - y_quality[i]))
            return {"x": x, "y": y, "index": float(i) + t}
    # no crossing: pick closest point
    j = int(np.argmin(np.abs(diff)))
    return {"x": float(xs[j]), "y": float(y_quality[j]), "index": float(j)}


def find_knee(xs: np.ndarray, quality: np.ndarray, latency: np.ndarray) -> Dict[str, float]:
    """
    Knee on quality–latency curve via max perpendicular distance to chord
    (quality↑ good, latency↓ good → use -latency on the cost axis).
    """
    qn = normalize(quality, higher_better=True)
    cost = normalize(latency, higher_better=True)  # higher latency = higher cost
    p0 = np.array([cost[0], qn[0], 0.0])
    p1 = np.array([cost[-1], qn[-1], 0.0])
    chord = p1 - p0
    denom = float(np.linalg.norm(chord)) + 1e-12
    dists = []
    for i in range(len(xs)):
        p = np.array([cost[i], qn[i], 0.0])
        dists.append(float(np.linalg.norm(np.cross(chord, p0 - p)) / denom))
    j = int(np.argmax(dists))
    return {
        "x_freq": float(xs[j]),
        "quality": float(quality[j]),
        "latency_ms": float(latency[j]),
        "index": float(j),
        "distance": float(dists[j]),
    }


def plot_dataset(
    name: str,
    ages: np.ndarray,
    stale: np.ndarray,
    corr: np.ndarray,
    metric: str,
    t_rebuild: float,
    t_sidecar: float,
    out_dir: str,
) -> Dict[str, Any]:
    periods = list(range(1, int(ages.max()) + 1))
    oracle = 1.0 if "overlap" in metric or "ndcg" in metric or "cosine" in metric else float(
        max(corr.max(), stale.max())
    )
    # cosine/ndcg already near 1; overlap oracle = 1.0
    if metric.startswith("cosine") or "ndcg" in metric:
        oracle = 1.0

    stale_rows = attach_latency(
        policy_curve(ages, stale, periods, oracle), t_rebuild, t_between=0.0
    )
    side_rows = attach_latency(
        policy_curve(ages, corr, periods, oracle), t_rebuild, t_between=t_sidecar
    )

    def pack(rows: List[Dict[str, float]]) -> Dict[str, np.ndarray]:
        return {
            "freq": np.array([r["update_freq"] for r in rows]),
            "K": np.array([r["rebuild_period_K"] for r in rows]),
            "quality": np.array([r["mean_quality"] for r in rows]),
            "latency": np.array([r["latency_ms"] for r in rows]),
            "speedup": np.array([r["speedup_vs_always_rebuild"] for r in rows]),
        }

    stale_p = pack(stale_rows)
    side_p = pack(side_rows)

    # Sort ascending by frequency for clean curves / interpolation.
    order = np.argsort(side_p["freq"])
    for key in side_p:
        side_p[key] = side_p[key][order]
    order_s = np.argsort(stale_p["freq"])
    for key in stale_p:
        stale_p[key] = stale_p[key][order_s]

    # True crossover needs opposing trends:
    #   quality ↑ with freq, speedup ↓ with freq  (or error↓ vs latency↑)
    q_norm = normalize(side_p["quality"], higher_better=True)
    s_norm = normalize(side_p["speedup"], higher_better=True)  # falls as freq rises
    err = oracle - side_p["quality"]
    e_norm = normalize(err, higher_better=True)  # larger error → higher (falls with freq)
    l_norm = normalize(side_p["latency"], higher_better=True)  # rises with freq
    cross_qs = find_crossover(side_p["freq"], q_norm, s_norm)
    cross_el = find_crossover(side_p["freq"], e_norm, l_norm)
    knee = find_knee(side_p["freq"], side_p["quality"], side_p["latency"])
    # utility prefers high quality and low latency
    utility = q_norm - l_norm
    best_u = int(np.argmax(utility))
    cross = cross_qs  # primary "交叉" for the story

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5))

    # ---- (a) dual-axis: quality ↑ vs latency ↑ ----
    ax = axes[0]
    ax2 = ax.twinx()
    ln1 = ax.plot(
        side_p["freq"],
        side_p["quality"],
        "o-",
        color="#C62828",
        lw=2.2,
        label="quality (sidecar+periodic KV)",
    )
    ln2 = ax.plot(
        stale_p["freq"],
        stale_p["quality"],
        "s--",
        color="#E07A3D",
        lw=1.6,
        alpha=0.85,
        label="quality (stale+periodic KV)",
    )
    ln3 = ax2.plot(
        side_p["freq"],
        side_p["latency"],
        "^-",
        color="#3A7CA5",
        lw=2.0,
        label="latency (sidecar policy)",
    )
    ax.set_xlabel("KV update frequency (rebuilds / visit)")
    ax.set_ylabel(f"Mean {metric}", color="#C62828")
    ax2.set_ylabel("Expected latency (ms / user)", color="#3A7CA5")
    ax.tick_params(axis="y", labelcolor="#C62828")
    ax2.tick_params(axis="y", labelcolor="#3A7CA5")
    bal_freq = float(side_p["freq"][best_u])
    ax.axvline(bal_freq, color="#2E7D32", ls="--", lw=1.4, alpha=0.85)
    ax.annotate(
        f"balance K={int(side_p['K'][best_u])}",
        xy=(bal_freq, float(side_p["quality"][best_u])),
        xytext=(bal_freq + 0.04, float(side_p["quality"][best_u]) - 0.02),
        fontsize=8.5,
        color="#2E7D32",
        arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1),
    )
    ax.set_title(f"(a) {name}: raise freq → quality↑, latency↑")
    ax.grid(True, alpha=0.3)
    lines = ln1 + ln2 + ln3
    ax.legend(lines, [line.get_label() for line in lines], fontsize=7.5, loc="center right")

    # ---- (b) literal crossover: norm quality ↑ × norm speedup ↓ ----
    ax = axes[1]
    ax.plot(side_p["freq"], q_norm, "o-", color="#C62828", lw=2.2, label="norm. quality ↑")
    ax.plot(side_p["freq"], s_norm, "^-", color="#3A7CA5", lw=2.0, label="norm. speedup ↓")
    ax.plot(
        side_p["freq"],
        e_norm,
        "s--",
        color="#E07A3D",
        lw=1.4,
        alpha=0.75,
        label="norm. quality-gap ↓",
    )
    ax.plot(
        side_p["freq"],
        l_norm,
        "v--",
        color="#5B7C99",
        lw=1.4,
        alpha=0.75,
        label="norm. latency ↑",
    )
    ax.scatter(
        [cross_qs["x"]],
        [cross_qs["y"]],
        s=100,
        c="black",
        zorder=6,
        label="quality×speedup cross",
    )
    ax.scatter(
        [cross_el["x"]],
        [cross_el["y"]],
        s=70,
        c="#666666",
        marker="D",
        zorder=5,
        label="gap×latency cross",
    )
    ax.axvline(cross_qs["x"], color="#000000", ls=":", lw=1.2)
    cross_K = 1.0 / max(cross_qs["x"], 1e-12)
    ax.annotate(
        f"crossover K≈{cross_K:.1f}",
        xy=(cross_qs["x"], cross_qs["y"]),
        xytext=(min(cross_qs["x"] + 0.08, 0.85), min(cross_qs["y"] + 0.18, 0.95)),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1),
    )
    ax.set_xlabel("KV update frequency (rebuilds / visit)")
    ax.set_ylabel("Normalized score ∈ [0,1]")
    ax.set_title("(b) Crossover (opposing trends)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, loc="best")

    # ---- (c) SpecEE-style quality vs speedup ----
    ax = axes[2]
    ax.plot(
        side_p["speedup"],
        side_p["quality"],
        "o-",
        color="#C62828",
        lw=2.2,
        label="sidecar + period K",
    )
    ax.plot(
        stale_p["speedup"],
        stale_p["quality"],
        "s--",
        color="#E07A3D",
        lw=1.6,
        label="stale + period K",
    )
    for idx in [0, len(side_p["K"]) // 2, len(side_p["K"]) - 1]:
        ax.annotate(
            f"K={int(side_p['K'][idx])}",
            (side_p["speedup"][idx], side_p["quality"][idx]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    j = int(knee["index"])
    ax.scatter(
        [side_p["speedup"][j]],
        [side_p["quality"][j]],
        s=120,
        c="black",
        marker="*",
        zorder=5,
        label=f"knee K={int(side_p['K'][j])}",
    )
    ax.scatter(
        [side_p["speedup"][best_u]],
        [side_p["quality"][best_u]],
        s=90,
        c="#2E7D32",
        marker="D",
        zorder=5,
        label=f"max utility K={int(side_p['K'][best_u])}",
    )
    ax.set_xlabel("Speedup vs always-rebuild")
    ax.set_ylabel(f"Mean {metric}")
    ax.set_title("(c) Quality–speedup operating curve")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(
        f"KV update frequency tradeoff — {name} ({metric})\n"
        f"T_rebuild={t_rebuild:.3f}ms, T_sidecar={t_sidecar:.4f}ms",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = os.path.join(out_dir, f"{name}_kv_freq_crossover.png")
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    summary = {
        "dataset": name,
        "metric": metric,
        "t_rebuild_ms": t_rebuild,
        "t_sidecar_ms": t_sidecar,
        "crossover_quality_x_speedup": {
            "update_freq": cross_qs["x"],
            "rebuild_period_K": 1.0 / max(cross_qs["x"], 1e-12),
            "normalized_y": cross_qs["y"],
        },
        "crossover_gap_x_latency": {
            "update_freq": cross_el["x"],
            "rebuild_period_K": 1.0 / max(cross_el["x"], 1e-12),
            "normalized_y": cross_el["y"],
        },
        "max_utility": {
            "update_freq": float(side_p["freq"][best_u]),
            "rebuild_period_K": float(side_p["K"][best_u]),
            "quality": float(side_p["quality"][best_u]),
            "latency_ms": float(side_p["latency"][best_u]),
            "speedup": float(side_p["speedup"][best_u]),
            "utility": float(utility[best_u]),
        },
        "knee": {
            "update_freq": knee["x_freq"],
            "rebuild_period_K": float(side_p["K"][j]),
            "quality": knee["quality"],
            "latency_ms": knee["latency_ms"],
            "speedup": float(side_p["speedup"][j]),
        },
        "sidecar_policy": side_rows,
        "stale_policy": stale_rows,
        "plot": plot_path,
    }
    with open(os.path.join(out_dir, f"{name}_kv_freq_crossover.json"), "w") as sink:
        json.dump(summary, sink, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kuairand-results",
        default="results/freshness_sidecar/kuairand_true_kv_angle_sidecar/results.json",
    )
    parser.add_argument(
        "--ml1m-results",
        default="results/freshness_sidecar/ml1m_true_kv_angle_sidecar/results.json",
    )
    parser.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kv_update_freq_crossover",
    )
    parser.add_argument(
        "--metric",
        default="top10_overlap",
        choices=["top10_overlap", "ndcg10_graded", "ndcg10_binary", "cosine"],
    )
    parser.add_argument(
        "--t-rebuild-ms",
        type=float,
        default=0.0,
        help="If 0, use built-in microbench defaults.",
    )
    parser.add_argument("--t-sidecar-ms", type=float, default=0.0)
    args = parser.parse_args()

    # Defaults from a short CUDA microbench in this repo's HSTU dims (B=64,L=200,D=50).
    # Override with measured pipeline latencies when available.
    t_rebuild = args.t_rebuild_ms if args.t_rebuild_ms > 0 else 2.50
    t_sidecar = args.t_sidecar_ms if args.t_sidecar_ms > 0 else 0.05

    os.makedirs(args.output_dir, exist_ok=True)
    summaries = []
    for name, path in (
        ("kuairand", args.kuairand_results),
        ("ml1m", args.ml1m_results),
    ):
        if not os.path.isfile(path):
            print(f"skip missing {path}")
            continue
        ages, stale, corr = load_angle_curve(path, args.metric)
        summary = plot_dataset(
            name=name,
            ages=ages,
            stale=stale,
            corr=corr,
            metric=args.metric,
            t_rebuild=t_rebuild,
            t_sidecar=t_sidecar,
            out_dir=args.output_dir,
        )
        summaries.append(
            {
                "dataset": name,
                "crossover_K": summary["crossover_quality_x_speedup"]["rebuild_period_K"],
                "gap_latency_crossover_K": summary["crossover_gap_x_latency"][
                    "rebuild_period_K"
                ],
                "max_utility_K": summary["max_utility"]["rebuild_period_K"],
                "knee_K": summary["knee"]["rebuild_period_K"],
                "max_utility_quality": summary["max_utility"]["quality"],
                "max_utility_speedup": summary["max_utility"]["speedup"],
                "plot": summary["plot"],
            }
        )
        print(json.dumps(summaries[-1], indent=2))

    with open(os.path.join(args.output_dir, "summary.json"), "w") as sink:
        json.dump(
            {
                "metric": args.metric,
                "t_rebuild_ms": t_rebuild,
                "t_sidecar_ms": t_sidecar,
                "datasets": summaries,
                "note": (
                    "Quality from measured true-KV angle-sidecar visit curves; "
                    "latency from T_rebuild/T_sidecar composition under periodic rebuild."
                ),
            },
            sink,
            indent=2,
        )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
