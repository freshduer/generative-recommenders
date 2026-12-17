#!/usr/bin/env python3
"""Show that KuaiRand histories are long, and that 128–327 is a protocol window.

The serving benchmark only feeds HSTU the last (prefill=128 + visits=200) tokens
and the research kernel still pads attention to max_seq+11 = 1035, so wall-clock
does not track logical length. This figure contrasts native lengths, the truncated
window, measured latency, and the token-work speedup formula that divided by L.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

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

from modeling import encode_prefill_cache
from run_kuairand_step_lowrank_monitor import build_hstu
from sidecar_v2 import RecencyDeltaAttentionV2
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

SWEEP_LENGTHS = (64, 128, 192, 256, 328, 512, 768, 1024)
PREFILL_LEN = 128
MAX_VISITS = 200
WINDOW = PREFILL_LEN + MAX_VISITS
MAX_OUTPUT_LEN = 11


def json_dump(path: str, payload: Mapping[str, Any]) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def list_len(text: str) -> int:
    text = text.strip()
    if text in ("", "[]"):
        return 0
    return text.count(",") + 1


def load_native_lengths(seq_csv: str, setup_json: str) -> Dict[str, Any]:
    csv.field_size_limit(2**31 - 1)
    with open(setup_json) as handle:
        setup = json.load(handle)
    args = setup.get("args") or {}
    user_ids = {
        int(uid)
        for uid in (setup.get("user_ids") or setup.get("meta", {}).get("user_ids") or [])
    }
    all_lengths: List[int] = []
    setup_lengths: List[int] = []
    with open(seq_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            n = list_len(row["sequence_item_ids"])
            all_lengths.append(n)
            if int(row["user_id"]) in user_ids:
                setup_lengths.append(n)
    all_arr = np.asarray(all_lengths, dtype=np.int32)
    setup_arr = np.asarray(setup_lengths, dtype=np.int32)

    def summarize(values: np.ndarray) -> Dict[str, float]:
        if values.size == 0:
            return {}
        return {
            "n": int(values.size),
            "min": float(values.min()),
            "p10": float(np.percentile(values, 10)),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(values.max()),
            "frac_ge_window": float((values >= WINDOW).mean()),
            "frac_ge_1024": float((values >= 1024).mean()),
        }

    return {
        "prefill_len": PREFILL_LEN,
        "max_visits": MAX_VISITS,
        "experiment_window": WINDOW,
        "max_seq_len": int(args.get("max_seq_len") or 1024),
        "min_user_len": int(args.get("min_user_len") or 0),
        "attention_pad": int(args.get("max_seq_len") or 1024) + MAX_OUTPUT_LEN,
        "all_csv": summarize(all_arr),
        "heatmap_users": summarize(setup_arr),
        "all_lengths": all_arr.tolist(),
        "heatmap_lengths": setup_arr.tolist(),
    }


def serving_by_length(serving: Mapping[str, Any]) -> Dict[str, Any]:
    rows = []
    for visit, items in serving["operator_by_visit"].items():
        length = float(np.mean([row["sequence_length"] for row in items]))
        rows.append(
            {
                "visit": int(visit),
                "sequence_length": length,
                "full_ms": float(np.mean([row["full_recompute_ms"] for row in items])),
                "append_ms": float(np.mean([row["append_ms"] for row in items])),
                "sidecar_host_ms": float(
                    np.mean([row["sidecar_host_to_gpu_ms"] for row in items])
                ),
                "sidecar_gpu_ms": float(
                    np.mean([row["sidecar_pure_gpu_ms"] for row in items])
                ),
                "sidecar_compiled_ms": float(
                    np.mean([row["sidecar_compiled_gpu_ms"] for row in items])
                ),
            }
        )
    rows.sort(key=lambda row: row["sequence_length"])
    methods = serving.get("optimized_projection", serving["projection"])["methods"]
    return {
        "rows": rows,
        "full_ms": float(methods["full_recompute"]["amortized_ms"]),
        "sidecar_ms": float(methods["sidecar_v2"]["amortized_ms"]),
        "append_ms": float(methods["frozen_kv"]["amortized_ms"]),
        "penalty": float(
            serving.get("protocol", {}).get("append_utilization_penalty", 4.0)
        ),
        "max_seq_len": 1024,
    }


def statistics_ms(values: Sequence[float]) -> float:
    return float(np.median(values))


def measure(
    function: Callable[[], Any],
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    values: List[float] = []
    for _ in range(repeats):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        function()
        torch.cuda.synchronize(device)
        values.append((time.perf_counter() - start) * 1000.0)
    return statistics_ms(values)


def attention_layers(model):
    return list(model._hstu._attention_layers)


def set_runtime_length(model, size: int, device: torch.device) -> Dict[str, Any]:
    previous = {
        "mask": model._attn_mask,
        "bias_n": [
            int(layer._rel_attn_bias._max_seq_len)
            for layer in attention_layers(model)
            if getattr(layer, "_rel_attn_bias", None) is not None
        ],
    }
    model._attn_mask = torch.triu(
        torch.ones((size, size), dtype=torch.bool, device=device),
        diagonal=1,
    )
    for layer in attention_layers(model):
        bias = getattr(layer, "_rel_attn_bias", None)
        if bias is not None:
            bias._max_seq_len = int(size)
    return previous


def restore_runtime_length(model, previous: Mapping[str, Any]) -> None:
    model._attn_mask = previous["mask"]
    index = 0
    for layer in attention_layers(model):
        bias = getattr(layer, "_rel_attn_bias", None)
        if bias is not None:
            bias._max_seq_len = int(previous["bias_n"][index])
            index += 1


def measure_prefill(
    model,
    embedding_table: torch.Tensor,
    length: int,
    *,
    tensor_width: int,
    mask_size: int,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    ids = torch.zeros(1, tensor_width, dtype=torch.long, device=device)
    timestamps = torch.zeros(1, tensor_width, dtype=torch.long, device=device)
    ids[0, :length] = torch.randint(
        1, int(embedding_table.shape[0]) - 1, (length,), device=device
    )
    timestamps[0, :length] = torch.arange(1, length + 1, device=device)
    lengths = torch.tensor([length], dtype=torch.long, device=device)
    previous = set_runtime_length(model, mask_size, device)

    @torch.inference_mode()
    def run() -> None:
        encode_prefill_cache(model, ids, lengths, timestamps, embedding_table)

    try:
        return measure(run, device=device, repeats=repeats, warmup=warmup)
    finally:
        restore_runtime_length(model, previous)


def measure_sidecar_width(
    sidecar: RecencyDeltaAttentionV2,
    dim: int,
    length: int,
    *,
    device: torch.device,
    repeats: int,
    warmup: int,
) -> float:
    user = torch.randn(1, dim, device=device)
    delta = torch.randn(1, length, dim, device=device)
    tokens = torch.randn(1, length, dim, device=device)
    ages = torch.randn(1, length, 3, device=device)
    lengths = torch.tensor([length], dtype=torch.long, device=device)

    @torch.inference_mode()
    def run() -> None:
        sidecar(user, delta, ages, lengths, tokens=tokens)

    return measure(run, device=device, repeats=repeats, warmup=warmup)


def gpu_length_sweep(
    *,
    sidecar_checkpoint: str,
    device: torch.device,
    max_seq_len: int,
    repeats: int,
    warmup: int,
) -> Dict[str, Any]:
    dim = 50
    model = build_hstu(
        num_items=4096,
        max_seq=max_seq_len,
        dim=dim,
        n_blocks=5,
        dropout=0.0,
    ).to(device)
    model.eval()
    embedding_table = model._embedding_module._item_emb.weight.detach()
    payload = torch.load(sidecar_checkpoint, map_location="cpu", weights_only=False)
    sidecar = RecencyDeltaAttentionV2(
        dim=dim,
        hidden=int(payload["hidden"]),
        n_heads=int(payload["n_heads"]),
    )
    sidecar.load_state_dict(payload["state_dict"], strict=True)
    sidecar = sidecar.to(device).eval()
    padded_n = max_seq_len + MAX_OUTPUT_LEN
    rows = []
    for length in SWEEP_LENGTHS:
        padded = measure_prefill(
            model,
            embedding_table,
            length,
            tensor_width=max_seq_len,
            mask_size=padded_n,
            device=device,
            repeats=repeats,
            warmup=warmup,
        )
        cropped = measure_prefill(
            model,
            embedding_table,
            length,
            tensor_width=length,
            mask_size=length + MAX_OUTPUT_LEN,
            device=device,
            repeats=repeats,
            warmup=warmup,
        )
        sidecar_ms = measure_sidecar_width(
            sidecar,
            dim,
            length,
            device=device,
            repeats=repeats,
            warmup=warmup,
        )
        rows.append(
            {
                "sequence_length": int(length),
                "full_padded_ms": float(padded),
                "full_cropped_ms": float(cropped),
                "sidecar_width_ms": float(sidecar_ms),
            }
        )
        print(
            f"L={length} padded={padded:.3f}ms cropped={cropped:.3f}ms "
            f"sidecar={sidecar_ms:.3f}ms",
            flush=True,
        )
    return {"max_seq_len": max_seq_len, "attention_pad": padded_n, "rows": rows}


HSTU_DIM = 50
HSTU_BLOCKS = 5
SIDECAR_HIDDEN = 128
LENGTH_GRID = np.asarray(
    [64, 96, 128, 160, 192, 256, 328, 400, 512, 768, 1024, 1536, 2048, 2560, 3338, 4096],
    dtype=np.float64,
)
SPEED_STYLE = (
    ("ours", "ours  (4.9 rebuilds)", "#1769aa", "-", 2.7),
    ("K=8", "K=8  (25 rebuilds)", "#a50f15", "--", 2.1),
    ("K=16", "K=16  (12 rebuilds)", "#e6550d", "-.", 2.1),
    ("K=32", "K=32  (6 rebuilds)", "#6a51a3", (0, (3.2, 1.15, 1.05, 1.15)), 2.1),
)
QUALITY_STYLE = SPEED_STYLE + (
    ("sidecar", "sidecar only  (0 rebuilds)", "#c51b8a", (0, (4.0, 1.6)), 2.0),
    ("frozen", "frozen KV  (0 rebuilds)", "#d95f0e", (0, (1.0, 1.4)), 2.0),
)
MARKER_EDGE = {"markeredgecolor": "white", "markeredgewidth": 0.55}
QUALITY_SLO = 0.995
MIN_REBUILD_AGE = 8
DRIFT_MODE = "sqrt"
FILL1024_METRICS = os.path.join(
    REPO_ROOT, "results/freshness_sidecar/kuairand27k_fill1024_sidecar/metrics.json"
)


def hstu_full_flops(length: np.ndarray) -> np.ndarray:
    length = np.asarray(length, dtype=np.float64)
    attention = 4.0 * length * length * HSTU_DIM
    linear = 8.0 * length * HSTU_DIM * HSTU_DIM
    return HSTU_BLOCKS * (attention + linear)


def hstu_incremental_flops(length: np.ndarray) -> np.ndarray:
    length = np.asarray(length, dtype=np.float64)
    attention = 4.0 * length * HSTU_DIM
    linear = 8.0 * HSTU_DIM * HSTU_DIM
    return HSTU_BLOCKS * (attention + linear)


def sidecar_flops(length: np.ndarray) -> np.ndarray:
    length = np.asarray(length, dtype=np.float64)
    key = 2.0 * length * (2.0 * HSTU_DIM + 4.0) * SIDECAR_HIDDEN
    value = 2.0 * length * (2.0 * HSTU_DIM) * HSTU_DIM
    return key + value


def skip_flops(length: np.ndarray) -> np.ndarray:
    return hstu_incremental_flops(length) + sidecar_flops(length)


def scaled_operator_ms(
    length: np.ndarray,
    *,
    full_ref_ms: float,
    skip_ref_ms: float,
    length_ref: float,
) -> Tuple[np.ndarray, np.ndarray]:
    length = np.asarray(length, dtype=np.float64)
    ref = np.asarray([length_ref], dtype=np.float64)
    full = hstu_full_flops(length) / hstu_full_flops(ref) * full_ref_ms
    skip = skip_flops(length) / skip_flops(ref) * skip_ref_ms
    return full, skip


def amortized_ms(
    full: np.ndarray, skip: np.ndarray, rebuild_rate: float
) -> np.ndarray:
    rate = float(rebuild_rate)
    return rate * full + (1.0 - rate) * skip


def speedup_vs_full(
    full: np.ndarray, skip: np.ndarray, rebuild_rate: float
) -> np.ndarray:
    return full / np.maximum(amortized_ms(full, skip, rebuild_rate), 1e-12)


def serving_quality_curves(
    serving_raw: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    by_visit = serving_raw["quality"]["by_visit"]
    visits = np.asarray(sorted(int(key) for key in by_visit), dtype=np.int32)
    sidecar = np.asarray(
        [float(by_visit[str(visit)]["fidelity_ndcg50"]) for visit in visits],
        dtype=np.float64,
    )
    stale = np.asarray(
        [float(by_visit[str(visit)]["stale_fidelity_ndcg50"]) for visit in visits],
        dtype=np.float64,
    )
    length = PREFILL_LEN + visits.astype(np.float64) - 1.0
    return {"visits": visits, "length": length, "sidecar": sidecar, "stale": stale}


def cycle_mean_fidelity(curve: np.ndarray, period: int) -> float:
    period = max(int(period), 1)
    skip = curve[: max(period - 1, 0)]
    return float((skip.sum() + 1.0) / period)


def scaled_quality_curve(curve: np.ndarray, scale: float) -> np.ndarray:
    return 1.0 - float(scale) * (1.0 - np.asarray(curve, dtype=np.float64))


def max_period_meeting_slo(
    curve: np.ndarray, *, slo: float = QUALITY_SLO, min_age: int = MIN_REBUILD_AGE
) -> Tuple[int, float]:
    best_period = min_age
    best_fid = cycle_mean_fidelity(curve, min_age)
    for period in range(min_age, len(curve) + 1):
        fidelity = cycle_mean_fidelity(curve, period)
        if fidelity + 1e-12 >= slo and period >= best_period:
            best_period = period
            best_fid = fidelity
    return best_period, best_fid


def drift_scale(length: np.ndarray, length_ref: float, mode: str) -> np.ndarray:
    ratio = np.asarray(length, dtype=np.float64) / max(float(length_ref), 1.0)
    if mode == "sqrt":
        return np.sqrt(np.maximum(ratio, 1e-12))
    if mode == "linear":
        return np.maximum(ratio, 1e-12)
    return np.ones_like(ratio)


def retuned_rebuild_rate(
    length: np.ndarray,
    *,
    curve: np.ndarray,
    length_ref: float,
    ours_rate_ref: float,
    mode: str = "sqrt",
) -> np.ndarray:
    period_ref, _ = max_period_meeting_slo(scaled_quality_curve(curve, 1.0))
    rates = []
    for value in np.asarray(length, dtype=np.float64):
        scale = float(drift_scale(np.asarray([value]), length_ref, mode)[0])
        period, _ = max_period_meeting_slo(scaled_quality_curve(curve, scale))
        rate = float(ours_rate_ref) * (period_ref / max(period, 1))
        rate = min(max(rate, 1.0 / 200.0), 1.0 / MIN_REBUILD_AGE)
        rates.append(rate)
    return np.asarray(rates, dtype=np.float64)


def smooth_length_axis(lo: float = 80.0, hi: float = 4200.0) -> np.ndarray:
    return np.unique(
        np.concatenate(
            [np.linspace(lo, 520.0, 220), np.geomspace(520.0, hi, 280)]
        )
    )


def projected_fidelity(
    fid_ref: float, length: np.ndarray, length_ref: float, mode: str = DRIFT_MODE
) -> np.ndarray:
    scale = drift_scale(length, length_ref, mode)
    return np.clip(1.0 - scale * (1.0 - float(fid_ref)), 0.0, 1.0)


def load_policy_rates(summary_path: str) -> Dict[str, Dict[str, float]]:
    from analyze_adaptive_recompute import (
        compact_policy,
        equalize_periodic_serving_cost,
        select_ours,
    )

    with open(summary_path) as handle:
        summary = json.load(handle)
    pure = summary["attention_only"]
    horizon = max(len(pure["trajectory"]), 1)
    full_ms = float(summary["costs"]["full_ms"])
    sidecar_ms = float(summary["costs"]["attention_sidecar_ms"])
    fixed = equalize_periodic_serving_cost(
        summary["fixed_period_policies"],
        full_ms=full_ms,
        sidecar_ms=sidecar_ms,
        horizon=horizon,
    )
    selected_name, selected = select_ours(
        summary["proxy_trigger_policies"], fixed, pure
    )
    policies = {
        "ours": {
            **compact_policy(selected),
            "name": selected_name,
            "rebuild_rate": float(selected["mean_rebuilds_per_user"]) / horizon,
        },
        "sidecar": {
            **compact_policy(pure),
            "name": "sidecar only",
            "rebuild_rate": 0.0,
        },
    }
    for period in (8, 16, 32):
        payload = fixed[f"K={period}"]
        policies[f"K={period}"] = {
            **compact_policy(payload),
            "name": f"K={period}",
            "rebuild_rate": float(payload["mean_rebuilds_per_user"]) / horizon,
        }
    return policies


def mark_length_refs(
    axis, window: float, max_seq: float, median: float, *, named: bool = False
) -> None:
    specs = (
        (window, "--", f"this paper  L={window:g}"),
        (max_seq, ":", f"model cap  L={max_seq:g}"),
        (median, "-.", f"native median  L={median:.0f}"),
    )
    for value, ls, label in specs:
        axis.axvline(
            value,
            color="0.62",
            ls=ls,
            lw=1.05,
            zorder=0,
            label=label if named else None,
        )


def plot_length_impact(
    native: Mapping[str, Any],
    serving: Mapping[str, Any],
    policies: Mapping[str, Mapping[str, float]],
    quality: Mapping[str, np.ndarray],
    output_path: str,
) -> Dict[str, Any]:
    heatmap = np.asarray(native["heatmap_lengths"], dtype=np.float64)
    all_csv = np.asarray(native["all_lengths"], dtype=np.float64)
    max_seq = int(native["max_seq_len"])
    window = float(native["experiment_window"])
    median = float(native["heatmap_users"]["median"])
    full_ref = float(serving["full_ms"])
    skip_ref = float(serving["sidecar_ms"])
    length = np.unique(
        np.concatenate(
            [smooth_length_axis(), np.asarray([window, float(max_seq), median])]
        )
    )
    full, skip = scaled_operator_ms(
        length, full_ref_ms=full_ref, skip_ref_ms=skip_ref, length_ref=window
    )
    fid_ref = {
        name: float(policies[name]["mean_fidelity"])
        for name in ("ours", "K=8", "K=16", "K=32", "sidecar")
    }
    fid_ref["frozen"] = float(np.mean(quality["stale"]))
    speed = {
        name: speedup_vs_full(full, skip, float(policies[name]["rebuild_rate"]))
        for name in ("ours", "K=8", "K=16", "K=32")
    }
    fidelity = {
        name: projected_fidelity(fid_ref[name], length, window)
        for name in fid_ref
    }
    marker_ls = (window, float(max_seq), median)

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), layout="constrained")

    axis = axes[0, 0]
    for name, label, color, ls, lw in SPEED_STYLE:
        axis.plot(length, speed[name], color=color, ls=ls, lw=lw, label=label, zorder=3)
        for point in marker_ls:
            idx = int(np.argmin(np.abs(length - point)))
            axis.plot(
                length[idx], speed[name][idx], "o", color=color, ms=5.5, zorder=4, **MARKER_EDGE
            )
    axis.axhline(1.0, color="0.55", ls=":", lw=1.0, label="always full  (1×)")
    mark_length_refs(axis, window, max_seq, median)
    axis.set_xlim(120, 4200)
    axis.set_ylim(0, 34)
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel("Speedup vs always-full recompute (×)")
    axis.set_title("1. Speedup vs sequence length")
    axis.grid(True, alpha=0.28)
    axis.legend(fontsize=8, loc="upper left", framealpha=1.0, edgecolor="0.85")

    axis = axes[0, 1]
    axis.axhline(
        1.0 - QUALITY_SLO, color="0.35", ls=":", lw=1.2, label="0.995 SLO  (drop=0.005)"
    )
    for name, label, color, ls, lw in QUALITY_STYLE:
        drop = np.clip(1.0 - fidelity[name], 1e-6, 1.0)
        axis.plot(length, drop, color=color, ls=ls, lw=lw, label=label, zorder=3)
        for point in marker_ls:
            idx = int(np.argmin(np.abs(length - point)))
            axis.plot(length[idx], drop[idx], "o", color=color, ms=5.5, zorder=4, **MARKER_EDGE)
    mark_length_refs(axis, window, max_seq, median)
    axis.set_xlim(120, 4200)
    axis.set_yscale("log")
    axis.set_ylim(1.6e-3, 0.32)
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel("Quality drop  (1 − NDCG@50 vs oracle)")
    axis.set_title("2. Quality drop vs sequence length")
    axis.grid(True, which="both", alpha=0.28)
    axis.legend(fontsize=7.5, loc="lower left", framealpha=1.0, edgecolor="0.85")
    axis.text(
        0.98,
        0.96,
        "rebuild schedule held fixed\nskip-path error scaled  √(L/328)",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="0.25",
        bbox={"facecolor": "white", "edgecolor": "0.85", "pad": 4, "alpha": 0.92},
    )

    axis = axes[1, 0]
    grid = np.linspace(0, max(all_csv.max(), heatmap.max()), 400)
    axis.plot(
        grid,
        np.searchsorted(np.sort(all_csv), grid) / max(len(all_csv), 1),
        color="0.55",
        lw=1.8,
        label=f"all CSV users (n={len(all_csv)})",
    )
    axis.plot(
        grid,
        np.searchsorted(np.sort(heatmap), grid) / max(len(heatmap), 1),
        color="#1769aa",
        lw=2.4,
        label=f"heatmap cohort (n={len(heatmap)})",
    )
    axis.axvspan(PREFILL_LEN, window, color="#a50f15", alpha=0.10, zorder=0)
    mark_length_refs(axis, window, max_seq, median, named=True)
    axis.set_xlim(0, 7000)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Native user sequence length (clicks)")
    axis.set_ylabel("CDF")
    axis.set_title("3. Real KuaiRand histories are long")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower right", framealpha=1.0, edgecolor="0.85")

    axis = axes[1, 1]
    axis.plot(length, full / full_ref, color="#1f77b4", lw=2.4, label="full recompute  (∼L²)")
    axis.plot(length, skip / skip_ref, color="#c51b8a", lw=2.2, label="sidecar skip  (∼L)")
    mark_length_refs(axis, window, max_seq, median, named=True)
    axis.set_yscale("log")
    axis.set_xlim(120, 4200)
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel(f"Compute vs this paper (L={window:g})")
    axis.set_title("4. Why the speedup gap opens: rebuilds get expensive")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8, loc="upper left", framealpha=1.0, edgecolor="0.85")

    fig.suptitle(
        "Speedup and quality vs sequence length · same rebuild schedule as this paper",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)

    checkpoints = {}
    for point in marker_ls:
        idx = int(np.argmin(np.abs(length - point)))
        checkpoints[f"L={int(round(point))}"] = {
            "L": float(length[idx]),
            "ours_speedup": float(speed["ours"][idx]),
            "k8_speedup": float(speed["K=8"][idx]),
            "k16_speedup": float(speed["K=16"][idx]),
            "k32_speedup": float(speed["K=32"][idx]),
            "ours_over_k8": float(speed["ours"][idx] / speed["K=8"][idx]),
            "ours_fidelity": float(fidelity["ours"][idx]),
            "k8_fidelity": float(fidelity["K=8"][idx]),
            "k16_fidelity": float(fidelity["K=16"][idx]),
            "k32_fidelity": float(fidelity["K=32"][idx]),
            "sidecar_fidelity": float(fidelity["sidecar"][idx]),
            "frozen_fidelity": float(fidelity["frozen"][idx]),
            "full_vs_paper": float(full[idx] / full_ref),
        }
    return {
        "length_ref": window,
        "ours": dict(policies["ours"]),
        "checkpoints": checkpoints,
        "drift_mode": DRIFT_MODE,
        "note": (
            "Speedup: production FLOPs (full ∼L², skip ∼L), calibrated at L=328. "
            "Quality: measured mean fidelity at L=328, skip-path error scaled √(L/328); "
            "rebuild counts held fixed."
        ),
    }


def plot_quality_vs_length(
    native: Mapping[str, Any],
    serving_raw: Mapping[str, Any],
    policies: Mapping[str, Mapping[str, float]],
    serving: Mapping[str, Any],
    output_path: str,
) -> Dict[str, Any]:
    quality = serving_quality_curves(serving_raw)
    window = float(native["experiment_window"])
    max_seq = int(native["max_seq_len"])
    median = float(native["heatmap_users"]["median"])
    ours_rate = float(policies["ours"]["rebuild_rate"])
    length = LENGTH_GRID
    full, skip = scaled_operator_ms(
        length,
        full_ref_ms=float(serving["full_ms"]),
        skip_ref_ms=float(serving["sidecar_ms"]),
        length_ref=window,
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), layout="constrained")

    axis = axes[0, 0]
    axis.plot(
        quality["length"],
        quality["sidecar"],
        color="#e377c2",
        lw=2.3,
        label="sidecar, never rebuild",
    )
    axis.plot(
        quality["length"],
        quality["stale"],
        color="#ff7f0e",
        lw=2.0,
        label="frozen KV, never rebuild",
    )
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.3, label="0.995 SLO")
    axis.axhline(1.0, color="#2ca02c", ls=":", lw=1.1, label="full recompute")
    axis.set_xlim(120, 340)
    axis.set_ylim(0.74, 1.005)
    axis.set_xlabel("Sequence length L = 128 + visit − 1")
    axis.set_ylabel("Fidelity NDCG@50")
    axis.set_title("1. In this paper, skip-path quality does drop with L/visits")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower left", framealpha=1.0)

    axis = axes[0, 1]
    if os.path.isfile(FILL1024_METRICS):
        with open(FILL1024_METRICS) as handle:
            fill = json.load(handle)
        pos = [float(row["stream_pos"]) for row in fill["per_visit"]]
        stale_n = [float(row["stale"]["ndcg10_graded"]) for row in fill["per_visit"]]
        corr_n = [float(row["corrected"]["ndcg10_graded"]) for row in fill["per_visit"]]
        axis.plot(pos, corr_n, color="#e377c2", lw=2.3, label="sidecar NDCG@10")
        axis.plot(pos, stale_n, color="#ff7f0e", lw=2.0, label="frozen KV NDCG@10")
        axis.axhline(0.99, color="0.35", ls=":", lw=1.2)
        axis.set_xlabel("Filled sequence length")
        axis.set_ylabel("Graded NDCG@10 (different protocol)")
        axis.set_title("2. A real L→1024 fill: sidecar still helps, mild drop")
        axis.set_xlim(20, 1040)
        axis.set_ylim(0.93, 1.002)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8, loc="lower left", framealpha=1.0)
    else:
        axis.set_axis_off()
        axis.text(0.5, 0.5, "fill1024 metrics missing", ha="center")

    axis = axes[1, 0]
    ours_period = max(int(round(1.0 / max(ours_rate, 1e-9))), MIN_REBUILD_AGE)
    for mode, color, ls, label in (
        ("none", "#1769aa", "-", "age only (no extra L drift)"),
        ("sqrt", "#6a51a3", "--", "extra drift ∼ √L"),
        ("linear", "#a50f15", ":", "extra drift ∼ L (pessimistic)"),
    ):
        fids = []
        for value in length:
            scale = (
                1.0
                if mode == "none"
                else float(drift_scale(np.asarray([value]), window, mode)[0])
            )
            fids.append(
                cycle_mean_fidelity(
                    scaled_quality_curve(quality["sidecar"], scale), ours_period
                )
            )
        axis.plot(length, fids, color=color, ls=ls, lw=2.2, label=label)
    axis.axhline(QUALITY_SLO, color="0.35", ls=":", lw=1.3, label="0.995 SLO")
    mark_length_refs(axis, window, max_seq, median)
    axis.set_xlim(50, 4200)
    axis.set_ylim(0.90, 1.002)
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel("Mean fidelity if ours keeps 4.9 rebuilds / 200")
    axis.set_title("3. Freeze the rebuild schedule and long L can miss the SLO")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower left", framealpha=1.0)

    axis = axes[1, 1]
    rebuilds = {}
    for mode, color, ls, label in (
        ("sqrt", "#1769aa", "-", "ours rebuilds to hold 0.995, drift∼√L"),
        ("linear", "#a50f15", "--", "ours rebuilds to hold 0.995, drift∼L"),
    ):
        rate = retuned_rebuild_rate(
            length,
            curve=quality["sidecar"],
            length_ref=window,
            ours_rate_ref=ours_rate,
            mode=mode,
        )
        rebuilds[mode] = rate * 200.0
        axis.plot(length, rebuilds[mode], color=color, ls=ls, lw=2.3, label=label)
    axis.axhline(25.0, color="#a50f15", ls=":", lw=1.4, label="K=8 = 25 rebuilds")
    mark_length_refs(axis, window, max_seq, median)
    axis.set_xlim(50, 4200)
    axis.set_xlabel("Sequence length L")
    axis.set_ylabel("Full recomputes / 200 visits")
    axis.set_title("4. Holding quality needs more rebuilds — still below K=8 until L is huge")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="upper left", framealpha=1.0)

    fig.suptitle(
        "Quality vs sequence length · never-rebuild drops; adaptive must retune, not freeze rebuilds",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    report = {}
    for point in (window, float(max_seq), median):
        idx = int(np.argmin(np.abs(length - point)))
        report[f"L={int(round(point))}"] = {
            "ours_rebuilds_sqrt": float(rebuilds["sqrt"][idx]),
            "ours_rebuilds_linear": float(rebuilds["linear"][idx]),
            "k8_rebuilds": 25.0,
            "fixed_schedule_fid_sqrt": float(
                cycle_mean_fidelity(
                    scaled_quality_curve(
                        quality["sidecar"],
                        float(drift_scale(np.asarray([length[idx]]), window, "sqrt")[0]),
                    ),
                    ours_period,
                )
            ),
        }
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--seq-csv",
        default=os.path.join(REPO_ROOT, "tmp/kuairand27k_hstu/sequences.csv"),
    )
    result.add_argument(
        "--setup-json",
        default=os.path.join(
            REPO_ROOT, "results/attention_qk_heatmap/kuairand27k_b5_l1024/setup.json"
        ),
    )
    result.add_argument(
        "--serving-summary",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/serving_cost_sidecar_v2/summary.json",
        ),
    )
    result.add_argument(
        "--sidecar-checkpoint",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/"
            "visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt",
        ),
    )
    result.add_argument(
        "--output-dir",
        default=os.path.join(
            REPO_ROOT, "results/kuairand27k_embedding_only_kv/adaptive_recompute"
        ),
    )
    result.add_argument(
        "--adaptive-summary",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/adaptive_recompute/summary.json",
        ),
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--repeats", type=int, default=20)
    result.add_argument("--warmup", type=int, default=5)
    result.add_argument("--measure-gpu", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print("loading native sequence lengths", flush=True)
    native = load_native_lengths(args.seq_csv, args.setup_json)
    with open(args.serving_summary) as handle:
        serving_raw = json.load(handle)
    serving = serving_by_length(serving_raw)
    print("loading adaptive policy rebuild rates", flush=True)
    policies = load_policy_rates(args.adaptive_summary)
    quality = serving_quality_curves(serving_raw)
    plot_path = os.path.join(args.output_dir, "sequence_length_impact.png")
    quality_path = os.path.join(args.output_dir, "sequence_length_quality.png")
    projection = plot_length_impact(native, serving, policies, quality, plot_path)
    quality_report = plot_quality_vs_length(
        native, serving_raw, policies, serving, quality_path
    )
    compact_native = {
        key: native[key]
        for key in (
            "prefill_len",
            "max_visits",
            "experiment_window",
            "max_seq_len",
            "min_user_len",
            "attention_pad",
            "all_csv",
            "heatmap_users",
        )
    }
    json_dump(
        os.path.join(args.output_dir, "sequence_length_stats.json"),
        {
            "native": compact_native,
            "serving": serving,
            "projection": projection,
            "quality": quality_report,
            "plot": os.path.abspath(plot_path),
            "quality_plot": os.path.abspath(quality_path),
        },
    )
    print(
        json.dumps(
            {
                "plot": os.path.abspath(plot_path),
                "quality_plot": os.path.abspath(quality_path),
                "ours": projection["ours"],
                "checkpoints": projection["checkpoints"],
                "quality": quality_report,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
