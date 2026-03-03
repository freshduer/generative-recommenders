"""
latency_calibration.py
Step 0: Verify that config parameters produce ~55/45 EMB/KV latency split
        under Baseline 1 (all EMB in CPU DRAM, zero GPU cache).

Usage:
    python latency_calibration.py --dataset kuairand
    python latency_calibration.py --dataset amazon
    python latency_calibration.py --dataset ml20m
    python latency_calibration.py --dataset all
"""

from __future__ import annotations

import argparse
import math
import pathlib
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

# ---------------------------------------------------------------------------
# Hardware constants (Baseline 1: CPU-only EMB, PCIe 4.0 x16)
# ---------------------------------------------------------------------------
HTOD_BW_GBPS: float = 32.0          # PCIe 4.0 x16 unidirectional GB/s
HTOD_CONTENTION_MS: float = 0.05    # fixed overhead per batch (bus arbitration)
KV_RECOMPUTE_MS_PER_1K: float = 2.5 # ms per 1000 KV tokens (recompute)
KV_HIT_MS_PER_1K: float = 0.1       # ms per 1000 KV tokens (GPU cache hit)
KV_HIT_RATE_BASELINE1: float = 0.35 # low: no EMB offload → less GPU for KV cache

TARGET_LOW: float = 0.48
TARGET_HIGH: float = 0.62
N_SAMPLES: int = 1_000

SIMULATOR_DIR = pathlib.Path(__file__).parent
CONFIG_DIR = SIMULATOR_DIR / "config"

DATASET_CONFIGS = {
    "kuairand": CONFIG_DIR / "kuairand_config.yaml",
    "amazon":   CONFIG_DIR / "amazon_config.yaml",
    "ml20m":    CONFIG_DIR / "ml20m_config.yaml",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: pathlib.Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(path: pathlib.Path, cfg: dict[str, Any]) -> None:
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def sample_seq_len(cfg_dist: dict[str, Any], n: int, rng: np.random.Generator) -> np.ndarray:
    d = cfg_dist["dist"]
    if d == "uniform":
        return rng.integers(cfg_dist["low"], cfg_dist["high"] + 1, size=n).astype(float)
    elif d == "lognormal":
        vals = rng.lognormal(cfg_dist["mu"], cfg_dist["sigma"], size=n)
        return np.clip(vals, cfg_dist.get("clip_min", 0), cfg_dist.get("clip_max", np.inf))
    else:
        raise ValueError(f"Unknown dist: {d}")


def compute_t_emb(
    seq_lens: np.ndarray,
    n_tables: int,
    emb_dim: int,
    bytes_per_item: int = 2,
    htod_bw_gbps: float = HTOD_BW_GBPS,
    gpu_hit_rate: float = 0.0,  # Baseline 1: no GPU cache
    contention_ms: float = HTOD_CONTENTION_MS,
) -> np.ndarray:
    """Per-request EMB latency (ms) under CPU-only embedding."""
    bw_bytes_per_ms = htod_bw_gbps * 1e9 / 1e3  # bytes per ms
    transfer_bytes = seq_lens * n_tables * emb_dim * bytes_per_item * (1.0 - gpu_hit_rate)
    t_ms = transfer_bytes / bw_bytes_per_ms + contention_ms
    return t_ms


def compute_t_kv(
    kv_lens: np.ndarray,
    hit_rate: float = KV_HIT_RATE_BASELINE1,
    recompute_ms_per_1k: float = KV_RECOMPUTE_MS_PER_1K,
    hit_ms_per_1k: float = KV_HIT_MS_PER_1K,
) -> np.ndarray:
    """Per-request KV latency (ms) — mixture of recompute vs hit."""
    t_recompute = kv_lens / 1000.0 * recompute_ms_per_1k
    t_hit = kv_lens / 1000.0 * hit_ms_per_1k
    return hit_rate * t_hit + (1.0 - hit_rate) * t_recompute


def simulate_ratio(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[float, float, float]:
    """Simulate N_SAMPLES requests and return mean t_emb / (t_emb + t_kv)."""
    # Use hot_user_request_share (fraction of *requests* from hot users),
    # not hot_user_pct (fraction of *users* that are hot).  The two differ
    # because hot users are far more active per-user.
    hot_pct = float(cfg.get("hot_user_request_share", cfg["hot_user_pct"]))
    is_hot = rng.random(N_SAMPLES) < hot_pct

    # Sample seq_len (EMB side)
    seq_lens = np.empty(N_SAMPLES, dtype=float)
    n_hot = int(is_hot.sum())
    n_cold = N_SAMPLES - n_hot
    if n_hot > 0:
        seq_lens[is_hot] = sample_seq_len(cfg["seq_len_hot"], n_hot, rng)
    if n_cold > 0:
        seq_lens[~is_hot] = sample_seq_len(cfg["seq_len_cold"], n_cold, rng)

    # Sample kv_seq_len
    kv_lens = sample_seq_len(cfg["kv_seq_len"], N_SAMPLES, rng)

    t_emb = compute_t_emb(seq_lens, cfg["emb_tables"], cfg["emb_dim"])
    t_kv  = compute_t_kv(kv_lens)
    ratio = t_emb / (t_emb + t_kv)
    return float(ratio.mean()), float(t_emb.mean()), float(t_kv.mean())


# ---------------------------------------------------------------------------
# Auto-tuning via binary search on seq_len_hot.high
# ---------------------------------------------------------------------------

def _tune_one_param(
    cfg: dict[str, Any],
    rng_seed: int,
    param_path: list[str],
    lo: float,
    hi: float,
    target: float = (TARGET_LOW + TARGET_HIGH) / 2,
    max_iters: int = 30,
    decreasing: bool = False,
) -> float:
    """
    Binary-search a single scalar config parameter to hit a target ratio.

    decreasing=False (default): ratio is increasing in the parameter value
      → used for seq_len_hot (larger seq → more EMB → higher ratio)
    decreasing=True: ratio is decreasing in the parameter value
      → used for kv_seq_len.mu (larger mu → more KV → lower ratio)
    """

    def _set(c: dict[str, Any], path: list[str], val: float) -> None:
        node: Any = c
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = float(val)

    for _ in range(max_iters):
        mid = (lo + hi) / 2.0
        _set(cfg, param_path, mid)
        rng = np.random.default_rng(rng_seed)
        ratio, _, _ = simulate_ratio(cfg, rng)
        # For increasing function: ratio<target → need larger value → lo=mid
        # For decreasing function: ratio<target → need smaller value → hi=mid
        if (ratio < target) != decreasing:
            lo = mid
        else:
            hi = mid
        if (hi - lo) / max(abs(lo), 1.0) < 1e-4:
            break

    _set(cfg, param_path, (lo + hi) / 2.0)
    return (lo + hi) / 2.0


def auto_tune(cfg: dict[str, Any], dataset: str) -> dict[str, Any]:
    """
    Binary-search kv_seq_len.mu to achieve target EMB/KV ratio.

    Using a single knob (kv_seq_len.mu) avoids two-stage inconsistencies:
      ratio < TARGET_LOW  → decrease kv_seq_len.mu (reduce KV latency)
      ratio > TARGET_HIGH → increase kv_seq_len.mu (raise KV latency)

    Fallback: if kv_seq_len.mu alone cannot reach the target (e.g., ratio too
    low even at clip_min level), also increase seq_len_hot.high.
    """
    rng = np.random.default_rng(cfg.get("seed", 42))
    ratio, t_emb, t_kv = simulate_ratio(cfg, rng)
    print(f"  [tune] initial ratio={ratio:.3f}  t_emb={t_emb:.2f}ms  t_kv={t_kv:.2f}ms")

    if TARGET_LOW <= ratio <= TARGET_HIGH:
        print("  [tune] already in target range, no tuning needed.")
        return cfg

    orig_mu: float = float(cfg["kv_seq_len"]["mu"])

    if ratio < TARGET_LOW:
        print("  [tune] ratio too low — decreasing kv_seq_len.mu ...")
        # ratio is DECREASING in kv_seq_len.mu → use decreasing=True
        new_mu = _tune_one_param(
            cfg, int(cfg.get("seed", 42)),
            ["kv_seq_len", "mu"],
            lo=max(orig_mu - 5.0, 0.1),
            hi=orig_mu,
            decreasing=True,
        )
    else:
        print("  [tune] ratio too high — increasing kv_seq_len.mu ...")
        new_mu = _tune_one_param(
            cfg, int(cfg.get("seed", 42)),
            ["kv_seq_len", "mu"],
            lo=orig_mu,
            hi=orig_mu + 5.0,
            decreasing=True,
        )
    cfg["kv_seq_len"]["mu"] = round(new_mu, 4)

    # Fallback: if kv_seq_len.mu hit its boundary and ratio still out of range,
    # also increase seq_len_hot.high as secondary knob.
    rng_check = np.random.default_rng(cfg.get("seed", 42))
    ratio_check, _, _ = simulate_ratio(cfg, rng_check)
    if not (TARGET_LOW <= ratio_check <= TARGET_HIGH) and ratio_check < TARGET_LOW:
        print(
            f"  [tune] kv_seq_len.mu alone not sufficient (ratio={ratio_check:.3f}); "
            "increasing seq_len_hot.high ..."
        )
        orig_high: float = float(cfg["seq_len_hot"]["high"])
        new_high = _tune_one_param(
            cfg, int(cfg.get("seed", 42)),
            ["seq_len_hot", "high"],
            lo=orig_high,
            hi=orig_high * 5.0,
            decreasing=False,
        )
        cfg["seq_len_hot"]["high"] = int(round(new_high))

    rng2 = np.random.default_rng(cfg.get("seed", 42))
    ratio_after, t_emb2, t_kv2 = simulate_ratio(cfg, rng2)
    print(
        f"  [tune] after tuning: ratio={ratio_after:.3f}  "
        f"t_emb={t_emb2:.2f}ms  t_kv={t_kv2:.2f}ms"
    )
    return cfg


# ---------------------------------------------------------------------------
# Per-dataset calibration report
# ---------------------------------------------------------------------------

def calibrate_dataset(name: str, cfg_path: pathlib.Path, save: bool) -> None:
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(cfg.get("seed", 42))

    ratio, t_emb, t_kv = simulate_ratio(cfg, rng)
    status = "OK" if TARGET_LOW <= ratio <= TARGET_HIGH else "NEEDS TUNING"

    print(f"\n{'='*60}")
    print(f"Dataset: {name.upper()}")
    print(f"  mean t_emb : {t_emb:.3f} ms")
    print(f"  mean t_kv  : {t_kv:.3f} ms")
    print(f"  ratio      : {ratio:.3f}  (target [{TARGET_LOW}, {TARGET_HIGH}])  [{status}]")
    if ratio < TARGET_LOW:
        print("  → ratio < 0.48: increase seq_len_hot or reduce kv_seq_len")
    elif ratio > TARGET_HIGH:
        print("  → ratio > 0.62: decrease seq_len_hot or increase kv_seq_len")

    if status == "NEEDS TUNING":
        print("  → Auto-tuning ...")
        cfg = auto_tune(cfg, name)
        if save:
            save_config(cfg_path, cfg)
            print(f"  → Saved tuned params to {cfg_path}")

        rng2 = np.random.default_rng(cfg.get("seed", 42))
        ratio2, t_emb2, t_kv2 = simulate_ratio(cfg, rng2)
        final_status = "OK" if TARGET_LOW <= ratio2 <= TARGET_HIGH else "WARNING: still out of range"
        print(f"  Final ratio: {ratio2:.3f}  [{final_status}]")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify EMB/KV latency 55/45 split under Baseline 1 (CPU-only EMB)."
    )
    parser.add_argument(
        "--dataset",
        choices=["kuairand", "amazon", "ml20m", "all"],
        default="all",
        help="Which dataset config to calibrate.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="Save auto-tuned parameters back to config YAML (default: True).",
    )
    parser.add_argument(
        "--no-save",
        dest="save",
        action="store_false",
        help="Do not write tuned parameters back to config YAML.",
    )
    args = parser.parse_args()

    datasets = (
        list(DATASET_CONFIGS.keys()) if args.dataset == "all" else [args.dataset]
    )

    print(
        "\nLatency Calibration — Baseline 1 (CPU-only EMB, PCIe 4.0 x16)\n"
        f"HTOD BW   : {HTOD_BW_GBPS} GB/s\n"
        f"KV hit rate: {KV_HIT_RATE_BASELINE1} (Baseline 1 — no GPU EMB cache)\n"
        f"Samples   : {N_SAMPLES}\n"
        f"Target EMB/(EMB+KV) : [{TARGET_LOW}, {TARGET_HIGH}]\n"
    )

    for ds in datasets:
        calibrate_dataset(ds, DATASET_CONFIGS[ds], save=args.save)

    print("\nCalibration complete.")


if __name__ == "__main__":
    main()
