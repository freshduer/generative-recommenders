#!/usr/bin/env python3
"""Run the dense-migration simulator for every dataset / load / policy.

This is CPU-only. Iteration times come from the GPU cost table measured by
profile_cost.py. Output is a single JSON consumed by plot.py.

Default sweep:
  datasets          kuairand, kuairec, recflow
  peak utilization  0.50, 0.70, 0.85
  KV hit target     25% (pool bytes scale with amplification)
  policies          invalidate, fixed, idle, ours
  horizon           one local day, dense publish every hour
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = os.path.join(REPO, "results/paper_figures/eval/dense-migration-cb/data.json")

from costmodel import CostModel
from sim import POLICIES, SimConfig, calibrate_pool, simulate, t_cover, window_stats
from trace import LABELS, load_day, scale_qps, window

MAIN_POLICIES = ("invalidate", "fixed", "idle", "ours")
ABLATION_POLICIES = ("ours_oracle", "ours_noprio", "ours_noaimd", "ours_noupgrade")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost", default=os.path.join(HERE, "cost_model_NVIDIA_GeForce_RTX_4090.json"))
    parser.add_argument("--datasets", default="kuairand,kuairec,recflow")
    parser.add_argument("--utils", default="0.50,0.70,0.85")
    parser.add_argument("--policies", default=",".join(MAIN_POLICIES))
    parser.add_argument("--ablation-policies", default="")
    parser.add_argument("--hit-target", type=float, default=0.25)
    parser.add_argument("--slo-ms", type=float, default=30.0)
    parser.add_argument("--bin-s", type=float, default=60.0)
    parser.add_argument("--quick", action="store_true", help="peak hour plus one off-peak hour only")
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args()


def parse_csv(text: str, cast):
    return [cast(part.strip()) for part in text.split(",") if part.strip()]


def hour_publishes(day_start: float) -> List[float]:
    return [day_start + 3600.0 * h for h in range(24)]


def choose_k(trace, cost, cfg: SimConfig, peak_hour: int, target_util: float) -> float:
    """One unamplified peak-hour sim gives mean service time; k follows from QPS."""
    start = trace.day_start_s + 3600.0 * max(peak_hour - 1, 0)
    stop = trace.day_start_s + 3600.0 * (peak_hour + 1)
    probe = window(trace, start, stop)
    pubs = [p for p in cfg.publish_s if start <= p < stop]
    probe_cfg = SimConfig(
        slo_ms=cfg.slo_ms,
        pool_bytes=cfg.pool_bytes,
        publish_s=pubs,
        seed=cfg.seed,
    )
    result = simulate(probe, cost, POLICIES["idle"], probe_cfg)
    done = ~np.isnan(result.latency_ms)
    if not done.any():
        return 1.0
    # Utilization at k=1 on this window.
    span = max(float(probe.t[-1] - probe.t[0]), 1e-9)
    util1 = result.busy_ms / 1000.0 / span
    if util1 <= 1e-9:
        return 1.0
    return max(1.0, float(target_util / util1))


def timeline(result, start_s: float, end_s: float, bin_s: float, slo_ms: float) -> Dict[str, list]:
    edges = np.arange(start_s, end_s + bin_s, bin_s)
    minutes = ((edges[:-1] + edges[1:]) * 0.5 - start_s) / 60.0
    p99, stale, miss, offered = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = window_stats(result, lo, hi, slo_ms)
        p99.append(row["p99_ms"])
        stale.append(100.0 * row["stale"])
        miss.append(100.0 * row["miss"])
        offered.append(row["n"] / bin_s)
    return {
        "minutes": minutes.astype(float).tolist(),
        "offered_qps": offered,
        "p99_ms": p99,
        "stale_pct": stale,
        "miss_pct": miss,
    }


def run_one(trace, cost, policy_name: str, cfg: SimConfig, t_end: float) -> Dict:
    t0 = time.time()
    result = simulate(trace, cost, POLICIES[policy_name], cfg, t_end=t_end)
    elapsed = time.time() - t0
    day0 = trace.day_start_s
    covers = []
    peaks = []
    for pub in cfg.publish_s:
        if pub < day0 or pub >= t_end:
            continue
        covers.append(t_cover(result, pub, 3600.0, 0.90))
        peaks.append(window_stats(result, pub, min(pub + 600.0, t_end), cfg.slo_ms)["p99_ms"])
    day = window_stats(result, day0, t_end, cfg.slo_ms)
    print(
        f"    {policy_name:16s} {elapsed:6.1f}s  day p99={day['p99_ms']:.2f} ms  "
        f"viol={100 * day['violation']:.2f}%  stale={100 * day['stale']:.1f}%  "
        f"T90={np.nanmedian([c if c is not None else np.nan for c in covers]):.1f} min",
        flush=True,
    )
    return {
        "policy": policy_name,
        "elapsed_s": elapsed,
        "day": day,
        "t90_min": covers,
        "peak5_p99_ms": peaks,
        "publish_log": result.publish_log,
        "stats": result.stats,
        "timeline": timeline(result, day0, min(t_end, day0 + 86400.0), 60.0, cfg.slo_ms),
    }


def main() -> str:
    args = parse_args()
    cost = CostModel(args.cost)
    print(f"cost {cost.gpu}  refit prefill |err|={cost.models['prefill'].get('fit_median_abs_rel_err')}", flush=True)
    datasets = parse_csv(args.datasets, str)
    utils = parse_csv(args.utils, float)
    policies = parse_csv(args.policies, str)
    ablations = parse_csv(args.ablation_policies, str) if args.ablation_policies else []
    payload = {
        "schema": "dense-migration-cb-v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": cost.gpu,
        "cost_path": os.path.basename(args.cost),
        "slo_ms": args.slo_ms,
        "hit_target": args.hit_target,
        "model": cost.payload["model"],
        "cost_fit": {k: cost.models[k] for k in cost.models},
        "datasets": [],
    }
    for key in datasets:
        base = load_day(key)
        qps = base.natural_qps_by_hour()
        peak_hour = int(np.argmax(qps))
        off_hour = int(np.argmin(qps))
        pool1, hit1 = calibrate_pool(base, cost, args.hit_target, base.day_start_s)
        print(
            f"{LABELS[key]} users={base.n_base_users} visits={base.n} "
            f"peak_hour={peak_hour} qps={qps[peak_hour]:.2f}  "
            f"pool@1x={pool1/1e9:.2f} GB hit={hit1:.3f}",
            flush=True,
        )
        ds = {
            "key": key,
            "label": LABELS[key],
            "n_base_users": base.n_base_users,
            "n_base_visits": base.n,
            "hourly_qps": qps.astype(float).tolist(),
            "peak_hour": peak_hour,
            "off_hour": off_hour,
            "pool_gb_1x": pool1 / 1e9,
            "hit_1x": hit1,
            "loads": [],
        }
        for util in utils:
            cfg0 = SimConfig(slo_ms=args.slo_ms, pool_bytes=pool1, publish_s=hour_publishes(base.day_start_s))
            k = choose_k(base, cost, cfg0, peak_hour, util)
            cfg = SimConfig(
                slo_ms=args.slo_ms,
                pool_bytes=pool1,
                publish_s=hour_publishes(base.day_start_s),
                seed=7,
            )
            if args.quick:
                t0 = max(base.day_start_s + 3600.0 * peak_hour - 900.0, 0.0)
                t1 = base.day_start_s + 3600.0 * (peak_hour + 1)
                src = window(base, t0, t1)
                cfg.publish_s = [base.day_start_s + 3600.0 * peak_hour]
                t_end = t1
            else:
                src = base
                t_end = base.day_start_s + 86400.0
            amp = scale_qps(src, k, seed=abs(hash((key, util))) % 10_000)
            print(f"  util={util:.2f}  k={k:.1f}  visits={amp.n}  pool={cfg.pool_bytes/1e9:.1f} GB", flush=True)
            runs = [run_one(amp, cost, name, cfg, t_end) for name in policies]
            extra = [run_one(amp, cost, name, cfg, t_end) for name in ablations] if util == utils[len(utils) // 2] else []
            ds["loads"].append(
                {
                    "target_util": util,
                    "k": k,
                    "n_visits": amp.n,
                    "n_users": int(np.unique(amp.user).size),
                    "pool_gb": cfg.pool_bytes / 1e9,
                    "runs": runs,
                    "ablations": extra,
                }
            )
        payload["datasets"].append(ds)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(payload, handle)
            handle.write("\n")
    print(args.out, flush=True)
    return args.out


if __name__ == "__main__":
    main()
