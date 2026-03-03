"""
run_baselines.py -- Run B1 / B2 / B2.5 static baselines.

Baseline definitions
--------------------
B1  cpu_emb    — Mooncake scheduling, no GPU EMB cache (all from CPU)
B2  split55    — Mooncake scheduling, fixed emb_ratio=0.55
B2.5 split55_gr — GR-aware scheduling, fixed emb_ratio=0.55

Clean ablation:
  B1  vs B2    isolates EMB cache effect    (same Mooncake scheduling)
  B2  vs B2.5  isolates scheduling effect   (same emb_ratio=0.55)
  B2.5 vs B3   isolates dynamic partition   (handled by run_rl.py)

Usage (3-dataset experiment):
    python run_baselines.py --dataset all
    python run_baselines.py --dataset kuairand --scenario flash_event

Usage (hot_pct sweep on KuaiRand):
    python run_baselines.py --hot-pct all
    python run_baselines.py --hot-pct 0.10

Outputs per run:
    data/metrics/{dataset}/{scenario}/{mode}/metrics.csv       (240 rows)
    data/metrics/{dataset}/{scenario}/{mode}/p99_baseline.txt
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

SIMULATOR_DIR = pathlib.Path(__file__).parent
if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_DIR))

from simulator.memory_model   import make_memory_models, mode_to_scheduling
from simulator.node_simulator import load_window, simulate_window

METRICS_DIR = SIMULATOR_DIR / "data" / "metrics"

DATASETS  = ["kuairand", "amazon", "ml20m"]
SCENARIOS = ["daytime", "nighttime", "flash_event"]

# All three static baselines
MODES = ["cpu_emb", "split55", "split55_gr"]

# emb_ratio for MemoryModel at construction.
# cpu_emb: ratio=0.55 keeps KV capacity identical to B2 (since _sim_gpu
# bypasses the LRU cache for cpu_emb mode, only KV model uses this value).
INITIAL_RATIOS = {
    "cpu_emb":    0.55,
    "split55":    0.55,
    "split55_gr": 0.55,
}

# hot_pct sweep helpers (KuaiRand flash_event_hotXX scenarios)
HOT_PCTS = [0.05, 0.10, 0.20, 0.30]

def hot_pct_to_scenario(pct: float) -> str:
    return f"flash_event_hot{int(round(pct * 100)):02d}"


METRICS_HEADER = [
    "window_id", "n_requests",
    "p50_latency_ms", "p99_latency_ms", "p999_latency_ms",
    "kv_hit_rate", "emb_hit_rate", "emb_partition_ratio",
    "hot_user_ratio", "mean_seq_len", "mean_kv_seq_len", "htod_bytes_total",
]


def run_one(
    dataset:      str,
    scenario:     str,
    mode:         str,
    hot_user_pct: float = 0.10,
) -> float:
    """Run one (dataset, scenario, mode) baseline. Returns mean p99 latency."""
    out_dir = METRICS_DIR / dataset / scenario / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    ratio      = INITIAL_RATIOS[mode]
    scheduling = mode_to_scheduling(mode)
    models     = make_memory_models(
        ratio, hot_user_pct=hot_user_pct, scheduling=scheduling
    )
    results = []

    for w in tqdm(range(240), desc=f"{dataset}/{scenario}/{mode}", leave=False):
        window_df = load_window(dataset, scenario, w)
        metrics   = simulate_window(window_df, models, mode)
        results.append(metrics)

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in METRICS_HEADER})

    p99_baseline = float(np.mean([r["p99_latency_ms"] for r in results]))
    with open(out_dir / "p99_baseline.txt", "w") as f:
        f.write(f"{p99_baseline:.6f}\n")

    print(
        f"  {dataset:12s} {scenario:22s} {mode:12s}  "
        f"mean_p99={p99_baseline:.1f} ms"
    )
    return p99_baseline


def _worker(args_tuple):
    return run_one(*args_tuple)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hot-pct", default=None,
        help="hot_user_pct ∈ {0.05, 0.10, 0.20, 0.30, all}  (KuaiRand sweep mode)",
    )
    parser.add_argument("--dataset",  default="all")
    parser.add_argument("--scenario", default="all")
    args = parser.parse_args()

    if args.hot_pct is not None:
        pcts   = HOT_PCTS if args.hot_pct == "all" else [float(args.hot_pct)]
        combos = [
            ("kuairand", hot_pct_to_scenario(pct), mode, pct)
            for pct in pcts
            for mode in MODES
        ]
    else:
        datasets  = DATASETS  if args.dataset  == "all" else [args.dataset]
        scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
        combos = [
            (d, s, m, 0.10)
            for d in datasets
            for s in scenarios
            for m in MODES
        ]

    total   = len(combos)
    workers = min(total, os.cpu_count() or 4)
    print(f"Running baselines: {total} combos, {workers} parallel workers")
    print(f"  Modes: {MODES}")
    print()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker, combo): combo for combo in combos}
        done = 0
        for f in as_completed(futs):
            combo = futs[f]
            try:
                f.result()
            except Exception as e:
                print(f"  ERROR {combo}: {e}")
            done += 1
            print(f"  [{done}/{total}] {combo[0]}/{combo[1]}/{combo[2]} done")

    print("\nAll baseline runs complete.")


if __name__ == "__main__":
    main()
