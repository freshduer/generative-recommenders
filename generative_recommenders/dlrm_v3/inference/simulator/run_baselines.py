"""
run_baselines.py -- Run B1 / B2 / B2.5 / B4 static baselines.

Baseline definitions
--------------------
B1  cpu_emb    — Mooncake scheduling, no GPU EMB cache (all from CPU)
B2  split55    — Mooncake scheduling, fixed emb_ratio=0.55
B2.5 split55_gr — GR-aware scheduling, fixed emb_ratio=0.55
B4  user_aware — User-Aware scoring scheduler (Algorithm 1), emb_ratio=0.55

Clean ablation:
  B1  vs B2    isolates EMB cache effect    (same Mooncake scheduling)
  B2  vs B2.5  isolates scheduling effect   (same emb_ratio=0.55)
  B2.5 vs B3   isolates dynamic partition   (handled by run_rl.py)
  B2.5 vs B4   isolates user-aware scoring  (same fixed emb_ratio=0.55)

Usage (3-dataset experiment):
    python run_baselines.py --dataset all
    python run_baselines.py --dataset kuairand --scenario flash_event
    python run_baselines.py --dataset kuairand --mode user_aware

Usage (hot_pct sweep on KuaiRand):
    python run_baselines.py --hot-pct all
    python run_baselines.py --hot-pct 0.10

User-Aware tuning:
    python run_baselines.py --dataset kuairand --mode user_aware \\
        --alpha 5.0 --beta 3.0 --gamma 2.0 --tau 0.80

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
from simulator.scheduler      import UserAwareScheduler

METRICS_DIR = SIMULATOR_DIR / "data" / "metrics"

DATASETS  = ["kuairand", "amazon", "ml20m"]
SCENARIOS = ["daytime", "nighttime", "flash_event"]

# All four static baselines (B1 / B2 / B2.5 / B4)
MODES = ["cpu_emb", "split55", "split55_gr", "user_aware"]

# emb_ratio for MemoryModel at construction.
# cpu_emb: ratio=0.55 keeps KV capacity identical to B2 (since _sim_gpu
# bypasses the LRU cache for cpu_emb mode, only KV model uses this value).
INITIAL_RATIOS = {
    "cpu_emb":    0.55,
    "split55":    0.55,
    "split55_gr": 0.55,
    "user_aware": 0.55,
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


def _detect_item_routing(dataset: str, scenario: str) -> bool:
    """
    Return True if the trace for this (dataset, scenario) has item_0 columns
    (old-format trace with explicit item IDs for GR-Aware item routing).

    GR-Aware routes cold users by item_0 % N_GPU only when item_0 is present.
    Without it, all users are routed by user_id hash — identical to Mooncake.
    In that case, the GR-Aware memory model should use Mooncake KV hit rates
    rather than the optimistic GR-Aware rates (which assume hot/cold isolation).
    """
    sample_path = (
        METRICS_DIR.parent / "traces" / dataset / scenario / "window_000.parquet"
    )
    if not sample_path.exists():
        return False
    import pandas as pd
    df = pd.read_parquet(sample_path, columns=None)
    return "item_0" in df.columns


def run_one(
    dataset:      str,
    scenario:     str,
    mode:         str,
    hot_user_pct: float = 0.10,
    alpha:        float = 5.0,
    beta:         float = 3.0,
    gamma:        float = 2.0,
    tau:          float = 0.80,
) -> float:
    """Run one (dataset, scenario, mode) baseline. Returns mean p99 latency."""
    out_dir = METRICS_DIR / dataset / scenario / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    ratio      = INITIAL_RATIOS.get(mode, 0.55)
    scheduling = mode_to_scheduling(mode)

    # GR-Aware relies on item_0-based cold routing for hot/cold KV isolation.
    # New-format traces lack item_0, so GR-Aware falls back to user_id hash for
    # ALL users — identical to Mooncake.  Use Mooncake KV rates in that case.
    if mode == "split55_gr" and not _detect_item_routing(dataset, scenario):
        scheduling = "mooncake"

    models     = make_memory_models(
        ratio, hot_user_pct=hot_user_pct, scheduling=scheduling
    )

    # Instantiate UserAwareScheduler for B4; None for all other modes.
    scheduler: UserAwareScheduler | None = None
    if mode == "user_aware":
        scheduler = UserAwareScheduler(
            alpha      = alpha,
            beta       = beta,
            gamma      = gamma,
            tau        = tau,
            emb_ratio  = ratio,
        )

    results = []

    for w in tqdm(range(240), desc=f"{dataset}/{scenario}/{mode}", leave=False):
        window_df = load_window(dataset, scenario, w)
        if scheduler is not None:
            scheduler.reset_window()
        metrics   = simulate_window(window_df, models, mode, scheduler=scheduler)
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
    """Unpack (dataset, scenario, mode, hot_pct, alpha, beta, gamma, tau)."""
    return run_one(*args_tuple)


def main():
    parser = argparse.ArgumentParser(
        description="Run static-baseline simulations (B1 / B2 / B2.5 / B4).",
    )
    parser.add_argument(
        "--hot-pct", default=None,
        help="hot_user_pct ∈ {0.05, 0.10, 0.20, 0.30, all}  (KuaiRand sweep mode)",
    )
    parser.add_argument("--dataset",      default="all",
                        help="Dataset name or 'all'.")
    parser.add_argument("--scenario",     default="all",
                        help="Scenario name or 'all'.")
    parser.add_argument("--mode",         default="all",
                        help="Mode name or 'all'.  E.g. user_aware.")
    parser.add_argument("--hot-user-pct", default=0.10, type=float,
                        help="Fraction of hot users (default 0.10).")

    # User-Aware scheduler weights (only used when mode includes 'user_aware').
    parser.add_argument("--alpha", default=5.0, type=float,
                        help="KV hit weight α for user_aware scorer (default 5.0).")
    parser.add_argument("--beta",  default=3.0, type=float,
                        help="EMB hit weight β for user_aware scorer (default 3.0).")
    parser.add_argument("--gamma", default=2.0, type=float,
                        help="Load penalty weight γ for user_aware scorer (default 2.0).")
    parser.add_argument("--tau",   default=1.2, type=float,
                        help="Load threshold τ for soft-affinity fallback (default 1.2).")

    args = parser.parse_args()

    # Resolve which modes to run.
    modes = MODES if args.mode == "all" else [args.mode]

    if args.hot_pct is not None:
        pcts   = HOT_PCTS if args.hot_pct == "all" else [float(args.hot_pct)]
        combos = [
            ("kuairand", hot_pct_to_scenario(pct), mode,
             pct, args.alpha, args.beta, args.gamma, args.tau)
            for pct in pcts
            for mode in modes
        ]
    else:
        datasets  = DATASETS  if args.dataset  == "all" else [args.dataset]
        scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
        combos = [
            (d, s, m, args.hot_user_pct,
             args.alpha, args.beta, args.gamma, args.tau)
            for d in datasets
            for s in scenarios
            for m in modes
        ]

    total   = len(combos)
    workers = min(total, os.cpu_count() or 4)
    print(f"Running baselines: {total} combos, {workers} parallel workers")
    print(f"  Modes: {modes}")
    if "user_aware" in modes:
        print(f"  user_aware weights: α={args.alpha} β={args.beta} γ={args.gamma} τ={args.tau}")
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
