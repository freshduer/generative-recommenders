"""
run_rl.py -- Train and evaluate PPO agents for GR partition control.

New mode (--hot-pct): KuaiRand flash_event × 4 hot_user_pct values.
Legacy mode (--dataset/--scenario): original multi-dataset setup.

Usage (new):
    python run_rl.py --hot-pct all --mode train
    python run_rl.py --hot-pct all --mode eval

Usage (legacy):
    python run_rl.py --dataset kuairand --scenario flash_event --mode train

Outputs:
    rl/checkpoints/{dataset}_{scenario}_best.pt
    rl/logs/{dataset}_{scenario}_train.csv
    data/metrics/{dataset}/{scenario}/rl_partitioner/metrics.csv
    data/metrics/{dataset}/{scenario}/rl_partitioner/partition_trajectory.csv
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np
import torch

SIMULATOR_DIR = pathlib.Path(__file__).parent
if str(SIMULATOR_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATOR_DIR))

from rl.agent  import ActorCritic, N_EPISODES
from rl.env    import GRPartitionEnv
from rl.train  import train
from simulator.node_simulator import load_window, simulate_window
from simulator.memory_model   import make_memory_models

HOT_PCTS = [0.05, 0.10, 0.20, 0.30]

def hot_pct_to_scenario(pct: float) -> str:
    return f"flash_event_hot{int(round(pct * 100)):02d}"

METRICS_DIR     = SIMULATOR_DIR / "data" / "metrics"
CHECKPOINTS_DIR = SIMULATOR_DIR / "rl" / "checkpoints"

DATASETS  = ["kuairand", "amazon", "ml20m"]
SCENARIOS = ["daytime", "nighttime", "flash_event"]

METRICS_HEADER = [
    "window_id", "n_requests",
    "p50_latency_ms", "p99_latency_ms", "p999_latency_ms",
    "kv_hit_rate", "emb_hit_rate", "emb_partition_ratio",
    "hot_user_ratio", "mean_seq_len", "mean_kv_seq_len", "htod_bytes_total",
]

TRAJ_HEADER = [
    "window_id", "emb_ratio", "action", "delta", "reward",
    "p99_latency_ms", "kv_hit_rate", "emb_hit_rate", "hot_user_ratio",
]


def load_p99_baseline(dataset: str, scenario: str) -> float:
    path = METRICS_DIR / dataset / scenario / "split55" / "p99_baseline.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Baseline not found at {path}. Run run_baselines.py first."
        )
    return float(path.read_text().strip())


def run_train(
    dataset: str, scenario: str, n_episodes: int,
    device_str: str = "cpu", hot_user_pct: float = 0.10,
):
    p99_norm = load_p99_baseline(dataset, scenario)
    print(f"\n[TRAIN] {dataset}/{scenario}  hot_pct={hot_user_pct:.0%}  "
          f"p99_norm={p99_norm:.1f} ms  episodes={n_episodes}  device={device_str}")
    train(
        dataset, scenario, p99_norm,
        n_episodes=n_episodes,
        device_str=device_str,
        hot_user_pct=hot_user_pct,
    )


def run_eval(dataset: str, scenario: str, hot_user_pct: float = 0.10):
    p99_norm  = load_p99_baseline(dataset, scenario)
    ckpt_path = CHECKPOINTS_DIR / f"{dataset}_{scenario}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train the model first."
        )

    print(f"\n[EVAL]  {dataset}/{scenario}  hot_pct={hot_user_pct:.0%}  "
          f"p99_norm={p99_norm:.1f} ms")
    device = torch.device("cpu")
    agent  = ActorCritic().to(device)
    agent.load_state_dict(torch.load(ckpt_path, map_location=device))
    agent.eval()

    env     = GRPartitionEnv(dataset, scenario, p99_norm, hot_user_pct=hot_user_pct)
    obs, _  = env.reset()
    done    = False
    results = []
    traj    = []

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            action, _, _ = agent.get_action(obs_t)
        obs, _, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        results.append(info)
        traj.append({
            "window_id":      info["window_id"],
            "emb_ratio":      info["emb_partition_ratio"],
            "action":         info["action"],
            "delta":          info["delta"],
            "reward":         info["reward"],
            "p99_latency_ms": info["p99_latency_ms"],
            "kv_hit_rate":    info["kv_hit_rate"],
            "emb_hit_rate":   info["emb_hit_rate"],
            "hot_user_ratio": info["hot_user_ratio"],
        })

    out_dir = METRICS_DIR / dataset / scenario / "rl_partitioner"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in METRICS_HEADER})

    with open(out_dir / "partition_trajectory.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJ_HEADER)
        writer.writeheader()
        writer.writerows(traj)

    mean_p99   = float(np.mean([r["p99_latency_ms"] for r in results]))
    mean_ratio = float(np.mean([r["emb_partition_ratio"] for r in results]))
    print(
        f"  mean_p99={mean_p99:.1f} ms  mean_ratio={mean_ratio:.3f}  "
        f"kv_hit={np.mean([r['kv_hit_rate'] for r in results]):.3f}  "
        f"emb_hit={np.mean([r['emb_hit_rate'] for r in results]):.3f}"
    )


def _train_worker(args_tuple):
    dataset, scenario, n_episodes, device_str, hot_user_pct = args_tuple
    try:
        run_train(dataset, scenario, n_episodes, device_str=device_str,
                  hot_user_pct=hot_user_pct)
        return (dataset, scenario, "ok")
    except Exception as e:
        import traceback
        return (dataset, scenario, f"ERROR: {e}\n{traceback.format_exc()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hot-pct", default=None,
        help="hot_user_pct ∈ {0.05, 0.10, 0.20, 0.30, all}  (new sweep mode)",
    )
    parser.add_argument("--dataset",  default="all")
    parser.add_argument("--scenario", default="all")
    parser.add_argument("--mode",     default="train", choices=["train", "eval"])
    parser.add_argument("--episodes", type=int, default=N_EPISODES)
    parser.add_argument("--workers",  type=int, default=4)
    parser.add_argument(
        "--clean", action="store_true",
        help="delete existing training logs before starting",
    )
    args = parser.parse_args()

    if args.hot_pct is not None:
        # New hot_pct sweep mode.
        pcts = HOT_PCTS if args.hot_pct == "all" else [float(args.hot_pct)]
        combos = [
            ("kuairand", hot_pct_to_scenario(pct), pct)
            for pct in pcts
        ]
    else:
        # Legacy mode.
        datasets  = DATASETS  if args.dataset  == "all" else [args.dataset]
        scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
        combos = [(d, s, 0.10) for d in datasets for s in scenarios]

    # --clean: wipe old training logs.
    if args.clean and args.mode == "train":
        logs_dir = SIMULATOR_DIR / "rl" / "logs"
        for d, s, _pct in combos:
            p = logs_dir / f"{d}_{s}_train.csv"
            if p.exists():
                p.unlink()
                print(f"  [clean] removed {p.name}")

    if args.mode == "eval":
        for dataset, scenario, pct in combos:
            run_eval(dataset, scenario, hot_user_pct=pct)
    else:
        try:
            import torch as _torch
            n_gpus = _torch.cuda.device_count()
        except Exception:
            n_gpus = 0
        if n_gpus:
            print(f"  [GPU] {n_gpus} CUDA device(s) detected")

        jobs = [
            (d, s, args.episodes,
             f"cuda:{i % n_gpus}" if n_gpus else "cpu",
             pct)
            for i, (d, s, pct) in enumerate(combos)
        ]
        n_workers = min(args.workers, len(jobs))
        print(f"Training {len(jobs)} models with {n_workers} parallel workers...")
        if n_workers <= 1:
            for job in jobs:
                _train_worker(job)
        else:
            import multiprocessing as mp
            with mp.Pool(processes=n_workers) as pool:
                results = pool.map(_train_worker, jobs)
            for dataset, scenario, status in results:
                print(f"  {dataset}/{scenario}: {status}")

    print("\nAll RL runs complete.")


if __name__ == "__main__":
    main()
