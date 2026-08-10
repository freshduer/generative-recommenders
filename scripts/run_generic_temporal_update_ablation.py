#!/usr/bin/env python3
"""Run update-frequency policies on a prepared chronological HSTU artifact."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)


def load_script(name: str, filename: str):
    path = os.path.join(REPO_ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_online = load_script(
    "generic_temporal_online_helpers",
    "run_kuairand_hourly_dense_online_ablation.py",
)
build_hstu = _online.build_hstu
deterministic_subset = _online.deterministic_subset
drift_l2 = _online.drift_l2
make_examples_for_window = _online.make_examples_for_window
sampled_metrics = _online.sampled_metrics
set_trainable = _online.set_trainable
set_seed = _online.set_seed
snapshot = _online.snapshot
split_params = _online.split_params
train_window = _online.train_window

POLICIES = ("freeze_all", "emb_micro", "emb_micro_dense_macro", "joint_micro")


def weighted_mean(rows: List[Dict[str, Any]], key: str) -> float:
    total = sum(float(row["n_eval"]) for row in rows)
    return (
        sum(float(row[key]) * float(row["n_eval"]) for row in rows) / total
        if total
        else 0.0
    )


def configure(
    policy: str,
    window_index: int,
    dense_update_windows: int,
    emb_params,
    dense_params,
) -> bool:
    if policy == "freeze_all":
        set_trainable(emb_params, False)
        set_trainable(dense_params, False)
        return False
    set_trainable(emb_params, True)
    if policy == "joint_micro":
        dense_active = True
    elif policy == "emb_micro":
        dense_active = False
    elif policy == "emb_micro_dense_macro":
        dense_active = (window_index + 1) % dense_update_windows == 0
    else:
        raise ValueError(policy)
    set_trainable(dense_params, dense_active)
    return dense_active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--window-minutes", type=int, required=True)
    parser.add_argument("--dense-update-windows", type=int, default=12)
    parser.add_argument("--max-windows", type=int, default=864)
    parser.add_argument("--train-examples-per-window", type=int, default=256)
    parser.add_argument("--eval-examples-per-window", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-lr", type=float, default=1e-4)
    parser.add_argument("--dense-lr", type=float, default=1e-5)
    parser.add_argument("--num-negatives-train", type=int, default=2048)
    parser.add_argument("--num-negatives-eval", type=int, default=999)
    parser.add_argument("--softmax-temperature", type=float, default=0.05)
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--n-blocks", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy_dir = os.path.join(args.output_dir, args.policy)
    os.makedirs(policy_dir, exist_ok=True)
    artifact = torch.load(args.artifact, map_location="cpu", weights_only=False)
    if artifact.get("version") != 1:
        raise ValueError("unsupported artifact")
    num_items = int(artifact["num_items"])
    max_seq_len = int(artifact["max_seq_len"])
    events_tensor = artifact["online_events"]
    events = pd.DataFrame(
        events_tensor.numpy(), columns=["user_id", "item_id", "time_ms"]
    ).rename(columns={"item_id": "mapped_item"})
    start_ms = int(events.time_ms.min())
    window_ms = args.window_minutes * 60 * 1000
    events["window_index"] = ((events.time_ms - start_ms) // window_ms).astype(
        "int64"
    )
    events = events[events.window_index < args.max_windows].copy()
    events = events.rename(columns={"mapped_item": "item_id"})

    model = build_hstu(
        num_items=num_items,
        max_seq=max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    emb_params, dense_params = split_params(model)
    emb_reference = snapshot(emb_params)
    dense_reference = snapshot(dense_params)
    optimizer = None
    if args.policy != "freeze_all":
        optimizer = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": args.emb_lr},
                {"params": dense_params, "lr": args.dense_lr},
            ],
            weight_decay=0.0,
        )
    train_negatives = min(args.num_negatives_train, max(num_items - 1, 1))
    eval_negatives = min(args.num_negatives_eval, max(num_items - 1, 1))
    loss_module = SampledSoftmaxLoss(
        num_to_sample=train_negatives,
        softmax_temperature=args.softmax_temperature,
        model=model,
    ).to(device)
    negative_sampler = LocalNegativesSampler(
        num_items=num_items,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    histories = {
        int(uid): list(pairs)[-max_seq_len:]
        for uid, pairs in artifact["anchor_histories"].items()
    }

    rows: List[Dict[str, Any]] = []
    total_steps = 0
    dense_active_windows = 0
    metrics_path = os.path.join(policy_dir, "window_metrics.jsonl")
    with open(metrics_path, "w") as output:
        for absolute_window, group in events.groupby("window_index", sort=True):
            absolute_window = int(absolute_window)
            examples = make_examples_for_window(group, histories, max_seq_len)
            if not examples:
                continue
            eval_examples = deterministic_subset(
                examples,
                args.eval_examples_per_window,
                args.seed + absolute_window * 2 + 1,
            )
            train_examples = deterministic_subset(
                examples,
                args.train_examples_per_window,
                args.seed + absolute_window * 2 + 2,
            )
            metrics = sampled_metrics(
                model,
                eval_examples,
                max_seq_len,
                num_items,
                eval_negatives,
                args.seed + absolute_window * 17 + 3,
                device,
            )
            dense_active = configure(
                args.policy,
                absolute_window,
                args.dense_update_windows,
                emb_params,
                dense_params,
            )
            dense_active_windows += int(dense_active)
            loss, steps = train_window(
                model,
                optimizer,
                loss_module,
                negative_sampler,
                train_examples,
                args.batch_size,
                max_seq_len,
                device,
            )
            total_steps += steps
            row = {
                "window_index": absolute_window,
                "elapsed_windows": absolute_window + 1,
                "elapsed_time_hours": (
                    (absolute_window + 1) * args.window_minutes / 60.0
                ),
                "window_events": len(group),
                "n_train_examples": len(train_examples),
                "dense_active": dense_active,
                "train_loss": loss,
                "optimizer_steps": steps,
                **metrics,
            }
            rows.append(row)
            output.write(json.dumps(row) + "\n")
            output.flush()
            if absolute_window == 0 or (
                absolute_window + 1
            ) % args.dense_update_windows == 0:
                print(
                    f"[{artifact['dataset']}:{args.policy}] "
                    f"window={absolute_window + 1} HR={row['sampled_hr@10']:.4f} "
                    f"dense={dense_active}",
                    flush=True,
                )

    summary = {
        "dataset": artifact["dataset"],
        "policy": args.policy,
        "n_windows": len(rows),
        "n_eval": int(sum(row["n_eval"] for row in rows)),
        "sampled_hr@10": weighted_mean(rows, "sampled_hr@10"),
        "sampled_ndcg@10": weighted_mean(rows, "sampled_ndcg@10"),
        "sampled_mrr": weighted_mean(rows, "sampled_mrr"),
        "window_minutes": args.window_minutes,
        "dense_update_windows": args.dense_update_windows,
        "dense_update_minutes": (
            args.window_minutes * args.dense_update_windows
            if args.policy == "emb_micro_dense_macro"
            else (args.window_minutes if args.policy == "joint_micro" else None)
        ),
        "total_optimizer_steps": total_steps,
        "dense_active_windows": dense_active_windows,
        "emb_drift_l2": drift_l2(emb_params, emb_reference),
        "dense_drift_l2": drift_l2(dense_params, dense_reference),
        "artifact_meta": artifact["meta"],
        "args": vars(args),
    }
    with open(os.path.join(policy_dir, "summary.json"), "w") as output:
        json.dump(summary, output, indent=2)

    if rows:
        x = [row["elapsed_windows"] for row in rows]
        values = [row["sampled_hr@10"] for row in rows]
        rolling = [
            float(np.mean(values[max(0, index - 11) : index + 1]))
            for index in range(len(values))
        ]
        fig, axis = plt.subplots(figsize=(8, 4))
        axis.plot(x, rolling)
        axis.set_xlabel("Elapsed micro-windows")
        axis.set_ylabel("Sampled HR@10 (12-window rolling)")
        axis.set_title(f"{artifact['dataset']} — {args.policy}")
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(policy_dir, "quality.png"), dpi=140)
        plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
