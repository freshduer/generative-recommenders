#!/usr/bin/env python3
"""
Chronological Monolith-style update-frequency ablation on KuaiRand.

The anchor is trained only on Apr 8--21. The online stream is Apr 22--May 8.
Every event is evaluated before it can be used for training (prequential
evaluation), so no future feedback leaks into a metric.

Policies:
  freeze_all          no online updates
  emb_5m              embedding update every 5-minute window; dense frozen
  emb_5m_dense_1h     embedding every window; dense active once per hour
  joint_5m            embedding and dense active every window (oracle cadence)

The default run covers the first 72 online hours. Within each 5-minute window,
the same deterministic train/eval examples and sampled negatives are used for
all policies.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)
from kuairand_temporal_common import (
    DEFAULT_ONLINE_LOG,
    load_clicks,
    load_manifest,
    mapped_sequences,
)


def load_script(name: str, filename: str):
    path = os.path.join(REPO_ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_train = load_script("hourly_dense_train", "train_kuairand_hstu_b5_full.py")
build_hstu = _train.build_hstu
collate_batch = _train.collate_batch
set_seed = _train.set_seed

POLICIES = ("freeze_all", "emb_5m", "emb_5m_dense_1h", "joint_5m")


def file_md5(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def split_params(
    model: torch.nn.Module,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    emb, dense = [], []
    for name, param in model.named_parameters():
        (emb if "item_emb" in name else dense).append(param)
    return emb, dense


def set_trainable(params: Sequence[torch.nn.Parameter], value: bool) -> None:
    for param in params:
        param.requires_grad = value


def snapshot(params: Sequence[torch.nn.Parameter]) -> List[torch.Tensor]:
    return [param.detach().float().cpu().clone() for param in params]


def drift_l2(
    params: Sequence[torch.nn.Parameter], reference: Sequence[torch.Tensor]
) -> float:
    total = 0.0
    for param, ref in zip(params, reference):
        delta = param.detach().float().cpu() - ref
        total += float(delta.square().sum())
    return total**0.5


def make_examples_for_window(
    events,
    histories: Dict[int, List[Tuple[int, int]]],
    max_seq_len: int,
) -> List[Dict[str, Any]]:
    """Create next-item examples, then reveal each event to user history."""
    examples: List[Dict[str, Any]] = []
    for event in events.itertuples(index=False):
        uid = int(event.user_id)
        item_id = int(event.item_id)
        event_ts = int(event.time_ms)
        history = histories.setdefault(uid, [])
        if len(history) >= 3:
            kept = history[-max_seq_len:]
            examples.append(
                {
                    "user_id": uid,
                    "history": [item for item, _ts in kept],
                    "history_ts": [ts for _item, ts in kept],
                    "target": item_id,
                }
            )
        history.append((item_id, event_ts))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
    return examples


def deterministic_subset(
    examples: Sequence[Dict[str, Any]], n: int, seed: int
) -> List[Dict[str, Any]]:
    if len(examples) <= n:
        return list(examples)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(examples), size=n, replace=False)
    return [examples[int(index)] for index in indices]


@torch.no_grad()
def sampled_metrics(
    model,
    examples: Sequence[Dict[str, Any]],
    max_seq_len: int,
    num_items: int,
    num_negatives: int,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    if not examples:
        return {"n_eval": 0.0, "sampled_hr@10": 0.0, "sampled_ndcg@10": 0.0}
    model.eval()
    batch = collate_batch(list(examples), max_seq_len, device)
    past_ids = batch["past_ids"]
    past_ts = batch["past_ts"]
    lengths = batch["lengths"]
    targets = batch["targets"]
    emb = model.get_item_embeddings(past_ids)
    users = model.encode(
        past_lengths=lengths,
        past_ids=past_ids,
        past_embeddings=emb,
        past_payloads={"timestamps": past_ts},
    )
    users = F.normalize(users.float(), dim=-1)

    rng = np.random.default_rng(seed)
    target_np = targets.cpu().numpy()
    negatives = rng.integers(
        1, num_items + 1, size=(len(examples), num_negatives), dtype=np.int64
    )
    duplicate = negatives == target_np[:, None]
    negatives[duplicate] = (negatives[duplicate] % num_items) + 1
    candidate_ids = np.concatenate([target_np[:, None], negatives], axis=1)
    candidate_ids_t = torch.as_tensor(candidate_ids, dtype=torch.long, device=device)
    candidate_emb = F.normalize(
        model._embedding_module._item_emb(candidate_ids_t).float(), dim=-1
    )
    scores = torch.einsum("bd,bkd->bk", users, candidate_emb)
    ranks = 1 + (scores[:, 1:] >= scores[:, :1]).sum(dim=1)
    ranks_f = ranks.float()
    return {
        "n_eval": float(ranks.numel()),
        "sampled_mrr": float((1.0 / ranks_f).mean()),
        "sampled_hr@10": float((ranks <= 10).float().mean()),
        "sampled_ndcg@10": float(
            torch.where(
                ranks <= 10,
                1.0 / torch.log2(ranks_f + 1.0),
                torch.zeros_like(ranks_f),
            ).mean()
        ),
        "mean_sampled_rank": float(ranks_f.mean()),
    }


def supervision_forward(model, loss_module, negative_sampler, batch) -> torch.Tensor:
    past_ids = batch["past_ids"].clone()
    past_ts = batch["past_ts"].clone()
    lengths = batch["lengths"]
    _, width = past_ids.shape
    target_pos = lengths.clamp(max=width - 1)
    past_ids.scatter_(1, target_pos.view(-1, 1), batch["targets"].view(-1, 1))
    last_ts = past_ts.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
    past_ts.scatter_(1, target_pos.view(-1, 1), last_ts + 1)
    supervised_lengths = (lengths + 1).clamp(max=width)

    input_emb = model.get_item_embeddings(past_ids)
    sequence_emb = model(
        past_lengths=supervised_lengths,
        past_ids=past_ids,
        past_embeddings=input_emb,
        past_payloads={"timestamps": past_ts},
    )
    negative_sampler._item_emb = model._embedding_module._item_emb
    mask = past_ids[:, 1:] != 0
    loss, _ = loss_module(
        lengths=supervised_lengths,
        output_embeddings=sequence_emb[:, :-1, :],
        supervision_ids=past_ids[:, 1:],
        supervision_embeddings=input_emb[:, 1:, :],
        supervision_weights=mask.float(),
        negatives_sampler=negative_sampler,
        timestamps=past_ts,
    )
    return loss


def train_window(
    model,
    optimizer,
    loss_module,
    negative_sampler,
    examples: Sequence[Dict[str, Any]],
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[float, int]:
    if optimizer is None or not examples:
        return 0.0, 0
    model.train()
    losses = []
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start : start + batch_size])
        if len(chunk) < 2:
            continue
        batch = collate_batch(chunk, max_seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        loss = supervision_forward(model, loss_module, negative_sampler, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [param for param in model.parameters() if param.requires_grad], 1.0
        )
        optimizer.step()
        losses.append(float(loss.detach()))
    return (float(np.mean(losses)) if losses else 0.0), len(losses)


def configure_window_policy(
    policy: str,
    window_index: int,
    windows_per_dense_update: int,
    emb_params: Sequence[torch.nn.Parameter],
    dense_params: Sequence[torch.nn.Parameter],
) -> bool:
    if policy == "freeze_all":
        set_trainable(emb_params, False)
        set_trainable(dense_params, False)
        return False
    set_trainable(emb_params, True)
    if policy == "joint_5m":
        dense_active = True
    elif policy == "emb_5m":
        dense_active = False
    elif policy == "emb_5m_dense_1h":
        dense_active = (window_index + 1) % windows_per_dense_update == 0
    else:
        raise ValueError(policy)
    set_trainable(dense_params, dense_active)
    return dense_active


def weighted_mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    total_n = sum(float(row["n_eval"]) for row in rows)
    if total_n <= 0:
        return 0.0
    return sum(float(row[key]) * float(row["n_eval"]) for row in rows) / total_n


def plot_results(output_dir: str, rows: Sequence[Mapping[str, Any]], policy: str) -> None:
    if not rows:
        return
    hours = [float(row["elapsed_hours"]) for row in rows]
    hr = [float(row["sampled_hr@10"]) for row in rows]
    ndcg = [float(row["sampled_ndcg@10"]) for row in rows]
    smooth = 12

    def rolling(values: Sequence[float]) -> List[float]:
        return [
            float(np.mean(values[max(0, idx - smooth + 1) : idx + 1]))
            for idx in range(len(values))
        ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hours, rolling(hr), label="1h rolling")
    axes[0].set_ylabel("Sampled HR@10")
    axes[1].plot(hours, rolling(ndcg), color="C1", label="1h rolling")
    axes[1].set_ylabel("Sampled NDCG@10")
    for axis in axes:
        axis.set_xlabel("Online elapsed hours")
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.suptitle(policy)
    fig.tight_layout()
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    fig.savefig(
        os.path.join(output_dir, "plots", f"{policy}_online_quality.png"), dpi=140
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=(
            "results/freshness_sidecar/kuairand_temporal_anchor/"
            "temporal_manifest.json"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "results/freshness_sidecar/kuairand_temporal_anchor/"
            "checkpoint_best.pt"
        ),
    )
    parser.add_argument("--online-log", default=DEFAULT_ONLINE_LOG)
    parser.add_argument(
        "--output-dir",
        default="results/dense_timescale_ablation/kuairand_hourly_v1",
    )
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--n-blocks", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--window-minutes", type=int, default=5)
    parser.add_argument("--dense-update-minutes", type=int, default=60)
    parser.add_argument("--max-hours", type=int, default=72)
    parser.add_argument("--train-examples-per-window", type=int, default=256)
    parser.add_argument("--eval-examples-per-window", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-lr", type=float, default=1e-4)
    parser.add_argument("--dense-lr", type=float, default=1e-5)
    parser.add_argument("--num-negatives-train", type=int, default=2048)
    parser.add_argument("--num-negatives-eval", type=int, default=999)
    parser.add_argument("--softmax-temperature", type=float, default=0.05)
    args = parser.parse_args()

    if args.dense_update_minutes % args.window_minutes != 0:
        raise ValueError("dense-update-minutes must be divisible by window-minutes")
    windows_per_dense_update = args.dense_update_minutes // args.window_minutes
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy_dir = os.path.join(args.output_dir, args.policy)
    os.makedirs(policy_dir, exist_ok=True)

    item2id, meta = load_manifest(args.manifest)
    num_items = int(meta["num_items"])
    max_seq_len = int(meta["max_seq_len"])
    users = [int(uid) for uid in meta["user_ids"]]
    anchor_df = load_clicks(
        str(meta["anchor_log"]), max_rows=int(meta.get("anchor_max_rows", 0))
    )
    online_df = load_clicks(args.online_log)
    anchor_seqs, anchor_oov = mapped_sequences(anchor_df, item2id, users)
    user_set = set(users)
    online_df = online_df[online_df.user_id.isin(user_set)].copy()
    online_df["item_id"] = online_df.video_id.map(item2id)
    online_oov = int(online_df.item_id.isna().sum())
    online_df = online_df[online_df.item_id.notna()].copy()
    online_df["item_id"] = online_df.item_id.astype("int64")
    online_df = online_df.sort_values(["time_ms", "_row_order"], kind="stable")
    start_ms = int(online_df.time_ms.min())
    end_ms = start_ms + args.max_hours * 60 * 60 * 1000
    online_df = online_df[online_df.time_ms < end_ms].copy()
    window_ms = args.window_minutes * 60 * 1000
    online_df["window_index"] = ((online_df.time_ms - start_ms) // window_ms).astype(
        "int64"
    )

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
    emb_ref = snapshot(emb_params)
    dense_ref = snapshot(dense_params)

    optimizer = None
    if args.policy != "freeze_all":
        optimizer = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": args.emb_lr},
                {"params": dense_params, "lr": args.dense_lr},
            ],
            weight_decay=0.0,
        )
    loss_module = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives_train,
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

    histories: Dict[int, List[Tuple[int, int]]] = {
        uid: list(events)[-max_seq_len:] for uid, events in anchor_seqs.items()
    }
    rows: List[Dict[str, Any]] = []
    jsonl_path = os.path.join(policy_dir, "window_metrics.jsonl")
    total_optimizer_steps = 0
    dense_active_windows = 0
    with open(jsonl_path, "w") as output:
        for window_index, events in online_df.groupby("window_index", sort=True):
            window_index = int(window_index)
            examples = make_examples_for_window(events, histories, max_seq_len)
            if not examples:
                continue
            eval_examples = deterministic_subset(
                examples,
                args.eval_examples_per_window,
                args.seed + window_index * 2 + 1,
            )
            train_examples = deterministic_subset(
                examples,
                args.train_examples_per_window,
                args.seed + window_index * 2 + 2,
            )
            metrics = sampled_metrics(
                model,
                eval_examples,
                max_seq_len,
                num_items,
                args.num_negatives_eval,
                args.seed + window_index * 17 + 3,
                device,
            )
            dense_active = configure_window_policy(
                args.policy,
                window_index,
                windows_per_dense_update,
                emb_params,
                dense_params,
            )
            dense_active_windows += int(dense_active)
            loss, optimizer_steps = train_window(
                model,
                optimizer,
                loss_module,
                negative_sampler,
                train_examples,
                args.batch_size,
                max_seq_len,
                device,
            )
            total_optimizer_steps += optimizer_steps
            row = {
                "window_index": window_index,
                "elapsed_hours": (window_index + 1) * args.window_minutes / 60.0,
                "window_events": len(events),
                "n_train_examples": len(train_examples),
                "dense_active": dense_active,
                "train_loss": loss,
                "optimizer_steps": optimizer_steps,
                "total_optimizer_steps": total_optimizer_steps,
                **metrics,
            }
            rows.append(row)
            output.write(json.dumps(row) + "\n")
            output.flush()
            if window_index == 0 or (window_index + 1) % windows_per_dense_update == 0:
                print(
                    f"[{args.policy}] hour={row['elapsed_hours']:.1f} "
                    f"HR={row['sampled_hr@10']:.4f} "
                    f"NDCG={row['sampled_ndcg@10']:.4f} "
                    f"dense_active={dense_active} steps={total_optimizer_steps}",
                    flush=True,
                )

    summary = {
        "policy": args.policy,
        "protocol": {
            "anchor_period": os.path.abspath(str(meta["anchor_log"])),
            "online_period": os.path.abspath(args.online_log),
            "prequential": True,
            "window_minutes": args.window_minutes,
            "embedding_update_minutes": (
                None if args.policy == "freeze_all" else args.window_minutes
            ),
            "dense_update_minutes": (
                args.window_minutes
                if args.policy == "joint_5m"
                else (
                    args.dense_update_minutes
                    if args.policy == "emb_5m_dense_1h"
                    else None
                )
            ),
        },
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_md5": file_md5(args.checkpoint),
        "max_hours": args.max_hours,
        "n_windows": len(rows),
        "n_eval": int(sum(row["n_eval"] for row in rows)),
        "sampled_hr@10": weighted_mean(rows, "sampled_hr@10"),
        "sampled_ndcg@10": weighted_mean(rows, "sampled_ndcg@10"),
        "sampled_mrr": weighted_mean(rows, "sampled_mrr"),
        "total_optimizer_steps": total_optimizer_steps,
        "dense_active_windows": dense_active_windows,
        "emb_drift_l2": drift_l2(emb_params, emb_ref),
        "dense_drift_l2": drift_l2(dense_params, dense_ref),
        "anchor_oov_events": anchor_oov,
        "online_oov_events": online_oov,
        "online_in_vocab_events": len(online_df),
        "args": vars(args),
    }
    with open(os.path.join(policy_dir, "summary.json"), "w") as output:
        json.dump(summary, output, indent=2)
    plot_results(policy_dir, rows, args.policy)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
