#!/usr/bin/env python3
"""Minimal embedding-only frozen-KV angle walk.

Train a normal April HSTU, freeze dense, then for one user (then a few users)
walk clicks one visit at a time:

  1. append the new click into a frozen historical KV cache
  2. compare that user vector with a full recompute on the current item table
  3. take one sampled-softmax step that updates only item embeddings

No sidecar, no rebuild policy, no baseline subtraction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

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

from data import (  # noqa: E402
    DEFAULT_ANCHOR_LOG,
    DEFAULT_ONLINE_LOG,
    load_manifest,
    load_positive_clicks,
    sha256_file,
)
from modeling import (  # noqa: E402
    append_probe,
    assert_trainer_embedding_only,
    build_hstu,
    collate_batch,
    dense_sha256,
    encode_with_embedding_table,
    freeze_dense_train_embeddings,
    initialize_probe,
    last_target_supervision_mask,
    load_checkpoint,
    set_seed,
    split_trainer_parameters,
)


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def mapped_clicks(
    frame: pd.DataFrame, item2id: Dict[int, int]
) -> Dict[int, List[Tuple[int, int]]]:
    sequences: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, raw_item, timestamp in frame[
        ["user_id", "video_id", "time_ms"]
    ].itertuples(index=False):
        item_id = item2id.get(int(raw_item))
        if item_id is None:
            continue
        sequences[int(uid)].append((int(item_id), int(timestamp)))
    return dict(sequences)


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    cosine = float((a.float() * b.float()).sum().clamp(-1.0, 1.0))
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))


def make_example(
    uid: int,
    item_id: int,
    history: Sequence[Tuple[int, int]],
    max_seq_len: int,
) -> Dict[str, Any] | None:
    if len(history) < 3:
        return None
    kept = list(history)[-max(1, max_seq_len - 1) :]
    return {
        "user_id": uid,
        "history": [item for item, _ in kept],
        "history_ts": [timestamp for _, timestamp in kept],
        "target": item_id,
    }


def train_one_click(
    model,
    optimizer: torch.optim.Optimizer,
    loss_module,
    sampler,
    example: Dict[str, Any],
    max_seq_len: int,
    device: torch.device,
) -> float:
    assert_trainer_embedding_only(model)
    model.train()
    batch = collate_batch([example], max_seq_len, device)
    ids = batch["past_ids"].clone()
    timestamps = batch["past_ts"].clone()
    lengths = batch["lengths"]
    width = ids.shape[1]
    target_positions = lengths.clamp(max=width - 1)
    ids.scatter_(1, target_positions.view(-1, 1), batch["targets"].view(-1, 1))
    last_timestamps = timestamps.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
    timestamps.scatter_(1, target_positions.view(-1, 1), last_timestamps + 1)
    supervised_lengths = (lengths + 1).clamp(max=width)
    optimizer.zero_grad(set_to_none=True)
    input_embeddings = model.get_item_embeddings(ids)
    sequence_embeddings = model(
        past_lengths=supervised_lengths,
        past_ids=ids,
        past_embeddings=input_embeddings,
        past_payloads={"timestamps": timestamps},
    )
    sampler._item_emb = model._embedding_module._item_emb
    mask = last_target_supervision_mask(ids, target_positions)
    loss, _ = loss_module(
        lengths=supervised_lengths,
        output_embeddings=sequence_embeddings[:, :-1, :],
        supervision_ids=ids[:, 1:],
        supervision_embeddings=input_embeddings[:, 1:, :],
        supervision_weights=mask,
        negatives_sampler=sampler,
        timestamps=timestamps,
    )
    loss.backward()
    dense_grads = [
        name
        for name, parameter in model.named_parameters()
        if "item_emb" not in name and parameter.grad is not None
    ]
    if dense_grads:
        raise RuntimeError(f"dense gradients exist: {dense_grads[:8]}")
    torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        1.0,
    )
    optimizer.step()
    model.eval()
    return float(loss.detach())


def select_users(
    anchor: Dict[int, List[Tuple[int, int]]],
    online: Dict[int, List[Tuple[int, int]]],
    *,
    prefill_len: int,
    max_visits: int,
    n_users: int,
) -> List[int]:
    eligible = [
        uid
        for uid in online
        if len(anchor.get(uid, [])) >= prefill_len
        and len(online.get(uid, [])) >= max_visits
    ]
    ranked = sorted(
        eligible,
        key=lambda uid: (-len(online[uid]), -len(anchor.get(uid, [])), uid),
    )
    if len(ranked) < n_users:
        raise RuntimeError(
            f"only {len(ranked)} users have April>={prefill_len} and "
            f"online>={max_visits}"
        )
    return ranked[:n_users]


def walk_users(
    *,
    model,
    optimizer,
    loss_module,
    sampler,
    anchor: Dict[int, List[Tuple[int, int]]],
    online: Dict[int, List[Tuple[int, int]]],
    user_ids: Sequence[int],
    prefill_len: int,
    max_visits: int,
    max_seq_len: int,
    device: torch.device,
    train: bool,
) -> List[Dict[str, Any]]:
    dense_before = dense_sha256(model)
    histories = {
        uid: list(anchor[uid])[-max_seq_len:] for uid in user_ids
    }
    states = {
        uid: initialize_probe(
            model,
            uid,
            histories[uid][-prefill_len:],
            max_seq_len,
            model._embedding_module._item_emb.weight.detach(),
            device,
        )
        for uid in user_ids
    }
    streams = {
        uid: list(online[uid][:max_visits]) for uid in user_ids
    }
    cursors = {uid: 0 for uid in user_ids}
    records: List[Dict[str, Any]] = []
    remaining = sum(len(stream) for stream in streams.values())
    global_step = 0
    while remaining:
        next_uid = min(
            (uid for uid in user_ids if cursors[uid] < len(streams[uid])),
            key=lambda uid: streams[uid][cursors[uid]][1],
        )
        item_id, timestamp = streams[next_uid][cursors[next_uid]]
        cursors[next_uid] += 1
        remaining -= 1
        state = states[next_uid]
        history = histories[next_uid]
        prefix_diff = append_probe(
            model,
            state,
            item_id,
            timestamp,
            model._embedding_module._item_emb.weight.detach(),
            check_immutability=state.appends <= 3,
        )
        if prefix_diff is not None and prefix_diff > 1e-5:
            raise RuntimeError(f"KV prefix mutated: {prefix_diff}")
        oracle = encode_with_embedding_table(
            model,
            state.ids,
            state.length,
            state.timestamps,
            model._embedding_module._item_emb.weight.detach(),
        )
        angle = angle_deg(state.last_user_embedding, oracle)
        loss = None
        example = make_example(next_uid, item_id, history, max_seq_len)
        if train and example is not None:
            loss = train_one_click(
                model,
                optimizer,
                loss_module,
                sampler,
                example,
                max_seq_len,
                device,
            )
            if dense_sha256(model) != dense_before:
                raise RuntimeError("dense parameters moved during visit training")
        history.append((item_id, timestamp))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
        global_step += 1
        records.append(
            {
                "mode": "emb_update" if train else "no_update",
                "user_id": int(next_uid),
                "visit": int(state.appends),
                "global_step": global_step,
                "timestamp": int(timestamp),
                "item_id": int(item_id),
                "seq_len": int(state.length[0]),
                "angle_deg": angle,
                "loss": loss,
            }
        )
        if global_step % 50 == 0 or remaining == 0:
            print(
                f"  {'train' if train else 'control'} step={global_step} "
                f"user={next_uid} visit={state.appends} angle={angle:.3f} "
                f"loss={loss if loss is not None else 'na'}",
                flush=True,
            )
    return records


def plot_curves(records: List[Dict[str, Any]], output_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for mode, label, style in (
        ("no_update", "no-update control", "k--"),
        ("emb_update", "freeze-dense, train item emb", "C0-"),
    ):
        rows = [row for row in records if row["mode"] == mode]
        if not rows:
            continue
        by_visit: Dict[int, List[float]] = defaultdict(list)
        for row in rows:
            by_visit[int(row["visit"])].append(float(row["angle_deg"]))
        xs = sorted(by_visit)
        means = [float(np.mean(by_visit[x])) for x in xs]
        axes[0].plot(xs, means, style, marker="o", ms=3, label=label)
        users = sorted({int(row["user_id"]) for row in rows})
        for uid in users[: min(8, len(users))]:
            user_rows = [row for row in rows if int(row["user_id"]) == uid]
            axes[1].plot(
                [row["visit"] for row in user_rows],
                [row["angle_deg"] for row in user_rows],
                alpha=0.75,
                label=f"{label.split()[0]} u{uid}" if len(users) <= 4 else None,
            )
    axes[0].set_title("Mean raw angle vs visit")
    axes[1].set_title("Per-user raw angle vs visit")
    for axis in axes:
        axis.set_xlabel("Visit index after April prefill")
        axis.set_ylabel("Angle to full-recompute user embedding (deg)")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--manifest",
        default="results/kuairand_stale_kv/anchor_l1024_seed20260814/temporal_manifest.json",
    )
    result.add_argument(
        "--checkpoint",
        default="results/kuairand_stale_kv/anchor_l1024_seed20260814/checkpoint_best.pt",
    )
    result.add_argument("--anchor-log", default=DEFAULT_ANCHOR_LOG)
    result.add_argument("--online-log", default=DEFAULT_ONLINE_LOG)
    result.add_argument(
        "--output-dir",
        default="results/kuairand_embedding_only_kv/visit_angle_one_user",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260815)
    result.add_argument("--n-users", type=int, default=1)
    result.add_argument("--prefill-len", type=int, default=128)
    result.add_argument("--max-visits", type=int, default=200)
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument("--num-negatives", type=int, default=512)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    return result


def build_trainables(args, num_items: int, max_seq_len: int, device: torch.device):
    model = build_hstu(
        num_items=num_items,
        max_seq=max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    load_checkpoint(model, args.checkpoint, device)
    freeze_dense_train_embeddings(model)
    embeddings, _dense = split_trainer_parameters(model)
    optimizer = torch.optim.AdamW(embeddings, lr=args.emb_lr, weight_decay=0.0)
    loss_module = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=0.05,
        model=model,
    ).to(device)
    sampler = LocalNegativesSampler(
        num_items=num_items,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    return model, optimizer, loss_module, sampler


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item2id, meta = load_manifest(args.manifest)
    max_seq_len = int(meta["max_seq_len"])
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    print("loading clicks", flush=True)
    anchor = mapped_clicks(load_positive_clicks(args.anchor_log), item2id)
    online = mapped_clicks(load_positive_clicks(args.online_log), item2id)
    user_ids = select_users(
        anchor,
        online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        n_users=args.n_users,
    )
    print(f"users={user_ids}", flush=True)

    all_records: List[Dict[str, Any]] = []
    for train, tag in ((False, "no-update control"), (True, "embedding update")):
        print(f"=== {tag} ===", flush=True)
        model, optimizer, loss_module, sampler = build_trainables(
            args, int(meta["num_items"]), max_seq_len, device
        )
        all_records.extend(
            walk_users(
                model=model,
                optimizer=optimizer,
                loss_module=loss_module,
                sampler=sampler,
                anchor=anchor,
                online=online,
                user_ids=user_ids,
                prefill_len=args.prefill_len,
                max_visits=args.max_visits,
                max_seq_len=max_seq_len,
                device=device,
                train=train,
            )
        )
        del model, optimizer, loss_module, sampler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    plot_path = os.path.join(args.output_dir, "visit_angle.png")
    plot_curves(all_records, plot_path)
    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in all_records:
            handle.write(json.dumps(row) + "\n")

    def mean_at(mode: str, visit: int) -> float:
        values = [
            row["angle_deg"]
            for row in all_records
            if row["mode"] == mode and int(row["visit"]) == visit
        ]
        return float(np.mean(values)) if values else float("nan")

    summary = {
        "users": user_ids,
        "n_users": args.n_users,
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "protocol": {
            "trainer_updates_dense": False,
            "weight_decay": 0.0,
            "one_visit_one_train_step": True,
            "angle": "raw_no_baseline_subtraction",
        },
        "no_update_angle_first": mean_at("no_update", 1),
        "no_update_angle_last": mean_at("no_update", args.max_visits),
        "emb_update_angle_first": mean_at("emb_update", 1),
        "emb_update_angle_last": mean_at("emb_update", args.max_visits),
        "plot": os.path.abspath(plot_path),
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
