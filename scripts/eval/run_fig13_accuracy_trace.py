#!/usr/bin/env python3
"""Figure 13, Section 5.3: 12-hour streaming Normalized NDCG@10 traces.

Replays a contiguous request window on KuaiRand-27K, KuaiRec, and RecFlow
with second-ordered sparse embedding updates and a dense publish every two
hours.  Six serving policies are scored against a full-recompute Oracle:

  Oracle          latest embedding + latest dense, full HSTU recompute
  GRUpdate        AngularAdapter + async CPU KV rebuild after dense publish
  Ang-Periodic    periodic full KV refresh
  Ang-Mean        mean of historical delta embeddings
  DLRM-emb-opt    refresh only the latest KV row from the live table
  DLRM-emb-opt    never refresh historical KV

Trained HSTU checkpoints in this repo are HSTU-b5 d=50 (not an untrained
6-layer d=512 serving skeleton).  Architecture is read from the checkpoint.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
STALE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, "kuairand_stale_kv"))
EMB_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, "kuairand_embedding_only_kv"))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, EMB_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.nn.functional as F

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (  # noqa: E402
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (  # noqa: E402
    SampledSoftmaxLoss,
)

from metrics import _graded_ndcg  # noqa: E402
from modeling import (  # noqa: E402
    ProbeState,
    append_probe,
    build_hstu,
    collate_batch,
    encode_with_embedding_table,
    initialize_probe,
    last_target_supervision_mask,
    rebuild_probe,
    split_trainer_parameters,
)
from partial_refresh import build_context, clone_probe, refresh_rows  # noqa: E402
from run_seqcsv_visit_angle_sidecar import DATASETS, load_setup  # noqa: E402
from run_smart_adaptor_ablation import train_one  # noqa: E402
from run_visit_angle import make_example  # noqa: E402
from sidecar import (  # noqa: E402
    TransitionBatch,
    apply_correction,
    make_transition_sample,
    stack_transition_samples,
)
from smart_adaptor import SmartAdaptor, build_smart_adaptor  # noqa: E402

MS_PER_HOUR = 3_600_000
MS_PER_MINUTE = 60_000
METHOD_IDS = (
    "oracle",
    "grupdate",
    "periodic",
    "ang_mean",
    "dlrm_emb_opt",
    "stale",
)
METHOD_LABELS = {
    "oracle": "Oracle",
    "grupdate": "GRUpdate (Ours)",
    "periodic": "Ang-Periodic",
    "ang_mean": "Ang-Mean",
    "dlrm_emb_opt": "DLRM-emb-opt",
    "stale": "DLRM-emb-opt",
}
DATASET_CSV_NAME = {
    "kuairand27k": "kuairand",
    "kuairec": "kuairec",
    "recflow": "recflow",
}
DEFAULT_ADAPTER = {
    "kuairand27k": os.path.join(
        REPO_ROOT,
        "results/kuairand27k_embedding_only_kv/smart_adaptor_ablation/attn_both_mul.pt",
    ),
}


def parse_int_list(text: str) -> List[int]:
    value = str(text).strip()
    if not value:
        return []
    if value.startswith("["):
        try:
            return [int(v) for v in json.loads(value)]
        except json.JSONDecodeError:
            return [int(v) for v in ast.literal_eval(value)]
    return [int(v) for v in value.split(",") if v != ""]


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def infer_arch(state: Dict[str, Any]) -> Dict[str, int]:
    n_blocks = 0
    for name in state:
        if "_attention_layers." in name:
            index = int(name.split("_attention_layers.")[1].split(".")[0])
            n_blocks = max(n_blocks, index + 1)
    weight = state["_embedding_module._item_emb.weight"]
    attn = state.get("_attn_mask")
    max_seq = int(attn.shape[0] - 11) if attn is not None else 1024
    return {
        "n_blocks": int(n_blocks),
        "dim": int(weight.shape[1]),
        "num_items": int(weight.shape[0] - 1),
        "max_seq": max_seq,
    }


def load_checkpoint_state(path: str, device: torch.device) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    return payload if isinstance(payload, dict) else {}, state


def load_user_sequences(
    seq_csv: str,
    item2id: Dict[int, int],
    allowed: Optional[Sequence[int]],
) -> Dict[int, List[Tuple[int, int]]]:
    keep = set(int(uid) for uid in allowed) if allowed is not None else None
    sequences: Dict[int, List[Tuple[int, int]]] = {}
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    n_rows = 0
    with open(seq_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            n_rows += 1
            uid = int(row["user_id"])
            if keep is not None and uid not in keep:
                continue
            ids = parse_int_list(row["sequence_item_ids"])
            timestamps = parse_int_list(row["sequence_timestamps"])
            if len(ids) != len(timestamps):
                raise RuntimeError(f"user {uid}: ids/ts length mismatch")
            pairs = [
                (item2id[int(item_id)], int(timestamp))
                for item_id, timestamp in zip(ids, timestamps)
                if int(item_id) in item2id
            ]
            if pairs:
                sequences[uid] = pairs
    print(
        f"  loaded sequences csv_rows={n_rows} kept_users={len(sequences)}",
        flush=True,
    )
    return sequences


def pick_window(
    sequences: Dict[int, List[Tuple[int, int]]],
    hours: float,
) -> Tuple[int, int, Dict[str, Any]]:
    events = sorted(
        (int(ts), int(uid), int(item))
        for uid, pairs in sequences.items()
        for item, ts in pairs
    )
    if not events:
        raise RuntimeError("no mapped clicks in candidate sequences")
    t_min = events[0][0]
    t_max = events[-1][0]
    span_ms = int(round(float(hours) * MS_PER_HOUR))
    actual_span = t_max - t_min
    if actual_span <= span_ms:
        info = {
            "mode": "full_span",
            "requested_hours": float(hours),
            "actual_hours": actual_span / MS_PER_HOUR,
            "n_events": len(events),
        }
        return t_min, t_max, info

    def count_in(start: int, end: int) -> int:
        left = 0
        right = len(events)
        lo, hi = 0, len(events)
        while lo < hi:
            mid = (lo + hi) // 2
            if events[mid][0] < start:
                lo = mid + 1
            else:
                hi = mid
        left = lo
        lo, hi = 0, len(events)
        while lo < hi:
            mid = (lo + hi) // 2
            if events[mid][0] <= end:
                lo = mid + 1
            else:
                hi = mid
        return lo - left

    best_start = t_max - span_ms
    best_count = count_in(best_start, t_max)
    step = MS_PER_HOUR // 2
    cursor = t_min
    while cursor + span_ms <= t_max:
        n_here = count_in(cursor, cursor + span_ms)
        if n_here > best_count:
            best_count = n_here
            best_start = cursor
        cursor += step
    t0 = int(best_start)
    t1 = int(best_start + span_ms)
    info = {
        "mode": "densest_or_last",
        "requested_hours": float(hours),
        "actual_hours": (t1 - t0) / MS_PER_HOUR,
        "n_events_window": int(best_count),
        "n_events_all": len(events),
    }
    return t0, t1, info


def split_prefill_online(
    sequences: Dict[int, List[Tuple[int, int]]],
    t0: int,
    t1: int,
    *,
    prefill_len: int,
    max_seq_len: int,
) -> Tuple[
    Dict[int, List[Tuple[int, int]]],
    Dict[int, List[Tuple[int, int]]],
]:
    anchor: Dict[int, List[Tuple[int, int]]] = {}
    online: Dict[int, List[Tuple[int, int]]] = {}
    for uid, pairs in sequences.items():
        before = [(item, ts) for item, ts in pairs if ts < t0]
        during = [(item, ts) for item, ts in pairs if t0 <= ts <= t1]
        if len(before) < 8 or not during:
            continue
        prefill = before[-prefill_len:]
        cap = max_seq_len - len(prefill)
        if cap <= 0:
            prefill = prefill[-(max_seq_len - 8) :]
            cap = max_seq_len - len(prefill)
        online[uid] = during[: max(cap, 1)]
        anchor[uid] = prefill
    return anchor, online


def subsample_spread(
    pairs: Sequence[Tuple[int, int]], max_n: int
) -> List[Tuple[int, int]]:
    if max_n <= 0 or len(pairs) <= max_n:
        return list(pairs)
    index = np.unique(np.linspace(0, len(pairs) - 1, max_n).round().astype(int))
    return [pairs[int(i)] for i in index]


def set_dense_trainable(model: torch.nn.Module, flag: bool) -> None:
    for name, parameter in model.named_parameters():
        if "item_emb" in name:
            parameter.requires_grad_(True)
        else:
            parameter.requires_grad_(flag)


def train_click(
    model,
    optimizer: torch.optim.Optimizer,
    loss_module,
    sampler,
    example: Dict[str, Any],
    max_seq_len: int,
    device: torch.device,
    *,
    allow_dense: bool,
) -> float:
    if not allow_dense:
        set_dense_trainable(model, False)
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
    if not allow_dense:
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


def load_smart_adaptor(path: str, dim: int, device: torch.device) -> Optional[SmartAdaptor]:
    if not path or not os.path.isfile(path):
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(payload.get("config") or {})
    ckpt_dim = int(cfg.pop("dim", dim))
    if ckpt_dim != dim:
        print(
            f"  skip adaptor {path}: dim {ckpt_dim} != {dim}",
            flush=True,
        )
        return None
    model = SmartAdaptor(ckpt_dim, **cfg)
    model.load_state_dict(payload["state_dict"], strict=True)
    print(f"  loaded AngularAdapter {path}", flush=True)
    return model.to(device).eval()


@torch.no_grad()
def mean_delta_user(state: ProbeState, table: torch.Tensor) -> torch.Tensor:
    length = int(state.length[0])
    user = state.last_user_embedding
    if user is None or length <= 0:
        return user
    ids = state.ids[0, :length]
    current = table[ids].float()
    birth = state.birth_embeddings[:length].to(device=table.device, dtype=current.dtype)
    delta = current - birth
    changed = delta.norm(dim=-1) > 1e-6
    if not bool(changed.any()):
        return user
    residual = delta[changed].mean(dim=0, keepdim=True)
    return apply_correction(user, residual)


@torch.no_grad()
def dlrm_last_row_user(model, state: ProbeState, table: torch.Tensor) -> torch.Tensor:
    length = int(state.length[0])
    if length <= 0 or state.last_user_embedding is None:
        return state.last_user_embedding
    try:
        cloned = clone_probe(state)
        ctx = build_context(model, cloned, table)
        return refresh_rows(model, cloned, ctx, [length - 1], commit=False)
    except Exception:
        return mean_delta_user(state, table)


@torch.no_grad()
def adapter_user(
    adaptor: Optional[SmartAdaptor],
    state: ProbeState,
    table: torch.Tensor,
    timestamp: int,
    recency_divisor: float,
) -> torch.Tensor:
    if adaptor is None:
        return mean_delta_user(state, table)
    length = int(state.length[0])
    if length <= 0 or state.last_user_embedding is None:
        return state.last_user_embedding
    oracle_dummy = state.last_user_embedding
    sample = make_transition_sample(
        user_id=state.user_id,
        interaction_index=int(state.appends) + 1,
        timestamp=int(timestamp),
        ids=state.ids,
        timestamps=state.timestamps,
        length=length,
        birth_embeddings=state.birth_embeddings,
        current_embedding_table=table,
        u_stale=state.last_user_embedding,
        u_oracle=oracle_dummy,
        candidate_ids=torch.tensor([1], dtype=torch.long),
        evaluable=True,
        recency_divisor=recency_divisor,
    )
    user = sample["u_stale"].view(1, -1).to(table.device)
    delta = sample["delta"].unsqueeze(0).float().to(table.device)
    age = sample["age_features"].unsqueeze(0).float().to(table.device)
    lengths = torch.tensor([length], dtype=torch.long, device=table.device)
    residual = adaptor(user, delta, age, lengths)
    return apply_correction(user, residual)


@torch.no_grad()
def score_methods(
    users: Dict[str, torch.Tensor],
    oracle: torch.Tensor,
    target: int,
    table: torch.Tensor,
    k: int,
) -> Dict[str, Dict[str, float]]:
    order = list(users.keys())
    stacked = torch.cat(
        [users[name].float().view(1, -1).to(table.device) for name in order],
        dim=0,
    )
    catalog = F.normalize(table[1:].float(), dim=-1)
    users_n = F.normalize(stacked, dim=-1)
    oracle_n = F.normalize(oracle.float().view(1, -1).to(table.device), dim=-1)
    scores = users_n @ catalog.T
    oracle_scores = (oracle_n @ catalog.T).squeeze(0)
    top = scores.topk(min(k, scores.shape[1]), dim=-1).indices + 1
    oracle_top = (oracle_scores.topk(min(k, oracle_scores.shape[0])).indices + 1).cpu()
    oracle_list = [int(x) for x in oracle_top]
    target_index = int(target) - 1
    valid_target = 0 <= target_index < scores.shape[1]
    if valid_target:
        target_score = scores[:, target_index]
        ranks = (scores > target_score.unsqueeze(-1)).sum(dim=-1) + 1
    else:
        ranks = torch.full((stacked.shape[0],), float("nan"), device=scores.device)
    out: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(order):
        rank = float(ranks[i].detach().cpu())
        top_list = [int(x) for x in top[i].detach().cpu()]
        ndcg = (
            1.0 / np.log2(rank + 1.0)
            if np.isfinite(rank) and rank <= k
            else 0.0
        )
        out[name] = {
            "ndcg10": float(ndcg) if valid_target else float("nan"),
            "fidelity_ndcg10": float(_graded_ndcg(top_list, oracle_list, k=k)),
            "target_rank": float(rank),
            "top10_overlap": float(
                len(set(top_list) & set(oracle_list)) / float(max(len(top_list), 1))
            ),
        }
    return out


def collect_sample(
    state: ProbeState,
    table: torch.Tensor,
    oracle: torch.Tensor,
    item_id: int,
    timestamp: int,
    recency_divisor: float,
) -> Dict[str, torch.Tensor]:
    return make_transition_sample(
        user_id=state.user_id,
        interaction_index=int(state.appends) + 1,
        timestamp=int(timestamp),
        ids=state.ids,
        timestamps=state.timestamps,
        length=int(state.length[0]),
        birth_embeddings=state.birth_embeddings,
        current_embedding_table=table,
        u_stale=state.last_user_embedding,
        u_oracle=oracle,
        candidate_ids=torch.tensor([int(item_id)], dtype=torch.long),
        evaluable=True,
        recency_divisor=recency_divisor,
    )


def maybe_train_adaptor(
    samples: List[Dict[str, torch.Tensor]],
    dim: int,
    device: torch.device,
    current: Optional[SmartAdaptor],
    *,
    epochs: int,
) -> Optional[SmartAdaptor]:
    if len(samples) < 24:
        return current
    data = stack_transition_samples(samples)
    n = len(data)
    n_val = max(4, n // 5)
    perm = torch.randperm(n)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    if train_idx.numel() < 8:
        return current
    model = current if current is not None else build_smart_adaptor(dim, "attn_both_mul")
    print(f"  training AngularAdapter n={n} epochs={epochs}", flush=True)
    model, _info = train_one(
        model,
        data,
        train_idx,
        val_idx,
        device,
        epochs=epochs,
        batch_size=min(64, int(train_idx.numel())),
        lr=1e-3,
        patience=3,
        angle_aux_weight=0.25,
    )
    return model.eval()


def append_all(
    model,
    states: Dict[str, ProbeState],
    item_id: int,
    timestamp: int,
    table: torch.Tensor,
) -> None:
    for state in states.values():
        if int(state.length[0]) >= state.ids.shape[1]:
            continue
        append_probe(model, state, item_id, timestamp, table)


def rebuild_named(model, state: ProbeState, table: torch.Tensor) -> None:
    rebuild_probe(model, state, table)


def write_csv(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = [
        "dataset",
        "method_id",
        "method",
        "elapsed_hour",
        "window_start_ms",
        "window_end_ms",
        "n_eval",
        "ndcg10",
        "oracle_ndcg10",
        "normalized_ndcg10_pct",
        "normalized_ndcg10_std",
        "fidelity_ndcg10_pct",
        "next_item_ratio_pct",
        "dense_publish",
        "dense_publish_at_hour",
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run Figure 13 12-hour accuracy traces.")
    result.add_argument(
        "--datasets",
        default="kuairand27k,kuairec,recflow",
        help="Comma-separated dataset keys from run_seqcsv_visit_angle_sidecar.DATASETS",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20261202)
    result.add_argument("--hours", type=float, default=12.0)
    result.add_argument("--eval-minutes", type=float, default=10.0)
    result.add_argument("--dense-hours", type=float, default=2.0)
    result.add_argument("--periodic-minutes", type=float, default=30.0)
    result.add_argument("--n-train", type=int, default=64)
    result.add_argument("--n-eval", type=int, default=40)
    result.add_argument("--prefill-len", type=int, default=256)
    result.add_argument("--max-seq-len", type=int, default=0, help="0 = checkpoint max")
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument("--dense-lr", type=float, default=2e-5)
    result.add_argument("--dense-steps", type=int, default=24)
    result.add_argument("--num-negatives", type=int, default=128)
    result.add_argument("--ndcg-k", type=int, default=10)
    result.add_argument("--cpu-rebuild-per-window", type=int, default=8)
    result.add_argument(
        "--max-online-per-user",
        type=int,
        default=48,
        help="Spread at most this many window clicks per user across the horizon",
    )
    result.add_argument("--adapter-epochs", type=int, default=6)
    result.add_argument(
        "--csv-out",
        default=os.path.join(
            REPO_ROOT,
            "results/paper_figures/eval/fig13_accuracy_trace/fig13_accuracy_trace.csv",
        ),
    )
    result.add_argument(
        "--meta-out",
        default=os.path.join(
            REPO_ROOT,
            "results/paper_figures/eval/fig13_accuracy_trace/fig13_accuracy_trace_meta.json",
        ),
    )
    result.add_argument("--quick", action="store_true")
    return result


def apply_quick(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.hours = min(float(args.hours), 2.0)
    args.eval_minutes = max(float(args.eval_minutes), 20.0)
    args.n_train = min(int(args.n_train), 8)
    args.n_eval = min(int(args.n_eval), 6)
    args.prefill_len = min(int(args.prefill_len), 64)
    args.dense_steps = min(int(args.dense_steps), 8)
    args.adapter_epochs = min(int(args.adapter_epochs), 3)
    args.max_online_per_user = min(int(args.max_online_per_user), 32)
    print("  quick mode enabled", flush=True)


def run_dataset(
    dataset_key: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    spec = DATASETS[dataset_key]
    csv_name = DATASET_CSV_NAME[dataset_key]
    print(f"\n=== {dataset_key} ===", flush=True)
    item2id, num_items_setup, setup_users, setup_args = load_setup(spec["setup_json"])
    payload, state = load_checkpoint_state(spec["checkpoint"], torch.device("cpu"))
    arch = infer_arch(state)
    dim = int(arch["dim"])
    n_blocks = int(arch["n_blocks"])
    # Probe tensors must match the checkpoint attention mask (max_seq + 11).
    max_seq = int(arch["max_seq"])
    prefill_len = min(int(args.prefill_len), max(16, max_seq - 48))
    print(
        f"  checkpoint {spec['checkpoint']}  "
        f"HSTU-b{n_blocks} d={dim} max_seq={max_seq} items={arch['num_items']} "
        f"(setup items={num_items_setup} epoch={payload.get('epoch')})",
        flush=True,
    )
    if int(arch["num_items"]) != int(num_items_setup):
        raise RuntimeError(
            f"item count mismatch checkpoint {arch['num_items']} vs setup {num_items_setup}"
        )

    if setup_users:
        pool = list(setup_users)[: max(400, int(args.n_train) + int(args.n_eval)) * 3]
        sequences = load_user_sequences(spec["seq_csv"], item2id, pool)
    else:
        print("  setup has no user_ids; scanning sequences.csv", flush=True)
        sequences = load_user_sequences(spec["seq_csv"], item2id, None)
    t0, t1, window_info = pick_window(sequences, float(args.hours))
    actual_hours = (t1 - t0) / MS_PER_HOUR
    print(
        f"  window {window_info['mode']} elapsed_hours={actual_hours:.3f} "
        f"t0={t0} t1={t1}",
        flush=True,
    )
    anchor, online = split_prefill_online(
        sequences, t0, t1, prefill_len=prefill_len, max_seq_len=max_seq
    )
    cap = int(args.max_online_per_user)
    if cap > 0:
        online = {uid: subsample_spread(pairs, cap) for uid, pairs in online.items()}
    ranked = sorted(
        online,
        key=lambda uid: (-len(online[uid]), -len(anchor.get(uid, [])), uid),
    )
    need = int(args.n_train) + int(args.n_eval)
    if len(ranked) < need:
        raise RuntimeError(
            f"{dataset_key}: only {len(ranked)} users have prefill+window clicks, need {need}"
        )
    rng = np.random.default_rng(int(args.seed) + sum(ord(ch) for ch in dataset_key))
    eval_users = ranked[: int(args.n_eval)]
    train_users = ranked[int(args.n_eval) : int(args.n_eval) + int(args.n_train)]
    walk_users = train_users + eval_users
    eval_set = set(eval_users)
    train_set = set(train_users)
    recency_divisor = float(spec["recency_divisor"])
    print(
        f"  train={len(train_users)} eval={len(eval_users)} "
        f"window_clicks={sum(len(online[u]) for u in walk_users)} "
        f"prefill_len={prefill_len}",
        flush=True,
    )

    model = build_hstu(
        num_items=int(arch["num_items"]),
        max_seq=max_seq,
        dim=dim,
        n_blocks=n_blocks,
        dropout=0.2,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch missing={missing} unexpected={unexpected}")
    model.eval()
    set_dense_trainable(model, False)
    emb_params, dense_params = split_trainer_parameters(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": float(args.emb_lr)},
            {"params": dense_params, "lr": 0.0},
        ],
        weight_decay=0.0,
    )
    loss_module = SampledSoftmaxLoss(
        num_to_sample=int(args.num_negatives),
        softmax_temperature=0.05,
        model=model,
    ).to(device)
    sampler = LocalNegativesSampler(
        num_items=int(arch["num_items"]),
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, int(arch["num_items"]) + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)

    table0 = model._embedding_module._item_emb.weight.detach()
    stale: Dict[int, ProbeState] = {}
    periodic: Dict[int, ProbeState] = {}
    grupdate: Dict[int, ProbeState] = {}
    for uid in walk_users:
        stale[uid] = initialize_probe(
            model, uid, anchor[uid], max_seq, table0, device
        )
        if uid in eval_set:
            periodic[uid] = clone_probe(stale[uid])
            grupdate[uid] = clone_probe(stale[uid])

    adaptor = load_smart_adaptor(DEFAULT_ADAPTER.get(dataset_key, ""), dim, device)
    adapter_samples: List[Dict[str, torch.Tensor]] = []
    recent_examples: Deque[Dict[str, Any]] = deque(maxlen=512)
    rebuild_queue: Deque[int] = deque()
    histories = {uid: list(anchor[uid]) for uid in walk_users}

    events = sorted(
        (int(ts), int(uid), int(item))
        for uid in walk_users
        for item, ts in online[uid]
    )
    eval_every = int(round(float(args.eval_minutes) * MS_PER_MINUTE))
    dense_every = int(round(float(args.dense_hours) * MS_PER_HOUR))
    periodic_every = int(round(float(args.periodic_minutes) * MS_PER_MINUTE))
    next_eval = t0 + eval_every
    next_dense = t0 + dense_every
    next_periodic = t0 + periodic_every
    pending: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    rows: List[Dict[str, Any]] = []
    publish_hours: List[float] = []
    n_train_steps = 0
    n_dense_publishes = 0
    n_cpu_rebuilds = 0
    n_periodic_rebuilds = 0

    def elapsed(ts: int) -> float:
        return (int(ts) - t0) / MS_PER_HOUR

    def flush_window(window_end: int, dense_flag: bool) -> None:
        nonlocal adaptor
        samples = pending.pop(window_end, [])
        if not samples:
            return
        by_method: Dict[str, List[float]] = {key: [] for key in METHOD_IDS}
        fid: Dict[str, List[float]] = {key: [] for key in METHOD_IDS}
        next_item: Dict[str, List[float]] = {key: [] for key in METHOD_IDS}
        oracle_items: List[float] = []
        for sample in samples:
            oracle_ndcg = float(sample["oracle"]["ndcg10"])
            oracle_items.append(oracle_ndcg)
            for method in METHOD_IDS:
                rec = sample[method]
                fid[method].append(100.0 * float(rec["fidelity_ndcg10"]))
                next_item[method].append(float(rec["ndcg10"]))
        oracle_mean = float(np.mean(oracle_items)) if oracle_items else 0.0
        hour = elapsed(window_end)
        for method in METHOD_IDS:
            fid_mean = float(np.mean(fid[method]))
            fid_std = float(np.std(fid[method])) if len(fid[method]) > 1 else 0.0
            method_ndcg = float(np.mean(next_item[method]))
            ratio = (
                100.0 * method_ndcg / oracle_mean
                if oracle_mean > 1e-12
                else float("nan")
            )
            # Ranking agreement with the full-recompute oracle.  Oracle is 100
            # by construction; this is the Normalized NDCG@10 plotted in Fig 13.
            normalized = 100.0 if method == "oracle" else fid_mean
            norm_std = 0.0 if method == "oracle" else fid_std
            rows.append(
                {
                    "dataset": csv_name,
                    "method_id": method,
                    "method": METHOD_LABELS[method],
                    "elapsed_hour": round(hour, 6),
                    "window_start_ms": int(window_end - eval_every),
                    "window_end_ms": int(window_end),
                    "n_eval": int(len(samples)),
                    "ndcg10": method_ndcg,
                    "oracle_ndcg10": oracle_mean,
                    "normalized_ndcg10_pct": normalized,
                    "normalized_ndcg10_std": norm_std,
                    "fidelity_ndcg10_pct": fid_mean,
                    "next_item_ratio_pct": ratio,
                    "dense_publish": int(dense_flag),
                    "dense_publish_at_hour": (
                        round(float(publish_hours[-1]), 6)
                        if dense_flag and publish_hours
                        else ""
                    ),
                }
            )
        print(
            f"  eval t={hour:.2f}h n={len(samples)} "
            f"oracle_fid=100.0 gr={np.mean(fid['grupdate']):.2f} "
            f"periodic={np.mean(fid['periodic']):.2f} "
            f"mean={np.mean(fid['ang_mean']):.2f} "
            f"dlrm={np.mean(fid['dlrm_emb_opt']):.2f} "
            f"stale={np.mean(fid['stale']):.2f}",
            flush=True,
        )

    def run_dense_publish() -> None:
        nonlocal n_dense_publishes
        if not recent_examples:
            print("  dense publish skipped (no recent clicks)", flush=True)
            return
        n_dense_publishes += 1
        set_dense_trainable(model, True)
        optimizer.param_groups[1]["lr"] = float(args.dense_lr)
        examples = list(recent_examples)
        print(
            f"  dense publish #{n_dense_publishes} steps={args.dense_steps} "
            f"buffer={len(examples)}",
            flush=True,
        )
        for step in range(int(args.dense_steps)):
            example = examples[step % len(examples)]
            train_click(
                model,
                optimizer,
                loss_module,
                sampler,
                example,
                max_seq,
                device,
                allow_dense=True,
            )
        set_dense_trainable(model, False)
        optimizer.param_groups[1]["lr"] = 0.0
        model.eval()
        rebuild_queue.clear()
        rebuild_queue.extend(eval_users)
        publish_hours.append(elapsed(next_dense))

    def run_periodic_refresh() -> None:
        nonlocal n_periodic_rebuilds
        table = model._embedding_module._item_emb.weight.detach()
        for uid, state in periodic.items():
            rebuild_named(model, state, table)
            n_periodic_rebuilds += 1

    def run_cpu_rebuilds() -> None:
        nonlocal n_cpu_rebuilds
        table = model._embedding_module._item_emb.weight.detach()
        n_do = min(int(args.cpu_rebuild_per_window), len(rebuild_queue))
        for _ in range(n_do):
            uid = rebuild_queue.popleft()
            if uid in grupdate:
                rebuild_named(model, grupdate[uid], table)
                n_cpu_rebuilds += 1

    def score_click(uid: int, item_id: int, timestamp: int) -> Dict[str, Any]:
        table = model._embedding_module._item_emb.weight.detach()
        state = stale[uid]
        oracle = encode_with_embedding_table(
            model, state.ids, state.length, state.timestamps, table
        )
        users = {
            "oracle": oracle,
            "stale": state.last_user_embedding,
            "dlrm_emb_opt": dlrm_last_row_user(model, state, table),
            "ang_mean": mean_delta_user(state, table),
            "periodic": periodic[uid].last_user_embedding,
            "grupdate": adapter_user(
                adaptor, grupdate[uid], table, timestamp, recency_divisor
            ),
        }
        scored = score_methods(users, oracle, int(item_id), table, k=int(args.ndcg_k))
        scored["oracle"]["fidelity_ndcg10"] = 1.0
        scored["oracle"]["ndcg10"] = scored["oracle"]["ndcg10"]
        if uid in train_set and len(adapter_samples) < 4000:
            adapter_samples.append(
                collect_sample(state, table, oracle, item_id, timestamp, recency_divisor)
            )
        return scored

    t_start = time.time()
    dense_this_window = False
    for step, (timestamp, uid, item_id) in enumerate(events, start=1):
        while next_eval <= timestamp:
            flush_window(next_eval, dense_this_window)
            run_cpu_rebuilds()
            if adaptor is None or (n_dense_publishes > 0 and dense_this_window):
                adaptor = maybe_train_adaptor(
                    adapter_samples,
                    dim,
                    device,
                    adaptor,
                    epochs=int(args.adapter_epochs),
                )
            dense_this_window = False
            next_eval += eval_every
        while next_periodic <= timestamp:
            run_periodic_refresh()
            next_periodic += periodic_every
        while next_dense <= timestamp:
            run_dense_publish()
            dense_this_window = True
            next_dense += dense_every

        table = model._embedding_module._item_emb.weight.detach()
        if uid in eval_set and stale[uid].last_user_embedding is not None:
            scored = score_click(uid, item_id, timestamp)
            pending[next_eval].append(scored)
        elif uid in train_set and step % 8 == 0 and stale[uid].last_user_embedding is not None:
            oracle = encode_with_embedding_table(
                model,
                stale[uid].ids,
                stale[uid].length,
                stale[uid].timestamps,
                table,
            )
            adapter_samples.append(
                collect_sample(
                    stale[uid], table, oracle, item_id, timestamp, recency_divisor
                )
            )

        states = {"stale": stale[uid]}
        if uid in eval_set:
            states["periodic"] = periodic[uid]
            states["grupdate"] = grupdate[uid]
        append_all(model, states, item_id, timestamp, table)

        example = make_example(uid, item_id, histories[uid], max_seq)
        if example is not None:
            recent_examples.append(example)
            # Second-level sparse updates: one SGD step per click, in timestamp
            # order.  Clicks sharing a second are still applied sequentially
            # inside that second, which is the existing embedding-only protocol.
            train_click(
                model,
                optimizer,
                loss_module,
                sampler,
                example,
                max_seq,
                device,
                allow_dense=False,
            )
            n_train_steps += 1
        histories[uid].append((item_id, timestamp))
        if len(histories[uid]) > max_seq:
            del histories[uid][: len(histories[uid]) - max_seq]
        if step % 400 == 0 or step == len(events):
            print(
                f"  step={step}/{len(events)} t={elapsed(timestamp):.2f}h "
                f"train_steps={n_train_steps} elapsed={time.time() - t_start:.0f}s",
                flush=True,
            )

    if events and next_dense <= t1:
        last_ts = events[-1][0]
        if last_ts + eval_every >= next_dense:
            run_dense_publish()
            dense_this_window = True
            run_cpu_rebuilds()

    for window_end in sorted(pending):
        flush_window(window_end, dense_this_window)
        dense_this_window = False

    meta = {
        "dataset": dataset_key,
        "csv_name": csv_name,
        "checkpoint": spec["checkpoint"],
        "arch": arch,
        "max_seq_used": max_seq,
        "prefill_len": prefill_len,
        "window": window_info,
        "t0": t0,
        "t1": t1,
        "actual_hours": actual_hours,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "n_events": len(events),
        "n_train_steps": n_train_steps,
        "n_dense_publishes": n_dense_publishes,
        "n_cpu_rebuilds": n_cpu_rebuilds,
        "n_periodic_rebuilds": n_periodic_rebuilds,
        "publish_hours": publish_hours,
        "n_rows": len(rows),
        "wall_s": time.time() - t_start,
    }
    print(
        f"  done rows={len(rows)} dense={n_dense_publishes} "
        f"cpu_rebuilds={n_cpu_rebuilds} wall={meta['wall_s']:.0f}s",
        flush=True,
    )
    return rows, meta


def main() -> None:
    args = parser().parse_args()
    apply_quick(args)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    keys = [part.strip() for part in str(args.datasets).split(",") if part.strip()]
    unknown = [key for key in keys if key not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown datasets {unknown}; choose from {sorted(DATASETS)}")
    all_rows: List[Dict[str, Any]] = []
    all_meta: Dict[str, Any] = {"args": vars(args), "datasets": {}}
    for key in keys:
        rows, meta = run_dataset(key, args, device)
        all_rows.extend(rows)
        all_meta["datasets"][key] = meta
        write_csv(args.csv_out, all_rows)
        json_dump(args.meta_out, all_meta)
        print(f"  wrote {args.csv_out} ({len(all_rows)} rows)", flush=True)
    print(f"finished {len(keys)} datasets, {len(all_rows)} CSV rows", flush=True)


if __name__ == "__main__":
    main()
