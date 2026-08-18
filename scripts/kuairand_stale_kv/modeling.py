"""HSTU embedding-only online training and exact frozen-KV primitives.

After the anchor checkpoint, every dense parameter is immutable. Online
training updates only the item table. Serving uses the same current item table
but keeps historical per-layer KV states frozen until an explicit rebuild.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import fbgemm_gpu  # noqa: F401
import numpy as np
import torch

from run_kuairand_step_lowrank_monitor import (  # noqa: E402
    build_hstu,
    collate_batch,
    normalize_t,
    pad_for_hstu,
    set_seed,
)


CacheLayers = List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class ProbeState:
    user_id: int
    ids: torch.Tensor
    timestamps: torch.Tensor
    length: torch.Tensor
    cache: CacheLayers
    birth_embeddings: torch.Tensor
    appends: int = 0
    last_user_embedding: torch.Tensor | None = None


def load_checkpoint(
    model: torch.nn.Module, path: str, device: torch.device
) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload.get("model_state_dict", payload)
    model.load_state_dict(state, strict=True)
    return payload if isinstance(payload, dict) else {}


def parameter_counts(model: torch.nn.Module) -> Dict[str, int]:
    embedding_params = 0
    dense_params = 0
    for name, parameter in model.named_parameters():
        if "item_emb" in name:
            embedding_params += parameter.numel()
        else:
            dense_params += parameter.numel()
    if embedding_params == 0:
        raise RuntimeError("no item embedding parameters found")
    return {"embedding": embedding_params, "dense": dense_params}


def unfreeze_all(model: torch.nn.Module) -> Dict[str, int]:
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return parameter_counts(model)


def freeze_all(model: torch.nn.Module) -> Dict[str, int]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return parameter_counts(model)


def freeze_dense_train_embeddings(model: torch.nn.Module) -> Dict[str, int]:
    """Freeze the anchor network and leave only the item table trainable."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("item_emb" in name)
    assert_trainer_embedding_only(model)
    return parameter_counts(model)


def assert_trainer_embedding_only(model: torch.nn.Module) -> None:
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise RuntimeError("trainer has no trainable item embedding parameter")
    unexpected = [name for name in trainable if "item_emb" not in name]
    if unexpected:
        raise RuntimeError(f"trainer dense parameters are trainable: {unexpected[:10]}")


def assert_serving_frozen(model: torch.nn.Module) -> None:
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if trainable:
        raise RuntimeError(f"serving parameters are trainable: {trainable[:10]}")


def split_trainer_parameters(
    model: torch.nn.Module,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    embeddings: List[torch.nn.Parameter] = []
    dense: List[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if "item_emb" in name:
            embeddings.append(parameter)
        else:
            dense.append(parameter)
    return embeddings, dense


@torch.no_grad()
def sync_item_embeddings(trainer: torch.nn.Module, serving: torch.nn.Module) -> None:
    source = trainer._embedding_module._item_emb.weight
    destination = serving._embedding_module._item_emb.weight
    if destination.data_ptr() != source.data_ptr():
        destination.data.copy_(source.data)


@torch.no_grad()
def share_item_embedding_storage(
    trainer: torch.nn.Module, serving: torch.nn.Module
) -> None:
    """Alias serving to the trainer table without making it trainable."""
    source = trainer._embedding_module._item_emb.weight
    destination = serving._embedding_module._item_emb.weight
    destination.data = source.data
    if destination.data_ptr() != source.data_ptr():
        raise RuntimeError("failed to share trainer/serving item embedding storage")
    destination.requires_grad_(False)


def dense_param_l2(left: torch.nn.Module, right: torch.nn.Module) -> float:
    total = 0.0
    for (left_name, left_param), (right_name, right_param) in zip(
        left.named_parameters(), right.named_parameters()
    ):
        if left_name != right_name:
            raise RuntimeError(f"parameter name mismatch: {left_name} vs {right_name}")
        if "item_emb" in left_name:
            continue
        total += float((left_param.detach().float() - right_param.detach().float()).pow(2).sum())
    return total ** 0.5


def dense_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if "item_emb" in name:
            continue
        digest.update(name.encode("utf-8"))
        array = parameter.detach().float().cpu().contiguous().numpy()
        digest.update(array.tobytes())
    return digest.hexdigest()


def clone_cache(cache: CacheLayers) -> CacheLayers:
    return [(v.clone(), q.clone(), k.clone(), out.clone()) for v, q, k, out in cache]


def cache_prefix_max_diff(
    before: CacheLayers,
    after: CacheLayers,
    old_lengths: torch.Tensor,
    new_lengths: torch.Tensor,
) -> float:
    old_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(old_lengths)
    new_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
    result = 0.0
    for (v0, q0, k0, out0), (v1, q1, k1, out1) in zip(before, after):
        for batch_index in range(old_lengths.numel()):
            length = int(old_lengths[batch_index])
            old_start = int(old_offsets[batch_index])
            old_end = int(old_offsets[batch_index + 1])
            new_start = int(new_offsets[batch_index])
            if length:
                result = max(
                    result,
                    float(
                        (v1[new_start : new_start + length] - v0[old_start:old_end])
                        .abs()
                        .max()
                    ),
                    float(
                        (out1[new_start : new_start + length] - out0[old_start:old_end])
                        .abs()
                        .max()
                    ),
                    float((k1[batch_index, :length] - k0[batch_index, :length]).abs().max()),
                    float((q1[batch_index, :length] - q0[batch_index, :length]).abs().max()),
                )
    return result


def _expand_cache_one_token(
    cache: CacheLayers, old_lengths: torch.Tensor
) -> Tuple[CacheLayers, torch.Tensor, torch.Tensor]:
    device = old_lengths.device
    new_lengths = old_lengths + 1
    old_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(old_lengths)
    new_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
    new_positions = new_offsets[1:] - 1
    expanded: CacheLayers = []
    for values, padded_q, padded_k, outputs in cache:
        new_values = torch.zeros(
            int(new_offsets[-1]),
            values.shape[-1],
            device=device,
            dtype=values.dtype,
        )
        new_outputs = torch.zeros(
            int(new_offsets[-1]),
            outputs.shape[-1],
            device=device,
            dtype=outputs.dtype,
        )
        for batch_index in range(old_lengths.numel()):
            old_start = int(old_offsets[batch_index])
            old_end = int(old_offsets[batch_index + 1])
            new_start = int(new_offsets[batch_index])
            length = old_end - old_start
            if length:
                new_values[new_start : new_start + length] = values[old_start:old_end]
                new_outputs[new_start : new_start + length] = outputs[old_start:old_end]
        expanded.append(
            (new_values, padded_q.clone(), padded_k.clone(), new_outputs)
        )
    return expanded, new_lengths, new_positions


@torch.no_grad()
def encode_with_embedding_table(
    model,
    ids: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    embedding_table: torch.Tensor,
) -> torch.Tensor:
    model.eval()
    padded_ids, padded_ts, padded_lengths = pad_for_hstu(
        ids, timestamps, lengths, 11
    )
    embeddings = embedding_table.to(ids.device)[padded_ids]
    users = model.encode(
        past_lengths=padded_lengths,
        past_ids=padded_ids,
        past_embeddings=embeddings,
        past_payloads={"timestamps": padded_ts},
    )
    return normalize_t(users.float())


@torch.no_grad()
def encode_prefill_cache(
    model,
    ids: torch.Tensor,
    lengths: torch.Tensor,
    timestamps: torch.Tensor,
    embedding_table: torch.Tensor,
) -> Tuple[torch.Tensor, CacheLayers]:
    model.eval()
    padded_ids, padded_ts, padded_lengths = pad_for_hstu(
        ids, timestamps, lengths, 11
    )
    embeddings = embedding_table.to(ids.device)[padded_ids]
    users, cache = model.encode(
        past_lengths=padded_lengths,
        past_ids=padded_ids,
        past_embeddings=embeddings,
        past_payloads={"timestamps": padded_ts},
        return_cache_states=True,
    )
    if not isinstance(cache, list):
        raise TypeError("HSTU did not return per-layer cache states")
    return normalize_t(users.float()), clone_cache(cache)


@torch.no_grad()
def append_one_true_kv(
    model,
    cache: CacheLayers,
    old_lengths: torch.Tensor,
    ids: torch.Tensor,
    timestamps: torch.Tensor,
    embedding_table: torch.Tensor,
) -> Tuple[torch.Tensor, CacheLayers, torch.Tensor]:
    """Append exactly one token while preserving every old per-layer K/V slot."""
    old_position = int(old_lengths[0])
    if not torch.all(old_lengths == old_position):
        raise ValueError("append_one_true_kv requires equal batch lengths")
    expanded, new_lengths, new_positions = _expand_cache_one_token(
        cache, old_lengths
    )
    padded_ids, padded_ts, padded_lengths = pad_for_hstu(
        ids, timestamps, new_lengths, 11
    )
    embeddings = embedding_table.to(ids.device)[padded_ids]
    delta_offsets = (
        new_positions.to(torch.int64),
        torch.full(
            (new_lengths.numel(),),
            old_position,
            dtype=torch.int64,
            device=ids.device,
        ),
    )
    users, updated = model.encode(
        past_lengths=padded_lengths,
        past_ids=padded_ids,
        past_embeddings=embeddings,
        past_payloads={"timestamps": padded_ts},
        delta_x_offsets=delta_offsets,
        cache=expanded,
        return_cache_states=True,
    )
    if not isinstance(updated, list):
        raise TypeError("HSTU delta encode did not return cache states")
    return normalize_t(users.float()), clone_cache(updated), new_lengths


def make_sequence_tensors(
    pairs: Sequence[Tuple[int, int]],
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kept = list(pairs)[-max_seq_len:]
    ids = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    timestamps = torch.zeros(1, max_seq_len, dtype=torch.long, device=device)
    if kept:
        ids[0, : len(kept)] = torch.tensor(
            [item for item, _ in kept], dtype=torch.long, device=device
        )
        timestamps[0, : len(kept)] = torch.tensor(
            [timestamp for _, timestamp in kept],
            dtype=torch.long,
            device=device,
        )
    lengths = torch.tensor([len(kept)], dtype=torch.long, device=device)
    return ids, timestamps, lengths


@torch.no_grad()
def initialize_probe(
    model,
    user_id: int,
    prefill: Sequence[Tuple[int, int]],
    max_seq_len: int,
    embedding_table: torch.Tensor,
    device: torch.device,
) -> ProbeState:
    ids, timestamps, lengths = make_sequence_tensors(
        prefill, max_seq_len, device
    )
    user, cache = encode_prefill_cache(
        model, ids, lengths, timestamps, embedding_table
    )
    birth_embeddings = torch.zeros(
        max_seq_len,
        embedding_table.shape[-1],
        dtype=torch.float32,
        device="cpu",
    )
    length = int(lengths[0])
    if length:
        birth_embeddings[:length] = (
            embedding_table[ids[0, :length]].detach().float().cpu()
        )
    return ProbeState(
        user_id=int(user_id),
        ids=ids,
        timestamps=timestamps,
        length=lengths,
        cache=cache,
        birth_embeddings=birth_embeddings,
        last_user_embedding=user,
    )


@torch.no_grad()
def append_probe(
    model,
    state: ProbeState,
    item_id: int,
    timestamp: int,
    embedding_table: torch.Tensor,
    *,
    check_immutability: bool = False,
) -> float | None:
    old_length = int(state.length[0])
    if old_length >= state.ids.shape[1]:
        raise RuntimeError(
            f"probe {state.user_id} reached max sequence length {old_length}"
        )
    state.ids[0, old_length] = int(item_id)
    state.timestamps[0, old_length] = int(timestamp)
    old_lengths = state.length.clone()
    before = clone_cache(state.cache) if check_immutability else None
    user, state.cache, state.length = append_one_true_kv(
        model,
        state.cache,
        state.length,
        state.ids,
        state.timestamps,
        embedding_table,
    )
    state.birth_embeddings[old_length] = (
        embedding_table[int(item_id)].detach().float().cpu()
    )
    state.last_user_embedding = user
    state.appends += 1
    if before is None:
        return None
    return cache_prefix_max_diff(before, state.cache, old_lengths, state.length)


@torch.no_grad()
def rebuild_probe(
    model, state: ProbeState, embedding_table: torch.Tensor
) -> torch.Tensor:
    user, cache = encode_prefill_cache(
        model,
        state.ids,
        state.length,
        state.timestamps,
        embedding_table,
    )
    state.cache = cache
    length = int(state.length[0])
    state.birth_embeddings[:length] = (
        embedding_table[state.ids[0, :length]].detach().float().cpu()
    )
    state.last_user_embedding = user
    return user


def last_target_supervision_mask(
    ids: torch.Tensor,
    target_positions: torch.Tensor,
) -> torch.Tensor:
    """Mask that keeps only the newly placed target in sampled-softmax."""
    mask = torch.zeros_like(ids[:, 1:], dtype=torch.float32)
    supervised_index = (target_positions - 1).clamp(min=0, max=mask.shape[1] - 1)
    mask.scatter_(1, supervised_index.view(-1, 1), 1.0)
    return mask * (ids[:, 1:] != 0).float()


def online_train_step(
    trainer,
    serving,
    optimizer: torch.optim.Optimizer,
    loss_module,
    negative_sampler,
    examples: Sequence[Dict[str, Any]],
    max_seq_len: int,
    device: torch.device,
) -> float:
    """Update only item embeddings; serving observes the same table afterward."""
    trainer.train()
    serving.eval()
    assert_trainer_embedding_only(trainer)
    assert_serving_frozen(serving)
    batch = collate_batch(list(examples), max_seq_len, device)
    ids = batch["past_ids"].clone()
    timestamps = batch["past_ts"].clone()
    lengths = batch["lengths"]
    width = ids.shape[1]
    target_positions = lengths.clamp(max=width - 1)
    ids.scatter_(
        1,
        target_positions.view(-1, 1),
        batch["targets"].view(-1, 1),
    )
    last_timestamps = timestamps.gather(
        1, (lengths - 1).clamp(min=0).view(-1, 1)
    )
    timestamps.scatter_(
        1, target_positions.view(-1, 1), last_timestamps + 1
    )
    supervised_lengths = (lengths + 1).clamp(max=width)
    touched_ids = torch.unique(ids[ids > 0])
    touched_before = (
        trainer._embedding_module._item_emb.weight[touched_ids]
        .detach()
        .clone()
    )
    optimizer.zero_grad(set_to_none=True)
    input_embeddings = trainer.get_item_embeddings(ids)
    sequence_embeddings = trainer(
        past_lengths=supervised_lengths,
        past_ids=ids,
        past_embeddings=input_embeddings,
        past_payloads={"timestamps": timestamps},
    )
    negative_sampler._item_emb = trainer._embedding_module._item_emb
    # Event-level online learning: supervise only the newly arrived click.
    mask = last_target_supervision_mask(ids, target_positions)
    loss, _ = loss_module(
        lengths=supervised_lengths,
        output_embeddings=sequence_embeddings[:, :-1, :],
        supervision_ids=ids[:, 1:],
        supervision_embeddings=input_embeddings[:, 1:, :],
        supervision_weights=mask,
        negatives_sampler=negative_sampler,
        timestamps=timestamps,
    )
    loss.backward()
    dense_gradients = [
        name
        for name, parameter in trainer.named_parameters()
        if "item_emb" not in name and parameter.grad is not None
    ]
    if dense_gradients:
        raise RuntimeError(f"dense gradients exist: {dense_gradients[:10]}")
    torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in trainer.parameters() if parameter.requires_grad],
        1.0,
    )
    optimizer.step()
    touched_after = trainer._embedding_module._item_emb.weight[touched_ids].detach()
    max_embedding_update = float((touched_after - touched_before).abs().max())
    if max_embedding_update == 0.0:
        raise RuntimeError(
            "online optimizer step did not change any touched item embedding"
        )
    sync_item_embeddings(trainer, serving)
    trainer.eval()
    return float(loss.detach())


def sample_without_replacement(
    rng: np.random.Generator,
    num_items: int,
    target: int,
    count: int,
) -> np.ndarray:
    count = min(count, num_items - 1)
    values = rng.choice(num_items - 1, size=count, replace=False) + 1
    values = np.where(values >= target, values + 1, values)
    return values.astype(np.int64)

