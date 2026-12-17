"""Joint partial refresh of frozen HSTU per-layer KV states for an arbitrary row set.

hstu.py's delta path overwrites exactly one row per sequence, because its
flattened_offsets has one entry per batch element. Refreshing an arbitrary set S
of history rows therefore needs its own layer loop. This module re-implements
SequentialTransductionUnitJagged.forward (rel_bias, uvqk, silu, one head,
no concat_ua, eval mode) for one user:

- rows in S are recomputed from fresh layer inputs at every layer, and their
  K/V are written into working copies;
- every other row keeps the frozen K/V from the cache. Their outputs are never
  read, because layer l only consumes K/V of other rows.

Refreshing every valid row must reproduce the full recompute. The fbgemm jagged
ops used by the full encode do not support float64, so dense_fp64_user() gives
an exact-precision reference built from the same dense formulas.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Sequence

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch
import torch.nn.functional as F

from modeling import CacheLayers, ProbeState, clone_cache, encode_prefill_cache  # noqa: E402
from run_kuairand_step_lowrank_monitor import normalize_t, pad_for_hstu  # noqa: E402

MAX_OUTPUT_LEN = 11  # matches every pad_for_hstu call in the embedding-only pipeline


def angle_deg64(a: torch.Tensor, b: torch.Tensor) -> float:
    """Angle in degrees from a float64 cosine (resolves angles well below 0.02 deg)."""
    cosine = float((a.double().reshape(-1) * b.double().reshape(-1)).sum())
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))


def _check_supported(layer) -> None:
    if layer._normalization not in ("rel_bias", "hstu_rel_bias"):
        raise NotImplementedError(f"unsupported normalization {layer._normalization}")
    if layer._linear_activation != "silu" or layer._linear_config != "uvqk":
        raise NotImplementedError("only uvqk + silu is implemented")
    if layer._num_heads != 1 or layer._concat_ua:
        raise NotImplementedError("only one head without concat_ua is implemented")


@torch.no_grad()
def layer_inputs(model, ids, ts, lengths, embeddings) -> torch.Tensor:
    """Layer-1 input (1, M, D), built the same way as HSTU.generate_user_embeddings."""
    _, x, _ = model._input_features_preproc(
        past_lengths=lengths,
        past_ids=ids,
        past_embeddings=embeddings,
        past_payloads={"timestamps": ts},
    )
    return x


@torch.no_grad()
def relative_biases(model, ts) -> List[torch.Tensor]:
    """Per-layer relative bias (M, M). Row i uses timestamps[i + 1] (next-item gap)."""
    return [layer._rel_attn_bias(ts)[0] for layer in model._hstu._attention_layers]


@torch.no_grad()
def build_context(model, state: ProbeState, embedding_table: torch.Tensor) -> Dict:
    """Per-visit tensors shared by every refresh variant of this probe state.

    `birth` holds the embeddings each row had when it was appended. Positions
    beyond the valid length stay zero and are masked by the preprocessor.
    """
    model.eval()
    ids, ts, lengths = pad_for_hstu(
        state.ids, state.timestamps, state.length, MAX_OUTPUT_LEN
    )
    padded_len = int(ids.shape[1])
    if padded_len != int(model._attn_mask.shape[0]):
        raise RuntimeError(
            f"padded length {padded_len} != attention mask {int(model._attn_mask.shape[0])}"
        )
    current = embedding_table.to(ids.device)[ids]
    birth = torch.zeros_like(current)
    stored = state.birth_embeddings.to(device=ids.device, dtype=current.dtype)
    birth[0, : stored.shape[0]] = stored
    invalid = 1.0 - model._attn_mask.to(current.dtype)
    return {
        "length": int(state.length[0]),
        "ids": ids,
        "ts": ts,
        "lengths": lengths,
        "current": current,
        "birth": birth,
        "x_current": layer_inputs(model, ids, ts, lengths, current),
        "x_birth": layer_inputs(model, ids, ts, lengths, birth),
        "rabs": relative_biases(model, ts),
        "invalid": invalid,
    }


@torch.no_grad()
def refresh_user(
    model,
    cache: CacheLayers,
    layer_input: torch.Tensor,
    rabs: List[torch.Tensor],
    invalid: torch.Tensor,
    rows: torch.Tensor,
    length: int,
    *,
    commit: bool = False,
) -> torch.Tensor:
    """Jointly recompute `rows` through all layers and return the user vector (1, D).

    cache: per layer (values[length, lin], padded_q[1, M, att], padded_k[1, M, att], outputs).
    layer_input: (1, M, D) layer-1 inputs; only the rows in `rows` are read.
    rows: sorted unique int64 positions in [0, length) that end with length - 1.
    commit: if True, write the new K/V/outputs for `rows` back into `cache`.
    """
    if model.training:
        raise RuntimeError("refresh_user must run in eval mode")
    if rows.numel() == 0 or int(rows[-1]) != length - 1:
        raise ValueError("rows must be non-empty and end with the last valid position")
    padded_len = int(layer_input.shape[1])
    x = layer_input[0].index_select(0, rows)
    for layer, rab, (values, padded_q, padded_k, outputs) in zip(
        model._hstu._attention_layers, rabs, cache
    ):
        _check_supported(layer)
        lin = int(layer._linear_dim)
        att = int(layer._attention_dim)
        if values.shape[0] != length:
            raise RuntimeError(f"cache has {values.shape[0]} rows, expected {length}")
        mm = F.silu(torch.mm(layer._norm_input(x), layer._uvqk))
        u, v_new, q_new, k_new = torch.split(mm, [lin, lin, att, att], dim=1)
        v_full = torch.zeros((padded_len, lin), dtype=x.dtype, device=x.device)
        v_full[:length] = values
        v_full = v_full.index_copy(0, rows, v_new)
        q_full = padded_q[0].index_copy(0, rows, q_new)
        k_full = padded_k[0].index_copy(0, rows, k_new)
        scores = q_full.index_select(0, rows) @ k_full.T + rab.index_select(0, rows)
        weights = F.silu(scores) / padded_len * invalid.index_select(0, rows)
        attn = weights @ v_full
        x = layer._o(u * layer._norm_attn_output(attn)) + x
        if commit:
            values.index_copy_(0, rows, v_new)
            padded_q[0].index_copy_(0, rows, q_new)
            padded_k[0].index_copy_(0, rows, k_new)
            outputs.index_copy_(0, rows, x)
    return model._output_postproc(x[-1:]).reshape(1, -1)


@torch.no_grad()
def refresh_rows(
    model,
    state: ProbeState,
    ctx: Dict,
    positions: Sequence[int],
    *,
    birth_inputs: bool = False,
    commit: bool = False,
) -> torch.Tensor:
    """Refresh `positions` plus the last valid row, using current (or birth) inputs."""
    length = ctx["length"]
    chosen = sorted({int(p) for p in positions} | {length - 1})
    rows = torch.as_tensor(chosen, dtype=torch.long, device=ctx["ids"].device)
    layer_input = ctx["x_birth"] if birth_inputs else ctx["x_current"]
    return refresh_user(
        model,
        state.cache,
        layer_input,
        ctx["rabs"],
        ctx["invalid"],
        rows,
        length,
        commit=commit,
    )


def clone_probe(state: ProbeState) -> ProbeState:
    """Independent copy of a probe (ids, cache, birth embeddings, user vector)."""
    return ProbeState(
        user_id=int(state.user_id),
        ids=state.ids.clone(),
        timestamps=state.timestamps.clone(),
        length=state.length.clone(),
        cache=clone_cache(state.cache),
        birth_embeddings=state.birth_embeddings.clone(),
        appends=int(state.appends),
        last_user_embedding=(
            None
            if state.last_user_embedding is None
            else state.last_user_embedding.clone()
        ),
    )


@torch.no_grad()
def attention_mass(model, state: ProbeState, ctx: Dict) -> torch.Tensor:
    """Sum over layers of |SiLU(q_last · k + rab) / M| on the frozen cache, per key."""
    length = ctx["length"]
    padded_len = int(ctx["ids"].shape[1])
    mass = torch.zeros(length, dtype=torch.float32, device=ctx["ids"].device)
    for _layer, rab, (_values, padded_q, padded_k, _outputs) in zip(
        model._hstu._attention_layers, ctx["rabs"], state.cache
    ):
        scores = padded_q[0, length - 1] @ padded_k[0].T + rab[length - 1]
        weights = F.silu(scores) / padded_len * ctx["invalid"][length - 1]
        mass = mass + weights[:length].abs()
    return mass


@torch.no_grad()
def commit_refresh(
    model, state: ProbeState, ctx: Dict, positions: Sequence[int]
) -> tuple:
    """Refresh `positions` plus the last row, write K/V/outputs back, update birth.

    Returns (user_vector, n_rows_written). After this call the refreshed rows
    are treated as newly born on the current item table.
    """
    length = ctx["length"]
    chosen = sorted({int(p) for p in positions} | {length - 1})
    user = refresh_rows(model, state, ctx, chosen, commit=True)
    rows = torch.as_tensor(chosen, dtype=torch.long, device=ctx["ids"].device)
    state.birth_embeddings[chosen] = (
        ctx["current"][0].index_select(0, rows).detach().float().cpu()
    )
    state.last_user_embedding = user
    return user, len(chosen)


@torch.no_grad()
def birth_user(model, ctx: Dict) -> torch.Tensor:
    """Full recompute with birth-time inputs and current timestamps (no embedding drift)."""
    users = model.encode(
        past_lengths=ctx["lengths"],
        past_ids=ctx["ids"],
        past_embeddings=ctx["birth"],
        past_payloads={"timestamps": ctx["ts"]},
    )
    return normalize_t(users.float())


@torch.no_grad()
def dense_fp64_user(model64, state: ProbeState, embedding_table: torch.Tensor) -> torch.Tensor:
    """Exact-precision full recompute on the current table and timestamps.

    model64 must be a float64 copy of the serving model (dense weights unchanged).
    Every row is recomputed from fresh inputs, so the cache contents are unused.
    """
    table64 = embedding_table.detach().double()
    ctx = build_context(model64, state, table64)
    length = ctx["length"]
    padded_len = int(ctx["ids"].shape[1])
    device = ctx["ids"].device
    zero_cache = []
    for layer in model64._hstu._attention_layers:
        lin, att, dim = int(layer._linear_dim), int(layer._attention_dim), int(layer._embedding_dim)
        zero_cache.append(
            (
                torch.zeros((length, lin), dtype=torch.float64, device=device),
                torch.zeros((1, padded_len, att), dtype=torch.float64, device=device),
                torch.zeros((1, padded_len, att), dtype=torch.float64, device=device),
                torch.zeros((length, dim), dtype=torch.float64, device=device),
            )
        )
    rows = torch.arange(length, dtype=torch.long, device=device)
    return refresh_user(
        model64, zero_cache, ctx["x_current"], ctx["rabs"], ctx["invalid"], rows, length
    )


@torch.no_grad()
def verify_refresh(model, state: ProbeState, embedding_table, ctx: Dict, oracle) -> Dict[str, float]:
    """Identity checks on the live probe state (angles in degrees, float64 cosine).

    all_rows: refreshing every row from current inputs must equal the oracle.
    fresh_last_row: a fully fresh cache plus a last-row refresh must equal the oracle.
    stale_last_row: refreshing only the last row from birth inputs and the stale
        cache must reproduce the stored stale user vector.
    """
    length = ctx["length"]
    device = ctx["ids"].device
    all_rows = torch.arange(length, dtype=torch.long, device=device)
    last_row = torch.tensor([length - 1], dtype=torch.long, device=device)
    full = refresh_user(
        model, state.cache, ctx["x_current"], ctx["rabs"], ctx["invalid"], all_rows, length
    )
    fresh_user, fresh_cache = encode_prefill_cache(
        model, state.ids, state.length, state.timestamps, embedding_table
    )
    fresh_last = refresh_user(
        model, fresh_cache, ctx["x_current"], ctx["rabs"], ctx["invalid"], last_row, length
    )
    stale_last = refresh_user(
        model, state.cache, ctx["x_birth"], ctx["rabs"], ctx["invalid"], last_row, length
    )
    return {
        "all_rows_vs_oracle_deg": angle_deg64(full, oracle),
        "fresh_encode_vs_oracle_deg": angle_deg64(fresh_user, oracle),
        "fresh_last_row_vs_oracle_deg": angle_deg64(fresh_last, oracle),
        "stale_last_row_vs_state_deg": angle_deg64(stale_last, state.last_user_embedding),
    }
