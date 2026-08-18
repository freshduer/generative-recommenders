#!/usr/bin/env python3
"""Canonical chronological KuaiRand trainer/serving frozen true-KV experiment."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

from data import (  # noqa: E402
    DEFAULT_ONLINE_LOG,
    TemporalData,
    build_histories,
    prepare_temporal_data,
    sha256_file,
)
from metrics import (  # noqa: E402
    aggregate_method_rows,
    evaluate_embedding,
    sampled_target_metrics,
    trend_diagnostics,
)
from modeling import (  # noqa: E402
    ProbeState,
    append_probe,
    assert_serving_frozen,
    assert_trainer_embedding_only,
    build_hstu,
    clone_cache,
    dense_param_l2,
    dense_sha256,
    encode_prefill_cache,
    encode_with_embedding_table,
    freeze_all,
    freeze_dense_train_embeddings,
    initialize_probe,
    load_checkpoint,
    online_train_step,
    rebuild_probe,
    sample_without_replacement,
    set_seed,
    share_item_embedding_storage,
    split_trainer_parameters,
)
from sidecar import (  # noqa: E402
    TransitionBatch,
    calibrate_staleness_monitor,
    make_transition_sample,
    predict_one,
    sidecar_constructors,
    sidecar_staleness_components,
    stack_transition_samples,
    train_sidecar_suite,
)


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _cpu_byte_tensor(state: Any) -> torch.Tensor:
    if not torch.is_tensor(state):
        state = torch.tensor(state, dtype=torch.uint8)
    return state.detach().to("cpu").contiguous().byte()


def snapshot_rng(device: torch.device) -> Dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "numpy": np.random.get_state(),
    }


def restore_rng(payload: Mapping[str, Any], device: torch.device) -> None:
    torch.set_rng_state(_cpu_byte_tensor(payload["torch"]))
    cuda_state = payload.get("cuda")
    if cuda_state is not None and device.type == "cuda":
        if isinstance(cuda_state, (list, tuple)):
            torch.cuda.set_rng_state_all(
                [_cpu_byte_tensor(state) for state in cuda_state]
            )
        else:
            torch.cuda.set_rng_state(_cpu_byte_tensor(cuda_state))
    if payload.get("numpy") is not None:
        np.random.set_state(payload["numpy"])


def protocol_fingerprint(args, temporal: TemporalData, checkpoint_sha: str) -> Dict[str, Any]:
    return {
        "manifest_sha256": temporal.metadata["manifest_sha256"],
        "online_log": temporal.metadata["online_log"],
        "checkpoint_sha256": checkpoint_sha,
        "prefill_len": args.prefill_len,
        "cohort_size": args.cohort_size,
        "cheap_monitor_every_probe_clicks": 1,
        "expensive_observation_every_probe_clicks": args.cohort_size,
        "calibration_observations": args.calibration_observations,
        "test_observations": args.test_observations,
        "n_probe": args.n_probe,
        "dim": args.dim,
        "n_blocks": args.n_blocks,
        "emb_lr": args.emb_lr,
        "update_every": args.update_every,
        "train_batch_size": args.train_batch_size,
        "online_training_enabled": not args.disable_online_training,
        "probe_user_ids": list(temporal.probe_user_ids),
        "serving_update_contract": "evaluate_then_sampled_minibatch_train",
        "phase_start_cache_policy": "fresh_current_embedding_prefill",
    }


def is_evaluable_next(event) -> bool:
    value = getattr(event, "next_item_id", None)
    if value is None:
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)


def make_dual_models(
    *,
    num_items: int,
    max_seq_len: int,
    dim: int,
    n_blocks: int,
    dropout: float,
    checkpoint: str,
    emb_lr: float,
    dense_lr: float,
    weight_decay: float,
    num_negatives: int,
    temperature: float,
    device: torch.device,
):
    def _build():
        return build_hstu(
            num_items=num_items,
            max_seq=max_seq_len,
            dim=dim,
            n_blocks=n_blocks,
            dropout=dropout,
        ).to(device)

    trainer = _build()
    checkpoint_info = load_checkpoint(trainer, checkpoint, device)
    serving = _build()
    load_checkpoint(serving, checkpoint, device)
    trainer_counts = freeze_dense_train_embeddings(trainer)
    serving_counts = freeze_all(serving)
    serving.eval()
    assert_trainer_embedding_only(trainer)
    assert_serving_frozen(serving)
    embeddings, dense = split_trainer_parameters(trainer)
    if not embeddings or not dense:
        raise RuntimeError("failed to split item embedding and dense parameters")
    if any(parameter.requires_grad for parameter in dense):
        raise RuntimeError("anchor dense parameters must remain frozen online")
    optimizer = torch.optim.AdamW(
        embeddings,
        lr=emb_lr,
        weight_decay=weight_decay,
    )
    share_item_embedding_storage(trainer, serving)
    loss_module = SampledSoftmaxLoss(
        num_to_sample=num_negatives,
        softmax_temperature=temperature,
        model=trainer,
    ).to(device)
    sampler = LocalNegativesSampler(
        num_items=num_items,
        item_emb=trainer._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    report = {
        "trainer_updates_dense": False,
        "trainer_updates_item_embeddings": True,
        "serving_dense_pinned": True,
        "shared_embedding_storage": (
            trainer._embedding_module._item_emb.weight.data_ptr()
            == serving._embedding_module._item_emb.weight.data_ptr()
        ),
        "trainer_counts": trainer_counts,
        "serving_counts": serving_counts,
        "serving_dense_sha256": dense_sha256(serving),
        "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
    }
    return trainer, serving, optimizer, loss_module, sampler, checkpoint_info, report


def initialize_probe_states(
    model,
    temporal: TemporalData,
    histories: Mapping[int, Sequence[Tuple[int, int]]],
    *,
    prefill_len: int,
    max_seq_len: int,
    device: torch.device,
) -> Dict[int, ProbeState]:
    embedding_table = model._embedding_module._item_emb.weight.detach()
    states = {}
    for uid in temporal.probe_user_ids:
        prefill = list(histories[uid])[-prefill_len:]
        if len(prefill) < prefill_len:
            raise RuntimeError(f"probe {uid} has only {len(prefill)} prefill events")
        # Serving KV is (re)built from the latest prefill_len clicks using the
        # current serving embeddings. Calibration and May test therefore start
        # with a fresh prefix and only accumulate true-KV staleness afterward.
        states[uid] = initialize_probe(
            model,
            uid,
            prefill,
            max_seq_len,
            embedding_table,
            device,
        )
    return states


@torch.no_grad()
def no_update_sanity(
    model,
    temporal: TemporalData,
    *,
    prefill_len: int,
    max_seq_len: int,
    device: torch.device,
    appends: int = 3,
) -> Dict[str, float]:
    uid = temporal.probe_user_ids[0]
    state = initialize_probe(
        model,
        uid,
        temporal.anchor_sequences[uid][-prefill_len:],
        max_seq_len,
        model._embedding_module._item_emb.weight.detach(),
        device,
    )
    events = temporal.calibration_events[
        temporal.calibration_events.user_id == uid
    ].iloc[:appends]
    cosines = []
    angles = []
    prefix_diffs = []
    for event in events.itertuples(index=False):
        prefix_diff = append_probe(
            model,
            state,
            int(event.item_id),
            int(event.time_ms),
            model._embedding_module._item_emb.weight.detach(),
            check_immutability=True,
        )
        oracle = encode_with_embedding_table(
            model,
            state.ids,
            state.length,
            state.timestamps,
            model._embedding_module._item_emb.weight.detach(),
        )
        cosine = float((state.last_user_embedding * oracle).sum())
        cosines.append(cosine)
        angles.append(
            math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))
        )
        prefix_diffs.append(float(prefix_diff or 0.0))
    min_cosine = min(cosines) if cosines else 1.0
    baseline_angle = math.degrees(math.acos(min(max(min_cosine, -1.0), 1.0)))
    report = {
        "n": len(cosines),
        "min_cosine": min_cosine,
        "baseline_angle_deg": baseline_angle,
        "angle_by_append_deg": angles,
        "max_prefix_abs_diff": max(prefix_diffs) if prefix_diffs else 0.0,
    }
    # HSTU's incremental and one-shot kernels are not bit-equivalent. Keep this
    # as an explicit raw control and never subtract it from primary results.
    if report["max_prefix_abs_diff"] > 1e-5:
        raise RuntimeError(f"cache immutability sanity failed: {report}")
    if report["min_cosine"] < 0.999 or baseline_angle > 2.5:
        raise RuntimeError(f"no-update true-KV sanity failed: {report}")
    print(f"no-update true-KV sanity: {report}", flush=True)
    return report


def make_online_example(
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


def make_sample(
    *,
    state: ProbeState,
    event,
    target_item: int,
    evaluable: bool,
    model,
    rng: np.random.Generator,
    candidate_count: int,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    embedding_table = model._embedding_module._item_emb.weight.detach()
    oracle = encode_with_embedding_table(
        model,
        state.ids,
        state.length,
        state.timestamps,
        embedding_table,
    )
    negatives = sample_without_replacement(
        rng,
        embedding_table.shape[0] - 1,
        int(target_item),
        candidate_count - 1,
    )
    candidate_ids = torch.tensor(
        [int(target_item), *negatives.tolist()], dtype=torch.long
    )
    sample = make_transition_sample(
        user_id=state.user_id,
        interaction_index=state.appends,
        timestamp=int(event.time_ms),
        ids=state.ids,
        timestamps=state.timestamps,
        length=int(state.length[0]),
        birth_embeddings=state.birth_embeddings,
        current_embedding_table=embedding_table,
        u_stale=state.last_user_embedding,
        u_oracle=oracle,
        candidate_ids=candidate_ids,
        evaluable=evaluable,
    )
    return sample, oracle


def make_monitor_sample(
    *,
    state: ProbeState,
    event,
    model,
) -> TransitionBatch:
    """Build the cheap delta/age input without an oracle or ranking catalog."""
    embedding_table = model._embedding_module._item_emb.weight.detach()
    sample = make_transition_sample(
        user_id=state.user_id,
        interaction_index=state.appends,
        timestamp=int(event.time_ms),
        ids=state.ids,
        timestamps=state.timestamps,
        length=int(state.length[0]),
        birth_embeddings=state.birth_embeddings,
        current_embedding_table=embedding_table,
        u_stale=state.last_user_embedding,
        u_oracle=state.last_user_embedding,
        candidate_ids=torch.tensor([1], dtype=torch.long),
        evaluable=False,
    )
    return stack_transition_samples([sample])


def maybe_train(
    *,
    pending: List[Dict[str, Any]],
    update_every: int,
    train_batch_size: int,
    trainer,
    serving,
    optimizer,
    loss_module,
    sampler,
    max_seq_len: int,
    device: torch.device,
    rng: np.random.Generator,
    loss_log: List[Dict[str, float]],
    event_count: int,
) -> int:
    if len(pending) < update_every:
        return 0
    batch_size = min(train_batch_size, len(pending))
    # One unbiased minibatch per update window keeps the online workload
    # bounded. Every click is eligible, but we do not replay the entire stream.
    selected = rng.choice(len(pending), size=batch_size, replace=False)
    batch = [pending[int(index)] for index in selected]
    window_size = len(pending)
    pending.clear()
    loss = online_train_step(
        trainer,
        serving,
        optimizer,
        loss_module,
        sampler,
        batch,
        max_seq_len,
        device,
    )
    loss_log.append(
        {
            "event_count": event_count,
            "loss": loss,
            "window_examples": window_size,
            "sampled_examples": batch_size,
            "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
        }
    )
    return 1


def run_calibration(
    args,
    temporal: TemporalData,
    trainer,
    serving,
    optimizer,
    loss_module,
    sampler,
    device: torch.device,
    output_dir: str,
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, Any]]:
    print(
        "=== calibration: Apr22-Apr30 embedding-only trainer + frozen dense/KV ===",
        flush=True,
    )
    max_seq_len = int(temporal.manifest_meta["max_seq_len"])
    histories = build_histories(temporal.anchor_sequences, max_seq_len)
    states = initialize_probe_states(
        serving,
        temporal,
        histories,
        prefill_len=args.prefill_len,
        max_seq_len=max_seq_len,
        device=device,
    )
    rng = np.random.default_rng(args.seed + 100)
    pending: List[Dict[str, Any]] = []
    samples: List[Dict[str, torch.Tensor]] = []
    loss_log: List[Dict[str, float]] = []
    optimizer_steps = 0
    max_appends = args.calibration_observations * args.cohort_size
    probe_set = set(temporal.probe_user_ids)
    serving_dense_before = dense_sha256(serving)
    trainer_dense_before = dense_sha256(trainer)
    total = len(temporal.calibration_events)
    observation_slots = 0
    evaluable_observations = 0

    for event_count, event in enumerate(
        temporal.calibration_events.itertuples(index=False), start=1
    ):
        uid = int(event.user_id)
        item_id = int(event.item_id)
        history = histories.setdefault(uid, [])
        # Observe first, then train causally on this click like all other
        # traffic. Excluding probes suppresses the drift being measured.
        example = (
            None
            if args.disable_online_training
            else make_online_example(uid, item_id, history, max_seq_len)
        )

        state = states.get(uid)
        if state is not None and state.appends < max_appends:
            prefix_diff = append_probe(
                serving,
                state,
                item_id,
                int(event.time_ms),
                serving._embedding_module._item_emb.weight.detach(),
                check_immutability=(
                    state.appends == 0
                    or (state.appends + 1) % args.cohort_size == 0
                ),
            )
            if prefix_diff is not None and prefix_diff > 1e-5:
                raise RuntimeError(
                    f"cache prefix changed for user {uid}: {prefix_diff}"
                )
            if state.appends % args.cohort_size == 0:
                observation_slots += 1
                evaluable = is_evaluable_next(event)
                if evaluable:
                    evaluable_observations += 1
                sample, _oracle = make_sample(
                    state=state,
                    event=event,
                    target_item=(
                        int(event.next_item_id) if evaluable else 1
                    ),
                    evaluable=evaluable,
                    model=serving,
                    rng=rng,
                    candidate_count=args.candidate_count,
                )
                samples.append(sample)

        if example is not None:
            pending.append(example)
        history.append((item_id, int(event.time_ms)))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
        optimizer_steps += maybe_train(
            pending=pending,
            update_every=args.update_every,
            train_batch_size=args.train_batch_size,
            trainer=trainer,
            serving=serving,
            optimizer=optimizer,
            loss_module=loss_module,
            sampler=sampler,
            max_seq_len=max_seq_len,
            device=device,
            rng=rng,
            loss_log=loss_log,
            event_count=event_count,
        )
        if event_count % 100_000 == 0 or event_count == total:
            collected = sum(state.appends for state in states.values())
            print(
                f"  calibration events={event_count}/{total} "
                f"optimizer_steps={optimizer_steps} probe_appends={collected} "
                f"samples={len(samples)} trainer_vs_serving_dense_l2="
                f"{dense_param_l2(trainer, serving):.6g}",
                flush=True,
            )

    if dense_sha256(serving) != serving_dense_before:
        raise RuntimeError("serving dense parameters changed during calibration")
    if dense_sha256(trainer) != trainer_dense_before:
        raise RuntimeError("trainer dense parameters changed during calibration")
    if dense_param_l2(trainer, serving) != 0.0:
        raise RuntimeError("trainer and serving dense parameters diverged")
    assert_trainer_embedding_only(trainer)
    assert_serving_frozen(serving)
    transitions = stack_transition_samples(samples)
    transition_path = os.path.join(output_dir, "calibration_transitions.pt")
    torch.save(transitions.to_dict(), transition_path)

    val_start = int(
        temporal.calibration_events[
            temporal.calibration_events.date >= args.validation_start_date
        ].time_ms.min()
    )
    models, sidecar_report = train_sidecar_suite(
        transitions,
        device,
        val_start_timestamp=val_start,
        hidden=args.sidecar_hidden,
        epochs=args.sidecar_epochs,
        lr=args.sidecar_lr,
    )
    monitor_report = calibrate_staleness_monitor(
        transitions, models["attention"], device
    )
    sidecar_report["staleness_monitor"] = monitor_report
    state_path = os.path.join(output_dir, "calibration_state.pt")
    fingerprint = protocol_fingerprint(
        args, temporal, sha256_file(args.checkpoint)
    )
    rng_state = snapshot_rng(device)
    torch.save(
        {
            "trainer_state_dict": trainer.state_dict(),
            "serving_emb": serving._embedding_module._item_emb.weight.detach().cpu(),
            "optimizer_state_dict": optimizer.state_dict(),
            "sidecars": {
                name: sidecar.state_dict() for name, sidecar in models.items()
            },
            "sidecar_hidden": args.sidecar_hidden,
            "sidecar_report": sidecar_report,
            "serving_dense_sha256": serving_dense_before,
            "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
            "optimizer_steps": optimizer_steps,
            "loss_log": loss_log,
            "protocol": fingerprint,
            "rng": rng_state,
        },
        state_path,
    )
    report = {
        "state_path": os.path.abspath(state_path),
        "transition_path": os.path.abspath(transition_path),
        "n_samples": len(transitions),
        "optimizer_steps": optimizer_steps,
        "n_observation_slots": observation_slots,
        "n_evaluable_observations": evaluable_observations,
        "next_click_coverage": (
            evaluable_observations / max(observation_slots, 1)
        ),
        "serving_dense_sha256": serving_dense_before,
        "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
        "sidecars": sidecar_report,
        "probe_users": sorted(probe_set),
    }
    json_dump(os.path.join(output_dir, "calibration_report.json"), report)
    return models, report


def load_calibration(
    path: str,
    trainer,
    serving,
    optimizer,
    device: torch.device,
    expected_protocol: Mapping[str, Any] | None = None,
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    trainer.load_state_dict(payload["trainer_state_dict"], strict=True)
    serving._embedding_module._item_emb.weight.data.copy_(
        payload["serving_emb"].to(device)
    )
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if dense_sha256(serving) != payload["serving_dense_sha256"]:
        raise RuntimeError("serving dense hash changed while loading calibration")
    if expected_protocol is not None:
        saved = payload.get("protocol")
        if saved != expected_protocol:
            raise RuntimeError(
                "calibration protocol mismatch; refusing to mix incompatible runs"
            )
    if "rng" in payload:
        restore_rng(payload["rng"], device)
    assert_serving_frozen(serving)
    dim = int(serving._embedding_module._item_emb.weight.shape[-1])
    constructors = sidecar_constructors(dim, int(payload["sidecar_hidden"]))
    models = {}
    for name, state in payload["sidecars"].items():
        sidecar = constructors[name]().to(device)
        sidecar.load_state_dict(state, strict=True)
        sidecar.eval()
        models[name] = sidecar
    return models, payload


def policy_trigger(
    args,
    interaction_index: int,
    staleness_score: float,
) -> bool:
    if args.policy == "never":
        return False
    if args.policy == "periodic":
        interval = args.periodic_cohorts * args.cohort_size
        return interval > 0 and interaction_index % interval == 0
    if args.policy == "threshold":
        return staleness_score >= args.staleness_threshold
    raise ValueError(args.policy)


def add_method_record(
    records: List[Dict[str, Any]],
    *,
    method: str,
    user: torch.Tensor,
    oracle: torch.Tensor,
    target_item: int | None,
    embedding_table: torch.Tensor,
    sample: TransitionBatch,
    state: ProbeState,
    staleness_score: float,
    triggered: bool,
    event,
    staleness_components: Mapping[str, float] | None = None,
    attention: torch.Tensor | None = None,
    kv_baseline_angle_deg: float = 0.0,
) -> None:
    metrics = evaluate_embedding(
        user, oracle, target_item, embedding_table, k=10
    )
    if target_item is not None:
        metrics.update(
            sampled_target_metrics(user.cpu(), sample.candidates[0].float())
        )
    raw_angle = float(metrics["angle_deg_vs_oracle"])
    metrics["angle_deg_vs_oracle_raw"] = raw_angle
    metrics["angle_deg_vs_oracle"] = raw_angle
    length = int(state.length[0])
    delta_norm = sample.delta[0, :length].float().norm(dim=-1)
    changed_fraction = float((delta_norm > 1e-8).float().mean())
    record: Dict[str, Any] = {
        "user_id": state.user_id,
        "interaction_index": state.appends,
        "sequence_length": length,
        "method": method,
        "event_time_ms": int(event.time_ms),
        "date": int(event.date),
        "evaluable_next": target_item is not None,
        "staleness_score": staleness_score,
        "changed_token_fraction": changed_fraction,
        "triggered": bool(triggered),
        "kv_baseline_angle_deg": kv_baseline_angle_deg,
        **metrics,
    }
    if staleness_components is not None:
        record.update(
            {
                f"monitor_{name}": float(value)
                for name, value in staleness_components.items()
                if name != "score"
            }
        )
    if attention is not None:
        weights = attention[0, :length].float()
        quarter = max(1, length // 4)
        record["attention_recent_quarter_mass"] = float(
            weights[-quarter:].sum()
        )
        record["attention_oldest_quarter_mass"] = float(
            weights[:quarter].sum()
        )
    records.append(record)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_serving(
    model,
    state: ProbeState,
    sample: TransitionBatch,
    attention_model,
    embedding_table: torch.Tensor,
    target_item: int | None,
    timestamp: int,
    device: torch.device,
    repeats: int,
) -> Dict[str, Any]:
    if repeats <= 0:
        return {}
    timings: Dict[str, List[float]] = {
        "full_recompute_ms": [],
        "kv_rebuild_ms": [],
        "attention_ms": [],
        "append_one_ms": [],
    }
    for _ in range(repeats):
        _synchronize(device)
        start = time.perf_counter()
        encode_with_embedding_table(
            model, state.ids, state.length, state.timestamps, embedding_table
        )
        _synchronize(device)
        timings["full_recompute_ms"].append((time.perf_counter() - start) * 1000)

        _synchronize(device)
        start = time.perf_counter()
        encode_prefill_cache(
            model, state.ids, state.length, state.timestamps, embedding_table
        )
        _synchronize(device)
        timings["kv_rebuild_ms"].append((time.perf_counter() - start) * 1000)

        _synchronize(device)
        start = time.perf_counter()
        predict_one(attention_model, sample, device)
        _synchronize(device)
        timings["attention_ms"].append((time.perf_counter() - start) * 1000)

        if int(state.length[0]) < state.ids.shape[1]:
            clone = ProbeState(
                user_id=state.user_id,
                ids=state.ids.clone(),
                timestamps=state.timestamps.clone(),
                length=state.length.clone(),
                cache=clone_cache(state.cache),
                birth_embeddings=state.birth_embeddings.clone(),
                appends=state.appends,
                last_user_embedding=state.last_user_embedding.clone(),
            )
            dummy_item = (
                int(target_item)
                if target_item is not None
                else max(int(clone.ids[0, max(int(clone.length[0]) - 1, 0)]), 1)
            )
            _synchronize(device)
            start = time.perf_counter()
            append_probe(
                model,
                clone,
                dummy_item,
                timestamp,
                embedding_table,
            )
            _synchronize(device)
            timings["append_one_ms"].append((time.perf_counter() - start) * 1000)
    summary: Dict[str, Any] = {"repeats": repeats}
    for name, values in timings.items():
        if values:
            summary[name] = {
                "median": statistics.median(values),
                "mean": statistics.mean(values),
                "p90": float(np.quantile(values, 0.9)),
            }
    full = summary.get("full_recompute_ms", {}).get("median")
    attention = summary.get("attention_ms", {}).get("median")
    if full and attention:
        summary["attention_vs_full_speedup"] = full / max(attention, 1e-12)
    return summary


def run_test(
    args,
    temporal: TemporalData,
    trainer,
    serving,
    optimizer,
    loss_module,
    sampler,
    sidecars: Mapping[str, torch.nn.Module],
    device: torch.device,
    output_dir: str,
) -> Dict[str, Any]:
    print(
        f"=== test: May1-May8 policy={args.policy} "
        f"periodic={args.periodic_cohorts} threshold={args.staleness_threshold} ===",
        flush=True,
    )
    max_seq_len = int(temporal.manifest_meta["max_seq_len"])
    histories = build_histories(
        temporal.anchor_sequences,
        max_seq_len,
        temporal.calibration_events.itertuples(index=False),
    )
    states = initialize_probe_states(
        serving,
        temporal,
        histories,
        prefill_len=args.prefill_len,
        max_seq_len=max_seq_len,
        device=device,
    )
    max_appends = args.test_observations * args.cohort_size
    if args.prefill_len + max_appends > max_seq_len:
        raise ValueError(
            f"prefill {args.prefill_len} + test appends {max_appends} "
            f"> max_seq_len {max_seq_len}"
        )
    rng = np.random.default_rng(args.seed + 200)
    pending: List[Dict[str, Any]] = []
    loss_log: List[Dict[str, float]] = []
    records: List[Dict[str, Any]] = []
    optimizer_steps = 0
    rebuilds = 0
    serving_dense_before = dense_sha256(serving)
    probe_set = set(temporal.probe_user_ids)
    benchmark: Dict[str, Any] = {}
    total = len(temporal.test_events)
    observation_slots = 0
    evaluable_observations = 0
    kv_baseline = float(getattr(args, "kv_baseline_angle_deg", 0.0))
    trainer_dense_before = dense_sha256(trainer)

    for event_count, event in enumerate(
        temporal.test_events.itertuples(index=False), start=1
    ):
        uid = int(event.user_id)
        item_id = int(event.item_id)
        history = histories.setdefault(uid, [])
        example = (
            None
            if args.disable_online_training
            else make_online_example(uid, item_id, history, max_seq_len)
        )
        state = states.get(uid)
        if state is not None and state.appends < max_appends:
            prefix_diff = append_probe(
                serving,
                state,
                item_id,
                int(event.time_ms),
                serving._embedding_module._item_emb.weight.detach(),
                check_immutability=(
                    state.appends == 0
                    or (state.appends + 1) % args.cohort_size == 0
                ),
            )
            if prefix_diff is not None and prefix_diff > 1e-5:
                raise RuntimeError(
                    f"cache prefix changed for user {uid}: {prefix_diff}"
                )
            if state.appends % args.cohort_size == 0:
                observation_slots += 1
                evaluable = is_evaluable_next(event)
                if evaluable:
                    evaluable_observations += 1
                target_item = int(event.next_item_id) if evaluable else None
                sample_dict, oracle = make_sample(
                    state=state,
                    event=event,
                    target_item=(
                        int(target_item) if target_item is not None else 1
                    ),
                    evaluable=evaluable,
                    model=serving,
                    rng=rng,
                    candidate_count=args.candidate_count,
                )
                sample = stack_transition_samples([sample_dict])
                corrected: Dict[str, torch.Tensor] = {}
                attentions: Dict[str, torch.Tensor | None] = {}
                for name, sidecar in sidecars.items():
                    user, attention = predict_one(sidecar, sample, device)
                    corrected[name] = user
                    attentions[name] = attention
                staleness_components = sidecar_staleness_components(
                    sample, attentions.get("attention")
                )
                score = staleness_components["score"]
                trigger = policy_trigger(args, state.appends, score)
                embedding_table = (
                    serving._embedding_module._item_emb.weight.detach()
                )
                add_method_record(
                    records,
                    method="stale",
                    user=state.last_user_embedding,
                    oracle=oracle,
                    target_item=target_item,
                    embedding_table=embedding_table,
                    sample=sample,
                    state=state,
                    staleness_score=score,
                    staleness_components=staleness_components,
                    triggered=trigger,
                    event=event,
                    kv_baseline_angle_deg=kv_baseline,
                )
                add_method_record(
                    records,
                    method="oracle",
                    user=oracle,
                    oracle=oracle,
                    target_item=target_item,
                    embedding_table=embedding_table,
                    sample=sample,
                    state=state,
                    staleness_score=score,
                    staleness_components=staleness_components,
                    triggered=trigger,
                    event=event,
                    kv_baseline_angle_deg=kv_baseline,
                )
                for name, user in corrected.items():
                    add_method_record(
                        records,
                        method=name,
                        user=user,
                        oracle=oracle,
                        target_item=target_item,
                        embedding_table=embedding_table,
                        sample=sample,
                        state=state,
                        staleness_score=score,
                        staleness_components=staleness_components,
                        triggered=trigger,
                        event=event,
                        attention=attentions[name],
                        kv_baseline_angle_deg=kv_baseline,
                    )
                if not benchmark:
                    benchmark = benchmark_serving(
                        serving,
                        state,
                        sample,
                        sidecars["attention"],
                        embedding_table,
                        target_item,
                        int(event.time_ms) + 1,
                        device,
                        args.benchmark_repeats,
                    )
                if trigger:
                    served = rebuild_probe(serving, state, embedding_table)
                    rebuilds += 1
                    rebuild_angle = evaluate_embedding(
                        served,
                        oracle,
                        target_item,
                        embedding_table,
                    )["angle_deg_vs_oracle"]
                    if rebuild_angle > kv_baseline + 0.25:
                        raise RuntimeError(
                            f"rebuild did not reset error: {rebuild_angle} "
                            f"(baseline={kv_baseline:.4f})"
                        )
                else:
                    served = corrected["attention"]
                add_method_record(
                    records,
                    method="policy_served",
                    user=served,
                    oracle=oracle,
                    target_item=target_item,
                    embedding_table=embedding_table,
                    sample=sample,
                    state=state,
                    staleness_score=score,
                    staleness_components=staleness_components,
                    triggered=trigger,
                    event=event,
                    kv_baseline_angle_deg=kv_baseline,
                )
            else:
                monitor_sample = make_monitor_sample(
                    state=state,
                    event=event,
                    model=serving,
                )
                _corrected, monitor_attention = predict_one(
                    sidecars["attention"], monitor_sample, device
                )
                monitor_components = sidecar_staleness_components(
                    monitor_sample, monitor_attention
                )
                monitor_trigger = policy_trigger(
                    args,
                    state.appends,
                    monitor_components["score"],
                )
                if monitor_trigger:
                    rebuild_probe(
                        serving,
                        state,
                        serving._embedding_module._item_emb.weight.detach(),
                    )
                    rebuilds += 1

        if example is not None:
            pending.append(example)
        history.append((item_id, int(event.time_ms)))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
        optimizer_steps += maybe_train(
            pending=pending,
            update_every=args.update_every,
            train_batch_size=args.train_batch_size,
            trainer=trainer,
            serving=serving,
            optimizer=optimizer,
            loss_module=loss_module,
            sampler=sampler,
            max_seq_len=max_seq_len,
            device=device,
            rng=rng,
            loss_log=loss_log,
            event_count=event_count,
        )
        if event_count % 100_000 == 0:
            print(
                f"  test events={event_count}/{total} "
                f"optimizer_steps={optimizer_steps} records={len(records)} "
                f"rebuilds={rebuilds} trainer_vs_serving_dense_l2="
                f"{dense_param_l2(trainer, serving):.6g}",
                flush=True,
            )
        if all(state.appends >= max_appends for state in states.values()):
            print(
                f"  all probes reached {max_appends} appends at event {event_count}",
                flush=True,
            )
            break

    incomplete = {
        uid: int(state.appends)
        for uid, state in states.items()
        if state.appends < max_appends
    }
    n_complete = len(states) - len(incomplete)
    coverage = {
        "n_probe": len(states),
        "n_complete_trajectories": n_complete,
        "n_censored_trajectories": len(incomplete),
        "completion_rate": n_complete / max(len(states), 1),
        "n_observation_slots": observation_slots,
        "n_evaluable_observations": evaluable_observations,
        "next_click_coverage": (
            evaluable_observations / max(observation_slots, 1)
        ),
        "censored_appends": incomplete,
    }
    if not records:
        raise RuntimeError(
            f"no test observations recorded; coverage={coverage}"
        )
    if dense_sha256(serving) != serving_dense_before:
        raise RuntimeError("serving dense parameters changed during test")
    if dense_sha256(trainer) != trainer_dense_before:
        raise RuntimeError("trainer dense parameters changed during test")
    if dense_param_l2(trainer, serving) != 0.0:
        raise RuntimeError("trainer and serving dense parameters diverged")
    assert_trainer_embedding_only(trainer)
    assert_serving_frozen(serving)

    aggregate = aggregate_method_rows(records, seed=args.seed)
    diagnostics = trend_diagnostics(aggregate, method="stale")
    policy_requests = sum(int(state.appends) for state in states.values())
    rebuild_rate = rebuilds / max(policy_requests, 1)
    latency = dict(benchmark)
    append_ms = latency.get("append_one_ms", {}).get("median", float("nan"))
    attention_ms = latency.get("attention_ms", {}).get("median", float("nan"))
    rebuild_ms = latency.get("kv_rebuild_ms", {}).get("median", float("nan"))
    if all(np.isfinite([append_ms, attention_ms, rebuild_ms])):
        latency["amortized_policy_ms"] = (
            append_ms + attention_ms + rebuild_rate * rebuild_ms
        )
        latency["rebuild_rate"] = rebuild_rate

    result = {
        "online_training_enabled": not args.disable_online_training,
        "policy": {
            "name": args.policy,
            "periodic_cohorts": args.periodic_cohorts,
            "staleness_threshold": args.staleness_threshold,
            "cohort_size": args.cohort_size,
        },
        "n_records": len(records),
        "optimizer_steps": optimizer_steps,
        "policy_requests": policy_requests,
        "rebuilds": rebuilds,
        "rebuild_rate": rebuild_rate,
        "coverage": coverage,
        "serving_dense_sha256": serving_dense_before,
        "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
        "aggregate": aggregate,
        "trend_diagnostics": diagnostics,
        "latency": latency,
        "loss_log": loss_log,
    }
    json_dump(os.path.join(output_dir, "test_results.json"), result)
    with open(os.path.join(output_dir, "per_observation.jsonl"), "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(json.dumps(diagnostics, indent=2), flush=True)
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--stage", choices=["calibrate", "test", "all"], default="all"
    )
    result.add_argument("--manifest", required=True)
    result.add_argument("--checkpoint", required=True)
    result.add_argument("--calibration-state", default="")
    result.add_argument("--online-log", default=DEFAULT_ONLINE_LOG)
    result.add_argument(
        "--output-dir", default="results/kuairand_stale_kv/experiment"
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--seed", type=int, default=20260814)
    result.add_argument("--test-start-date", type=int, default=20220501)
    result.add_argument("--validation-start-date", type=int, default=20220429)
    result.add_argument("--prefill-len", type=int, default=40)
    result.add_argument("--cohort-size", type=int, default=20)
    result.add_argument("--calibration-observations", type=int, default=4)
    result.add_argument("--test-observations", type=int, default=48)
    result.add_argument("--n-probe", type=int, default=24)
    result.add_argument("--dim", type=int, default=50)
    result.add_argument("--n-blocks", type=int, default=5)
    result.add_argument("--dropout", type=float, default=0.2)
    result.add_argument("--emb-lr", type=float, default=1e-4)
    result.add_argument(
        "--dense-lr",
        type=float,
        default=0.0,
        help="compatibility-only; dense is always frozen and this must be zero",
    )
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--num-negatives-train", type=int, default=512)
    result.add_argument("--softmax-temperature", type=float, default=0.05)
    result.add_argument("--update-every", type=int, default=256)
    result.add_argument("--train-batch-size", type=int, default=8)
    result.add_argument(
        "--disable-online-training",
        action="store_true",
        help="no-update control: freeze the item table as well",
    )
    result.add_argument("--candidate-count", type=int, default=64)
    result.add_argument("--sidecar-hidden", type=int, default=128)
    result.add_argument("--sidecar-epochs", type=int, default=30)
    result.add_argument("--sidecar-lr", type=float, default=1e-3)
    result.add_argument(
        "--policy", choices=["never", "periodic", "threshold"], default="never"
    )
    result.add_argument("--periodic-cohorts", type=int, default=4)
    result.add_argument("--staleness-threshold", type=float, default=0.02)
    result.add_argument("--benchmark-repeats", type=int, default=20)
    result.add_argument("--max-anchor-rows", type=int, default=0)
    result.add_argument("--max-online-rows", type=int, default=0)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.dense_lr != 0.0:
        raise ValueError("--dense-lr must be 0: online training is embedding-only")
    if args.weight_decay != 0.0:
        raise ValueError(
            "--weight-decay must be 0 online: AdamW decay would move every item "
            "row and create artificial global KV staleness"
        )
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    temporal = prepare_temporal_data(
        args.manifest,
        args.online_log,
        test_start_date=args.test_start_date,
        prefill_len=args.prefill_len,
        calibration_observations=args.calibration_observations,
        test_observations=args.test_observations,
        cohort_size=args.cohort_size,
        n_probe=args.n_probe,
        max_anchor_rows=args.max_anchor_rows,
        max_online_rows=args.max_online_rows,
    )
    max_seq_len = int(temporal.manifest_meta["max_seq_len"])
    if args.prefill_len + max(
        args.calibration_observations, args.test_observations
    ) * args.cohort_size > max_seq_len:
        raise ValueError("configured fill trajectory exceeds anchor max_seq_len")

    trainer, serving, optimizer, loss_module, sampler, checkpoint_info, freeze_report = (
        make_dual_models(
            num_items=int(temporal.manifest_meta["num_items"]),
            max_seq_len=max_seq_len,
            dim=args.dim,
            n_blocks=args.n_blocks,
            dropout=args.dropout,
            checkpoint=args.checkpoint,
            emb_lr=args.emb_lr,
            dense_lr=args.dense_lr,
            weight_decay=args.weight_decay,
            num_negatives=args.num_negatives_train,
            temperature=args.softmax_temperature,
            device=device,
        )
    )
    serving_dense_hash = dense_sha256(serving)
    sanity = no_update_sanity(
        serving,
        temporal,
        prefill_len=args.prefill_len,
        max_seq_len=max_seq_len,
        device=device,
    )
    setup = {
        "args": vars(args),
        "git_revision": git_revision(),
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch": checkpoint_info.get("epoch"),
        "data": temporal.metadata,
        "max_seq_len": max_seq_len,
        "protocol": {
            "name": "embedding_only_trainer_frozen_dense_true_kv",
            "trainer_updates_dense": False,
            "trainer_updates_item_embeddings": not args.disable_online_training,
            "online_training_enabled": not args.disable_online_training,
            "serving_dense_pinned": True,
            "emb_sync_trainer_to_serving": True,
            "probe_evaluated_before_causal_train": True,
            "serving_update_contract": "evaluate_then_sampled_minibatch_train",
            "next_click": "immediate_raw_positive_click_not_next_in_vocab",
            "online_queue": "uniform_minibatch_per_update_window_last_target_only",
            "probe_selection": "fixed_test_activity_conditioned_paired_cohort",
            "phase_start_cache_policy": "fresh_current_embedding_prefill",
            "cheap_monitor_every_probe_clicks": 1,
            "expensive_observation_every_probe_clicks": args.cohort_size,
        },
        "freeze_report": freeze_report,
        "serving_dense_sha256": serving_dense_hash,
        "no_update_sanity": sanity,
    }
    json_dump(os.path.join(args.output_dir, "setup.json"), setup)
    args.kv_baseline_angle_deg = float(sanity["baseline_angle_deg"])
    fingerprint = protocol_fingerprint(
        args, temporal, sha256_file(args.checkpoint)
    )
    sidecars: Dict[str, torch.nn.Module] = {}

    if args.stage in ("calibrate", "all"):
        sidecars, calibration_report = run_calibration(
            args,
            temporal,
            trainer,
            serving,
            optimizer,
            loss_module,
            sampler,
            device,
            args.output_dir,
        )
        calibration_state = calibration_report["state_path"]
        loaded = torch.load(calibration_state, map_location="cpu", weights_only=False)
        if "rng" in loaded:
            restore_rng(loaded["rng"], device)
    else:
        calibration_state = args.calibration_state
        if not calibration_state:
            raise ValueError("--calibration-state is required for --stage test")
        sidecars, _payload = load_calibration(
            calibration_state,
            trainer,
            serving,
            optimizer,
            device,
            expected_protocol=fingerprint,
        )
    if dense_sha256(serving) != serving_dense_hash:
        raise RuntimeError("serving dense hash changed after calibration load/run")

    if args.stage in ("test", "all"):
        test_output = os.path.join(
            args.output_dir,
            f"test_{args.policy}"
            + (
                f"_k{args.periodic_cohorts}"
                if args.policy == "periodic"
                else (
                    f"_t{args.staleness_threshold:g}"
                    if args.policy == "threshold"
                    else ""
                )
            ),
        )
        os.makedirs(test_output, exist_ok=True)
        run_test(
            args,
            temporal,
            trainer,
            serving,
            optimizer,
            loss_module,
            sampler,
            sidecars,
            device,
            test_output,
        )
    print("DONE", args.output_dir, flush=True)


if __name__ == "__main__":
    main()

