"""Strict chronological data protocol for KuaiRand stale-KV experiments."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import pandas as pd


DEFAULT_ANCHOR_LOG = (
    "/home/comp/cswjyu/data/KuaiRand-1K/data/"
    "log_standard_4_08_to_4_21_1k.csv"
)
DEFAULT_ONLINE_LOG = (
    "/home/comp/cswjyu/data/KuaiRand-1K/data/"
    "log_standard_4_22_to_5_08_1k.csv"
)
DEFAULT_TEST_START_DATE = 20220501


@dataclass
class TemporalData:
    item2id: Dict[int, int]
    manifest_meta: Dict[str, Any]
    anchor_sequences: Dict[int, List[Tuple[int, int]]]
    calibration_events: pd.DataFrame
    test_events: pd.DataFrame
    probe_user_ids: List[int]
    metadata: Dict[str, Any]


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def load_manifest(path: str) -> Tuple[Dict[int, int], Dict[str, Any]]:
    with open(path) as handle:
        payload = json.load(handle)
    if payload.get("version") != 1:
        raise ValueError(f"unsupported manifest version: {payload.get('version')}")
    ordered = [int(value) for value in payload["ordered_raw_item_ids"]]
    encoded = ",".join(str(value) for value in ordered).encode("utf-8")
    actual_hash = hashlib.sha256(encoded).hexdigest()
    expected_hash = str(payload["meta"]["vocab_sha256"])
    if actual_hash != expected_hash:
        raise ValueError(f"vocabulary hash mismatch: {actual_hash} != {expected_hash}")
    return {raw: idx + 1 for idx, raw in enumerate(ordered)}, dict(payload["meta"])


def load_positive_clicks(path: str, max_rows: int = 0) -> pd.DataFrame:
    """Load positive clicks while bounding peak memory before the final sort."""
    usecols = ["user_id", "video_id", "date", "time_ms", "is_click"]
    dtypes = {
        "user_id": "int32",
        "video_id": "int32",
        "date": "int32",
        "time_ms": "int64",
        "is_click": "int8",
    }
    chunks: List[pd.DataFrame] = []
    raw_seen = 0
    kept_seen = 0
    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtypes,
        chunksize=250_000,
        low_memory=True,
    ):
        if max_rows and raw_seen >= max_rows:
            break
        if max_rows and raw_seen + len(chunk) > max_rows:
            chunk = chunk.iloc[: max_rows - raw_seen]
        order_start = raw_seen
        chunk = chunk.copy()
        chunk["_row_order"] = range(order_start, order_start + len(chunk))
        raw_seen += len(chunk)
        positive = chunk.loc[
            chunk["is_click"] == 1,
            ["user_id", "video_id", "date", "time_ms", "_row_order"],
        ].copy()
        if len(positive):
            positive.reset_index(drop=True, inplace=True)
            chunks.append(positive)
            kept_seen += len(positive)
        if raw_seen % 1_000_000 < 250_000:
            print(
                f"  {os.path.basename(path)} raw={raw_seen} clicks={kept_seen}",
                flush=True,
            )
    if not chunks:
        raise RuntimeError(f"no positive clicks in {path}")
    frame = pd.concat(chunks, ignore_index=True)
    frame["user_id"] = frame["user_id"].astype("int64")
    frame["video_id"] = frame["video_id"].astype("int64")
    frame["time_ms"] = frame["time_ms"].astype("int64")
    frame = frame.sort_values(["time_ms", "_row_order"], kind="stable")
    return frame.reset_index(drop=True)


def _mapped_sequences(
    events: pd.DataFrame,
    item2id: Mapping[int, int],
    allowed_users: Sequence[int],
) -> Tuple[Dict[int, List[Tuple[int, int]]], int]:
    allowed = set(int(uid) for uid in allowed_users)
    sequences: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    dropped = 0
    for uid, raw_item, timestamp in events[
        ["user_id", "video_id", "time_ms"]
    ].itertuples(index=False):
        uid = int(uid)
        if uid not in allowed:
            continue
        item_id = item2id.get(int(raw_item))
        if item_id is None:
            dropped += 1
            continue
        sequences[uid].append((item_id, int(timestamp)))
    return dict(sequences), dropped


def _map_online(
    events: pd.DataFrame,
    item2id: Mapping[int, int],
    allowed_users: Sequence[int],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep in-vocab current clicks, but next-click labels follow the raw stream.

    The immediately following positive click is the evaluation target. If that
    click is OOV or missing, the row stays in the serving stream but is not a
    ranking example. This avoids jumping to a later in-vocab item.
    """
    allowed = set(int(uid) for uid in allowed_users)
    mapped = events[events.user_id.isin(allowed)].copy()
    mapped = mapped.sort_values(["time_ms", "_row_order"], kind="stable")
    mapped["next_video_id"] = mapped.groupby("user_id", sort=False)[
        "video_id"
    ].shift(-1)
    mapped["item_id"] = mapped.video_id.map(item2id)
    mapped["next_item_id"] = mapped.next_video_id.map(item2id)
    current_in_vocab = mapped.item_id.notna()
    stats = {
        "online_oov_clicks": int(mapped.item_id.isna().sum()),
        "n_raw_positive_clicks": int(len(mapped)),
        "n_oov_next_targets": int(
            (
                current_in_vocab
                & mapped.next_video_id.notna()
                & mapped.next_item_id.isna()
            ).sum()
        ),
        "n_missing_next_targets": int(
            (current_in_vocab & mapped.next_video_id.isna()).sum()
        ),
    }
    in_vocab = mapped[mapped.item_id.notna()].copy()
    in_vocab["item_id"] = in_vocab["item_id"].astype("int64")
    in_vocab["next_is_evaluable"] = in_vocab["next_item_id"].notna()
    in_vocab["online_user_index"] = in_vocab.groupby(
        "user_id", sort=False
    ).cumcount()
    stats["n_in_vocab_events"] = len(in_vocab)
    stats["n_evaluable_next_targets"] = int(in_vocab["next_is_evaluable"].sum())
    return in_vocab.reset_index(drop=True), stats


def select_probe_users(
    users: Sequence[int],
    *,
    anchor_sequences: Mapping[int, Sequence[Any]],
    calibration_counts: Mapping[int, int],
    test_counts: Mapping[int, int],
    prefill_len: int,
    min_calibration: int,
    min_test: int,
    n_probe: int,
) -> Tuple[List[int], Dict[str, Any]]:
    """Choose a fixed activity-conditioned cohort for paired visit curves.

    Test activity is used only to require enough observations, never to rank
    users or inspect target labels. This keeps the same users at every x value,
    avoiding the severe survivor-composition bias of censored visit curves.
    The resulting estimand is explicitly conditional on active test users.
    """
    complete_eligible = [
        int(uid)
        for uid in users
        if len(anchor_sequences.get(uid, [])) >= prefill_len
        and int(calibration_counts.get(uid, 0)) >= min_calibration
        and int(test_counts.get(uid, 0)) >= min_test
    ]
    ranked = sorted(
        complete_eligible,
        key=lambda uid: (
            -int(calibration_counts.get(uid, 0)),
            -len(anchor_sequences.get(uid, [])),
            int(uid),
        ),
    )
    probes = ranked[:n_probe]
    if len(probes) < n_probe:
        raise RuntimeError(
            f"only {len(probes)} probes meet anchor>={prefill_len} and "
            f"calibration>={min_calibration} and test>={min_test}"
        )
    n_complete_selected = sum(
        1 for uid in probes if int(test_counts.get(uid, 0)) >= min_test
    )
    return probes, {
        "n_eligible_probe_users": len(complete_eligible),
        "n_complete_test_probe_users": len(complete_eligible),
        "n_complete_test_among_selected": n_complete_selected,
        "probe_ranking": "calibration_clicks_then_anchor_length",
        "probe_selection": "fixed_test_activity_conditioned_paired_cohort",
        "min_test_clicks_for_complete": int(min_test),
    }


def prepare_temporal_data(
    manifest_path: str,
    online_log: str = DEFAULT_ONLINE_LOG,
    *,
    test_start_date: int = DEFAULT_TEST_START_DATE,
    prefill_len: int = 40,
    calibration_observations: int = 4,
    test_observations: int = 8,
    cohort_size: int = 20,
    n_probe: int = 32,
    max_anchor_rows: int = 0,
    max_online_rows: int = 0,
) -> TemporalData:
    """Prepare April anchor, Apr-22..30 calibration, and May test streams."""
    item2id, manifest_meta = load_manifest(manifest_path)
    anchor_log = str(manifest_meta.get("anchor_log", DEFAULT_ANCHOR_LOG))
    users = [int(uid) for uid in manifest_meta["user_ids"]]

    print(f"loading anchor clicks: {anchor_log}", flush=True)
    anchor_clicks = load_positive_clicks(anchor_log, max_rows=max_anchor_rows)
    anchor_sequences, anchor_oov = _mapped_sequences(
        anchor_clicks, item2id, users
    )
    del anchor_clicks

    print(f"loading online clicks: {online_log}", flush=True)
    online_clicks = load_positive_clicks(online_log, max_rows=max_online_rows)
    online, online_stats = _map_online(online_clicks, item2id, users)
    del online_clicks

    calibration = online[online.date < test_start_date].copy()
    test = online[online.date >= test_start_date].copy()
    calibration_counts = calibration.groupby("user_id").size().to_dict()
    test_counts = test.groupby("user_id").size().to_dict()
    min_calibration = calibration_observations * cohort_size + 1
    min_test = test_observations * cohort_size + 1
    probes, probe_stats = select_probe_users(
        users,
        anchor_sequences=anchor_sequences,
        calibration_counts=calibration_counts,
        test_counts=test_counts,
        prefill_len=prefill_len,
        min_calibration=min_calibration,
        min_test=min_test,
        n_probe=n_probe,
    )

    probe_set = set(probes)
    # Probe rows are observed before being revealed to the online trainer.
    calibration["is_probe"] = calibration.user_id.isin(probe_set)
    test["is_probe"] = test.user_id.isin(probe_set)
    calibration["phase_user_index"] = calibration.groupby(
        "user_id", sort=False
    ).cumcount()
    test["phase_user_index"] = test.groupby("user_id", sort=False).cumcount()

    metadata = {
        "manifest": os.path.abspath(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "anchor_log": os.path.abspath(anchor_log),
        "online_log": os.path.abspath(online_log),
        "test_start_date": int(test_start_date),
        "prefill_len": int(prefill_len),
        "cohort_size": int(cohort_size),
        "calibration_observations": int(calibration_observations),
        "test_observations": int(test_observations),
        "n_probe": len(probes),
        "probe_user_ids": probes,
        **probe_stats,
        "anchor_oov_clicks": int(anchor_oov),
        "online_oov_clicks": int(online_stats["online_oov_clicks"]),
        "n_raw_positive_clicks": int(online_stats["n_raw_positive_clicks"]),
        "n_oov_next_targets": int(online_stats["n_oov_next_targets"]),
        "n_missing_next_targets": int(online_stats["n_missing_next_targets"]),
        "n_evaluable_next_targets": int(online_stats["n_evaluable_next_targets"]),
        "next_click_coverage": (
            float(online_stats["n_evaluable_next_targets"])
            / max(int(online_stats["n_in_vocab_events"]), 1)
        ),
        "n_calibration_events": len(calibration),
        "n_test_events": len(test),
        "calibration_date_range": [
            int(calibration.date.min()),
            int(calibration.date.max()),
        ],
        "test_date_range": [int(test.date.min()), int(test.date.max())],
        "num_items": len(item2id),
        "protocol": (
            "April-only anchor vocabulary; globally chronological positive clicks; "
            "Apr22-30 calibration; May1-8 frozen-sidecar test; one-token true-KV "
            "append with expensive observations every cohort_size probe clicks."
        ),
    }
    return TemporalData(
        item2id=item2id,
        manifest_meta=manifest_meta,
        anchor_sequences=anchor_sequences,
        calibration_events=calibration,
        test_events=test,
        probe_user_ids=probes,
        metadata=metadata,
    )


def build_histories(
    anchor_sequences: Mapping[int, Sequence[Tuple[int, int]]],
    max_seq_len: int,
    revealed_events: Iterable[Any] = (),
) -> Dict[int, List[Tuple[int, int]]]:
    histories = {
        int(uid): list(sequence)[-max_seq_len:]
        for uid, sequence in anchor_sequences.items()
    }
    for event in revealed_events:
        uid = int(event.user_id)
        history = histories.setdefault(uid, [])
        history.append((int(event.item_id), int(event.time_ms)))
        if len(history) > max_seq_len:
            del history[: len(history) - max_seq_len]
    return histories

