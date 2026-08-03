#!/usr/bin/env python3
"""Shared data utilities for chronological KuaiRand KV-freshness experiments."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pandas as pd


DEFAULT_ANCHOR_LOG = (
    "/home/comp/cswjyu/data/KuaiRand-1K/data/"
    "log_standard_4_08_to_4_21_1k.csv"
)
DEFAULT_ONLINE_LOG = (
    "/home/comp/cswjyu/data/KuaiRand-1K/data/"
    "log_standard_4_22_to_5_08_1k.csv"
)


def load_clicks(path: str, max_rows: int = 0) -> pd.DataFrame:
    """Load positive events in stable chronological order."""
    print(f"loading clicks: {path}", flush=True)
    usecols = ["user_id", "video_id", "time_ms", "is_click"]
    dtypes = {
        "user_id": "int32",
        "video_id": "int32",
        "time_ms": "int64",
        "is_click": "int8",
    }
    chunks = []
    rows_seen = 0
    reader = pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtypes,
        chunksize=500_000,
        low_memory=True,
    )
    for i, chunk in enumerate(reader):
        if max_rows and rows_seen >= max_rows:
            break
        if max_rows:
            remain = max_rows - rows_seen
            if len(chunk) > remain:
                chunk = chunk.iloc[:remain]
        pos = chunk[chunk["is_click"] == 1][["user_id", "video_id", "time_ms"]]
        if len(pos):
            chunks.append(pos)
        rows_seen += len(chunk)
        if (i + 1) % 2 == 0:
            print(
                f"  read_rows={rows_seen} kept_clicks={sum(len(c) for c in chunks)}",
                flush=True,
            )
    if not chunks:
        raise RuntimeError(f"no positive clicks found in {path}")
    df = pd.concat(chunks, ignore_index=True)
    df["user_id"] = df["user_id"].astype("int64")
    df["video_id"] = df["video_id"].astype("int64")
    df["time_ms"] = df["time_ms"].astype("int64")
    df["_row_order"] = range(len(df))
    df = df.sort_values(["time_ms", "_row_order"], kind="stable").reset_index(drop=True)
    print(
        f"  clicks={len(df)} users={df.user_id.nunique()} "
        f"items={df.video_id.nunique()} "
        f"mem_mb={df.memory_usage(deep=True).sum() / 1e6:.1f}",
        flush=True,
    )
    return df


def item_vocab_hash(item_ids: Sequence[int]) -> str:
    payload = ",".join(str(int(x)) for x in item_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_anchor_data(
    anchor_log: str,
    max_users: int,
    max_items: int,
    min_item_freq: int,
    max_seq_len: int,
    prefixes_per_user: int,
    max_rows: int = 0,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[int, int],
    Dict[int, List[Tuple[int, int]]],
    Dict[str, Any],
]:
    """Build an anchor-only vocabulary and chronological next-item examples."""
    df = load_clicks(anchor_log, max_rows=max_rows)
    counts = df.groupby("user_id", sort=False).size().sort_values(ascending=False)
    users = [int(x) for x in counts.head(max_users).index.tolist()]
    user_set = set(users)
    df = df[df.user_id.isin(user_set)].copy()

    freq = Counter(int(x) for x in df.video_id.tolist())
    kept = [
        int(item)
        for item, count in freq.most_common(max_items)
        if count >= min_item_freq
    ]
    item2id = {item: idx + 1 for idx, item in enumerate(kept)}

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        mapped = item2id.get(int(vid))
        if mapped is not None:
            seqs[int(uid)].append((mapped, int(ts)))

    train_examples: List[Dict[str, Any]] = []
    eval_examples: List[Dict[str, Any]] = []
    for uid in users:
        pairs = seqs.get(uid, [])
        if len(pairs) < 8:
            continue
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        ids = [x[0] for x in train_pairs]
        tss = [x[1] for x in train_pairs]
        stride = max(1, len(ids) // max(prefixes_per_user, 1))
        for end in range(4, len(ids), stride):
            prefix_ids = ids[:end]
            prefix_ts = tss[:end]
            train_examples.append(
                {
                    "user_id": uid,
                    "history": prefix_ids[:-1],
                    "history_ts": prefix_ts[:-1],
                    "target": prefix_ids[-1],
                }
            )
        full_ids = [x[0] for x in pairs]
        full_ts = [x[1] for x in pairs]
        eval_examples.append(
            {
                "user_id": uid,
                "history": full_ids[:-1][-max_seq_len:],
                "history_ts": full_ts[:-1][-max_seq_len:],
                "target": full_ids[-1],
            }
        )

    meta = {
        "anchor_log": os.path.abspath(anchor_log),
        "anchor_max_rows": int(max_rows),
        "max_users": int(max_users),
        "max_items": int(max_items),
        "min_item_freq": int(min_item_freq),
        "max_seq_len": int(max_seq_len),
        "prefixes_per_user": int(prefixes_per_user),
        "num_items": len(item2id),
        "num_users": len(users),
        "user_ids": users,
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "vocab_sha256": item_vocab_hash(kept),
    }
    print(json.dumps({k: v for k, v in meta.items() if k != "user_ids"}, indent=2))
    return train_examples, eval_examples, item2id, dict(seqs), meta


def save_manifest(
    path: str,
    item2id: Mapping[int, int],
    meta: Mapping[str, Any],
) -> None:
    ordered_items = [
        int(raw)
        for raw, _mapped in sorted(item2id.items(), key=lambda pair: pair[1])
    ]
    payload = {
        "version": 1,
        "meta": dict(meta),
        "ordered_raw_item_ids": ordered_items,
    }
    with open(path, "w") as f:
        json.dump(payload, f)


def load_manifest(path: str) -> Tuple[Dict[int, int], Dict[str, Any]]:
    with open(path) as f:
        payload = json.load(f)
    if payload.get("version") != 1:
        raise ValueError(f"unsupported manifest version: {payload.get('version')}")
    ordered = [int(x) for x in payload["ordered_raw_item_ids"]]
    expected = payload["meta"]["vocab_sha256"]
    actual = item_vocab_hash(ordered)
    if actual != expected:
        raise ValueError(f"vocabulary hash mismatch: {actual} != {expected}")
    return {raw: idx + 1 for idx, raw in enumerate(ordered)}, payload["meta"]


def mapped_sequences(
    df: pd.DataFrame,
    item2id: Mapping[int, int],
    allowed_users: Sequence[int],
) -> Tuple[Dict[int, List[Tuple[int, int]]], int]:
    allowed = set(int(x) for x in allowed_users)
    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    dropped_oov = 0
    for uid, vid, ts in df[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        uid = int(uid)
        if uid not in allowed:
            continue
        mapped = item2id.get(int(vid))
        if mapped is None:
            dropped_oov += 1
            continue
        seqs[uid].append((mapped, int(ts)))
    return dict(seqs), dropped_oov


def prepare_online_data(
    online_log: str,
    item2id: Mapping[int, int],
    manifest_meta: Mapping[str, Any],
    prefill_len: int,
    max_appends: int,
    n_probe: int,
    max_rows: int = 0,
) -> Tuple[
    pd.DataFrame,
    Dict[int, List[Tuple[int, int]]],
    Dict[int, List[Tuple[int, int]]],
    List[int],
    Dict[str, Any],
]:
    """Map the online period and choose probes before any model outcomes exist."""
    anchor_df = load_clicks(
        str(manifest_meta["anchor_log"]),
        max_rows=int(manifest_meta.get("anchor_max_rows", 0)),
    )
    online_df = load_clicks(online_log, max_rows=max_rows)
    users = [int(x) for x in manifest_meta["user_ids"]]
    anchor_seqs, anchor_oov = mapped_sequences(anchor_df, item2id, users)
    online_seqs, online_oov = mapped_sequences(online_df, item2id, users)

    eligible = [
        uid
        for uid in users
        if len(anchor_seqs.get(uid, [])) >= prefill_len
        and len(online_seqs.get(uid, [])) >= max_appends + 1
    ]
    eligible.sort(key=lambda uid: (-len(online_seqs[uid]), uid))
    probe_uids = eligible[:n_probe]
    if len(probe_uids) < n_probe:
        raise RuntimeError(
            f"only {len(probe_uids)} probes have anchor>={prefill_len} and "
            f"online>={max_appends + 1} mapped clicks"
        )

    user_set = set(users)
    mapped = online_df[online_df.user_id.isin(user_set)].copy()
    mapped["item_id"] = mapped.video_id.map(item2id)
    in_vocab = mapped.item_id.notna()
    mapped = mapped[in_vocab].copy()
    mapped["item_id"] = mapped.item_id.astype("int64")

    # Stop after every probe has reached its requested horizon.
    end_time = max(online_seqs[uid][max_appends - 1][1] for uid in probe_uids)
    mapped = mapped[mapped.time_ms <= end_time].copy()
    mapped = mapped.sort_values(["time_ms", "_row_order"], kind="stable")

    meta = {
        "online_log": os.path.abspath(online_log),
        "online_max_rows": int(max_rows),
        "prefill_len": int(prefill_len),
        "max_appends": int(max_appends),
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "eligible_probe_users": len(eligible),
        "anchor_oov_events": int(anchor_oov),
        "online_oov_events": int(online_oov),
        "online_events_until_horizon": len(mapped),
        "online_end_time_ms": int(end_time),
    }
    print(json.dumps(meta, indent=2), flush=True)
    return mapped, anchor_seqs, online_seqs, probe_uids, meta
