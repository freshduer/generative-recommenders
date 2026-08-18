#!/usr/bin/env python3
"""Build tmp/kuaisar_hstu/sequences.csv from KuaiSAR rec_inter clicks."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_ZIP = "/home/comp/cswjyu/data/KuaiSAR_v2.zip"
INNER = "KuaiSAR_v2/rec_inter.csv"


def iter_clicks(zip_path: str) -> Iterable[Tuple[int, int, int]]:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(INNER) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
            for index, row in enumerate(reader, start=1):
                if int(float(row["click"])) != 1:
                    continue
                yield int(row["user_id"]), int(row["item_id"]), int(float(row["timestamp"]))
                if index % 5_000_000 == 0:
                    print(f"  scanned={index}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", default=DEFAULT_ZIP)
    parser.add_argument("--output-dir", default=os.path.join(REPO_ROOT, "tmp/kuaisar_hstu"))
    parser.add_argument("--max-users", type=int, default=8000)
    parser.add_argument("--max-items", type=int, default=80000)
    parser.add_argument("--min-item-freq", type=int, default=5)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    csv.field_size_limit(sys.maxsize)

    print(f"pass1 counting users from {args.zip_path}", flush=True)
    user_counts: Counter[int] = Counter()
    n_clicks = 0
    for user_id, _item_id, _ts in iter_clicks(args.zip_path):
        user_counts[user_id] += 1
        n_clicks += 1
    ranked_users = [uid for uid, _count in user_counts.most_common(args.max_users)]
    keep_users = set(ranked_users)
    print(
        f"clicks={n_clicks} users={len(user_counts)} selected={len(keep_users)}",
        flush=True,
    )

    print("pass2 collecting sequences", flush=True)
    sequences: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for user_id, item_id, timestamp in iter_clicks(args.zip_path):
        if user_id not in keep_users:
            continue
        sequences[user_id].append((item_id, timestamp))
    for user_id in sequences:
        sequences[user_id].sort(key=lambda pair: (pair[1], pair[0]))

    item_freq: Counter[int] = Counter()
    for pairs in sequences.values():
        item_freq.update(item_id for item_id, _ts in pairs)
    keep_items = {
        item_id
        for item_id, count in item_freq.most_common(args.max_items)
        if count >= args.min_item_freq
    }
    print(f"kept_items={len(keep_items)}", flush=True)

    out_csv = os.path.join(args.output_dir, "sequences.csv")
    lengths: List[int] = []
    n_out = 0
    with open(out_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "sequence_item_ids", "sequence_timestamps"])
        for user_id in ranked_users:
            pairs = [
                (item_id, timestamp)
                for item_id, timestamp in sequences.get(user_id, [])
                if item_id in keep_items
            ]
            if len(pairs) < 8:
                continue
            ids = [item_id for item_id, _ts in pairs]
            timestamps = [timestamp for _item, timestamp in pairs]
            writer.writerow([user_id, json.dumps(ids), json.dumps(timestamps)])
            lengths.append(len(ids))
            n_out += 1
    lengths.sort()
    summary = {
        "dataset": "kuaisar",
        "zip_path": os.path.abspath(args.zip_path),
        "n_clicks": n_clicks,
        "n_users_raw": len(user_counts),
        "n_users_out": n_out,
        "num_items": len(keep_items),
        "seq_len_max": lengths[-1] if lengths else 0,
        "seq_len_p50": lengths[len(lengths) // 2] if lengths else 0,
        "users_ge_200": sum(length >= 200 for length in lengths),
        "users_ge_328": sum(length >= 328 for length in lengths),
        "users_ge_500": sum(length >= 500 for length in lengths),
        "users_ge_1100": sum(length >= 1100 for length in lengths),
        "seq_csv": os.path.abspath(out_csv),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
