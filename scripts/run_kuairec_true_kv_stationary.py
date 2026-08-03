#!/usr/bin/env python3
"""
KuaiRec true KV-cache under stationary item-emb updates.

Aligned with full-seq KuaiRec train:
  - ALL users for vocab (max_users=0)
  - model max_seq read from training setup.json (can be >> visit horizon)
  - visit protocol still 40×5=200 (no left-truncation within visits)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd

_kv_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
_spec = importlib.util.spec_from_file_location("kr_truekv", _kv_path)
assert _spec and _spec.loader
_kv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kv)

DEFAULT_DATA = (
    "/home/comp/cswjyu/data/KuaiRec/KuaiRec 2.0/data/big_matrix.csv"
)


def load_kuairec_stationary_protocol(
    log_paths: Sequence[str],
    max_users: int,
    max_items: int,
    min_item_freq: int,
    max_seq_len: int,
    visit_len: int,
    n_visits: int,
    n_probe: int,
    prefixes_per_user: int,
    min_probe_tokens: int,
    watch_ratio_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    frames = []
    for p in log_paths:
        print(f"loading {p}", flush=True)
        df = pd.read_csv(
            p, usecols=["user_id", "video_id", "timestamp", "watch_ratio"]
        )
        df = df[df["watch_ratio"] >= watch_ratio_threshold][
            ["user_id", "video_id", "timestamp"]
        ]
        df["time_ms"] = (df["timestamp"].astype(float) * 1000.0).round().astype(
            "int64"
        )
        frames.append(df[["user_id", "video_id", "time_ms"]])
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["user_id", "time_ms"])
    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    if max_users > 0:
        users = user_counts.head(max_users).index.tolist()
    else:
        users = user_counts.index.tolist()
        print(f"using ALL users for vocab: {len(users)}", flush=True)
    df_vocab = df[df.user_id.isin(users)].copy()
    item_freq = Counter(df_vocab.video_id.tolist())
    keep = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep)}
    print(
        f"aligned vocab: users={len(users)} kept_items={len(item2id)} "
        f"(min_freq={min_item_freq}, max_items={max_items}, "
        f"watch_ratio>={watch_ratio_threshold})",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df_vocab[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    need_hist = visit_len * n_visits
    ranked = sorted(
        ((uid, len(seqs.get(int(uid), []))) for uid in users),
        key=lambda x: -x[1],
    )
    probe_uids: List[int] = []
    for uid, ntok in ranked:
        if ntok >= min_probe_tokens and ntok > need_hist:
            probe_uids.append(int(uid))
        if len(probe_uids) >= n_probe:
            break
    if len(probe_uids) < n_probe:
        raise RuntimeError(
            f"only found {len(probe_uids)} probe users with >= {min_probe_tokens} tokens"
        )
    probe_set = set(probe_uids)

    visits_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for uid in probe_uids:
        pairs = seqs[uid]
        vs = []
        for v in range(n_visits):
            L = (v + 1) * visit_len
            assert L <= max_seq_len
            hist_pairs = pairs[:L]
            ids = [x[0] for x in hist_pairs]
            tss = [x[1] for x in hist_pairs]
            target = pairs[L][0]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": ids,
                    "history_ts": tss,
                    "target": int(target),
                    "prefix_len": L,
                    "n_clicks_seen": L,
                }
            )
        visits_by_user[int(uid)] = vs

    # ML-style train prefixes from non-probe: one full sequence / user (no densify)
    train_examples: List[Dict[str, Any]] = []
    n_train_users = 0
    for uid in users:
        if int(uid) in probe_set:
            continue
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        train_pairs = pairs[:-1]
        if len(train_pairs) < 5:
            continue
        # For emb updates, cap to max_seq_len (visit horizon capacity) to keep
        # burn-in/gap steps cheap; model itself may support longer.
        train_pairs = train_pairs[-max_seq_len:]
        n_train_users += 1
        ids = [x[0] for x in train_pairs]
        tss = [x[1] for x in train_pairs]
        if prefixes_per_user <= 1:
            train_examples.append(
                {
                    "user_id": int(uid),
                    "history": ids[:-1],
                    "history_ts": tss[:-1],
                    "target": ids[-1],
                }
            )
        else:
            stride = max(1, len(ids) // prefixes_per_user)
            for t in range(4, len(ids), stride):
                hist = ids[:t]
                ts_hist = tss[:t]
                train_examples.append(
                    {
                        "user_id": int(uid),
                        "history": hist[:-1],
                        "history_ts": ts_hist[:-1],
                        "target": hist[-1],
                    }
                )

    meta = {
        "dataset": "kuairec",
        "watch_ratio_threshold": watch_ratio_threshold,
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "probe_click_counts": {str(u): int(len(seqs[u])) for u in probe_uids},
        "probe_raw_click_counts": {str(u): int(user_counts[u]) for u in probe_uids},
        "num_items": len(item2id),
        "n_users_vocab": len(users),
        "n_train_users": n_train_users,
        "n_train_examples": len(train_examples),
        "visit_len": visit_len,
        "n_visits": n_visits,
        "max_seq_len": max_seq_len,
        "prefixes_per_user": prefixes_per_user,
        "min_probe_tokens": min_probe_tokens,
        "probe_excluded_from_train": True,
        "vocab_aligned_v2": True,
    }
    print(
        json.dumps(
            {k: v for k, v in meta.items() if "probe_" not in k or k == "n_probe"},
            indent=2,
        ),
        flush=True,
    )
    return meta, train_examples, visits_by_user


def _read_train_setup(ckpt_path: str) -> Dict[str, Any]:
    setup_path = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "setup.json")
    if not os.path.isfile(setup_path):
        return {}
    with open(setup_path) as f:
        return json.load(f)


def main() -> None:
    p = argparse.ArgumentParser(
        description="KuaiRec true KV stationary (full-seq ckpt compatible)."
    )
    p.add_argument("--log-paths", nargs="+", default=[DEFAULT_DATA])
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairec_true_kv_stationary",
    )
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairec_b5_fullseq/checkpoint_best.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument("--max-users", type=int, default=0, help="0=ALL users")
    p.add_argument("--max-items", type=int, default=20000)
    p.add_argument("--min-item-freq", type=int, default=1)
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=200,
        help="Visit horizon (visit_len * n_visits). Not model capacity.",
    )
    p.add_argument(
        "--model-max-seq-len",
        type=int,
        default=0,
        help="0=read from training setup.json next to checkpoint.",
    )
    p.add_argument("--visit-len", type=int, default=40)
    p.add_argument("--n-visits", type=int, default=5)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=1)
    p.add_argument("--watch-ratio-threshold", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-negatives", type=int, default=2048)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--rebuild-every", type=int, default=2)
    p.add_argument("--sanity-cos-threshold", type=float, default=0.999)
    p.add_argument("--immutability-atol", type=float, default=1e-5)
    p.add_argument("--expected-ckpt-md5", default="")
    args = p.parse_args()

    train_setup = _read_train_setup(args.checkpoint)
    model_max_seq = args.model_max_seq_len
    if model_max_seq <= 0:
        model_max_seq = int(
            train_setup.get("meta", {}).get("max_seq_len")
            or train_setup.get("args", {}).get("max_seq_len")
            or 0
        )
    if model_max_seq <= 0:
        raise SystemExit(
            "Cannot infer model max_seq. Pass --model-max-seq-len or ensure "
            "checkpoint dir has setup.json from fullseq training."
        )
    print(f"model_max_seq_len={model_max_seq} visit_max_seq={args.max_seq_len}", flush=True)

    _kv._Kuairec_WATCH_RATIO = args.watch_ratio_threshold
    _kv.load_stationary_protocol = (
        lambda log_paths, max_users, max_items, min_item_freq, max_seq_len,
        visit_len, n_visits, n_probe, prefixes_per_user, min_probe_tokens:
        load_kuairec_stationary_protocol(
            log_paths,
            max_users,
            max_items,
            min_item_freq,
            max_seq_len,
            visit_len,
            n_visits,
            n_probe,
            prefixes_per_user,
            min_probe_tokens,
            watch_ratio_threshold=_kv._Kuairec_WATCH_RATIO,
        )
    )
    _orig_build = _kv.build_hstu

    def _build_hstu(num_items, max_seq, dim, n_blocks, dropout):
        # Ignore visit max_seq; use training capacity so state_dict loads.
        return _orig_build(num_items, model_max_seq, dim, n_blocks, dropout)

    _kv.build_hstu = _build_hstu

    argv = [
        "run_kuairand_true_kv_stationary.py",
        "--log-paths",
        *args.log_paths,
        "--output-dir",
        args.output_dir,
        "--checkpoint",
        args.checkpoint,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--max-users",
        str(args.max_users if args.max_users > 0 else 10**9),
        "--max-items",
        str(args.max_items),
        "--min-item-freq",
        str(args.min_item_freq),
        "--max-seq-len",
        str(args.max_seq_len),
        "--visit-len",
        str(args.visit_len),
        "--n-visits",
        str(args.n_visits),
        "--n-probe",
        str(args.n_probe),
        "--min-probe-tokens",
        str(args.min_probe_tokens),
        "--prefixes-per-user",
        str(args.prefixes_per_user),
        "--dim",
        str(args.dim),
        "--n-blocks",
        str(args.n_blocks),
        "--dropout",
        str(args.dropout),
        "--batch-size",
        str(args.batch_size),
        "--num-negatives",
        str(args.num_negatives),
        "--softmax-temperature",
        str(args.softmax_temperature),
        "--emb-lr",
        str(args.emb_lr),
        "--weight-decay",
        str(args.weight_decay),
        "--burn-in-steps",
        str(args.burn_in_steps),
        "--gap",
        str(args.gap),
        "--rebuild-every",
        str(args.rebuild_every),
        "--sanity-cos-threshold",
        str(args.sanity_cos_threshold),
        "--immutability-atol",
        str(args.immutability_atol),
        "--expected-ckpt-md5",
        args.expected_ckpt_md5,
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        _kv.main()
    finally:
        sys.argv = old_argv
        res_path = os.path.join(args.output_dir, "results.json")
        if os.path.isfile(res_path):
            with open(res_path) as f:
                results = json.load(f)
            results["dataset"] = "kuairec"
            results["watch_ratio_threshold"] = args.watch_ratio_threshold
            results["model_max_seq_len"] = model_max_seq
            with open(res_path, "w") as f:
                json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
