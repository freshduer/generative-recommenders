#!/usr/bin/env python3
"""
KuaiRec HSTU-b5 training + QK attention heatmaps (MovieLens-style).

- ALL users (no top-K)
- NO sequence truncation: max_seq_len auto = max user length
- One train sequence per user (leave-last-out), AR loss over the full sequence
- Positive: watch_ratio >= threshold (default 1.0)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import torch

_tr_path = os.path.join(REPO_ROOT, "scripts", "train_kuairand_hstu_b5_full.py")
_spec = importlib.util.spec_from_file_location("kr_train", _tr_path)
assert _spec and _spec.loader
_tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tr)

build_hstu = _tr.build_hstu
set_seed = _tr.set_seed
eval_next_item = _tr.eval_next_item
train_epochs = _tr.train_epochs
extract_heatmaps = _tr.extract_heatmaps

# Pad each batch to its own max length (not global max_seq) to fit long KuaiRec
# sequences on GPU. Model positional/attn buffers still use global max_seq.
_orig_collate = _tr.collate_batch


def _collate_batch_dynamic(
    examples: List[Dict[str, Any]],
    max_seq: int,
    device: torch.device,
    max_output_length: int = 11,
) -> Dict[str, torch.Tensor]:
    if not examples:
        return _orig_collate(examples, max_seq, device, max_output_length)
    need = max(len(ex["history"]) + 1 for ex in examples)
    need = int(min(max(need, 4), max_seq))
    return _orig_collate(examples, need, device, max_output_length)


_tr.collate_batch = _collate_batch_dynamic

DEFAULT_DATA = (
    "/home/comp/cswjyu/data/KuaiRec/KuaiRec 2.0/data/big_matrix.csv"
)


def load_kuairec_ml_style(
    log_paths: Sequence[str],
    max_users: int,
    min_item_freq: int,
    max_items: int,
    n_probe: int,
    watch_ratio_threshold: float,
    heatmap_seq_len: int,
    max_seq_len_cap: int = 0,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """
    MovieLens-style:
      train: per user, full history except last click (no left-truncation)
      eval:  leave-last-out on full history
    max_seq for the model = max train/eval length (optionally capped).
    Heatmap probes use only the last heatmap_seq_len tokens (memory).
    """
    frames = []
    for p in log_paths:
        print(f"loading {p} ...", flush=True)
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
    print(
        f"pos rows={len(df)} users={df.user_id.nunique()} items={df.video_id.nunique()} "
        f"(watch_ratio>={watch_ratio_threshold})",
        flush=True,
    )

    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    if max_users > 0:
        users = user_counts.head(max_users).index.tolist()
        print(f"NOTE: restricting to top-{max_users} users", flush=True)
    else:
        users = user_counts.index.tolist()
        print(f"using ALL users: {len(users)}", flush=True)
    df = df[df.user_id.isin(users)].copy()
    df = df.sort_values(["user_id", "time_ms"])

    item_freq = Counter(df.video_id.tolist())
    keep_items = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep_items)}
    print(
        f"users={len(users)} kept_items={len(item2id)} "
        f"(min_freq={min_item_freq}, max_items={max_items})",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df[["user_id", "video_id", "time_ms"]].itertuples(index=False):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    train_examples: List[Dict[str, Any]] = []
    eval_examples: List[Dict[str, Any]] = []
    lengths_used: List[int] = []
    dropped_short = 0
    for uid in users:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 5:
            dropped_short += 1
            continue
        # leave-last-out; keep FULL remaining history (no left truncate)
        train_pairs = pairs[:-1]
        if len(train_pairs) < 4:
            dropped_short += 1
            continue
        train_ids = [x[0] for x in train_pairs]
        train_ts = [x[1] for x in train_pairs]
        # ML-style single sequence: history predicts next tokens via AR;
        # target slot = last train token (eval target is pairs[-1])
        train_examples.append(
            {
                "user_id": int(uid),
                "history": train_ids[:-1],
                "history_ts": train_ts[:-1],
                "target": train_ids[-1],
            }
        )
        lengths_used.append(len(train_ids))  # history + target in AR pack

        full_ids = [x[0] for x in pairs]
        full_ts = [x[1] for x in pairs]
        eval_examples.append(
            {
                "user_id": int(uid),
                "history": full_ids[:-1],
                "history_ts": full_ts[:-1],
                "target": full_ids[-1],
            }
        )
        lengths_used.append(len(full_ids[:-1]))

    max_seq_needed = max(lengths_used) if lengths_used else 1
    if max_seq_len_cap > 0:
        max_seq = min(max_seq_needed, max_seq_len_cap)
        if max_seq < max_seq_needed:
            print(
                f"WARNING: max_seq_len_cap={max_seq_len_cap} < needed={max_seq_needed}; "
                f"will LEFT-TRUNCATE longer users (you asked for no truncate — raise cap).",
                flush=True,
            )
            # apply left-truncate only if capped
            def _clip(ex: Dict[str, Any], keep_target: bool) -> None:
                if keep_target:
                    # eval/train history may exceed cap
                    h, t = ex["history"], ex["history_ts"]
                    if len(h) > max_seq:
                        ex["history"] = h[-max_seq:]
                        ex["history_ts"] = t[-max_seq:]
                else:
                    h, t = ex["history"], ex["history_ts"]
                    # history + target must fit in max_seq during train scatter
                    # history length <= max_seq-1
                    lim = max_seq - 1
                    if len(h) > lim:
                        ex["history"] = h[-lim:]
                        ex["history_ts"] = t[-lim:]

            for ex in train_examples:
                _clip(ex, keep_target=False)
            for ex in eval_examples:
                _clip(ex, keep_target=True)
    else:
        max_seq = max_seq_needed
        # train AR packs history+target into length = len(history)+1
        # ensure capacity: max history in train is max_seq_needed-? 
        # train history = train_ids[:-1], +target => len(train_ids) <= max(lengths_used)
        # eval history can equal max(len(full)-1). Safe max_seq = max_seq_needed.
        # Also need +1 slot when scattering target into past_ids of size max_seq:
        # lengths_sup = len(history)+1 must be <= max_seq after pad_for_hstu expands.
        # collate uses max_seq for past_ids; scatter at index=lengths.
        # Require max_seq >= max(len(history)+1).
        max_hist = max(len(ex["history"]) for ex in train_examples + eval_examples)
        max_seq = max(max_seq, max_hist + 1)

    print(
        f"max_seq_len={max_seq} (needed={max_seq_needed}, cap={max_seq_len_cap or 'none'}) "
        f"train_users={len(train_examples)} dropped_short={dropped_short}",
        flush=True,
    )

    # Heatmap probes: longest users, last heatmap_seq_len tokens only
    ranked = sorted(
        ((uid, len(seqs[int(uid)])) for uid in users if int(uid) in seqs),
        key=lambda x: -x[1],
    )
    probe_uids = [u for u, _ in ranked[:n_probe]]
    probe_ids_l: List[List[int]] = []
    probe_ts_l: List[List[int]] = []
    probe_lens: List[int] = []
    H = min(heatmap_seq_len, max_seq)
    for uid in probe_uids:
        pairs = seqs.get(int(uid), [])
        ids = [x[0] for x in pairs][-(H + 1) : -1]
        tss = [x[1] for x in pairs][-(H + 1) : -1]
        if len(ids) < 4:
            continue
        probe_ids_l.append(ids)
        probe_ts_l.append(tss)
        probe_lens.append(len(ids))

    B = len(probe_ids_l)
    past_ids = torch.zeros(B, H, dtype=torch.long)
    past_ts = torch.zeros(B, H, dtype=torch.long)
    past_lengths = torch.zeros(B, dtype=torch.long)
    for i, (ids, tss, L) in enumerate(zip(probe_ids_l, probe_ts_l, probe_lens)):
        past_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        past_ts[i, :L] = torch.tensor(tss, dtype=torch.long)
        past_lengths[i] = L

    lens_arr = [len(ex["history"]) + 1 for ex in train_examples]
    meta = {
        "dataset": "kuairec",
        "protocol": "ml_style_full_seq_no_top_users",
        "watch_ratio_threshold": watch_ratio_threshold,
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "n_probe": B,
        "probe_user_ids": probe_uids[:B],
        "probe_lengths": probe_lens,
        "heatmap_seq_len": H,
        "num_items": len(item2id),
        "n_users_used": len(eval_examples),
        "max_seq_len": max_seq,
        "max_seq_needed": max_seq_needed,
        "train_seq_len_p50": float(sorted(lens_arr)[len(lens_arr) // 2]) if lens_arr else 0,
        "train_seq_len_max": int(max(lens_arr)) if lens_arr else 0,
        "user_click_counts_top10": user_counts.head(10).tolist(),
        "dropped_short": dropped_short,
    }
    print(json.dumps({k: v for k, v in meta.items() if k != "probe_user_ids"}, indent=2), flush=True)
    return train_examples, eval_examples, meta, past_ids, past_lengths, past_ts, max_seq


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-paths", nargs="+", default=[DEFAULT_DATA])
    p.add_argument(
        "--output-dir",
        default="results/attention_qk_heatmap/kuairec_b5_fullseq",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
    p.add_argument(
        "--max-users",
        type=int,
        default=0,
        help="0 = ALL users (MovieLens-style).",
    )
    p.add_argument("--n-probe", type=int, default=64)
    p.add_argument(
        "--max-seq-len-cap",
        type=int,
        default=0,
        help="0 = no cap (use max user length). Only set if OOM.",
    )
    p.add_argument(
        "--heatmap-seq-len",
        type=int,
        default=200,
        help="Heatmaps only (full train/eval still untruncated).",
    )
    p.add_argument("--min-item-freq", type=int, default=1)
    p.add_argument("--max-items", type=int, default=20000)
    p.add_argument("--watch-ratio-threshold", type=float, default=1.0)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--num-negatives",
        type=int,
        default=1024,
        help="Large catalog-relative negatives for sharper HR.",
    )
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--num-epochs", type=int, default=101)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--early-stop-patience", type=int, default=6)
    p.add_argument("--lr-decay-every", type=int, default=0)
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument("--eval-sampled-negatives", type=int, default=999)
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--num-sample-heatmaps", type=int, default=3)
    p.add_argument("--min-sample-len", type=int, default=40)
    p.add_argument("--max-sample-len", type=int, default=96)
    p.add_argument("--sparsity-stride", type=int, default=8)
    p.add_argument("--max-sparsity-rows", type=int, default=12000)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    if not args.skip_train and not args.resume and os.path.exists(log_path):
        os.remove(log_path)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} host={os.uname().nodename} "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )

    (
        train_examples,
        eval_examples,
        meta,
        probe_ids,
        probe_lengths,
        probe_ts,
        max_seq,
    ) = load_kuairec_ml_style(
        args.log_paths,
        args.max_users,
        args.min_item_freq,
        args.max_items,
        args.n_probe,
        args.watch_ratio_threshold,
        args.heatmap_seq_len,
        args.max_seq_len_cap,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump({"args": vars(args), "meta": meta}, f, indent=2)

    num_items = meta["num_items"]
    # clamp negatives to catalog-1
    num_negatives = min(args.num_negatives, max(num_items - 1, 1))
    print(f"num_negatives={num_negatives} (catalog={num_items})", flush=True)

    model = build_hstu(
        num_items=num_items,
        max_seq=max_seq,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    print(f"model={model.debug_str()} max_seq={max_seq}", flush=True)

    ckpt_path = args.checkpoint or os.path.join(args.output_dir, "checkpoint.pt")
    train_logs: List[Dict[str, Any]] = []
    start_epoch = 0
    start_global_step = 0

    if args.skip_train or args.resume:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        start_epoch = int(state.get("epoch", 0))
        start_global_step = int(state.get("global_step", 0))
        print(
            f"loaded {os.path.abspath(ckpt_path)} "
            f"(epoch={start_epoch}, step={start_global_step})",
            flush=True,
        )

    if not args.skip_train:
        if len(train_examples) < args.batch_size:
            raise RuntimeError(f"too few train examples: {len(train_examples)}")
        train_logs = train_epochs(
            model=model,
            train_examples=train_examples,
            eval_examples=eval_examples,
            num_items=num_items,
            max_seq=max_seq,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            num_negatives=num_negatives,
            num_epochs=args.num_epochs,
            seed=args.seed,
            output_dir=args.output_dir,
            eval_every=args.eval_every,
            save_every=args.save_every,
            start_epoch=start_epoch if args.resume else 0,
            start_global_step=start_global_step if args.resume else 0,
            weight_decay=args.weight_decay,
            softmax_temperature=args.softmax_temperature,
            early_stop_patience=args.early_stop_patience,
            lr_decay_every=args.lr_decay_every,
            lr_decay_factor=args.lr_decay_factor,
            eval_sampled_negatives=args.eval_sampled_negatives,
        )

    best_path = os.path.join(args.output_dir, "checkpoint_best.pt")
    if os.path.isfile(best_path) and not args.skip_train:
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        print(
            f"loaded best for heatmap/eval: {best_path} "
            f"(epoch={state.get('epoch')})",
            flush=True,
        )

    print("=== extract QK heatmaps (last-window probes only) ===", flush=True)
    report = extract_heatmaps(
        model=model,
        past_ids=probe_ids,
        past_lengths=probe_lengths,
        past_ts=probe_ts,
        output_dir=args.output_dir,
        layers=args.layers if args.layers else list(range(args.n_blocks)),
        heatmap_size=args.heatmap_size,
        num_sample_heatmaps=args.num_sample_heatmaps,
        min_sample_len=args.min_sample_len,
        max_sample_len=min(args.max_sample_len, args.heatmap_seq_len),
        sparsity_stride=args.sparsity_stride,
        max_sparsity_rows=args.max_sparsity_rows,
        batch_size=args.eval_batch_size,
        device=device,
    )

    final_eval = None
    if eval_examples:
        final_eval = eval_next_item(
            model,
            eval_examples,
            max_seq,
            device,
            batch_size=max(1, min(8, args.eval_batch_size)),
            sampled_negatives=args.eval_sampled_negatives,
            eval_seed=args.seed,
        )
        print(
            f"FINAL EVAL HR@10={final_eval['hr@10']:.4f} "
            f"HR@50={final_eval['hr@50']:.4f} "
            f"sHR@10={final_eval['sampled_hr@10']:.4f} "
            f"sHR@50={final_eval['sampled_hr@50']:.4f} "
            f"MRR={final_eval['mrr']:.4f}",
            flush=True,
        )

    metrics = {
        "dataset": "kuairec",
        "protocol": "ml_style_full_seq",
        "model": model.debug_str(),
        "max_seq_len": max_seq,
        "checkpoint": ckpt_path,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_epochs": args.num_epochs if not args.skip_train else None,
        "final_eval": final_eval,
        "train_logs_tail": train_logs[-5:] if train_logs else None,
        "attn_definition": (
            "A = silu(Q·K + RAB) / N * causal_mask; heatmap x=key, y=query"
        ),
        **report,
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
