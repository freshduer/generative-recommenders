#!/usr/bin/env python3
"""Rolling last-max_seq true-KV over a long stream (KuaiRand).

Uses the L=200 checkpoint. Streams stream_len clicks (e.g. 2000) in visit_len
chunks. Serving only keeps the last max_seq tokens:

  - Each token's KV is frozen at the emb snapshot of its birth visit (true-KV).
  - When the window slides, we rebuild the window cache by replaying cohorts
    with their birth embeddings (correct under a fixed context window).
  - Oracle = full encode of the same last-max_seq window with live emb.

Trainer continues dense+emb; Serving dense pinned; emb synced each visit.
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

_spath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
_spec = importlib.util.spec_from_file_location("kr_truekv_stat", _spath)
assert _spec and _spec.loader
_s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s)

build_hstu = _s.build_hstu
encode_with_emb = _s.encode_with_emb
encode_prefill_cache = _s.encode_prefill_cache
encode_append_tokens_true_kv = _s.encode_append_tokens_true_kv
set_seed = _s.set_seed
file_md5 = _s.file_md5
safe_load_checkpoint = _s.safe_load_checkpoint
run_train_steps = _s.run_train_steps
cos_mean = _s.cos_mean
l2_mean = _s.l2_mean
per_user_cos = _s.per_user_cos
full_catalog_topk = _s.full_catalog_topk
overlap_at_k = _s.overlap_at_k
ANCHOR_MD5_EXPECTED = _s.ANCHOR_MD5_EXPECTED

_dpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_trainer_serving.py")
_dspec = importlib.util.spec_from_file_location("kr_truekv_dual", _dpath)
assert _dspec and _dspec.loader
_d = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_d)

freeze_all = _d.freeze_all
unfreeze_all = _d.unfreeze_all
sync_item_emb = _d.sync_item_emb
dense_state_cpu = _d.dense_state_cpu
dense_param_l2_vs_state = _d.dense_param_l2_vs_state


def ndcg_at_k(pred: Sequence[int], ideal: Sequence[int], k: int = 10) -> float:
    ideal_set = set(ideal[:k])
    if not ideal_set:
        return 1.0
    dcg = sum(1.0 / np.log2(i + 2) for i, x in enumerate(pred[:k]) if x in ideal_set)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(ideal_set))))
    return float(dcg / idcg) if idcg > 0 else 0.0


def angle_deg_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    c = (_s.normalize_t(a.float()) * _s.normalize_t(b.float())).sum(-1).clamp(-1, 1)
    return float(torch.rad2deg(torch.acos(c)).mean())


def load_rolling_protocol(
    log_paths: Sequence[str],
    max_users: int,
    max_items: int,
    min_item_freq: int,
    max_seq_len: int,
    stream_len: int,
    visit_len: int,
    n_visits: int,
    n_probe: int,
    prefixes_per_user: int,
    min_probe_tokens: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    assert stream_len == visit_len * n_visits
    assert max_seq_len < stream_len
    assert min_probe_tokens > stream_len

    frames = []
    for p in log_paths:
        print(f"loading {p}", flush=True)
        df = pd.read_csv(p, usecols=["user_id", "video_id", "time_ms", "is_click"])
        frames.append(df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]])
    df = pd.concat(frames, ignore_index=True).sort_values(["user_id", "time_ms"])

    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    users = user_counts.head(max_users).index.tolist()
    df_vocab = df[df.user_id.isin(users)].copy()
    item_freq = Counter(df_vocab.video_id.tolist())
    keep = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep)}
    print(
        f"aligned vocab: users={len(users)} kept_items={len(item2id)}",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df_vocab[["user_id", "video_id", "time_ms"]].itertuples(
        index=False
    ):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    ranked = sorted(
        ((uid, len(seqs.get(int(uid), []))) for uid in users),
        key=lambda x: -x[1],
    )
    probe_uids: List[int] = []
    for uid, ntok in ranked:
        if ntok >= min_probe_tokens and ntok > stream_len:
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
            end = (v + 1) * visit_len
            hist = pairs[:end]
            target = pairs[end][0]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": [x[0] for x in hist],
                    "history_ts": [x[1] for x in hist],
                    "target": int(target),
                    "stream_pos": end,
                }
            )
        visits_by_user[int(uid)] = vs

    train_examples: List[Dict[str, Any]] = []
    for uid in users:
        if int(uid) in probe_set:
            continue
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        n = min(prefixes_per_user, len(pairs) - 1)
        idxs = np.linspace(2, len(pairs) - 1, num=n, dtype=int)
        for t in idxs:
            hist = pairs[max(0, t - max_seq_len) : t]
            train_examples.append(
                {
                    "user_id": int(uid),
                    "history": [x[0] for x in hist],
                    "history_ts": [x[1] for x in hist],
                    "target": int(pairs[t][0]),
                }
            )

    meta = {
        "num_users": len(users),
        "num_items": len(item2id),
        "n_train_examples": len(train_examples),
        "probe_user_ids": probe_uids,
        "probe_lens": [len(seqs[u]) for u in probe_uids],
        "stream_len": stream_len,
        "max_seq": max_seq_len,
        "visit_len": visit_len,
        "n_visits": n_visits,
    }
    return meta, train_examples, visits_by_user


def batch_window(
    visits: List[Dict[str, Any]], max_seq: int, visit_len: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return last-max_seq window ids/ts/lengths/targets/birth_visit."""
    B = len(visits)
    win_ids = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    win_ts = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    birth = torch.full((B, max_seq), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    targets = torch.zeros(B, dtype=torch.long, device=device)
    for i, ex in enumerate(visits):
        hist = ex["history"][-max_seq:]
        tss = ex["history_ts"][-max_seq:]
        L = len(hist)
        stream_pos = int(ex["stream_pos"])
        # birth visit of token at absolute index t is t // visit_len
        abs_start = stream_pos - L
        for j in range(L):
            birth[i, j] = (abs_start + j) // visit_len
        win_ids[i, :L] = torch.tensor(hist, dtype=torch.long, device=device)
        win_ts[i, :L] = torch.tensor(tss, dtype=torch.long, device=device)
        lengths[i] = L
        targets[i] = int(ex["target"])
    return win_ids, lengths, win_ts, targets, birth


@torch.no_grad()
def _gather_birth_embeddings(
    ids: torch.Tensor,
    lengths: torch.Tensor,
    birth: torch.Tensor,
    emb_snaps: List[torch.Tensor],
) -> torch.Tensor:
    """past_emb[b,t] = emb_snaps[birth[b,t]][ids[b,t]] for t < L (vectorized)."""
    device = ids.device
    B, S = ids.shape
    L = int(lengths[0].item())
    D = emb_snaps[0].shape[-1]
    # Cache stacked snaps; rebuild only when a new visit snap appears.
    n = len(emb_snaps)
    cache = _gather_birth_embeddings.__dict__.setdefault("_cache", {"n": -1, "E": None, "dev": None})
    if cache["n"] != n or cache["dev"] != device:
        cache["E"] = torch.stack(
            [e.to(device=device, dtype=torch.float32) for e in emb_snaps], dim=0
        )
        cache["n"] = n
        cache["dev"] = device
    E = cache["E"]
    bv = birth[:, :L].clamp(0, E.size(0) - 1)
    ii = ids[:, :L]
    gathered = E[bv, ii]  # [B, L, D]
    past_emb = torch.zeros(B, S, D, device=device, dtype=gathered.dtype)
    past_emb[:, :L] = gathered
    return past_emb


@torch.no_grad()
def encode_birth_emb_prefill(
    model,
    ids: torch.Tensor,
    lengths: torch.Tensor,
    ts: torch.Tensor,
    birth: torch.Tensor,
    emb_snaps: List[torch.Tensor],
    return_cache: bool = False,
):
    """One-shot encode with per-token birth embeddings (fast stale path).

    Not identical to token-by-token true-KV multilayer freeze, but matches
    'each history token keeps the emb from its ingest visit' and is ~L× faster.
    """
    model.eval()
    past_emb = _gather_birth_embeddings(ids, lengths, birth, emb_snaps)
    ids_p, ts_p, lens_p = _s.pad_for_hstu(ids, ts, lengths, 11)
    pad = past_emb.new_zeros(past_emb.size(0), 11, past_emb.size(-1))
    past_emb_p = torch.cat([past_emb, pad], dim=1)
    if return_cache:
        u, cache = model.encode(
            past_lengths=lens_p,
            past_ids=ids_p,
            past_embeddings=past_emb_p,
            past_payloads={"timestamps": ts_p},
            return_cache_states=True,
        )
        return _s.normalize_t(u.float()), cache
    u = model.encode(
        past_lengths=lens_p,
        past_ids=ids_p,
        past_embeddings=past_emb_p,
        past_payloads={"timestamps": ts_p},
    )
    return _s.normalize_t(u.float())


@torch.no_grad()
def encode_true_kv_window_from_births(
    model,
    ids: torch.Tensor,
    lengths: torch.Tensor,
    ts: torch.Tensor,
    birth: torch.Tensor,
    emb_snaps: List[torch.Tensor],
    mode: str = "birth_emb_prefill",
) -> torch.Tensor:
    """Stale user emb for current window.

    mode:
      - birth_emb_prefill: 1 forward with per-token birth emb (default, fast)
      - true_kv_replay: exact cohort-wise KV append (slow, O(L) forwards)
    """
    if mode == "birth_emb_prefill":
        return encode_birth_emb_prefill(
            model, ids, lengths, ts, birth, emb_snaps, return_cache=False
        )

    L = int(lengths[0].item())
    assert int(lengths.min().item()) == L and int(lengths.max().item()) == L
    assert ids.size(1) >= L and ts.size(1) >= L
    births = [int(x) for x in birth[0, :L].tolist()]
    segments: List[Tuple[int, int, int]] = []
    s = 0
    while s < L:
        bv = births[s]
        e = s + 1
        while e < L and births[e] == bv:
            e += 1
        segments.append((s, e, bv))
        s = e

    s0, e0, bv0 = segments[0]
    assert s0 == 0
    lens0 = torch.full_like(lengths, e0)
    emb0 = emb_snaps[bv0].to(ids.device)
    u, cache = encode_prefill_cache(model, ids, lens0, ts, emb0)
    cur_len = lens0.clone()

    for s, e, bv in segments[1:]:
        emb = emb_snaps[bv].to(ids.device)
        u, cache, cur_len = encode_append_tokens_true_kv(
            model,
            cache,
            cur_len,
            ids,
            ts,
            emb,
            start_len=s,
            end_len=e,
        )
    return u

def main() -> None:
    p = argparse.ArgumentParser(description="Rolling max_seq true-KV over long stream")
    p.add_argument(
        "--log-paths",
        nargs="+",
        default=[
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv",
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv",
        ],
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_true_kv_rolling200_s2000",
    )
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--stream-len", type=int, default=2000)
    p.add_argument("--visit-len", type=int, default=20)
    p.add_argument("--n-visits", type=int, default=100)
    p.add_argument("--n-probe", type=int, default=24)
    p.add_argument("--min-probe-tokens", type=int, default=2100)
    p.add_argument("--prefixes-per-user", type=int, default=48)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-negatives", type=int, default=2048)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--dense-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--burn-in-steps", type=int, default=500)
    p.add_argument("--gap", type=int, default=80)
    p.add_argument("--expected-ckpt-md5", default=ANCHOR_MD5_EXPECTED)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument(
        "--stale-mode",
        choices=["birth_emb_prefill", "true_kv_replay"],
        default="birth_emb_prefill",
        help="birth_emb_prefill=1 forward/visit (fast); true_kv_replay=exact O(L) append",
    )
    args = p.parse_args()

    assert args.stream_len == args.visit_len * args.n_visits
    assert args.max_seq_len < args.stream_len
    # max_seq need not divide visit_len: after rolling the leftmost cohort may be partial.

    out_abs = os.path.abspath(args.output_dir)
    ckpt_abs = os.path.abspath(args.checkpoint)
    ckpt_dir = os.path.dirname(ckpt_abs)
    if out_abs == ckpt_dir or out_abs.startswith(ckpt_dir + os.sep):
        raise SystemExit(f"refuse to write under checkpoint dir {ckpt_dir}")
    if not os.path.isfile(ckpt_abs):
        raise SystemExit(f"checkpoint not found: {ckpt_abs}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    md5_before = file_md5(ckpt_abs)
    print(f"checkpoint md5 before load: {md5_before}", flush=True)
    if args.expected_ckpt_md5 and md5_before != args.expected_ckpt_md5:
        raise SystemExit(
            f"checkpoint md5 mismatch: got {md5_before}, expected {args.expected_ckpt_md5}"
        )

    meta, train_examples, visits_by_user = load_rolling_protocol(
        args.log_paths,
        args.max_users,
        args.max_items,
        args.min_item_freq,
        args.max_seq_len,
        args.stream_len,
        args.visit_len,
        args.n_visits,
        args.n_probe,
        args.prefixes_per_user,
        args.min_probe_tokens,
    )
    probe_uids = meta["probe_user_ids"]
    print(
        f"probes={len(probe_uids)} stream={args.stream_len} window={args.max_seq_len} "
        f"visits={args.n_visits}x{args.visit_len} train_ex={len(train_examples)} "
        f"probe_lens_min={min(meta['probe_lens'])} stale_mode={args.stale_mode}",
        flush=True,
    )

    def _make_model():
        return build_hstu(
            num_items=meta["num_items"],
            max_seq=args.max_seq_len,
            dim=args.dim,
            n_blocks=args.n_blocks,
            dropout=args.dropout,
        ).to(device)

    trainer = _make_model()
    safe_load_checkpoint(trainer, ckpt_abs, device)
    serving = _make_model()
    safe_load_checkpoint(serving, ckpt_abs, device)
    md5_after_load = file_md5(ckpt_abs)
    if md5_after_load != md5_before:
        raise SystemExit("FATAL: checkpoint file changed during load")

    unfreeze_all(trainer)
    freeze_all(serving)
    serving.eval()

    emb_params, dense_params = [], []
    for name, param in trainer.named_parameters():
        if "item_emb" in name:
            emb_params.append(param)
        else:
            dense_params.append(param)
    opt = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": args.emb_lr},
            {"params": dense_params, "lr": args.dense_lr},
        ],
        weight_decay=args.weight_decay,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.softmax_temperature,
        model=trainer,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=meta["num_items"],
        item_emb=trainer._embedding_module._item_emb,
        all_item_ids=list(range(1, meta["num_items"] + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    rng = np.random.default_rng(args.seed)
    loss_log: List[Dict[str, Any]] = []
    global_step = 0
    pinned_dense = dense_state_cpu(serving)

    print(f"=== trainer burn-in {args.burn_in_steps} steps ===", flush=True)
    global_step = run_train_steps(
        trainer,
        opt,
        ar_loss,
        negatives,
        train_examples,
        rng,
        args.burn_in_steps,
        args.batch_size,
        args.max_seq_len,
        device,
        "burn_in",
        loss_log,
        global_step,
    )
    e0 = sync_item_emb(trainer, serving)
    emb_snaps: List[torch.Tensor] = [e0]
    print(
        f"synced e0; serving_vs_pinned_dense_l2="
        f"{dense_param_l2_vs_state(serving, pinned_dense):.6e}",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    for v in range(args.n_visits):
        if v > 0:
            print(
                f"--- trainer gap {args.gap} steps → sync e_{v} (gstep={global_step}) ---",
                flush=True,
            )
            global_step = run_train_steps(
                trainer,
                opt,
                ar_loss,
                negatives,
                train_examples,
                rng,
                args.gap,
                args.batch_size,
                args.max_seq_len,
                device,
                f"gap_v{v}",
                loss_log,
                global_step,
            )
            emb_now = sync_item_emb(trainer, serving)
            emb_snaps.append(emb_now)
            pin_l2 = dense_param_l2_vs_state(serving, pinned_dense)
            if pin_l2 > 1e-5:
                raise SystemExit(f"FAIL: serving dense drifted: {pin_l2}")
        else:
            emb_now = emb_snaps[0]

        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _tgt, birth = batch_window(
            visits_now, args.max_seq_len, args.visit_len, device
        )
        win_L = int(lens[0].item())

        u_stale = encode_true_kv_window_from_births(
            serving, ids, lens, ts, birth, emb_snaps, mode=args.stale_mode
        )
        u_oracle = encode_with_emb(serving, ids, lens, ts, emb_now)

        top_s = full_catalog_topk(u_stale.cpu(), emb_now, k=10)
        top_o = full_catalog_topk(u_oracle.cpu(), emb_now, k=10)
        cos_ps = per_user_cos(u_stale.cpu(), u_oracle.cpu())
        overlaps = [
            overlap_at_k(top_s[i].tolist(), top_o[i].tolist())
            for i in range(len(probe_uids))
        ]
        ndcgs = [
            ndcg_at_k(top_s[i].tolist(), top_o[i].tolist(), k=10)
            for i in range(len(probe_uids))
        ]
        row = {
            "visit": v,
            "stream_pos": (v + 1) * args.visit_len,
            "window_len": win_L,
            "n_birth_cohorts": int(len(set(int(x) for x in birth[0, :win_L].tolist()))),
            "cos_mean": float(np.mean(cos_ps)),
            "angle_mean": angle_deg_mean(u_stale, u_oracle),
            "l2_mean": l2_mean(u_stale.cpu(), u_oracle.cpu()),
            "overlap10_mean": float(np.mean(overlaps)),
            "ndcg10_mean": float(np.mean(ndcgs)),
            "cos_per_user": cos_ps,
            "overlap10_per_user": overlaps,
            "ndcg10_per_user": ndcgs,
            "serving_vs_pinned_dense_l2": dense_param_l2_vs_state(serving, pinned_dense),
        }
        rows.append(row)
        if v % args.log_every == 0 or v == args.n_visits - 1:
            print(
                f"visit={v:03d} pos={row['stream_pos']:4d} win={win_L:3d} "
                f"cohorts={row['n_birth_cohorts']:2d} "
                f"cos={row['cos_mean']:.4f} ang={row['angle_mean']:.2f}° "
                f"ov10={row['overlap10_mean']:.3f} ndcg={row['ndcg10_mean']:.3f}",
                flush=True,
            )

        # checkpoint metrics periodically
        if v % 20 == 0 or v == args.n_visits - 1:
            with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
                json.dump({"rows": rows, "meta": meta, "args": vars(args)}, f, indent=2)

    md5_after = file_md5(ckpt_abs)
    setup = {
        "protocol": "rolling_max_seq_true_kv_birth_replay",
        "description": (
            "Stream stream_len clicks; serve last max_seq only. "
            "Stale=true-KV replay with birth emb snaps; oracle=live emb full encode."
        ),
        "checkpoint": ckpt_abs,
        "md5_before": md5_before,
        "md5_after": md5_after,
        "meta": meta,
        "args": vars(args),
    }
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump({"rows": rows, "meta": meta, "args": vars(args)}, f, indent=2)

    xs = [r["stream_pos"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(xs, [r["cos_mean"] for r in rows], "-", lw=1.5)
    axes[0, 0].set_title("cos(u_stale, u_oracle)")
    axes[0, 0].axvline(args.max_seq_len, color="gray", ls="--", alpha=0.7)
    axes[0, 0].set_xlabel("stream position")

    axes[0, 1].plot(xs, [r["angle_mean"] for r in rows], "-", color="C1", lw=1.5)
    axes[0, 1].set_title("angle (deg)")
    axes[0, 1].axvline(args.max_seq_len, color="gray", ls="--", alpha=0.7)
    axes[0, 1].set_xlabel("stream position")

    axes[1, 0].plot(xs, [r["overlap10_mean"] for r in rows], "-", color="C2", lw=1.5)
    axes[1, 0].set_title("Top10 overlap vs oracle")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].axvline(args.max_seq_len, color="gray", ls="--", alpha=0.7)
    axes[1, 0].set_xlabel("stream position")

    axes[1, 1].plot(xs, [r["ndcg10_mean"] for r in rows], "-", color="C3", lw=1.5)
    axes[1, 1].set_title("NDCG@10 vs oracle")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].axvline(args.max_seq_len, color="gray", ls="--", alpha=0.7)
    axes[1, 1].set_xlabel("stream position")

    fig.suptitle(
        f"KuaiRand rolling true-KV  window={args.max_seq_len}  stream={args.stream_len}",
        fontsize=12,
    )
    fig.tight_layout()
    plot_path = os.path.join(
        args.output_dir, "plots", "H_rolling200_angle_ndcg_overlap.png"
    )
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    print(f"done -> {args.output_dir}", flush=True)
    print(f"plot -> {plot_path}", flush=True)
    print(f"ckpt md5 unchanged: {md5_before == md5_after}", flush=True)


if __name__ == "__main__":
    main()
