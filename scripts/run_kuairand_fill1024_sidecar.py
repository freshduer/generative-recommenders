#!/usr/bin/env python3
"""Fill-phase (first ~1024 tokens) + Δu sidecar on KuaiRand L=1024 ckpt.

No rolling: visit_len=20 × n_visits=51 → stream_pos up to 1020.
Stale path = birth-emb prefill (same as rolling1024_v20 fill curve).
Then train MLP sidecar f(u_stale, φ(Δe)) → correct toward oracle.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_rpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_rolling200.py")
_rspec = importlib.util.spec_from_file_location("kr_roll", _rpath)
assert _rspec and _rspec.loader
_r = importlib.util.module_from_spec(_rspec)
_rspec.loader.exec_module(_r)

_apath = os.path.join(REPO_ROOT, "scripts", "run_true_kv_angle_sidecar.py")
_aspec = importlib.util.spec_from_file_location("kr_side", _apath)
assert _aspec and _aspec.loader
_a = importlib.util.module_from_spec(_aspec)
_aspec.loader.exec_module(_a)

load_rolling_protocol = _r.load_rolling_protocol
batch_window = _r.batch_window
encode_birth_emb_prefill = _r.encode_birth_emb_prefill
ndcg_at_k_simple = _r.ndcg_at_k
angle_deg_mean = _r.angle_deg_mean

build_hstu = _r.build_hstu
encode_with_emb = _r.encode_with_emb
set_seed = _r.set_seed
file_md5 = _r.file_md5
safe_load_checkpoint = _r.safe_load_checkpoint
run_train_steps = _r.run_train_steps
full_catalog_topk = _r.full_catalog_topk
overlap_at_k = _r.overlap_at_k
per_user_cos = _r.per_user_cos
l2_mean = _r.l2_mean
freeze_all = _r.freeze_all
unfreeze_all = _r.unfreeze_all
sync_item_emb = _r.sync_item_emb
dense_state_cpu = _r.dense_state_cpu
dense_param_l2_vs_state = _r.dense_param_l2_vs_state

history_delta_features = _a.history_delta_features
apply_correction = _a.apply_correction
normalize_t = _a.normalize_t
MLPSidecar = _a.MLPSidecar
train_sidecar = _a.train_sidecar
_angle_deg = _a._angle_deg
_birth_emb_table_fast = _a._birth_emb_table_fast
ndcg_at_k = _a.ndcg_at_k


def load_fill_protocol(
    log_paths,
    max_users,
    max_items,
    min_item_freq,
    max_seq_len,
    stream_len,
    visit_len,
    n_visits,
    n_probe,
    prefixes_per_user,
    min_probe_tokens,
):
    """Like rolling loader but stream_len <= max_seq (fill phase only)."""
    import pandas as pd
    from collections import Counter, defaultdict

    assert stream_len == visit_len * n_visits
    assert stream_len <= max_seq_len
    assert min_probe_tokens > stream_len

    frames = []
    for path in log_paths:
        print(f"loading {path}", flush=True)
        df = pd.read_csv(path, usecols=["user_id", "video_id", "time_ms", "is_click"])
        frames.append(df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]])
    df = pd.concat(frames, ignore_index=True).sort_values(["user_id", "time_ms"])
    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    users = user_counts.head(max_users).index.tolist()
    df_vocab = df[df.user_id.isin(users)].copy()
    item_freq = Counter(df_vocab.video_id.tolist())
    keep = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep)}
    seqs = defaultdict(list)
    for uid, vid, ts in df_vocab[["user_id", "video_id", "time_ms"]].itertuples(index=False):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))
    ranked = sorted(
        ((uid, len(seqs.get(int(uid), []))) for uid in users), key=lambda x: -x[1]
    )
    probe_uids = []
    for uid, ntok in ranked:
        if ntok >= min_probe_tokens and ntok > stream_len:
            probe_uids.append(int(uid))
        if len(probe_uids) >= n_probe:
            break
    if len(probe_uids) < n_probe:
        raise RuntimeError(f"only {len(probe_uids)} probes")
    probe_set = set(probe_uids)
    visits_by_user = {}
    for uid in probe_uids:
        pairs = seqs[uid]
        vs = []
        for v in range(n_visits):
            end = (v + 1) * visit_len
            hist = pairs[:end]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": [x[0] for x in hist],
                    "history_ts": [x[1] for x in hist],
                    "target": int(pairs[end][0]),
                    "stream_pos": end,
                }
            )
        visits_by_user[int(uid)] = vs
    train_examples = []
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


@torch.no_grad()
def collect_fill_transitions(
    serving,
    probe_uids: List[int],
    visits_by_user: Dict[int, List],
    emb_snaps: List[torch.Tensor],
    visit_len: int,
    n_visits: int,
    max_seq: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    us_old, us_new, feats, visits_out, user_idx, emb_i = [], [], [], [], [], []
    for v in range(n_visits):
        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _tgt, birth = batch_window(
            visits_now, max_seq, visit_len, device
        )
        emb = emb_snaps[v].to(device)
        u_stale = encode_birth_emb_prefill(
            serving, ids, lens, ts, birth, emb_snaps, return_cache=False
        )
        u_ora = encode_with_emb(serving, ids, lens, ts, emb)
        if v == 0:
            print(
                f"  visit0 sanity cos={float((normalize_t(u_stale)*normalize_t(u_ora)).sum(-1).mean()):.6f}",
                flush=True,
            )
            continue

        ids_cpu, lens_cpu = ids.cpu(), lens.cpu()
        e_now = emb.cpu()[ids_cpu]
        # fill phase: birth visit = t // visit_len (absolute from stream start)
        e_birth = _birth_emb_table_fast(
            [e.cpu() for e in emb_snaps[: v + 1]], ids_cpu, lens_cpu, visit_len
        )
        delta = e_now - e_birth
        feat = history_delta_features(delta, lens_cpu)

        B = ids.shape[0]
        us_old.append(normalize_t(u_stale.float()).cpu())
        us_new.append(normalize_t(u_ora.float()).cpu())
        feats.append(feat.float())
        visits_out.append(torch.full((B,), v, dtype=torch.long))
        user_idx.append(torch.arange(B, dtype=torch.long))
        emb_i.append(torch.full((B,), v, dtype=torch.long))
        print(
            f"  collected visit={v} pos={(v+1)*visit_len} "
            f"ang={float(_angle_deg(u_stale, u_ora).mean()):.3f} "
            f"cos={float((normalize_t(u_stale)*normalize_t(u_ora)).sum(-1).mean()):.6f}",
            flush=True,
        )
    return {
        "u_old": torch.cat(us_old),
        "u_new": torch.cat(us_new),
        "feat": torch.cat(feats),
        "visit": torch.cat(visits_out),
        "user_i": torch.cat(user_idx),
        "emb_i": torch.cat(emb_i),
        "n_probe": len(probe_uids),
    }


@torch.no_grad()
def eval_per_visit(
    model,
    data: Dict[str, torch.Tensor],
    emb_snaps: List[torch.Tensor],
    eval_users: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    rows = []
    for v in sorted(data["visit"].unique().tolist()):
        m = data["visit"] == v
        user_m = torch.zeros_like(m)
        for ui in eval_users:
            user_m |= data["user_i"] == int(ui)
        m = m & user_m
        if int(m.sum()) == 0:
            continue
        u_old = data["u_old"][m].to(device)
        u_new = data["u_new"][m].to(device)
        feat = data["feat"][m].to(device)
        u_hat = apply_correction(u_old, model(u_old, feat))
        emb = emb_snaps[int(v)].cpu()

        def pack(u):
            n10g, _n10b = ndcg_at_k(u.cpu(), u_new.cpu(), emb, k=10)
            cat = F.normalize(emb[1:].float(), dim=-1)
            top_u = (F.normalize(u.float().cpu(), dim=-1) @ cat.T).topk(10, -1).indices
            top_o = (F.normalize(u_new.float().cpu(), dim=-1) @ cat.T).topk(10, -1).indices
            ov = float(
                np.mean(
                    [
                        overlap_at_k(top_u[i].tolist(), top_o[i].tolist())
                        for i in range(top_u.size(0))
                    ]
                )
            )
            return {
                "angle_deg": float(_angle_deg(u, u_new).mean()),
                "cos": float((normalize_t(u) * normalize_t(u_new)).sum(-1).mean()),
                "ndcg10_graded": float(n10g),
                "top10_overlap": ov,
            }

        rows.append(
            {
                "visit": int(v),
                "stream_pos": (int(v) + 1) * 20,  # filled below with args
                "n": int(m.sum()),
                "stale": pack(u_old),
                "corrected": pack(u_hat),
            }
        )
    return rows


def plot_fill_sidecar(out_dir: str, rows: List[Dict[str, Any]], visit_len: int, title: str):
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    for r in rows:
        r["stream_pos"] = (r["visit"] + 1) * visit_len
    xs = [r["stream_pos"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(xs, [r["stale"]["cos"] for r in rows], "-", label="stale")
    axes[0, 0].plot(xs, [r["corrected"]["cos"] for r in rows], "-", label="sidecar")
    axes[0, 0].set_title("cos vs oracle")
    axes[0, 0].legend()
    axes[0, 0].set_xlabel("stream position")

    axes[0, 1].plot(xs, [r["stale"]["angle_deg"] for r in rows], "-", label="stale")
    axes[0, 1].plot(xs, [r["corrected"]["angle_deg"] for r in rows], "-", label="sidecar")
    axes[0, 1].set_title("angle (deg)")
    axes[0, 1].legend()
    axes[0, 1].set_xlabel("stream position")

    axes[1, 0].plot(xs, [r["stale"]["top10_overlap"] for r in rows], "-", label="stale")
    axes[1, 0].plot(xs, [r["corrected"]["top10_overlap"] for r in rows], "-", label="sidecar")
    axes[1, 0].set_title("Top10 overlap")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()
    axes[1, 0].set_xlabel("stream position")

    axes[1, 1].plot(xs, [r["stale"]["ndcg10_graded"] for r in rows], "-", label="stale")
    axes[1, 1].plot(xs, [r["corrected"]["ndcg10_graded"] for r in rows], "-", label="sidecar")
    axes[1, 1].set_title("NDCG@10 vs oracle")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].legend()
    axes[1, 1].set_xlabel("stream position")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path = os.path.join(plot_dir, "H_fill1024_sidecar_angle_ndcg_overlap.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"plot -> {path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_l1024/checkpoint_best.pt",
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/kuairand_fill1024_sidecar",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260728)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--stream-len", type=int, default=1020)
    p.add_argument("--visit-len", type=int, default=20)
    p.add_argument("--n-visits", type=int, default=51)
    p.add_argument("--n-probe", type=int, default=32)
    p.add_argument("--min-probe-tokens", type=int, default=1100)
    p.add_argument("--prefixes-per-user", type=int, default=16)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-negatives", type=int, default=2048)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--dense-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--burn-in-steps", type=int, default=200)
    p.add_argument("--gap", type=int, default=15)
    p.add_argument("--expected-ckpt-md5", default="1312a2c1adfe05b2e35e8b061248e047")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w-score", type=float, default=0.5)
    p.add_argument("--w-res", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.3)
    p.add_argument(
        "--skip-sidecar",
        action="store_true",
        help="Only run fill NDCG/angle curve (no sidecar train)",
    )
    args = p.parse_args()

    assert args.stream_len == args.visit_len * args.n_visits
    assert args.stream_len <= args.max_seq_len  # fill only, no rolling

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_abs = os.path.abspath(args.checkpoint)
    md5 = file_md5(ckpt_abs)
    print(f"ckpt md5={md5}", flush=True)
    if args.expected_ckpt_md5 and md5 != args.expected_ckpt_md5:
        raise SystemExit(f"md5 mismatch {md5} vs {args.expected_ckpt_md5}")

    meta, train_examples, visits_by_user = load_fill_protocol(
        [
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_08_to_4_21_1k.csv",
            "/home/comp/cswjyu/data/KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv",
        ],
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
    # (fill loader: stream_len <= max_seq, no rolling)

    probe_uids = meta["probe_user_ids"]
    print(
        f"probes={len(probe_uids)} fill_stream={args.stream_len} window={args.max_seq_len} "
        f"visits={args.n_visits}x{args.visit_len}",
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
    unfreeze_all(trainer)
    freeze_all(serving)
    serving.eval()
    pinned = dense_state_cpu(serving)

    emb_params, dense_params = [], []
    for name, param in trainer.named_parameters():
        (emb_params if "item_emb" in name else dense_params).append(param)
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
    gstep = 0

    print(f"=== burn-in {args.burn_in_steps} ===", flush=True)
    gstep = run_train_steps(
        trainer, opt, ar_loss, negatives, train_examples, rng,
        args.burn_in_steps, args.batch_size, args.max_seq_len, device,
        "burn_in", loss_log, gstep,
    )
    e0 = sync_item_emb(trainer, serving)
    emb_snaps: List[torch.Tensor] = [e0]

    baseline_rows = []
    for v in range(args.n_visits):
        if v > 0:
            gstep = run_train_steps(
                trainer, opt, ar_loss, negatives, train_examples, rng,
                args.gap, args.batch_size, args.max_seq_len, device,
                f"gap_v{v}", loss_log, gstep,
            )
            emb_snaps.append(sync_item_emb(trainer, serving))
            if dense_param_l2_vs_state(serving, pinned) > 1e-5:
                raise SystemExit("serving dense drifted")
        emb_now = emb_snaps[-1]
        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _tgt, birth = batch_window(
            visits_now, args.max_seq_len, args.visit_len, device
        )
        u_stale = encode_birth_emb_prefill(
            serving, ids, lens, ts, birth, emb_snaps, return_cache=False
        )
        u_ora = encode_with_emb(serving, ids, lens, ts, emb_now)
        top_s = full_catalog_topk(u_stale.cpu(), emb_now, k=10)
        top_o = full_catalog_topk(u_ora.cpu(), emb_now, k=10)
        overlaps = [
            overlap_at_k(top_s[i].tolist(), top_o[i].tolist())
            for i in range(len(probe_uids))
        ]
        ndcgs = [
            ndcg_at_k_simple(top_s[i].tolist(), top_o[i].tolist(), k=10)
            for i in range(len(probe_uids))
        ]
        row = {
            "visit": v,
            "stream_pos": (v + 1) * args.visit_len,
            "cos_mean": float(np.mean(per_user_cos(u_stale.cpu(), u_ora.cpu()))),
            "angle_mean": angle_deg_mean(u_stale, u_ora),
            "overlap10_mean": float(np.mean(overlaps)),
            "ndcg10_mean": float(np.mean(ndcgs)),
        }
        baseline_rows.append(row)
        if v % 5 == 0 or v == args.n_visits - 1:
            print(
                f"fill visit={v:02d} pos={row['stream_pos']:4d} "
                f"cos={row['cos_mean']:.4f} ang={row['angle_mean']:.2f} "
                f"ov={row['overlap10_mean']:.3f} ndcg={row['ndcg10_mean']:.3f}",
                flush=True,
            )

    # always dump baseline
    with open(os.path.join(args.output_dir, "baseline_metrics.json"), "w") as f:
        json.dump({"rows": baseline_rows, "args": vars(args), "ckpt_md5": md5}, f, indent=2)

    # baseline-only plot
    xs = [r["stream_pos"] for r in baseline_rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(xs, [r["cos_mean"] for r in baseline_rows], "-")
    axes[0, 0].set_title("cos(u_stale, u_oracle)")
    axes[0, 0].set_xlabel("stream position")
    axes[0, 1].plot(xs, [r["angle_mean"] for r in baseline_rows], "-", color="C1")
    axes[0, 1].set_title("angle (deg)")
    axes[0, 1].set_xlabel("stream position")
    axes[1, 0].plot(xs, [r["overlap10_mean"] for r in baseline_rows], "-", color="C2")
    axes[1, 0].set_title("Top10 overlap vs oracle")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_xlabel("stream position")
    axes[1, 1].plot(xs, [r["ndcg10_mean"] for r in baseline_rows], "-", color="C3")
    axes[1, 1].set_title("NDCG@10 vs oracle")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_xlabel("stream position")
    fig.suptitle(
        f"KuaiRand fill≤{args.stream_len} stale vs oracle  (L={args.max_seq_len}, visit={args.visit_len})",
        fontsize=12,
    )
    fig.tight_layout()
    base_plot = os.path.join(
        args.output_dir, "plots", f"H_fill{args.max_seq_len}_ndcg_overlap.png"
    )
    fig.savefig(base_plot, dpi=160)
    plt.close(fig)
    print(f"baseline plot -> {base_plot}", flush=True)

    if args.skip_sidecar:
        print("skip-sidecar: done after fill baseline", flush=True)
        print(f"done -> {args.output_dir}", flush=True)
        return

    print("=== collect transitions for sidecar ===", flush=True)
    data = collect_fill_transitions(
        serving, probe_uids, visits_by_user, emb_snaps,
        args.visit_len, args.n_visits, args.max_seq_len, device,
    )
    n_probe = data["n_probe"]
    perm = rng.permutation(n_probe)
    n_val = max(4, int(round(args.val_frac * n_probe)))
    val_users = perm[:n_val]
    train_users = perm[n_val:]
    print(f"train_users={len(train_users)} val_users={len(val_users)}", flush=True)

    print("=== train sidecar ===", flush=True)
    sidecar = train_sidecar(
        data, emb_snaps, train_users, val_users, device,
        args.epochs, args.lr, args.hidden, args.w_score, args.w_res,
    )
    rows = eval_per_visit(sidecar, data, emb_snaps, val_users, device)
    # fix stream_pos
    for r in rows:
        r["stream_pos"] = (r["visit"] + 1) * args.visit_len

    torch.save(sidecar.state_dict(), os.path.join(args.output_dir, "sidecar.pt"))
    # light save of snaps refs not full — save summary only
    out = {
        "args": vars(args),
        "meta": {k: meta[k] for k in meta if k != "probe_user_ids"}
        | {"probe_user_ids": probe_uids},
        "train_users": train_users.tolist(),
        "val_users": val_users.tolist(),
        "baseline_fill": baseline_rows,
        "per_visit": rows,
        "summary": {
            "stale_angle_last": rows[-1]["stale"]["angle_deg"] if rows else None,
            "sidecar_angle_last": rows[-1]["corrected"]["angle_deg"] if rows else None,
            "stale_ndcg_last": rows[-1]["stale"]["ndcg10_graded"] if rows else None,
            "sidecar_ndcg_last": rows[-1]["corrected"]["ndcg10_graded"] if rows else None,
            "stale_angle_mean": float(np.mean([r["stale"]["angle_deg"] for r in rows])) if rows else None,
            "sidecar_angle_mean": float(np.mean([r["corrected"]["angle_deg"] for r in rows])) if rows else None,
            "stale_ndcg_mean": float(np.mean([r["stale"]["ndcg10_graded"] for r in rows])) if rows else None,
            "sidecar_ndcg_mean": float(np.mean([r["corrected"]["ndcg10_graded"] for r in rows])) if rows else None,
        },
        "ckpt_md5": md5,
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    plot_fill_sidecar(
        args.output_dir,
        rows,
        args.visit_len,
        f"KuaiRand fill≤{args.stream_len} + sidecar  (L={args.max_seq_len}, visit={args.visit_len})",
    )
    print("summary:", json.dumps(out["summary"], indent=2), flush=True)
    print(f"done -> {args.output_dir}", flush=True)



if __name__ == "__main__":
    main()
