#!/usr/bin/env python3
"""
Fuller KuaiRand-1K HSTU-b5 training + QK attention heatmaps.

- all users (up to 1000)
- leave-last-out eval (HR@10/50, MRR)
- multi-epoch sampled-softmax training
- periodic checkpoints
- final QK heatmaps (same style as measure_attention_qk_sparsity.py)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import fbgemm_gpu  # noqa: F401

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_kr_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_step_lowrank_monitor.py")
_spec = importlib.util.spec_from_file_location("kr_lowrank", _kr_path)
assert _spec and _spec.loader
_kr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kr)

_qk_path = os.path.join(REPO_ROOT, "scripts", "measure_kuairand_attention_qk.py")
_qspec = importlib.util.spec_from_file_location("kr_qk", _qk_path)
assert _qspec and _qspec.loader
_qk = importlib.util.module_from_spec(_qspec)
_qspec.loader.exec_module(_qk)

build_hstu = _kr.build_hstu
collate_batch = _kr.collate_batch
set_seed = _kr.set_seed
pad_for_hstu = _kr.pad_for_hstu
extract_heatmaps = _qk.extract_heatmaps


def load_kuairand_full(
    log_paths: Sequence[str],
    max_users: int,
    max_seq_len: int,
    min_item_freq: int,
    max_items: int,
    prefixes_per_user: int,
    n_probe: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    frames = []
    for p in log_paths:
        print(f"loading {p} ...", flush=True)
        df = pd.read_csv(p, usecols=["user_id", "video_id", "time_ms", "is_click"])
        df = df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(
        f"click rows={len(df)} users={df.user_id.nunique()} items={df.video_id.nunique()}",
        flush=True,
    )

    user_counts = df.groupby("user_id").size().sort_values(ascending=False)
    users = user_counts.head(max_users).index.tolist()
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
    for uid in users:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        # leave last click for eval; train on earlier history (capped)
        train_pairs = pairs[:-1][-(max_seq_len + 1) :]
        if len(train_pairs) < 5:
            continue
        ids = [x[0] for x in train_pairs]
        tss = [x[1] for x in train_pairs]
        # denser prefixes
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
        # eval: history = all but last original click (within max_seq)
        full_ids = [x[0] for x in pairs]
        full_ts = [x[1] for x in pairs]
        eval_examples.append(
            {
                "user_id": int(uid),
                "history": full_ids[:-1][-max_seq_len:],
                "history_ts": full_ts[:-1][-max_seq_len:],
                "target": full_ids[-1],
            }
        )

    # probe = longest-history users for heatmaps
    ranked = sorted(
        ((uid, len(seqs[int(uid)])) for uid in users),
        key=lambda x: -x[1],
    )
    probe_uids = [u for u, _ in ranked[:n_probe]]
    probe_ids_l: List[List[int]] = []
    probe_ts_l: List[List[int]] = []
    probe_lens: List[int] = []
    for uid in probe_uids:
        pairs = seqs.get(int(uid), [])
        ids = [x[0] for x in pairs][-(max_seq_len + 1) : -1]
        tss = [x[1] for x in pairs][-(max_seq_len + 1) : -1]
        if len(ids) < 4:
            continue
        probe_ids_l.append(ids)
        probe_ts_l.append(tss)
        probe_lens.append(len(ids))

    N = max_seq_len
    B = len(probe_ids_l)
    past_ids = torch.zeros(B, N, dtype=torch.long)
    past_ts = torch.zeros(B, N, dtype=torch.long)
    past_lengths = torch.zeros(B, dtype=torch.long)
    for i, (ids, tss, L) in enumerate(zip(probe_ids_l, probe_ts_l, probe_lens)):
        past_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        past_ts[i, :L] = torch.tensor(tss, dtype=torch.long)
        past_lengths[i] = L

    meta = {
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "n_probe": B,
        "probe_user_ids": probe_uids[:B],
        "probe_lengths": probe_lens,
        "num_items": len(item2id),
        "n_users_used": len(eval_examples),
        "user_click_counts_top10": user_counts.head(10).tolist(),
    }
    print(json.dumps(meta, indent=2), flush=True)
    return train_examples, eval_examples, meta, past_ids, past_lengths, past_ts


@torch.no_grad()
def eval_next_item(
    model: HSTU,
    eval_examples: List[Dict[str, Any]],
    max_seq: int,
    device: torch.device,
    batch_size: int = 64,
    ks: Tuple[int, ...] = (10, 50),
    sampled_negatives: int = 999,
    eval_seed: int = 0,
) -> Dict[str, float]:
    """
    Leave-last-out next-item ranking:
      - full-catalog HR@K / MRR
      - sampled HR@K among {target + sampled_negatives} (paper-style)
    """
    model.eval()
    item_emb = F.normalize(model._embedding_module._item_emb.weight.float(), dim=-1)
    catalog = item_emb[1:]  # [N, D], row i <-> item id i+1
    num_items = int(catalog.size(0))
    hits = {k: 0.0 for k in ks}
    samp_hits = {k: 0.0 for k in ks}
    mrr = 0.0
    samp_mrr = 0.0
    n = 0
    rng = np.random.default_rng(eval_seed)
    for start in range(0, len(eval_examples), batch_size):
        batch = collate_batch(
            eval_examples[start : start + batch_size], max_seq, device
        )
        lengths = batch["lengths"]
        valid = lengths >= 3
        if valid.sum() == 0:
            continue
        past_ids = batch["past_ids"][valid]
        past_ts = batch["past_ts"][valid]
        lengths = lengths[valid]
        targets = batch["targets"][valid]
        emb = model.get_item_embeddings(past_ids)
        u = model.encode(
            past_lengths=lengths,
            past_ids=past_ids,
            past_embeddings=emb,
            past_payloads={"timestamps": past_ts},
        )
        u = F.normalize(u.float(), dim=-1)  # [B, D]
        scores = u @ catalog.T  # [B, N_items]
        target_idx = (targets - 1).clamp(min=0)
        target_scores = scores.gather(1, target_idx.view(-1, 1)).squeeze(1)
        ranks = (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1  # 1-based

        B = int(u.size(0))
        # sampled: 1 positive + sampled_negatives random others
        neg_idx = torch.zeros(B, sampled_negatives, dtype=torch.long, device=device)
        for b in range(B):
            # sample without replacement excluding target
            t = int(target_idx[b].item())
            choice = rng.integers(0, num_items - 1, size=sampled_negatives)
            choice = np.where(choice >= t, choice + 1, choice)
            neg_idx[b] = torch.as_tensor(choice, device=device)
        neg_scores = scores.gather(1, neg_idx)
        samp_ranks = (neg_scores > target_scores.unsqueeze(1)).sum(dim=1) + 1

        ranks_cpu = ranks.detach().cpu()
        samp_cpu = samp_ranks.detach().cpu()
        for r, sr in zip(ranks_cpu.tolist(), samp_cpu.tolist()):
            n += 1
            mrr += 1.0 / float(r)
            samp_mrr += 1.0 / float(sr)
            for k in ks:
                if r <= k:
                    hits[k] += 1.0
                if sr <= k:
                    samp_hits[k] += 1.0
    out = {
        "n_eval": float(n),
        "mrr": mrr / max(n, 1),
        "sampled_mrr": samp_mrr / max(n, 1),
        "sampled_negatives": float(sampled_negatives),
    }
    for k in ks:
        out[f"hr@{k}"] = hits[k] / max(n, 1)
        out[f"sampled_hr@{k}"] = samp_hits[k] / max(n, 1)
    return out


def train_epochs(
    model: HSTU,
    train_examples: List[Dict[str, Any]],
    eval_examples: List[Dict[str, Any]],
    num_items: int,
    max_seq: int,
    device: torch.device,
    batch_size: int,
    lr: float,
    num_negatives: int,
    num_epochs: int,
    seed: int,
    output_dir: str,
    eval_every: int,
    save_every: int,
    start_epoch: int = 0,
    start_global_step: int = 0,
    weight_decay: float = 0.0,
    softmax_temperature: float = 0.05,
    early_stop_patience: int = 0,
    lr_decay_every: int = 0,
    lr_decay_factor: float = 0.5,
    eval_sampled_negatives: int = 999,
) -> List[Dict[str, Any]]:
    """Train epochs start_epoch+1 .. start_epoch+num_epochs (absolute epoch ids)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=num_negatives,
        softmax_temperature=softmax_temperature,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=num_items,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)

    rng = np.random.default_rng(seed)
    logs: List[Dict[str, Any]] = []
    t0 = time.time()
    steps_per_epoch = max(1, len(train_examples) // batch_size)
    end_epoch = start_epoch + num_epochs
    print(
        f"=== train epochs {start_epoch + 1}..{end_epoch} "
        f"({num_epochs} more), ~{steps_per_epoch} steps/epoch, "
        f"{len(train_examples)} examples, lr={lr} wd={weight_decay} "
        f"negs={num_negatives} T={softmax_temperature} "
        f"early_stop={early_stop_patience} ===",
        flush=True,
    )

    global_step = int(start_global_step)
    best_hr10 = -1.0
    best_epoch = start_epoch
    bad_evals = 0

    for epoch in range(start_epoch + 1, end_epoch + 1):
        if lr_decay_every > 0 and epoch > start_epoch + 1:
            progressed = epoch - start_epoch - 1
            if progressed % lr_decay_every == 0:
                for g in opt.param_groups:
                    g["lr"] = max(g["lr"] * lr_decay_factor, 1e-5)
                print(f"lr decay -> {opt.param_groups[0]['lr']:.2e}", flush=True)

        model.train()
        order = rng.permutation(len(train_examples))
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[s : s + batch_size]
            batch = collate_batch(
                [train_examples[i] for i in idx], max_seq, device
            )
            if (batch["lengths"] > 0).sum() < 2:
                continue
            past_ids = batch["past_ids"].clone()
            past_ts = batch["past_ts"].clone()
            lengths = batch["lengths"]
            B, N = past_ids.shape
            scatter_index = lengths.clamp(max=N - 1)
            past_ids.scatter_(
                1, scatter_index.view(-1, 1), batch["targets"].view(-1, 1)
            )
            last_ts = past_ts.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
            past_ts.scatter_(1, scatter_index.view(-1, 1), last_ts + 1)
            lengths_sup = (lengths + 1).clamp(max=N)

            opt.zero_grad(set_to_none=True)
            input_emb = model.get_item_embeddings(past_ids)
            seq_emb = model(
                past_lengths=lengths_sup,
                past_ids=past_ids,
                past_embeddings=input_emb,
                past_payloads={"timestamps": past_ts},
            )
            negatives._item_emb = model._embedding_module._item_emb
            supervision_ids = past_ids
            ar_mask = supervision_ids[:, 1:] != 0
            loss, _ = ar_loss(
                lengths=lengths_sup,
                output_embeddings=seq_emb[:, :-1, :],
                supervision_ids=supervision_ids[:, 1:],
                supervision_embeddings=input_emb[:, 1:, :],
                supervision_weights=ar_mask.float(),
                negatives_sampler=negatives,
                timestamps=past_ts,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
            global_step += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        rec: Dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": avg_loss,
            "lr": float(opt.param_groups[0]["lr"]),
            "elapsed_s": time.time() - t0,
        }

        did_eval = (
            epoch == start_epoch + 1
            or epoch % eval_every == 0
            or epoch == end_epoch
        )
        if did_eval:
            metrics = eval_next_item(
                model,
                eval_examples,
                max_seq,
                device,
                batch_size=min(64, batch_size),
                sampled_negatives=eval_sampled_negatives,
                eval_seed=seed + epoch,
            )
            rec.update(metrics)
            print(
                f"[epoch {epoch:3d}/{end_epoch}] loss={avg_loss:.4f} "
                f"HR@10={metrics['hr@10']:.4f} HR@50={metrics['hr@50']:.4f} "
                f"sHR@10={metrics['sampled_hr@10']:.4f} "
                f"MRR={metrics['mrr']:.4f} step={global_step} "
                f"lr={rec['lr']:.2e} elapsed={rec['elapsed_s']:.0f}s",
                flush=True,
            )
            hr10 = float(metrics["hr@10"])
            if hr10 > best_hr10 + 1e-6:
                best_hr10 = hr10
                best_epoch = epoch
                bad_evals = 0
                best_path = os.path.join(output_dir, "checkpoint_best.pt")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "global_step": global_step,
                        "metrics": rec,
                    },
                    best_path,
                )
                print(
                    f"saved best {best_path} "
                    f"(HR@10={best_hr10:.4f} sHR@10={metrics['sampled_hr@10']:.4f})",
                    flush=True,
                )
            else:
                bad_evals += 1
                print(
                    f"no HR@10 improve ({bad_evals}"
                    f"{'/' + str(early_stop_patience) if early_stop_patience else ''}); "
                    f"best={best_hr10:.4f}@ep{best_epoch}",
                    flush=True,
                )
        else:
            print(
                f"[epoch {epoch:3d}/{end_epoch}] loss={avg_loss:.4f} "
                f"step={global_step} lr={rec['lr']:.2e} "
                f"elapsed={rec['elapsed_s']:.0f}s",
                flush=True,
            )

        logs.append(rec)
        with open(os.path.join(output_dir, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

        if epoch % save_every == 0 or epoch == end_epoch:
            ckpt = os.path.join(output_dir, f"checkpoint_ep{epoch}.pt")
            payload = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "metrics": rec,
            }
            torch.save(payload, ckpt)
            latest = os.path.join(output_dir, "checkpoint.pt")
            torch.save(payload, latest)
            print(f"saved {ckpt}", flush=True)

        if (
            early_stop_patience > 0
            and did_eval
            and bad_evals >= early_stop_patience
        ):
            print(
                f"early stop at epoch {epoch}: "
                f"best HR@10={best_hr10:.4f} @ epoch {best_epoch}",
                flush=True,
            )
            break

    with open(os.path.join(output_dir, "best_summary.json"), "w") as f:
        json.dump(
            {"best_epoch": best_epoch, "best_hr@10": best_hr10}, f, indent=2
        )
    return logs


def main() -> None:
    p = argparse.ArgumentParser()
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
        default="results/attention_qk_heatmap/kuairand_b5_full",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--n-probe", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--prefixes-per-user", type=int, default=64)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--num-epochs", type=int, default=40)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Stop after this many evals without full-catalog HR@10 improve (0=off).",
    )
    p.add_argument("--lr-decay-every", type=int, default=0)
    p.add_argument("--lr-decay-factor", type=float, default=0.5)
    p.add_argument(
        "--eval-sampled-negatives",
        type=int,
        default=999,
        help="Negatives for sampled HR@K (target + N).",
    )
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--num-sample-heatmaps", type=int, default=3)
    p.add_argument("--min-sample-len", type=int, default=40)
    p.add_argument("--max-sample-len", type=int, default=96)
    p.add_argument("--sparsity-stride", type=int, default=8)
    p.add_argument("--max-sparsity-rows", type=int, default=12000)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument(
        "--checkpoint",
        default="",
        help="Load weights (read-only source). Use with --resume to continue training.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue training from --checkpoint (writes only to --output-dir).",
    )
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    # fresh log only for from-scratch runs in this output dir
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

    train_examples, eval_examples, meta, probe_ids, probe_lengths, probe_ts = (
        load_kuairand_full(
            args.log_paths,
            args.max_users,
            args.max_seq_len,
            args.min_item_freq,
            args.max_items,
            args.prefixes_per_user,
            args.n_probe,
        )
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump({"args": vars(args), "meta": meta}, f, indent=2)

    num_items = meta["num_items"]
    model = build_hstu(
        num_items=num_items,
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    print(f"model={model.debug_str()}", flush=True)

    ckpt_path = args.checkpoint or os.path.join(args.output_dir, "checkpoint.pt")
    train_logs: List[Dict[str, Any]] = []
    start_epoch = 0
    start_global_step = 0

    if args.skip_train or args.resume:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        # read-only load; never write back to ckpt_path unless it is inside output_dir
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        start_epoch = int(state.get("epoch", 0))
        start_global_step = int(state.get("global_step", 0))
        print(
            f"loaded {os.path.abspath(ckpt_path)} "
            f"(epoch={start_epoch}, step={start_global_step})",
            flush=True,
        )

    if args.skip_train:
        pass
    else:
        if len(train_examples) < args.batch_size:
            raise RuntimeError(f"too few train examples: {len(train_examples)}")
        if args.resume and os.path.abspath(ckpt_path).startswith(
            os.path.abspath(args.output_dir) + os.sep
        ):
            print(
                "note: resume source is inside output_dir; latest checkpoint.pt will be overwritten",
                flush=True,
            )
        elif args.resume:
            print(
                f"resume writes ONLY to {os.path.abspath(args.output_dir)}; "
                f"source checkpoint left untouched",
                flush=True,
            )
        train_logs = train_epochs(
            model=model,
            train_examples=train_examples,
            eval_examples=eval_examples,
            num_items=num_items,
            max_seq=args.max_seq_len,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            num_negatives=args.num_negatives,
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

    # Prefer best checkpoint for heatmaps / final eval
    best_path = os.path.join(args.output_dir, "checkpoint_best.pt")
    if os.path.isfile(best_path) and not args.skip_train:
        state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        print(
            f"loaded best for heatmap/eval: {best_path} "
            f"(epoch={state.get('epoch')})",
            flush=True,
        )

    print("=== extract QK heatmaps ===", flush=True)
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
        max_sample_len=args.max_sample_len,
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
            args.max_seq_len,
            device,
            batch_size=64,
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
        "dataset": "kuairand-1k",
        "model": model.debug_str(),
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

    print("\n=== Attention Sparsity (KuaiRand full) ===", flush=True)
    for li in report["layers"]:
        rep = report["layers_report"].get(f"layer_{li}")
        if not rep:
            continue
        m = rep["mean"]
        print(
            f"layer_{li}: sparsity(1-H/logn)={m['sparsity_1_minus_norm_entropy']:.3f}  "
            f"hoyer={m['hoyer']:.3f}  top10%mass={m['top10pct_mass']:.3f}",
            flush=True,
        )
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
