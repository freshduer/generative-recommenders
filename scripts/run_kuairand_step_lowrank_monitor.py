#!/usr/bin/env python3
"""
KuaiRand-1K: train HSTU from scratch and monitor per-step user-embedding updates
on hot (long-sequence) users — is Δu low-rank?

Live outputs (append as training runs):
  <output_dir>/step_lowrank.jsonl
  <output_dir>/live_summary.json
  logs to stdout
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import fbgemm_gpu  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    LocalEmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_t(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def rank_energy(singular_values: np.ndarray) -> Dict[str, float]:
    energy = singular_values**2
    share = energy / max(float(energy.sum()), 1e-12)
    cumulative = np.cumsum(share)
    entropy = -float(np.sum(share * np.log(np.maximum(share, 1e-12))))
    out: Dict[str, float] = {
        "effective_rank": float(np.exp(entropy)),
        "stable_rank": float(energy.sum() / max(float(energy[0]), 1e-12)),
        "energy_top1": float(cumulative[0]) if len(cumulative) else 0.0,
        "energy_top2": float(cumulative[min(1, len(cumulative) - 1)]),
        "energy_top4": float(cumulative[min(3, len(cumulative) - 1)]),
        "energy_top8": float(cumulative[min(7, len(cumulative) - 1)]),
        "rank90": float(int(np.searchsorted(cumulative, 0.90) + 1)),
        "rank95": float(int(np.searchsorted(cumulative, 0.95) + 1)),
    }
    return out


def load_kuairand_click_sequences(
    log_paths: Sequence[str],
    max_users_train: int,
    n_probe: int,
    max_seq_len: int,
    min_item_freq: int,
    max_items: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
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
    hot_users = user_counts.head(max_users_train).index.tolist()
    probe_users = hot_users[:n_probe]
    df = df[df.user_id.isin(hot_users)].copy()
    df = df.sort_values(["user_id", "time_ms"])

    item_freq = Counter(df.video_id.tolist())
    keep_items = [i for i, c in item_freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: idx + 1 for idx, vid in enumerate(keep_items)}  # 0 = pad
    print(
        f"hot_users={len(hot_users)} probe={len(probe_users)} "
        f"kept_items={len(item2id)} (min_freq={min_item_freq}, max_items={max_items})",
        flush=True,
    )

    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df[["user_id", "video_id", "time_ms"]].itertuples(index=False):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    train_examples: List[Dict[str, Any]] = []
    for uid in hot_users:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 5:
            continue
        ids = [x[0] for x in pairs][-max_seq_len:]
        tss = [x[1] for x in pairs][-max_seq_len:]
        # next-item examples from prefixes (stride to keep volume moderate)
        stride = max(1, len(ids) // 32)
        for t in range(3, len(ids), stride):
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

    # Probe tensors: fixed full history prefix (leave last as target-ish length)
    probe_ids: List[List[int]] = []
    probe_ts: List[List[int]] = []
    probe_lens: List[int] = []
    probe_uids: List[int] = []
    for uid in probe_users:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < 8:
            continue
        ids = [x[0] for x in pairs][-(max_seq_len + 1) : -1]
        tss = [x[1] for x in pairs][-(max_seq_len + 1) : -1]
        if len(ids) < 4:
            continue
        probe_ids.append(ids)
        probe_ts.append(tss)
        probe_lens.append(len(ids))
        probe_uids.append(int(uid))

    N = max_seq_len
    B = len(probe_ids)
    past_ids = torch.zeros(B, N, dtype=torch.long)
    past_ts = torch.zeros(B, N, dtype=torch.long)
    past_lengths = torch.zeros(B, dtype=torch.long)
    for i, (ids, tss, L) in enumerate(zip(probe_ids, probe_ts, probe_lens)):
        past_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        past_ts[i, :L] = torch.tensor(tss, dtype=torch.long)
        past_lengths[i] = L

    meta = {
        "n_train_examples": len(train_examples),
        "n_probe": B,
        "probe_user_ids": probe_uids,
        "probe_lengths": probe_lens,
        "num_items": len(item2id),
        "hot_user_click_counts_top10": user_counts.head(10).tolist(),
    }
    print(json.dumps(meta, indent=2), flush=True)
    return train_examples, meta, past_ids, past_lengths, past_ts


def build_hstu(num_items: int, max_seq: int, dim: int, n_blocks: int, dropout: float) -> HSTU:
    emb = LocalEmbeddingModule(num_items=num_items, item_embedding_dim=dim)
    interaction_module, _ = get_similarity_function(
        module_type="DotProduct",
        query_embedding_dim=dim,
        item_embedding_dim=dim,
    )
    preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
        max_sequence_len=max_seq + 11,
        embedding_dim=dim,
        dropout_rate=dropout,
    )
    postproc = L2NormEmbeddingPostprocessor(embedding_dim=dim, eps=1e-6)
    # temporarily override gin-less construction via get_sequential_encoder defaults
    import gin

    gin.clear_config()
    gin.parse_config(
        [
            f"hstu_encoder.num_blocks = {n_blocks}",
            "hstu_encoder.num_heads = 1",
            f"hstu_encoder.dqk = {dim}",
            f"hstu_encoder.dv = {dim}",
            f"hstu_encoder.linear_dropout_rate = {dropout}",
        ]
    )
    model = get_sequential_encoder(
        module_type="HSTU",
        max_sequence_length=max_seq,
        max_output_length=11,
        embedding_module=emb,
        interaction_module=interaction_module,
        input_preproc_module=preproc,
        output_postproc_module=postproc,
        verbose=False,
    )
    assert isinstance(model, HSTU)
    return model


def pad_for_hstu(
    past_ids: torch.Tensor,
    past_ts: torch.Tensor,
    past_lengths: torch.Tensor,
    max_output_length: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match movielens_seq_features_from_row: append max_output_length slots."""
    if max_output_length <= 0:
        return past_ids, past_ts, past_lengths
    B = past_ids.size(0)
    device = past_ids.device
    z_ids = torch.zeros(
        (B, max_output_length), dtype=past_ids.dtype, device=device
    )
    z_ts = torch.zeros((B, max_output_length), dtype=past_ts.dtype, device=device)
    past_ids = torch.cat([past_ids, z_ids], dim=1)
    past_ts = torch.cat([past_ts, z_ts], dim=1)
    # fill next timestamp slots with last real ts (HSTU relative bias expects length)
    past_ts.scatter_(
        dim=1,
        index=past_lengths.view(-1, 1).clamp(max=past_ts.size(1) - 1),
        src=past_ts.gather(
            1, (past_lengths - 1).clamp(min=0).view(-1, 1)
        ),
    )
    return past_ids, past_ts, past_lengths


@torch.no_grad()
def encode_probe(
    model: HSTU,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_ts: torch.Tensor,
    max_output_length: int = 11,
) -> torch.Tensor:
    model.eval()
    past_ids, past_ts, past_lengths = pad_for_hstu(
        past_ids, past_ts, past_lengths, max_output_length
    )
    emb = model.get_item_embeddings(past_ids)
    u = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=emb,
        past_payloads={"timestamps": past_ts},
    )
    return normalize_t(u.float())


def collate_batch(
    examples: List[Dict[str, Any]],
    max_seq: int,
    device: torch.device,
    max_output_length: int = 11,
) -> Dict[str, torch.Tensor]:
    B = len(examples)
    past_ids = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    past_ts = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    targets = torch.zeros(B, dtype=torch.long, device=device)
    for i, ex in enumerate(examples):
        hist = ex["history"][-max_seq:]
        ts = ex["history_ts"][-max_seq:]
        L = len(hist)
        if L == 0:
            continue
        past_ids[i, :L] = torch.tensor(hist, dtype=torch.long, device=device)
        past_ts[i, :L] = torch.tensor(ts, dtype=torch.long, device=device)
        lengths[i] = L
        targets[i] = ex["target"]
    past_ids, past_ts, lengths = pad_for_hstu(
        past_ids, past_ts, lengths, max_output_length
    )
    return {
        "past_ids": past_ids,
        "past_ts": past_ts,
        "lengths": lengths,
        "targets": targets,
    }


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
        default="results/freshness_sidecar/kuairand_step_lowrank",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--max-users-train", type=int, default=200)
    p.add_argument("--n-probe", type=int, default=48)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-items", type=int, default=50000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--n-blocks", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-negatives", type=int, default=64)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--plot-every", type=int, default=50)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_examples, meta, probe_ids, probe_lengths, probe_ts = load_kuairand_click_sequences(
        args.log_paths,
        args.max_users_train,
        args.n_probe,
        args.max_seq_len,
        args.min_item_freq,
        args.max_items,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump({"args": vars(args), "meta": meta}, f, indent=2)

    if len(train_examples) < args.batch_size:
        raise RuntimeError(f"too few train examples: {len(train_examples)}")
    if probe_ids.shape[0] < 8:
        raise RuntimeError("too few probe users")

    num_items = meta["num_items"]
    model = build_hstu(
        num_items=num_items,
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    print(f"model={model.debug_str()} device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=0.05,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=num_items,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, num_items + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)

    probe_ids = probe_ids.to(device)
    probe_lengths = probe_lengths.to(device)
    probe_ts = probe_ts.to(device)

    jsonl_path = os.path.join(args.output_dir, "step_lowrank.jsonl")
    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    steps_log: List[Dict[str, Any]] = []

    print("=== start step-level low-rank monitor (hot users) ===", flush=True)
    for step in range(1, args.max_steps + 1):
        # sample batch
        idx = rng.choice(len(train_examples), size=args.batch_size, replace=False)
        batch = collate_batch(
            [train_examples[i] for i in idx], args.max_seq_len, device
        )
        # drop empty
        if (batch["lengths"] > 0).sum() < 2:
            continue

        # encode probe BEFORE update
        u_before = encode_probe(model, probe_ids, probe_lengths, probe_ts)

        model.train()
        past_ids = batch["past_ids"].clone()
        past_ts = batch["past_ts"].clone()
        lengths = batch["lengths"]
        B, N = past_ids.shape
        # put target into the next slot after history (within padded output region)
        scatter_index = lengths.clamp(max=N - 1)
        past_ids.scatter_(1, scatter_index.view(-1, 1), batch["targets"].view(-1, 1))
        # bump timestamp for the appended target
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
        opt.step()

        # encode probe AFTER update
        u_after = encode_probe(model, probe_ids, probe_lengths, probe_ts)
        delta = (u_after - u_before).float()
        # tangent to u_before (remove parallel component)
        parallel = (delta * u_before).sum(dim=-1, keepdim=True) * u_before
        tangent = delta - parallel
        D = tangent.detach().cpu().numpy()
        # center
        D = D - D.mean(axis=0, keepdims=True)
        # SVD
        try:
            singular = np.linalg.svd(D, full_matrices=False, compute_uv=False)
        except np.linalg.LinAlgError:
            singular = np.zeros(D.shape[1], dtype=np.float64)
        energy = rank_energy(singular)
        cos = float((u_before * u_after).sum(dim=-1).mean().item())
        mean_du = float(delta.norm(dim=-1).mean().item())
        mean_tan = float(torch.from_numpy(D).norm(dim=-1).float().mean().item())

        rec = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "mean_du": mean_du,
            "mean_tangent": mean_tan,
            "mean_cosine_before_after": cos,
            **energy,
            "elapsed_s": time.time() - t0,
        }
        steps_log.append(rec)
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        # live summary every step (small)
        summary = {
            "latest_step": step,
            "latest": rec,
            "running_mean_energy_top4": float(
                np.mean([x["energy_top4"] for x in steps_log[-50:]])
            ),
            "running_mean_rank90": float(
                np.mean([x["rank90"] for x in steps_log[-50:]])
            ),
            "probe_users": meta["probe_user_ids"],
        }
        with open(os.path.join(args.output_dir, "live_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        if step % 1 == 0 and (step <= 20 or step % 10 == 0):
            print(
                f"[step {step:5d}] loss={rec['loss']:.4f} "
                f"cos={cos:.6f} ||Δu||={mean_du:.5f} "
                f"E@1={energy['energy_top1']:.3f} E@4={energy['energy_top4']:.3f} "
                f"E@8={energy['energy_top8']:.3f} rank90={int(energy['rank90'])} "
                f"eff_rank={energy['effective_rank']:.2f}",
                flush=True,
            )

        if step % args.plot_every == 0 or step == args.max_steps:
            xs = [x["step"] for x in steps_log]
            fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0))
            axes[0, 0].plot(xs, [x["energy_top1"] for x in steps_log], label="top1")
            axes[0, 0].plot(xs, [x["energy_top4"] for x in steps_log], label="top4")
            axes[0, 0].plot(xs, [x["energy_top8"] for x in steps_log], label="top8")
            axes[0, 0].set_ylim(0, 1.05)
            axes[0, 0].set_title("Cumulative energy of Δu (hot users)")
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            axes[0, 1].plot(xs, [x["rank90"] for x in steps_log], label="rank@90%")
            axes[0, 1].plot(xs, [x["rank95"] for x in steps_log], label="rank@95%")
            axes[0, 1].plot(
                xs, [x["effective_rank"] for x in steps_log], label="effective_rank"
            )
            axes[0, 1].set_title("Rank metrics of per-step Δu")
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

            axes[1, 0].plot(xs, [x["mean_du"] for x in steps_log])
            axes[1, 0].set_title("Mean ||Δu|| per step")
            axes[1, 0].grid(True, alpha=0.3)

            axes[1, 1].plot(xs, [x["loss"] for x in steps_log])
            axes[1, 1].set_title("Train loss")
            axes[1, 1].grid(True, alpha=0.3)
            for ax in axes.ravel():
                ax.set_xlabel("step")
            fig.suptitle("KuaiRand-1K hot-user step-level low-rank monitor")
            fig.tight_layout()
            fig.savefig(os.path.join(args.output_dir, "live_curves.png"), dpi=140)
            plt.close(fig)

    with open(os.path.join(args.output_dir, "final_metrics.json"), "w") as f:
        json.dump(
            {
                "meta": meta,
                "mean_energy_top4": float(np.mean([x["energy_top4"] for x in steps_log])),
                "mean_rank90": float(np.mean([x["rank90"] for x in steps_log])),
                "last_50_mean_energy_top4": float(
                    np.mean([x["energy_top4"] for x in steps_log[-50:]])
                ),
                "last_50_mean_rank90": float(
                    np.mean([x["rank90"] for x in steps_log[-50:]])
                ),
            },
            f,
            indent=2,
        )
    print("done.", flush=True)


if __name__ == "__main__":
    main()
