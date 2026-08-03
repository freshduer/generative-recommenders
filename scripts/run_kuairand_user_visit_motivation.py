#!/usr/bin/env python3
"""
KuaiRand motivation on SPECIFIC recurring users (visit-level).

Wrong previous setup: aggregate E0 vs EΔ on static examples.
This setup:
  - pick hot users who appear many times
  - split each user into successive visits (interaction chunks)
  - between visits: continue emb-only training (item emb drifts)
  - at each visit, for THE SAME user history prefix H_v:
        u_stale  = encode(H_v, emb_{v-1})
        u_oracle = encode(H_v, emb_v)
        u_mlp    = MLP(u_stale, Δe features)
  - log per-user trajectories + mean curves vs visit / vs steps_between_visits

One script, one story.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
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

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_lr_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_step_lowrank_monitor.py")
_spec = importlib.util.spec_from_file_location("kuai_lr", _lr_path)
assert _spec and _spec.loader
_lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lr)

_v1_path = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_spec1 = importlib.util.spec_from_file_location("fresh_v1", _v1_path)
assert _spec1 and _spec1.loader
_v1 = importlib.util.module_from_spec(_spec1)
_spec1.loader.exec_module(_v1)

build_hstu = _lr.build_hstu
pad_for_hstu = _lr.pad_for_hstu
collate_batch = _lr.collate_batch
set_seed = _lr.set_seed
normalize_t = _lr.normalize_t
MLPSidecar = _v1.MLPSidecar
BottleneckMLPSidecar = _v1.BottleneckMLPSidecar
HybridSidecar = _v1.HybridSidecar
apply_correction = _v1.apply_correction
history_delta_features_full = _v1.history_delta_features
history_delta_features_compact = _v1.history_delta_features_compact
# classic / hybrid both use full f(Δe)
history_delta_features = history_delta_features_full


def freeze_non_embedding(model) -> int:
    n = 0
    for name, p in model.named_parameters():
        if "item_emb" in name:
            p.requires_grad = True
            n += p.numel()
        else:
            p.requires_grad = False
    return n


@torch.no_grad()
def encode_with_emb(
    model,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_ts: torch.Tensor,
    emb_table: torch.Tensor,
    max_output_length: int = 11,
) -> torch.Tensor:
    model.eval()
    past_ids, past_ts, past_lengths = pad_for_hstu(
        past_ids, past_ts, past_lengths, max_output_length
    )
    past_emb = emb_table.to(past_ids.device)[past_ids]
    u = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_emb,
        past_payloads={"timestamps": past_ts},
    )
    return normalize_t(u.float())


def load_hot_user_sequences(
    log_paths: Sequence[str],
    n_probe: int,
    n_train_users: int,
    max_seq_len: int,
    visit_len: int,
    min_visits: int,
    min_item_freq: int,
    max_items: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    frames = []
    for p in log_paths:
        print(f"loading {p}", flush=True)
        df = pd.read_csv(p, usecols=["user_id", "video_id", "time_ms", "is_click"])
        df = df[df["is_click"] == 1][["user_id", "video_id", "time_ms"]]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["user_id", "time_ms"])
    counts = df.groupby("user_id").size().sort_values(ascending=False)
    # need enough interactions for multiple visits
    min_clicks = visit_len * min_visits + 5
    eligible = counts[counts >= min_clicks].index.tolist()
    hot = eligible[: max(n_probe + n_train_users, n_probe)]
    probe_uids = hot[:n_probe]
    train_pool = hot[: n_probe + n_train_users]
    df = df[df.user_id.isin(train_pool)].copy()
    print(
        f"eligible_long_users={len(eligible)} probe={probe_uids[:10]}... "
        f"n_probe={len(probe_uids)} train_pool={len(train_pool)}",
        flush=True,
    )

    from collections import Counter

    freq = Counter(df.video_id.tolist())
    keep = [i for i, c in freq.most_common(max_items) if c >= min_item_freq]
    item2id = {vid: i + 1 for i, vid in enumerate(keep)}

    # raw sequences
    seqs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for uid, vid, ts in df[["user_id", "video_id", "time_ms"]].itertuples(index=False):
        if vid not in item2id:
            continue
        seqs[int(uid)].append((item2id[vid], int(ts)))

    # visits: successive non-overlapping chunks of visit_len (user comes back)
    visits_by_user: Dict[int, List[Dict[str, Any]]] = {}
    for uid in train_pool:
        pairs = seqs.get(int(uid), [])
        if len(pairs) < visit_len * min_visits:
            continue
        vs = []
        # cumulative prefixes at end of each visit chunk
        for v in range(min_visits):
            end = (v + 1) * visit_len
            chunk = pairs[:end][-max_seq_len:]
            ids = [x[0] for x in chunk]
            tss = [x[1] for x in chunk]
            vs.append(
                {
                    "user_id": int(uid),
                    "visit": v,
                    "history": ids,
                    "history_ts": tss,
                    "target": ids[-1],
                    "n_clicks_seen": end,
                }
            )
        visits_by_user[int(uid)] = vs

    probe_uids = [u for u in probe_uids if u in visits_by_user][:n_probe]
    # training examples = next-item from non-probe users + earlier parts
    train_examples: List[Dict[str, Any]] = []
    for uid, vs in visits_by_user.items():
        pairs = seqs[uid]
        ids = [x[0] for x in pairs]
        tss = [x[1] for x in pairs]
        stride = max(1, len(ids) // 40)
        for t in range(4, min(len(ids), max_seq_len + 200), stride):
            hist = ids[:t][-max_seq_len:]
            ts_hist = tss[:t][-max_seq_len:]
            train_examples.append(
                {
                    "user_id": uid,
                    "history": hist[:-1],
                    "history_ts": ts_hist[:-1],
                    "target": hist[-1],
                }
            )

    tracked = [u for u in train_pool if u in visits_by_user]
    meta = {
        "n_probe": len(probe_uids),
        "probe_user_ids": probe_uids,
        "tracked_user_ids": tracked,
        "n_tracked": len(tracked),
        "probe_click_counts": {str(u): int(counts[u]) for u in probe_uids},
        "num_items": len(item2id),
        "visit_len": visit_len,
        "min_visits": min_visits,
        "n_train_examples": len(train_examples),
    }
    print(json.dumps({k: v for k, v in meta.items() if k != "tracked_user_ids"}, indent=2), flush=True)
    return meta, train_examples, {u: visits_by_user[u] for u in tracked}


def batch_from_visits(
    visits: List[Dict[str, Any]], max_seq: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(visits)
    past_ids = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    past_ts = torch.zeros(B, max_seq, dtype=torch.long, device=device)
    lengths = torch.zeros(B, dtype=torch.long, device=device)
    for i, ex in enumerate(visits):
        hist = ex["history"][-max_seq:]
        ts = ex["history_ts"][-max_seq:]
        L = len(hist)
        past_ids[i, :L] = torch.tensor(hist, dtype=torch.long, device=device)
        past_ts[i, :L] = torch.tensor(ts, dtype=torch.long, device=device)
        lengths[i] = L
    return past_ids, lengths, past_ts


class _FeatNormSidecar(torch.nn.Module):
    """Wrap sidecar so inference can pass raw f(Δe); norm is baked in."""

    def __init__(self, core: torch.nn.Module, mu: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.core = core
        self.register_buffer("feat_mu", mu.view(1, -1))
        self.register_buffer("feat_std", std.view(1, -1))

    def forward(self, u_old: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        feat = (feat - self.feat_mu) / self.feat_std
        return self.core(u_old, feat)


class _PCAResidualSidecar(torch.nn.Module):
    """
    Predict coefficients on a PCA basis of train tangent residuals.
    Reduces effective output dim from d to rank (critical for d=128 + few samples).
    """

    def __init__(
        self,
        u_dim: int,
        feat_dim: int,
        basis: torch.Tensor,
        hidden: int = 512,
        feat_bottleneck: int = 64,
    ):
        super().__init__()
        rank = basis.shape[0]
        self.register_buffer("basis", basis)  # [R, D]
        self.feat_proj = torch.nn.Sequential(
            torch.nn.Linear(feat_dim, feat_bottleneck),
            torch.nn.ReLU(),
            torch.nn.LayerNorm(feat_bottleneck),
        )
        self.net = torch.nn.Sequential(
            torch.nn.Linear(u_dim + feat_bottleneck, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, rank),
        )
        with torch.no_grad():
            self.net[-1].weight.normal_(0.0, 1e-2)
            self.net[-1].bias.zero_()

    def forward(self, u_old: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        coeff = self.net(torch.cat([u_old, self.feat_proj(feat)], dim=-1))  # [B,R]
        return coeff @ self.basis  # [B,D]


def _tangent_residual(u_old: torch.Tensor, u_new: torch.Tensor) -> torch.Tensor:
    """Ambient tangent component of (u_new - u_old) at u_old (both ~unit)."""
    return u_new - (u_new * u_old).sum(dim=-1, keepdim=True) * u_old


def train_mlp(
    u_old,
    u_new,
    feat,
    device,
    epochs,
    hidden,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    val_frac: float = 0.2,
) -> MLPSidecar:
    """Classic sidecar (worked on d=32 strong): full f(Δe), zero-init last layer."""
    dim = u_old.shape[1]
    n = u_old.shape[0]
    n_val = max(8, int(n * val_frac))
    perm = torch.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if tr_idx.numel() < 16:
        tr_idx, val_idx = perm, perm[: max(4, n // 5)]

    model = MLPSidecar(dim + feat.shape[1], dim, hidden=hidden).to(device)
    with torch.no_grad():
        last = model.net[-1]
        last.weight.zero_()
        last.bias.zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        idx = tr_idx[torch.randperm(tr_idx.numel())]
        for s in range(0, idx.numel(), 128):
            b = idx[s : s + 128]
            uo, un, f = u_old[b].to(device), u_new[b].to(device), feat[b].to(device)
            uh = apply_correction(uo, model(uo, f))
            cos_hat = (uh * un).sum(-1)
            cos_stale = (uo * un).sum(-1)
            loss = (1.0 - cos_hat).mean() + 0.5 * torch.relu(cos_stale - cos_hat).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            uo = u_old[val_idx].to(device)
            un = u_new[val_idx].to(device)
            f = feat[val_idx].to(device)
            uh = apply_correction(uo, model(uo, f))
            val = float((uh * un).sum(-1).mean())
            stale_val = float((uo * un).sum(-1).mean())
        if val > best and val >= stale_val - 1e-4:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep == 0 or bad == 0 or ep == epochs - 1:
            print(
                f"  [mlp-classic] ep{ep+1}/{epochs} val={val:.4f} stale={stale_val:.4f} best={best:.4f}",
                flush=True,
            )
        if bad >= 3:
            break
    if best_state is None:
        with torch.no_grad():
            model.net[-1].weight.zero_()
            model.net[-1].bias.zero_()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("  [mlp-classic] fallback to zero residual", flush=True)
    model.load_state_dict(best_state)
    print(
        f"  [mlp-classic] done n={n} in_dim={dim + feat.shape[1]} best_val={best:.4f}",
        flush=True,
    )
    return model


def _tangent(u_old: torch.Tensor, u_new: torch.Tensor) -> torch.Tensor:
    return u_new - (u_new * u_old).sum(dim=-1, keepdim=True) * u_old


def train_hybrid(
    u_old,
    u_new,
    feat,
    delta,
    lengths,
    device,
    epochs,
    hidden,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.15,
    patience: int = 8,
    attn_hidden: int = 64,
) -> HybridSidecar:
    """
    Hybrid attention+MLP for deeper/higher-d HSTU.
    Difficulty-weighted loss: hard (low stale cosine) samples weigh more.
    """
    dim = u_old.shape[1]
    n = u_old.shape[0]
    n_val = max(16, int(n * val_frac))
    perm = torch.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if tr_idx.numel() < 32:
        tr_idx, val_idx = perm, perm[: max(8, n // 5)]

    with torch.no_grad():
        mu = feat[tr_idx].mean(0, keepdim=True)
        std = feat[tr_idx].std(0, keepdim=True).clamp_min(1e-3)
        # emphasize hard transitions in the sampler
        cos_all = (u_old * u_new).sum(-1).clamp(-1, 1)
        hard_w = (1.0 - cos_all).clamp_min(0.05)
        hard_w = hard_w / hard_w.mean()

    model = HybridSidecar(
        dim=dim,
        feat_dim=feat.shape[1],
        hidden=hidden,
        attn_hidden=attn_hidden,
        feat_bottleneck=min(64, feat.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad = -1.0, None, 0

    def _batch_forward(idx_t):
        uo = u_old[idx_t].to(device)
        un = u_new[idx_t].to(device)
        f = ((feat[idx_t] - mu) / std).to(device)
        dlt = delta[idx_t].to(device)
        lens = lengths[idx_t].to(device)
        uh = apply_correction(uo, model(uo, f, dlt, lens))
        return uo, un, uh

    for ep in range(epochs):
        model.train()
        # multinomial over train indices with hard weights
        w = hard_w[tr_idx]
        pick = torch.multinomial(w, num_samples=tr_idx.numel(), replacement=True)
        idx = tr_idx[pick]
        tr_loss, n_steps = 0.0, 0
        for s in range(0, idx.numel(), 64):
            b = idx[s : s + 64]
            uo, un, uh = _batch_forward(b)
            cos_hat = (uh * un).sum(-1)
            cos_stale = (uo * un).sum(-1)
            w_b = (1.0 - cos_stale.detach()).clamp_min(0.05)
            w_b = w_b / w_b.mean()
            t_loss = ((_tangent(uo, uh) - _tangent(uo, un)) ** 2).sum(-1)
            loss = (
                (w_b * (1.0 - cos_hat)).mean()
                + 0.5 * (w_b * t_loss).mean()
                + 0.15 * torch.relu(cos_stale - cos_hat).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += float(loss.detach())
            n_steps += 1
        model.eval()
        with torch.no_grad():
            uo, un, uh = _batch_forward(val_idx)
            val = float((uh * un).sum(-1).mean())
            stale_val = float((uo * un).sum(-1).mean())
        if val > best and val >= stale_val - 3e-3:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep == 0 or bad == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(
                f"  [hybrid] ep{ep+1}/{epochs} loss={tr_loss/max(n_steps,1):.4f} "
                f"val={val:.4f} stale={stale_val:.4f} best={best:.4f}",
                flush=True,
            )
        if bad >= patience:
            break
    if best_state is None:
        print("  [hybrid] fallback identity", flush=True)
        # zero mix last layer → near-zero residual
        with torch.no_grad():
            model.mix[-1].weight.zero_()
            model.mix[-1].bias.zero_()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # bake feat norm (keep on same device as model)
    model.register_buffer("_feat_mu", mu.view(1, -1).to(device))
    model.register_buffer("_feat_std", std.view(1, -1).to(device))
    model.to(device)
    print(f"  [hybrid] done n={n} best_val={best:.4f}", flush=True)
    return model


@torch.no_grad()
def predict_hybrid(model, u_old, feat, delta, lengths, device):
    model.eval()
    f = feat.to(device)
    if hasattr(model, "_feat_mu"):
        f = (f - model._feat_mu) / model._feat_std
    return apply_correction(
        u_old.to(device),
        model(u_old.to(device), f, delta.to(device), lengths.to(device)),
    )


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
        default="results/freshness_sidecar/kuairand_user_visit_strong",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--n-probe", type=int, default=40, help="held-out test users")
    p.add_argument(
        "--n-train-users",
        type=int,
        default=200,
        help="extra hot users beyond probe (MLP train pool uses tracked - probe)",
    )
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--visit-len", type=int, default=40, help="clicks per visit chunk")
    p.add_argument("--min-visits", type=int, default=6)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-items", type=int, default=40000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--n-blocks", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--emb-lr", type=float, default=3e-3, help="stronger emb drift")
    p.add_argument(
        "--steps-between-visits",
        type=str,
        default="200,400",
        help="larger gaps for bigger user-emb drift",
    )
    p.add_argument("--sidecar-epochs", type=int, default=20)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument(
        "--sidecar-type",
        choices=["mlp", "hybrid"],
        default="mlp",
        help="mlp=classic f(Δe); hybrid=Attention(Δe)+MLP for deeper/higher-d",
    )
    p.add_argument("--attn-hidden", type=int, default=64)
    args = p.parse_args()
    schedules = [int(x) for x in args.steps_between_visits.split(",") if x.strip()]

    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    meta, train_examples, visits_by_user = load_hot_user_sequences(
        args.log_paths,
        args.n_probe,
        args.n_train_users,
        args.max_seq_len,
        args.visit_len,
        args.min_visits,
        args.min_item_freq,
        args.max_items,
    )
    tracked_uids = meta["tracked_user_ids"]
    # held-out test = first n_probe that exist in tracked; MLP train = the rest
    test_uids = [u for u in meta["probe_user_ids"] if u in visits_by_user]
    train_uids = [u for u in tracked_uids if u not in set(test_uids)]
    print(
        f"MLP train users={len(train_uids)} test users={len(test_uids)} "
        f"(~{len(train_uids)*(args.min_visits-1)} transition samples if all visits)",
        flush=True,
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(
            {
                "args": vars(args),
                "meta": meta,
                "schedules": schedules,
                "n_mlp_train_users": len(train_uids),
                "n_test_users": len(test_uids),
            },
            f,
            indent=2,
        )

    all_schedule_results: Dict[str, Any] = {}

    for gap in schedules:
        print(f"\n######## schedule: {gap} emb-steps between visits ########", flush=True)
        set_seed(args.seed + gap)
        model = build_hstu(
            num_items=meta["num_items"],
            max_seq=args.max_seq_len,
            dim=args.dim,
            n_blocks=args.n_blocks,
            dropout=0.1,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ar_loss = SampledSoftmaxLoss(
            num_to_sample=64, softmax_temperature=0.05, model=model
        ).to(device)
        negatives = LocalNegativesSampler(
            num_items=meta["num_items"],
            item_emb=model._embedding_module._item_emb,
            all_item_ids=list(range(1, meta["num_items"] + 1)),
            l2_norm=True,
            l2_norm_eps=1e-6,
        ).to(device)
        rng = np.random.default_rng(args.seed + gap)

        def run_train(n_steps: int, phase: str, emb_only: bool) -> None:
            nonlocal opt
            if emb_only:
                freeze_non_embedding(model)
                opt = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=args.emb_lr,
                )
            for step in range(1, n_steps + 1):
                idx = rng.choice(len(train_examples), size=args.batch_size, replace=False)
                batch = collate_batch(
                    [train_examples[i] for i in idx], args.max_seq_len, device
                )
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
                model.eval()  # dropout off
                opt.zero_grad(set_to_none=True)
                input_emb = model.get_item_embeddings(past_ids)
                seq_emb = model(
                    past_lengths=lengths_sup,
                    past_ids=past_ids,
                    past_embeddings=input_emb,
                    past_payloads={"timestamps": past_ts},
                )
                negatives._item_emb = model._embedding_module._item_emb
                ar_mask = past_ids[:, 1:] != 0
                loss, _ = ar_loss(
                    lengths=lengths_sup,
                    output_embeddings=seq_emb[:, :-1, :],
                    supervision_ids=past_ids[:, 1:],
                    supervision_embeddings=input_emb[:, 1:, :],
                    supervision_weights=ar_mask.float(),
                    negatives_sampler=negatives,
                    timestamps=past_ts,
                )
                loss.backward()
                opt.step()
                if step == 1 or step == n_steps or step % 100 == 0:
                    print(
                        f"  [{phase}] step {step}/{n_steps} loss={float(loss.detach()):.4f}",
                        flush=True,
                    )

        print("warmup...", flush=True)
        run_train(args.warmup_steps, "warmup", emb_only=False)
        freeze_non_embedding(model)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=args.emb_lr
        )

        emb_prev = model._embedding_module._item_emb.weight.detach().cpu().clone()
        plot_users = test_uids[:12]
        per_user_rows: Dict[str, List[Dict[str, Any]]] = {
            str(u): [] for u in test_uids
        }
        visit_summaries: List[Dict[str, Any]] = []

        # accumulate sidecar train transitions across visits (more samples)
        pool_uo: List[torch.Tensor] = []
        pool_un: List[torch.Tensor] = []
        pool_f: List[torch.Tensor] = []
        pool_dlt: List[torch.Tensor] = []
        pool_len: List[torch.Tensor] = []

        for v in range(1, args.min_visits):
            print(
                f"--- visit {v}: train {gap} emb-steps @lr={args.emb_lr}, "
                f"sidecar={args.sidecar_type}, "
                f"measure train={len(train_uids)} test={len(test_uids)} users ---",
                flush=True,
            )
            run_train(gap, f"emb_between_v{v}", emb_only=True)
            emb_now = model._embedding_module._item_emb.weight.detach().cpu().clone()
            mean_item_delta = float((emb_now - emb_prev).norm(dim=-1).mean())

            # encode ALL tracked users at this visit
            all_uids = train_uids + test_uids
            visits_now = [visits_by_user[u][v] for u in all_uids]
            ids, lens, ts = batch_from_visits(visits_now, args.max_seq_len, device)
            # encode in chunks to limit memory
            u_stale_list, u_oracle_list, feat_list = [], [], []
            delta_list, len_list = [], []
            bs = 64
            for s in range(0, len(all_uids), bs):
                sl = slice(s, s + bs)
                us = encode_with_emb(
                    model, ids[sl], lens[sl], ts[sl], emb_prev
                )
                uo = encode_with_emb(
                    model, ids[sl], lens[sl], ts[sl], emb_now
                )
                dlt = emb_now.to(device)[ids[sl]] - emb_prev.to(device)[ids[sl]]
                pos = torch.arange(dlt.size(1), device=device).unsqueeze(0)
                valid = (pos < lens[sl].unsqueeze(1)).unsqueeze(-1).float()
                dlt = dlt * valid
                ft = history_delta_features(dlt, lens[sl])
                u_stale_list.append(us.cpu())
                u_oracle_list.append(uo.cpu())
                feat_list.append(ft.cpu())
                delta_list.append(dlt.cpu())
                len_list.append(lens[sl].cpu())
            u_stale = torch.cat(u_stale_list)
            u_oracle = torch.cat(u_oracle_list)
            feat = torch.cat(feat_list)
            delta_all = torch.cat(delta_list)
            lengths_all = torch.cat(len_list)

            n_tr = len(train_uids)
            tr_uo, tr_un, tr_f = u_stale[:n_tr], u_oracle[:n_tr], feat[:n_tr]
            tr_dlt, tr_len = delta_all[:n_tr], lengths_all[:n_tr]
            te_uo, te_un, te_f = u_stale[n_tr:], u_oracle[n_tr:], feat[n_tr:]
            te_dlt, te_len = delta_all[n_tr:], lengths_all[n_tr:]

            pool_uo.append(tr_uo)
            pool_un.append(tr_un)
            pool_f.append(tr_f)
            pool_dlt.append(tr_dlt)
            pool_len.append(tr_len)
            # accumulate transitions across visits
            cat_uo = torch.cat(pool_uo)
            cat_un = torch.cat(pool_un)
            cat_f = torch.cat(pool_f)
            if args.sidecar_type == "hybrid":
                sidecar = train_hybrid(
                    cat_uo,
                    cat_un,
                    cat_f,
                    torch.cat(pool_dlt),
                    torch.cat(pool_len),
                    device,
                    args.sidecar_epochs,
                    args.mlp_hidden,
                    attn_hidden=args.attn_hidden,
                )
            else:
                sidecar = train_mlp(
                    cat_uo,
                    cat_un,
                    cat_f,
                    device,
                    args.sidecar_epochs,
                    args.mlp_hidden,
                )
            n_mlp_samples = int(cat_uo.shape[0])

            with torch.no_grad():
                t0 = time.time()
                if args.sidecar_type == "hybrid":
                    u_mlp = predict_hybrid(
                        sidecar, te_uo, te_f, te_dlt, te_len, device
                    ).cpu()
                else:
                    u_mlp = apply_correction(
                        te_uo.to(device),
                        sidecar(te_uo.to(device), te_f.to(device)),
                    ).cpu()
                mlp_ms = 1000.0 * (time.time() - t0) / max(te_uo.shape[0], 1)
                t0 = time.time()
                _ = encode_with_emb(
                    model,
                    ids[n_tr:],
                    lens[n_tr:],
                    ts[n_tr:],
                    emb_now,
                )
                full_ms = 1000.0 * (time.time() - t0) / max(te_uo.shape[0], 1)

            cos_stale_te = float((normalize_t(te_uo) * normalize_t(te_un)).sum(-1).mean())
            cos_mlp_te = float((normalize_t(u_mlp) * normalize_t(te_un)).sum(-1).mean())
            cos_stale_all_test = cos_stale_te
            recovery = (
                (1 - cos_stale_te) - (1 - cos_mlp_te)
            ) / max(1 - cos_stale_te, 1e-8)
            du_te = float((te_un - te_uo).norm(dim=-1).mean())

            for i, u in enumerate(test_uids):
                c = float((te_uo[i] * te_un[i]).sum())
                per_user_rows[str(u)].append(
                    {
                        "visit": v,
                        "user_id": u,
                        "n_clicks_seen": visits_now[n_tr + i]["n_clicks_seen"],
                        "cosine_stale_vs_oracle": c,
                        "cosine_mlp_vs_oracle": float((u_mlp[i] * te_un[i]).sum()),
                        "du_norm": float((te_un[i] - te_uo[i]).norm()),
                        "mean_item_delta": mean_item_delta,
                        "steps_between_visits": gap,
                    }
                )

            summ = {
                "visit": v,
                "steps_between_visits": gap,
                "mean_item_delta": mean_item_delta,
                "mean_cosine_stale_test": cos_stale_all_test,
                "mean_du_test": du_te,
                "test_cosine_stale": cos_stale_te,
                "test_cosine_mlp": cos_mlp_te,
                "test_cosine_error_recovery": float(recovery),
                "mlp_ms_per_user": mlp_ms,
                "full_encode_ms_per_user": full_ms,
                "n_test_users": len(test_uids),
                "n_mlp_train_samples_accum": n_mlp_samples,
            }
            visit_summaries.append(summ)
            print(json.dumps(summ, indent=2), flush=True)
            emb_prev = emb_now

            out = {
                "schedule_gap": gap,
                "test_user_ids": test_uids,
                "n_mlp_train_users": len(train_uids),
                "visit_summaries": visit_summaries,
                "per_user": per_user_rows,
            }
            with open(
                os.path.join(args.output_dir, f"live_gap{gap}.json"), "w"
            ) as f:
                json.dump(out, f, indent=2)

        all_schedule_results[str(gap)] = {
            "visit_summaries": visit_summaries,
            "per_user": per_user_rows,
        }

        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for u in plot_users:
            rows = per_user_rows[str(u)]
            ax.plot(
                [r["visit"] for r in rows],
                [r["cosine_stale_vs_oracle"] for r in rows],
                "-o",
                ms=3,
                alpha=0.75,
                label=str(u),
            )
        ax.set_xlabel("visit index (same user returns)")
        ax.set_ylabel("cosine(u_stale, u_oracle) on this visit history")
        ax.set_title(
            f"Per-user emb drift (gap={gap}, emb_lr={args.emb_lr})"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=4, fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, f"01_per_user_cosine_gap{gap}.png"), dpi=150
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        xs = [r["visit"] for r in visit_summaries]
        ax.plot(xs, [r["test_cosine_stale"] for r in visit_summaries], "o-", label="stale")
        ax.plot(xs, [r["test_cosine_mlp"] for r in visit_summaries], "s-", label="MLP")
        ax.set_xlabel("visit")
        ax.set_ylabel("mean cosine vs oracle (held-out users)")
        ax.set_title(
            f"MLP (accum samples) gap={gap}, train_users={len(train_uids)}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, f"02_mlp_vs_stale_gap{gap}.png"), dpi=150
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for gap, blob in all_schedule_results.items():
        xs = [r["visit"] for r in blob["visit_summaries"]]
        ys = [r["mean_cosine_stale_test"] for r in blob["visit_summaries"]]
        ax.plot(xs, ys, "-o", label=f"gap={gap} steps")
    ax.set_xlabel("visit (user returns)")
    ax.set_ylabel("mean cosine(stale, oracle) on test users")
    ax.set_title("Larger gap → larger user-emb drift")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_schedules_compare.png"), dpi=150)
    plt.close(fig)

    # recovery compare
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for gap, blob in all_schedule_results.items():
        xs = [r["visit"] for r in blob["visit_summaries"]]
        ys = [r["test_cosine_error_recovery"] for r in blob["visit_summaries"]]
        ax.plot(xs, ys, "-o", label=f"gap={gap}")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("visit")
    ax.set_ylabel("cosine error recovery (MLP vs stale)")
    ax.set_title("MLP recovery (positive = better than stale)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "04_mlp_recovery.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(args.output_dir, "all_results.json"), "w") as f:
        json.dump(all_schedule_results, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
