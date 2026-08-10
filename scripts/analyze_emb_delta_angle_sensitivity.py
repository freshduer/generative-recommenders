#!/usr/bin/env python3
"""
Embedding-delta → user-angle sensitivity for sidecar design.

Protocol (ML-1M):
  - Freeze dense HSTU from anchor ckpt.
  - Real Δe from short emb-only training (E000 → Et), or load existing snaps.
  - Full reencode only (no true-KV append).

Sweeps:
  A) Magnitude: e(α) = e0 + α (et - e0) on all history positions.
  B) Recency buckets: apply real Δe only inside one bucket; others stay e0.
  C) Single-position probe: apply mean-scale real Δe at one recency offset.

Outputs under --output-dir:
  emb_snapshots/, sensitivity.json, plots/A|B|C_*.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_ppath = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_pspec = importlib.util.spec_from_file_location("fresh_pipe", _ppath)
assert _pspec and _pspec.loader
_p = importlib.util.module_from_spec(_pspec)
_pspec.loader.exec_module(_p)

load_hstu = _p.load_hstu
load_embedding_table = _p.load_embedding_table
save_embedding_table = _p.save_embedding_table
encode_with_embedding = _p.encode_with_embedding
freeze_non_embedding = _p.freeze_non_embedding
normalize_t = _p.normalize_t
set_seed = _p.set_seed

RECENCY_BUCKETS: Tuple[Tuple[int, int, str], ...] = (
    (0, 5, "r0_5"),
    (5, 20, "r5_20"),
    (20, 50, "r20_50"),
    (50, 1_000_000, "r50_inf"),
)

MAG_ALPHAS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
SINGLE_RECENCIES = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 160)


def _angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = (normalize_t(a) * normalize_t(b)).sum(-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(c))


def _top10_overlap(u: torch.Tensor, u_ora: torch.Tensor, catalog: torch.Tensor) -> float:
    cat = normalize_t(catalog.float())
    top_u = (normalize_t(u.float()) @ cat.T).topk(10, dim=-1).indices
    top_o = (normalize_t(u_ora.float()) @ cat.T).topk(10, dim=-1).indices
    inter = (top_u.unsqueeze(-1) == top_o.unsqueeze(-2)).any(dim=-1).float().mean(-1)
    return float(inter.mean().cpu())


def list_snaps(snap_dir: str) -> List[str]:
    if not os.path.isdir(snap_dir):
        return []
    names = sorted(
        f for f in os.listdir(snap_dir) if f.startswith("E") and f.endswith(".pt")
    )
    return [os.path.join(snap_dir, n) for n in names]


def ensure_emb_snapshots(args: argparse.Namespace, device: torch.device) -> Tuple[str, str]:
    snap_dir = os.path.join(args.output_dir, "emb_snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    snaps = list_snaps(snap_dir)
    if len(snaps) >= 2 and os.path.basename(snaps[0]) == "E000.pt":
        print(f"reusing {len(snaps)} snaps in {snap_dir}", flush=True)
        return snaps[0], snaps[-1]

    print("=== emb-only stage ===", flush=True)
    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    n_train = freeze_non_embedding(model)
    print(f"trainable_emb_params={n_train}", flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.emb_lr,
        betas=(0.9, 0.98),
        weight_decay=0.0,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.temperature,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=dataset.max_item_id,
        item_emb=model._embedding_module._item_emb,
        all_item_ids=dataset.all_item_ids,
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    train_loader = torch.utils.data.DataLoader(
        dataset.train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    save_embedding_table(
        model,
        os.path.join(snap_dir, "E000.pt"),
        {"epoch": 0, "source": "anchor", "checkpoint": args.anchor_checkpoint},
    )
    t0 = time.time()
    for epoch in range(1, args.emb_epochs + 1):
        model.eval()
        losses: List[float] = []
        for row in train_loader:
            seq_features, target_ids, _ = movielens_seq_features_from_row(
                row,
                device=device.index if device.type == "cuda" else device,
                max_output_length=11,
            )
            seq_features.past_ids.scatter_(
                dim=1,
                index=seq_features.past_lengths.view(-1, 1),
                src=target_ids.view(-1, 1),
            )
            opt.zero_grad(set_to_none=True)
            input_embeddings = model.get_item_embeddings(seq_features.past_ids)
            seq_embeddings = model(
                past_lengths=seq_features.past_lengths,
                past_ids=seq_features.past_ids,
                past_embeddings=input_embeddings,
                past_payloads=seq_features.past_payloads,
            )
            supervision_ids = seq_features.past_ids
            negatives._item_emb = model._embedding_module._item_emb
            ar_mask = supervision_ids[:, 1:] != 0
            loss, _ = ar_loss(
                lengths=seq_features.past_lengths,
                output_embeddings=seq_embeddings[:, :-1, :],
                supervision_ids=supervision_ids[:, 1:],
                supervision_embeddings=input_embeddings[:, 1:, :],
                supervision_weights=ar_mask.float(),
                negatives_sampler=negatives,
            )
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"  emb-only epoch {epoch}/{args.emb_epochs} "
            f"loss={np.mean(losses):.4f} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
        if epoch % args.save_every == 0 or epoch == args.emb_epochs:
            save_embedding_table(
                model,
                os.path.join(snap_dir, f"E{epoch:03d}.pt"),
                {"epoch": epoch, "source": "emb-only"},
            )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    snaps = list_snaps(snap_dir)
    return snaps[0], snaps[-1]


def _gather_eval_batches(
    loader,
    device: torch.device,
    max_batches: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]]:
    batches: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]] = []
    for i, row in enumerate(loader):
        if i >= max_batches:
            break
        seq_features, _, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        batches.append(
            (
                seq_features.past_ids,
                seq_features.past_lengths,
                seq_features.past_payloads,
            )
        )
    return batches


def _metrics_vs_oracle(
    u: torch.Tensor,
    u_ora: torch.Tensor,
    catalog: torch.Tensor,
) -> Dict[str, float]:
    ang = _angle_deg(u, u_ora)
    cos = (normalize_t(u) * normalize_t(u_ora)).sum(-1)
    return {
        "angle_deg_mean": float(ang.mean().cpu()),
        "angle_deg_p90": float(torch.quantile(ang.float(), 0.9).cpu()),
        "cosine_mean": float(cos.mean().cpu()),
        "top10_overlap": _top10_overlap(u, u_ora, catalog),
        "n": int(u.shape[0]),
    }


def _hybrid_history_emb(
    emb0: torch.Tensor,
    emb_t: torch.Tensor,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    alpha: float = 1.0,
    position_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build per-position embeddings for encode:
      default e0; where mask True (or all if mask None): e0 + α (et - e0).
    Returns [B, N, D].
    """
    device = past_ids.device
    e0 = emb0.to(device)[past_ids]
    et = emb_t.to(device)[past_ids]
    B, N, D = e0.shape
    positions = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    valid = positions < past_lengths.unsqueeze(1)
    if position_mask is None:
        use_new = valid
    else:
        use_new = valid & position_mask
    delta = (et - e0) * float(alpha)
    out = e0.clone()
    out = torch.where(use_new.unsqueeze(-1), e0 + delta, e0)
    out = out * valid.unsqueeze(-1).to(out.dtype)
    return out


@torch.no_grad()
def encode_hybrid(
    model,
    past_emb: torch.Tensor,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
) -> torch.Tensor:
    u = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_emb,
        past_payloads=past_payloads,
    )
    return normalize_t(u.float())


def recency_bucket_mask(
    past_lengths: torch.Tensor,
    seq_len: int,
    lo: int,
    hi: int,
) -> torch.Tensor:
    device = past_lengths.device
    B = past_lengths.shape[0]
    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, seq_len)
    valid = positions < past_lengths.unsqueeze(1)
    recency = past_lengths.unsqueeze(1) - 1 - positions
    return valid & (recency >= lo) & (recency < hi)


def single_recency_mask(
    past_lengths: torch.Tensor,
    seq_len: int,
    recency: int,
) -> torch.Tensor:
    device = past_lengths.device
    B = past_lengths.shape[0]
    positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, seq_len)
    valid = positions < past_lengths.unsqueeze(1)
    target = (past_lengths - 1 - recency).clamp_min(0)
    mask = valid & (positions == target.unsqueeze(1))
    # only keep users long enough for this recency
    long_enough = past_lengths > recency
    mask = mask & long_enough.unsqueeze(1)
    return mask


@torch.no_grad()
def run_magnitude_sweep(
    model,
    batches,
    emb0: torch.Tensor,
    emb_t: torch.Tensor,
    catalog: torch.Tensor,
    alphas: Sequence[float],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        us: List[torch.Tensor] = []
        uos: List[torch.Tensor] = []
        mean_delta_norms: List[float] = []
        for past_ids, past_lengths, past_payloads in batches:
            past_emb = _hybrid_history_emb(
                emb0, emb_t, past_ids, past_lengths, alpha=alpha, position_mask=None
            )
            u = encode_hybrid(model, past_emb, past_ids, past_lengths, past_payloads)
            u_ora = encode_with_embedding(
                model, emb_t, past_ids, past_lengths, past_payloads
            )
            us.append(u.cpu())
            uos.append(u_ora.cpu())
            delta = (emb_t.to(past_ids.device) - emb0.to(past_ids.device))[past_ids]
            B, N, _ = delta.shape
            pos = torch.arange(N, device=past_ids.device).unsqueeze(0)
            valid = pos < past_lengths.unsqueeze(1)
            dn = (delta.norm(dim=-1) * float(alpha) * valid.float()).sum() / valid.float().sum().clamp_min(1)
            mean_delta_norms.append(float(dn.cpu()))
        u_all = torch.cat(us)
        uo_all = torch.cat(uos)
        m = _metrics_vs_oracle(u_all, uo_all, catalog)
        m["alpha"] = float(alpha)
        m["mean_abs_delta_norm"] = float(np.mean(mean_delta_norms))
        rows.append(m)
        print(
            f"  mag α={alpha:.3f} angle={m['angle_deg_mean']:.4f} "
            f"cos={m['cosine_mean']:.6f} overlap={m['top10_overlap']:.4f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def run_bucket_sweep(
    model,
    batches,
    emb0: torch.Tensor,
    emb_t: torch.Tensor,
    catalog: torch.Tensor,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    configs: List[Tuple[str, Optional[Tuple[int, int]]]] = [
        ("all", None),
        ("none", (-1, -1)),  # no delta
    ]
    for lo, hi, name in RECENCY_BUCKETS:
        configs.append((name, (lo, hi)))

    for name, span in configs:
        us: List[torch.Tensor] = []
        uos: List[torch.Tensor] = []
        dirty_fracs: List[float] = []
        for past_ids, past_lengths, past_payloads in batches:
            B, N = past_ids.shape
            if span is None:
                mask = None
                alpha = 1.0
            elif span == (-1, -1):
                mask = torch.zeros(B, N, dtype=torch.bool, device=past_ids.device)
                alpha = 1.0
            else:
                lo, hi = span
                mask = recency_bucket_mask(past_lengths, N, lo, hi)
                alpha = 1.0
            past_emb = _hybrid_history_emb(
                emb0, emb_t, past_ids, past_lengths, alpha=alpha, position_mask=mask
            )
            u = encode_hybrid(model, past_emb, past_ids, past_lengths, past_payloads)
            u_ora = encode_with_embedding(
                model, emb_t, past_ids, past_lengths, past_payloads
            )
            us.append(u.cpu())
            uos.append(u_ora.cpu())
            if mask is None:
                pos = torch.arange(N, device=past_ids.device).unsqueeze(0)
                valid = pos < past_lengths.unsqueeze(1)
                dirty_fracs.append(float(valid.float().mean().cpu()))
            else:
                pos = torch.arange(N, device=past_ids.device).unsqueeze(0)
                valid = pos < past_lengths.unsqueeze(1)
                dirty_fracs.append(
                    float((mask & valid).float().sum().cpu() / valid.float().sum().clamp_min(1).cpu())
                )
        u_all = torch.cat(us)
        uo_all = torch.cat(uos)
        m = _metrics_vs_oracle(u_all, uo_all, catalog)
        m["bucket"] = name
        m["mean_dirty_frac"] = float(np.mean(dirty_fracs))
        rows.append(m)
        print(
            f"  bucket {name}: angle={m['angle_deg_mean']:.4f} "
            f"dirty_frac={m['mean_dirty_frac']:.4f} overlap={m['top10_overlap']:.4f}",
            flush=True,
        )
    return rows


@torch.no_grad()
def run_single_pos_sweep(
    model,
    batches,
    emb0: torch.Tensor,
    emb_t: torch.Tensor,
    catalog: torch.Tensor,
    recencies: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in recencies:
        us: List[torch.Tensor] = []
        uos: List[torch.Tensor] = []
        n_ok = 0
        for past_ids, past_lengths, past_payloads in batches:
            B, N = past_ids.shape
            mask = single_recency_mask(past_lengths, N, r)
            keep = past_lengths > r
            if int(keep.sum()) == 0:
                continue
            # filter batch to users long enough
            idx = keep.nonzero(as_tuple=False).view(-1)
            past_ids_k = past_ids.index_select(0, idx)
            past_lengths_k = past_lengths.index_select(0, idx)
            mask_k = mask.index_select(0, idx)
            payloads_k = {
                k: (v.index_select(0, idx) if torch.is_tensor(v) and v.shape[0] == B else v)
                for k, v in past_payloads.items()
            }
            past_emb = _hybrid_history_emb(
                emb0, emb_t, past_ids_k, past_lengths_k, alpha=1.0, position_mask=mask_k
            )
            u = encode_hybrid(model, past_emb, past_ids_k, past_lengths_k, payloads_k)
            u_ora = encode_with_embedding(
                model, emb_t, past_ids_k, past_lengths_k, payloads_k
            )
            us.append(u.cpu())
            uos.append(u_ora.cpu())
            n_ok += int(idx.numel())
        if not us:
            print(f"  single r={r}: skipped (no users)", flush=True)
            continue
        u_all = torch.cat(us)
        uo_all = torch.cat(uos)
        m = _metrics_vs_oracle(u_all, uo_all, catalog)
        m["recency"] = int(r)
        m["n"] = n_ok
        rows.append(m)
        print(
            f"  single r={r}: angle={m['angle_deg_mean']:.4f} "
            f"n={n_ok} overlap={m['top10_overlap']:.4f}",
            flush=True,
        )
    return rows


def plot_results(
    plot_dir: str,
    mag: List[Dict[str, Any]],
    buckets: List[Dict[str, Any]],
    singles: List[Dict[str, Any]],
) -> None:
    os.makedirs(plot_dir, exist_ok=True)

    # A: magnitude
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [r["alpha"] for r in mag]
    ys = [r["angle_deg_mean"] for r in mag]
    ax.plot(xs, ys, "o-", lw=2, color="C0", label="angle to oracle")
    if 1.0 in xs:
        i = xs.index(1.0)
        ax.axvline(1.0, color="C3", ls="--", alpha=0.7, label="α=1 real drift")
        ax.scatter([1.0], [ys[i]], s=80, zorder=5, color="C3")
    ax.set_xlabel("α (scale on real Δe)")
    ax.set_ylabel("mean angle to oracle (deg)")
    ax.set_title("A: embedding magnitude → user angle")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "A_magnitude_vs_angle.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        [r["mean_abs_delta_norm"] for r in mag],
        [r["angle_deg_mean"] for r in mag],
        "s-",
        lw=2,
    )
    ax.set_xlabel("mean ||α Δe|| on history positions")
    ax.set_ylabel("mean angle to oracle (deg)")
    ax.set_title("A': ||Δe|| → user angle")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "A_delta_norm_vs_angle.png"), dpi=150)
    plt.close(fig)

    # B: buckets
    show = [r for r in buckets if r["bucket"] not in ("none",)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [r["bucket"] for r in show]
    angles = [r["angle_deg_mean"] for r in show]
    colors = ["C0" if lab == "all" else "C1" for lab in labels]
    ax.bar(range(len(labels)), angles, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("mean angle to oracle (deg)")
    ax.set_title("B: Δe only in recency bucket → angle")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "B_bucket_vs_angle.png"), dpi=150)
    plt.close(fig)

    # recovery from stale: (stale - bucket) / (stale - all)
    stale_ang = next(r["angle_deg_mean"] for r in buckets if r["bucket"] == "none")
    all_ang = next(r["angle_deg_mean"] for r in buckets if r["bucket"] == "all")
    gap = max(stale_ang - all_ang, 1e-9)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bucket_only = [r for r in buckets if r["bucket"] not in ("all", "none")]
    labs = [r["bucket"] for r in bucket_only]
    recovery = [(stale_ang - r["angle_deg_mean"]) / gap for r in bucket_only]
    ax.bar(range(len(labs)), recovery, color="C2")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=20)
    ax.set_ylabel("angle recovery vs stale→oracle")
    ax.set_title("B': bucket-only Δe closes what fraction of stale angle")
    ax.set_ylim(0, max(1.05, max(recovery) * 1.1 if recovery else 1.05))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "B_bucket_fraction.png"), dpi=150)
    plt.close(fig)

    # efficiency: recovery / dirty_frac
    fig, ax = plt.subplots(figsize=(8, 4.5))
    eff = [
        ((stale_ang - r["angle_deg_mean"]) / gap)
        / max(float(r.get("mean_dirty_frac", 0.0)), 1e-9)
        for r in bucket_only
    ]
    ax.bar(range(len(labs)), eff, color="C3")
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, rotation=20)
    ax.set_ylabel("recovery / dirty_frac")
    ax.set_title("B'': per-token efficiency of bucket Δe")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "B_bucket_efficiency.png"), dpi=150)
    plt.close(fig)

    # C: single position
    if singles:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(
            [r["recency"] for r in singles],
            [r["angle_deg_mean"] for r in singles],
            "o-",
            lw=2,
            label="angle after updating 1 pos",
        )
        ax.axhline(stale_ang, color="C1", ls="--", alpha=0.8, label="stale (no update)")
        ax.set_xlabel("recency (tokens from sequence end)")
        ax.set_ylabel("mean angle to oracle (deg)")
        ax.set_title("C: single-position real Δe → angle")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "C_single_pos_vs_angle.png"), dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        recov = [(stale_ang - r["angle_deg_mean"]) / gap for r in singles]
        ax.plot([r["recency"] for r in singles], recov, "s-", lw=2, color="C2")
        ax.set_xlabel("recency (tokens from sequence end)")
        ax.set_ylabel("angle recovery vs stale→oracle")
        ax.set_title("C': single-position recovery (higher = more important)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "C_single_pos_recovery.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gin", default="configs/ml-1m/hstu-b5-sampled-softmax-n128.gin")
    p.add_argument(
        "--anchor-checkpoint",
        default=(
            "ckpts/ml-1m-l200/"
            "HSTU-b5-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_"
            "local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-07-21_ep100"
        ),
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/emb_angle_sensitivity",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260810)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--emb-epochs", type=int, default=6)
    p.add_argument("--save-every", type=int, default=2)
    p.add_argument("--emb-lr", type=float, default=3e-4)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-batches", type=int, default=40)
    p.add_argument(
        "--snap-et",
        default="",
        help="optional path to Et; default = last snap under output_dir/emb_snapshots",
    )
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    path0, path_t = ensure_emb_snapshots(args, device)
    if args.snap_et:
        path_t = args.snap_et
    print(f"using E0={path0} Et={path_t}", flush=True)
    emb0 = load_embedding_table(path0)
    emb_t = load_embedding_table(path_t)
    table_delta = (emb_t - emb0).norm(dim=-1)
    print(
        f"table Δe: mean={float(table_delta.mean()):.6f} "
        f"p95={float(torch.quantile(table_delta, 0.95)):.6f} "
        f"changed={(table_delta > 1e-6).sum().item()}",
        flush=True,
    )

    print("=== load frozen dense for eval ===", flush=True)
    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    eval_loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    batches = _gather_eval_batches(eval_loader, device, args.max_batches)
    n_users = sum(int(b[0].shape[0]) for b in batches)
    print(f"eval users≈{n_users} batches={len(batches)}", flush=True)

    catalog = emb_t[1:].cpu()  # skip padding id 0

    print("=== A magnitude sweep ===", flush=True)
    mag = run_magnitude_sweep(model, batches, emb0, emb_t, catalog, MAG_ALPHAS)

    print("=== B bucket sweep ===", flush=True)
    buckets = run_bucket_sweep(model, batches, emb0, emb_t, catalog)

    print("=== C single-position sweep ===", flush=True)
    singles = run_single_pos_sweep(
        model, batches, emb0, emb_t, catalog, SINGLE_RECENCIES
    )

    plot_dir = os.path.join(args.output_dir, "plots")
    plot_results(plot_dir, mag, buckets, singles)

    # design helpers: recovery = (stale - hybrid) / (stale - all)
    all_ang = next(r["angle_deg_mean"] for r in buckets if r["bucket"] == "all")
    none_ang = next(r["angle_deg_mean"] for r in buckets if r["bucket"] == "none")
    gap = max(none_ang - all_ang, 1e-9)
    bucket_recovery = {
        r["bucket"]: float((none_ang - r["angle_deg_mean"]) / gap)
        for r in buckets
        if r["bucket"] not in ("all", "none")
    }
    bucket_efficiency = {
        r["bucket"]: float(
            ((none_ang - r["angle_deg_mean"]) / gap)
            / max(float(r.get("mean_dirty_frac", 0.0)), 1e-9)
        )
        for r in buckets
        if r["bucket"] not in ("all", "none")
    }
    single_recovery = [
        {
            "recency": int(r["recency"]),
            "angle_deg_mean": float(r["angle_deg_mean"]),
            "recovery": float((none_ang - r["angle_deg_mean"]) / gap),
            "n": int(r["n"]),
        }
        for r in singles
    ]
    best_single = (
        max(single_recovery, key=lambda r: r["recovery"]) if single_recovery else None
    )
    # linearity: R^2 of angle ~ alpha on [0,1]
    sub = [r for r in mag if 0.0 <= r["alpha"] <= 1.0]
    a = np.array([r["alpha"] for r in sub], dtype=np.float64)
    y = np.array([r["angle_deg_mean"] for r in sub], dtype=np.float64)
    if len(a) >= 2 and np.std(a) > 0:
        coef = np.polyfit(a, y, 1)
        yhat = coef[0] * a + coef[1]
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    else:
        coef = [0.0, 0.0]
        r2 = float("nan")

    peak_single = max(singles, key=lambda r: r["angle_deg_mean"]) if singles else None
    near_single = min(
        (r for r in singles if r["recency"] <= 4),
        key=lambda r: r["recency"],
        default=None,
    )

    out = {
        "protocol": {
            "dataset": "ml-1m",
            "encode": "full_reencode_hybrid_history_emb",
            "dense_checkpoint": args.anchor_checkpoint,
            "e0": path0,
            "et": path_t,
            "max_batches": args.max_batches,
            "batch_size": args.batch_size,
            "n_users": n_users,
            "emb_epochs": args.emb_epochs,
        },
        "table_delta": {
            "mean": float(table_delta.mean()),
            "p95": float(torch.quantile(table_delta, 0.95)),
            "changed_rows": int((table_delta > 1e-6).sum()),
        },
        "magnitude": mag,
        "buckets": buckets,
        "single_position": singles,
        "summary": {
            "stale_angle_deg": none_ang,
            "full_drift_angle_deg": all_ang,
            "bucket_angle_recovery_from_stale": bucket_recovery,
            "bucket_recovery_per_dirty_frac": bucket_efficiency,
            "single_position_recovery": single_recovery,
            "magnitude_linear_fit_alpha_0_to_1": {
                "slope_deg_per_alpha": float(coef[0]),
                "intercept_deg": float(coef[1]),
                "r2": float(r2),
            },
            "best_single_position_by_recovery": best_single,
            "worst_single_position_by_angle": peak_single,
            "most_recent_single": near_single,
        },
    }
    out_path = os.path.join(args.output_dir, "sensitivity.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["summary"], indent=2), flush=True)
    print("DONE", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
