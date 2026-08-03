#!/usr/bin/env python3
"""
Paper-story experiments: hierarchical freshness for HSTU.

1) Hard hot-update: refresh only head items (or amplify), measure stale gap.
2) Exact dirty-suffix replay via hybrid embeddings (causal equivalence):
      emb[t] = old if t < leftmost_dirty else new
   Cost model: relative attention FLOPs vs full encode.
3) Three-tier policy: skip / sidecar / suffix-replay vs always-full.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import gin
import fbgemm_gpu  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.modeling.sequential.embedding_modules import (
    LocalEmbeddingModule,
)
from generative_recommenders.research.modeling.sequential.encoder_utils import (
    get_sequential_encoder,
)
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (
    LearnablePositionalEmbeddingInputFeaturesPreprocessor,
)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (
    L2NormEmbeddingPostprocessor,
)
from generative_recommenders.research.modeling.similarity_utils import (
    get_similarity_function,
)

_v1_path = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_spec = importlib.util.spec_from_file_location("fresh_v1", _v1_path)
assert _spec and _spec.loader
_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v1)

MLPSidecar = _v1.MLPSidecar
apply_correction = _v1.apply_correction
checkpoint_state = _v1.checkpoint_state
encode_with_embedding = _v1.encode_with_embedding
history_delta_features = _v1.history_delta_features
load_embedding_table = _v1.load_embedding_table
normalize_t = _v1.normalize_t


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hstu(gin_config: str, checkpoint: str, device: torch.device):
    gin.clear_config()
    gin.parse_config_file(gin_config)
    dataset_name = gin.query_parameter("train_fn.dataset_name") or "ml-1m"
    max_seq = gin.query_parameter("train_fn.max_sequence_length") or 200
    item_dim = gin.query_parameter("train_fn.item_embedding_dim") or 50
    dropout = gin.query_parameter("train_fn.dropout_rate") or 0.2
    gr_output_length = 10
    dataset = get_reco_dataset(
        dataset_name=dataset_name,
        max_sequence_length=max_seq,
        chronological=True,
    )
    emb = LocalEmbeddingModule(
        num_items=dataset.max_item_id, item_embedding_dim=item_dim
    )
    interaction_module, _ = get_similarity_function(
        module_type=gin.query_parameter("train_fn.interaction_module_type")
        or "DotProduct",
        query_embedding_dim=item_dim,
        item_embedding_dim=item_dim,
    )
    preproc = LearnablePositionalEmbeddingInputFeaturesPreprocessor(
        max_sequence_len=max_seq + gr_output_length + 1,
        embedding_dim=item_dim,
        dropout_rate=dropout,
    )
    postproc = L2NormEmbeddingPostprocessor(embedding_dim=item_dim, eps=1e-6)
    model = get_sequential_encoder(
        module_type="HSTU",
        max_sequence_length=max_seq,
        max_output_length=gr_output_length + 1,
        embedding_module=emb,
        interaction_module=interaction_module,
        input_preproc_module=preproc,
        output_postproc_module=postproc,
        verbose=False,
    )
    assert isinstance(model, HSTU)
    model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, dataset


def count_item_freq(train_dataset, max_users: int = 8000) -> Counter:
    freq: Counter = Counter()
    n = 0
    for row in train_dataset:
        # Single-example row: tensors may be 0-d / 1-d without batch dim.
        try:
            if isinstance(row, dict):
                lengths = row["history_lengths"]
                ids = row["historical_ids"]
                if torch.is_tensor(lengths):
                    L = int(lengths.view(-1)[0].item())
                else:
                    L = int(lengths)
                if torch.is_tensor(ids):
                    id_list = ids.view(-1)[:L].tolist()
                else:
                    id_list = list(ids)[:L]
            else:
                continue
        except Exception:
            continue
        for i in id_list:
            if int(i) > 0:
                freq[int(i)] += 1
        n += 1
        if n >= max_users:
            break
    print(f"freq users={n} unique_items={len(freq)}", flush=True)
    return freq


def build_hard_embedding(
    emb_old: torch.Tensor,
    emb_new: torch.Tensor,
    hot_item_ids: Sequence[int],
    mode: str = "swap",
    amplify: float = 1.0,
) -> torch.Tensor:
    out = emb_old.clone()
    if len(hot_item_ids) == 0:
        raise RuntimeError("hot_item_ids is empty — frequency counting failed")
    hot = torch.as_tensor(list(hot_item_ids), dtype=torch.long)
    if mode == "swap":
        out[hot] = emb_new[hot]
    elif mode == "amplify":
        delta = emb_new[hot] - emb_old[hot]
        out[hot] = emb_old[hot] + amplify * delta
    elif mode == "noise":
        # Large synthetic refresh for paper hard case
        g = torch.Generator().manual_seed(0)
        noise = torch.randn(hot.shape[0], emb_old.shape[1], generator=g)
        noise = F.normalize(noise, dim=-1)
        scale = emb_old[hot].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        out[hot] = F.normalize(emb_old[hot] + amplify * noise * scale.mean(), dim=-1) * scale
    else:
        raise ValueError(mode)
    changed = (out - emb_old).norm(dim=-1) > 1e-8
    print(
        f"hard emb mode={mode}: hot={len(hot_item_ids)} "
        f"changed_rows={int(changed.sum())} "
        f"mean_delta_hot={float((out[hot]-emb_old[hot]).norm(dim=-1).mean())}",
        flush=True,
    )
    return out


def causal_attn_flops(length: int) -> float:
    # sum_{i=1}^L i = L(L+1)/2
    return 0.5 * length * (length + 1)


def suffix_replay_flops(length: int, leftmost_dirty: int) -> float:
    """Queries from dirty..L-1 each attend to 1..pos+1 keys."""
    if leftmost_dirty >= length:
        return 0.0
    # sum_{i=leftmost_dirty}^{L-1} (i+1)
    total = 0.0
    for i in range(leftmost_dirty, length):
        total += i + 1
    return float(total)


def sampled_overlap_and_metrics(
    users: torch.Tensor,
    oracle_users: torch.Tensor,
    target_ids: torch.Tensor,
    item_emb: torch.Tensor,
    num_neg: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = target_ids.shape[0]
    num_items = item_emb.shape[0]
    negatives = rng.integers(1, num_items, size=(n, num_neg))
    tid = target_ids.numpy()
    dup = negatives == tid[:, None]
    negatives[dup] = (negatives[dup] % (num_items - 1)) + 1
    cand_ids = np.concatenate([tid[:, None], negatives], axis=1)
    cand = normalize_t(item_emb[torch.as_tensor(cand_ids)])
    users = normalize_t(users)
    oracle_users = normalize_t(oracle_users)
    scores = torch.einsum("nd,nkd->nk", users, cand)
    oracle = torch.einsum("nd,nkd->nk", oracle_users, cand)
    rank = 1 + (scores[:, 1:] >= scores[:, :1]).sum(dim=1)
    hr10 = (rank <= 10).float().mean().item()
    ndcg = torch.where(
        rank <= 10, 1.0 / torch.log2(rank.float() + 1), torch.zeros_like(rank.float())
    ).mean().item()
    top10 = torch.topk(scores, k=10, dim=1).indices
    otop10 = torch.topk(oracle, k=10, dim=1).indices
    overlap = [
        len(set(top10[i].tolist()) & set(otop10[i].tolist())) / 10.0 for i in range(n)
    ]
    return {
        "hr_at_10_sampled": float(hr10),
        "ndcg_at_10_sampled": float(ndcg),
        "oracle_top10_overlap": float(np.mean(overlap)),
        "user_cosine_vs_oracle": float((users * oracle_users).sum(dim=-1).mean().item()),
        "score_rmse_vs_oracle": float(
            torch.sqrt(torch.mean((scores - oracle) ** 2)).item()
        ),
    }


@torch.no_grad()
def encode_hybrid_suffix(
    model: HSTU,
    emb_old: torch.Tensor,
    emb_new: torch.Tensor,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_payloads: Dict[str, torch.Tensor],
    leftmost_dirty: torch.Tensor,
) -> torch.Tensor:
    """
    Exact dirty-suffix replay (causal): positions < dirty use old emb, else new.
    leftmost_dirty: [B] int, can be == length meaning no dirty (all old).
    """
    B, N = past_ids.shape
    device = past_ids.device
    positions = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    use_new = positions >= leftmost_dirty.unsqueeze(1)
    emb_old = emb_old.to(device)
    emb_new = emb_new.to(device)
    past_emb = torch.where(
        use_new.unsqueeze(-1),
        emb_new[past_ids],
        emb_old[past_ids],
    )
    u = model.encode(
        past_lengths=past_lengths,
        past_ids=past_ids,
        past_embeddings=past_emb,
        past_payloads=past_payloads,
    )
    return normalize_t(u.float())


def train_sidecar(
    train_u_old,
    train_u_new,
    train_feat,
    val_u_old,
    val_u_new,
    val_feat,
    device,
    epochs: int,
    lr: float,
    hidden: int,
):
    dim = train_u_old.shape[1]
    in_dim = dim + train_feat.shape[1]
    model = MLPSidecar(in_dim, dim, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(train_u_old.shape[0])
        losses = []
        for s in range(0, train_u_old.shape[0], 256):
            b = idx[s : s + 256]
            u_old = train_u_old[b].to(device)
            u_new = train_u_new[b].to(device)
            feat = train_feat[b].to(device)
            u_hat = apply_correction(u_old, model(u_old, feat))
            loss = 1.0 - (u_hat * u_new).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            u_hat = apply_correction(
                val_u_old.to(device), model(val_u_old.to(device), val_feat.to(device))
            )
            val = float((u_hat * val_u_new.to(device)).sum(-1).mean().item())
        print(f"  [sidecar] ep {ep+1}/{epochs} loss={np.mean(losses):.4f} val_cos={val:.6f}", flush=True)
        if val > best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main():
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
        "--emb-old",
        default="results/freshness_sidecar/b5_embonly_strong/emb_snapshots/E000.pt",
    )
    p.add_argument(
        "--emb-new",
        default="results/freshness_sidecar/b5_embonly_strong/emb_snapshots/E024.pt",
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/paper_hier_freshness",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260724)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=20)
    p.add_argument("--num-hot-items", type=int, default=100)
    p.add_argument("--amplify", type=float, default=3.0)
    p.add_argument("--dirty-norm-thresh", type=float, default=1e-4)
    p.add_argument("--sidecar-epochs", type=int, default=10)
    p.add_argument("--num-negatives-eval", type=int, default=200)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    emb_old = load_embedding_table(args.emb_old).float()
    emb_new_full = load_embedding_table(args.emb_new).float()

    print("counting item frequency...", flush=True)
    freq = count_item_freq(dataset.train_dataset, 8000)
    hot_ids = [i for i, _ in freq.most_common(args.num_hot_items)]
    print(f"hot items: {len(hot_ids)} top5={hot_ids[:5]}", flush=True)

    # Four settings: dense refresh + sparse hot refresh + synthetic hard noise
    settings = {
        "all_swap_E0_E24": emb_new_full.clone(),
        "hot100_swap": build_hard_embedding(emb_old, emb_new_full, hot_ids, "swap"),
        f"hot100_amp{args.amplify:g}": build_hard_embedding(
            emb_old, emb_new_full, hot_ids, "amplify", args.amplify
        ),
        "hot100_noise3": build_hard_embedding(
            emb_old, emb_new_full, hot_ids, "noise", 3.0
        ),
    }

    eval_loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    results: Dict[str, Any] = {"settings": {}, "hot_item_ids_top20": hot_ids[:20]}

    # Collect eval users once with old encode; then for each setting compute variants
    # Also build sidecar training from mild setting (all_swap) mid difficulty

    def collect_for_setting(name: str, emb_new: torch.Tensor) -> Dict[str, Any]:
        print(f"\n=== setting: {name} ===", flush=True)
        emb_new = emb_new.to(device)
        emb_old_d = emb_old.to(device)
        delta_table = (emb_new - emb_old_d).norm(dim=-1)  # [V]

        u_olds, u_oracles, u_suffixes = [], [], []
        feats, drifts, targets = [], [], []
        left_dirties, lengths_all = [], []
        flops_full, flops_suffix = [], []
        dirty_fracs = []

        n_batches = 0
        for row in eval_loader:
            if n_batches >= args.max_batches:
                break
            seq_features, target_ids, _ = movielens_seq_features_from_row(
                row,
                device=device.index if device.type == "cuda" else device,
                max_output_length=11,
            )
            past_ids = seq_features.past_ids
            lengths = seq_features.past_lengths
            B, N = past_ids.shape
            # dirty mask per position
            pos_delta = delta_table[past_ids]  # [B,N]
            positions = torch.arange(N, device=device).unsqueeze(0)
            valid = positions < lengths.unsqueeze(1)
            dirty = valid & (pos_delta >= args.dirty_norm_thresh)
            # leftmost dirty; if none, set to length (suffix empty)
            dirty_pos = torch.where(dirty, positions, torch.full_like(positions, N))
            leftmost = dirty_pos.min(dim=1).values  # [B]
            no_dirty = ~dirty.any(dim=1)
            leftmost = torch.where(no_dirty, lengths, leftmost)

            u_old = encode_with_embedding(
                model, emb_old_d, past_ids, lengths, seq_features.past_payloads
            )
            u_oracle = encode_with_embedding(
                model, emb_new, past_ids, lengths, seq_features.past_payloads
            )
            u_suf = encode_hybrid_suffix(
                model,
                emb_old_d,
                emb_new,
                past_ids,
                lengths,
                seq_features.past_payloads,
                leftmost,
            )
            delta_hist = emb_new[past_ids] - emb_old_d[past_ids]
            feat = history_delta_features(delta_hist, lengths)
            drift = (delta_hist.norm(dim=-1) * valid.float()).sum(1) / lengths.clamp_min(1).float()

            for b in range(B):
                L = int(lengths[b].item())
                d = int(leftmost[b].item())
                flops_full.append(causal_attn_flops(L))
                flops_suffix.append(suffix_replay_flops(L, min(d, L)))
                dirty_fracs.append(float(dirty[b, :L].float().mean().item()) if L > 0 else 0.0)

            u_olds.append(u_old.cpu())
            u_oracles.append(u_oracle.cpu())
            u_suffixes.append(u_suf.cpu())
            feats.append(feat.cpu())
            drifts.append(drift.cpu())
            targets.append(target_ids.view(-1).cpu())
            left_dirties.append(leftmost.cpu())
            lengths_all.append(lengths.cpu())
            n_batches += 1

        u_old = torch.cat(u_olds)
        u_oracle = torch.cat(u_oracles)
        u_suffix = torch.cat(u_suffixes)
        feat = torch.cat(feats)
        drift = torch.cat(drifts)
        target_ids = torch.cat(targets)
        leftmost = torch.cat(left_dirties)
        lengths = torch.cat(lengths_all)
        n = u_old.shape[0]

        # Verify suffix ≈ oracle (should be near-exact)
        suf_cos = float((u_suffix * u_oracle).sum(-1).mean().item())
        print(f"suffix vs oracle cosine (expect ~1): {suf_cos:.6f}", flush=True)

        # Train sidecar on first 60% users of this setting (transductive-ish for hard case demo)
        # Better: train on first half batches worth - use index split
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)
        sidecar = train_sidecar(
            u_old[:n_train],
            u_oracle[:n_train],
            feat[:n_train],
            u_old[n_train : n_train + n_val],
            u_oracle[n_train : n_train + n_val],
            feat[n_train : n_train + n_val],
            device,
            args.sidecar_epochs,
            1e-3,
            256,
        )
        with torch.no_grad():
            u_side = apply_correction(
                u_old.to(device), sidecar(u_old.to(device), feat.to(device))
            ).cpu()

        # Test on held-out last 20%
        te = slice(n_train + n_val, n)
        item_new = emb_new.detach().cpu()
        methods = {
            "stale": u_old[te],
            "sidecar": u_side[te],
            "suffix_replay": u_suffix[te],
            "full_oracle": u_oracle[te],
        }
        ranking = {
            k: sampled_overlap_and_metrics(
                v, u_oracle[te], target_ids[te], item_new, args.num_negatives_eval, args.seed
            )
            for k, v in methods.items()
        }

        rel_cost = float(np.mean(flops_suffix) / max(np.mean(flops_full), 1e-9))
        cost_stats = {
            "mean_full_attn_flops": float(np.mean(flops_full)),
            "mean_suffix_attn_flops": float(np.mean(flops_suffix)),
            "mean_relative_suffix_cost": rel_cost,
            "mean_dirty_frac": float(np.mean(dirty_fracs)),
            "mean_leftmost_dirty_ratio": float(
                (leftmost.float() / lengths.clamp_min(1).float()).mean().item()
            ),
            "suffix_vs_oracle_cosine": suf_cos,
        }
        print("ranking:", {k: round(v["oracle_top10_overlap"], 4) for k, v in ranking.items()}, flush=True)
        print("cost:", cost_stats, flush=True)

        # Three-tier sweep on test users
        # score for gate: drift
        dte = drift[te]
        # also severity: suffix relative cost (longer dirty suffix -> prefer suffix replay? or full)
        # Policy:
        #   drift < t1 -> stale
        #   t1 <= drift < t2 -> sidecar
        #   drift >= t2 -> suffix replay
        tiers = []
        qs = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
        # sweep t1,t2 as percentiles of drift
        for i, q1 in enumerate(qs):
            for q2 in qs[i:]:
                t1 = float(dte.quantile(q1)) if q1 > 0 else -1.0
                t2 = float(dte.quantile(q2)) if q2 < 1 else float(dte.max()) + 1
                if q2 == q1:
                    # only one boundary: below skip, above suffix
                    t2 = t1
                u = u_old[te].clone()
                # sidecar band
                m_side = (dte >= t1) & (dte < t2)
                m_suf = dte >= t2
                u[m_side] = u_side[te][m_side]
                u[m_suf] = u_suffix[te][m_suf]
                frac_skip = float((~(m_side | m_suf)).float().mean())
                frac_side = float(m_side.float().mean())
                frac_suf = float(m_suf.float().mean())
                # cost: skip=0, side≈0, suffix=relative per-user
                # use per-user suffix relative cost
                L = lengths[te].float()
                left = leftmost[te].float()
                # approximate per-user rel cost
                rel = []
                for b in range(L.shape[0]):
                    Ll = int(L[b].item())
                    dd = int(min(left[b].item(), Ll))
                    rel.append(suffix_replay_flops(Ll, dd) / max(causal_attn_flops(Ll), 1e-9))
                rel = torch.tensor(rel)
                exp_rel = float((rel * m_suf.float()).mean())  # only suffix tier pays
                # tiny sidecar cost ignored in FLOPs units; mark apply_side
                m = sampled_overlap_and_metrics(
                    u, u_oracle[te], target_ids[te], item_new, args.num_negatives_eval, args.seed
                )
                tiers.append(
                    {
                        "q1": q1,
                        "q2": q2,
                        "frac_skip": frac_skip,
                        "frac_sidecar": frac_side,
                        "frac_suffix": frac_suf,
                        "expected_relative_attn_flops": exp_rel,
                        **m,
                    }
                )

        # Window approximations: only refresh last W positions (approximate L2)
        windows = [0, 5, 10, 20, 40, 80, 200]
        window_rows = []
        # recompute on test set only (need past_ids) - re-iterate loader is heavy;
        # approximate using already-collected leftmost logic: force dirty start = max(0, L-W)
        # Re-collect window encodes for test users by re-walking loader — simpler: during first loop we didn't store ids.
        # Second pass only for windows on max_batches.
        return {
            "ranking": ranking,
            "cost_stats": cost_stats,
            "tier_sweep": tiers,
            "n_users": n,
            "n_test": int(n - n_train - n_val),
            "_cache": {
                "u_old": u_old,
                "u_oracle": u_oracle,
                "u_side": u_side,
                "u_suffix": u_suffix,
                "drift": drift,
                "target_ids": target_ids,
                "leftmost": leftmost,
                "lengths": lengths,
                "emb_new": item_new,
                "n_train": n_train,
                "n_val": n_val,
            },
        }

    # Window study on the hardest setting after main loop
    all_setting_out = {}
    caches = {}
    for name, emb in settings.items():
        out = collect_for_setting(name, emb)
        caches[name] = out.pop("_cache")
        all_setting_out[name] = out

    # Window replay study on hardest sparse setting
    sparse_names = [n for n in all_setting_out if n.startswith("hot")]
    hard_name = min(
        sparse_names,
        key=lambda n: all_setting_out[n]["ranking"]["stale"]["oracle_top10_overlap"],
    ) if sparse_names else f"hot100_amp{args.amplify:g}"
    print(f"\n=== window replay study on {hard_name} ===", flush=True)
    emb_new = settings[hard_name].to(device)
    emb_old_d = emb_old.to(device)
    windows = [0, 5, 10, 20, 40, 80, 200]
    window_metrics = []
    # gather users
    u_by_w = {w: [] for w in windows}
    u_oracle_list, target_list, length_list = [], [], []
    n_batches = 0
    for row in eval_loader:
        if n_batches >= args.max_batches:
            break
        seq_features, target_ids, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        past_ids = seq_features.past_ids
        lengths = seq_features.past_lengths
        u_oracle = encode_with_embedding(
            model, emb_new, past_ids, lengths, seq_features.past_payloads
        )
        for w in windows:
            # leftmost = max(0, L-W)  → refresh only last W tokens
            left = torch.clamp(lengths - w, min=0)
            if w == 0:
                u = encode_with_embedding(
                    model, emb_old_d, past_ids, lengths, seq_features.past_payloads
                )
            elif w >= 200:
                u = u_oracle
            else:
                u = encode_hybrid_suffix(
                    model,
                    emb_old_d,
                    emb_new,
                    past_ids,
                    lengths,
                    seq_features.past_payloads,
                    left,
                )
            u_by_w[w].append(u.cpu())
        u_oracle_list.append(u_oracle.cpu())
        target_list.append(target_ids.view(-1).cpu())
        length_list.append(lengths.cpu())
        n_batches += 1

    u_oracle = torch.cat(u_oracle_list)
    targets = torch.cat(target_list)
    lengths = torch.cat(length_list)
    item_new = emb_new.detach().cpu()
    for w in windows:
        u = torch.cat(u_by_w[w])
        m = sampled_overlap_and_metrics(
            u, u_oracle, targets, item_new, args.num_negatives_eval, args.seed
        )
        # mean relative cost if replaying last W
        rels = []
        for b in range(lengths.shape[0]):
            L = int(lengths[b].item())
            d = max(0, L - w) if w < 200 else 0
            if w == 0:
                rels.append(0.0)
            else:
                rels.append(suffix_replay_flops(L, d) / max(causal_attn_flops(L), 1e-9))
        row = {
            "window": w,
            "mean_relative_attn_flops": float(np.mean(rels)),
            **m,
        }
        window_metrics.append(row)
        print(
            f"  W={w}: overlap={m['oracle_top10_overlap']:.4f} "
            f"cos={m['user_cosine_vs_oracle']:.6f} rel_flops={row['mean_relative_attn_flops']:.3f}",
            flush=True,
        )

    results["settings"] = all_setting_out
    results["window_replay"] = {"setting": hard_name, "curves": window_metrics}

    # Pick best three-tier by overlap under cost budget for hard setting
    hard = all_setting_out[hard_name]
    # also mild for comparison
    results["summary"] = {
        "hard_setting": hard_name,
        "hard_stale_overlap": hard["ranking"]["stale"]["oracle_top10_overlap"],
        "hard_sidecar_overlap": hard["ranking"]["sidecar"]["oracle_top10_overlap"],
        "hard_suffix_overlap": hard["ranking"]["suffix_replay"]["oracle_top10_overlap"],
        "hard_oracle_overlap": hard["ranking"]["full_oracle"]["oracle_top10_overlap"],
        "hard_mean_relative_suffix_cost": hard["cost_stats"]["mean_relative_suffix_cost"],
        "note": (
            "Exact dirty-suffix replay equals full oracle under causal HSTU "
            "(hybrid emb forward). Gains come from skipping clean prefixes in FLOPs "
            "and routing easy users to skip/sidecar."
        ),
    }

    out_json = os.path.join(args.output_dir, "hier_freshness_metrics.json")
    # strip huge caches already removed
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_json}", flush=True)

    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Fig1: stale gap across settings
    names = list(all_setting_out.keys())
    stale_ov = [all_setting_out[n]["ranking"]["stale"]["oracle_top10_overlap"] for n in names]
    side_ov = [all_setting_out[n]["ranking"]["sidecar"]["oracle_top10_overlap"] for n in names]
    suf_ov = [all_setting_out[n]["ranking"]["suffix_replay"]["oracle_top10_overlap"] for n in names]
    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w, stale_ov, w, label="stale")
    ax.bar(x, side_ov, w, label="sidecar")
    ax.bar(x + w, suf_ov, w, label="suffix_replay(=oracle)")
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Top-10 overlap vs full encode")
    ax.set_title("Harder hot-updates create larger stale gaps")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "01_hard_update_gap.png"), dpi=150)
    plt.close(fig)

    # Fig2: window Pareto
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        [r["mean_relative_attn_flops"] for r in window_metrics],
        [r["oracle_top10_overlap"] for r in window_metrics],
        "o-",
    )
    for r in window_metrics:
        ax.text(
            r["mean_relative_attn_flops"],
            r["oracle_top10_overlap"],
            f" W={r['window']}",
            fontsize=8,
        )
    ax.set_xlabel("Relative attention FLOPs vs full encode")
    ax.set_ylabel("Top-10 overlap vs oracle")
    ax.set_title(f"Window replay Pareto ({hard_name})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "02_window_replay_pareto.png"), dpi=150)
    plt.close(fig)

    # Fig3: three-tier Pareto for hard setting
    tiers = hard["tier_sweep"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(
        [t["expected_relative_attn_flops"] for t in tiers],
        [t["oracle_top10_overlap"] for t in tiers],
        s=28,
        alpha=0.7,
        label="three-tier configs",
    )
    # baselines
    ax.scatter([0.0], [hard["ranking"]["stale"]["oracle_top10_overlap"]], s=80, marker="s", label="always stale")
    ax.scatter([0.0], [hard["ranking"]["sidecar"]["oracle_top10_overlap"]], s=80, marker="^", label="always sidecar")
    ax.scatter(
        [hard["cost_stats"]["mean_relative_suffix_cost"]],
        [hard["ranking"]["suffix_replay"]["oracle_top10_overlap"]],
        s=80,
        marker="D",
        label="always suffix",
    )
    ax.scatter([1.0], [1.0], s=80, marker="*", label="always full")
    ax.set_xlabel("Expected relative attention FLOPs")
    ax.set_ylabel("Top-10 overlap vs oracle")
    ax.set_title(f"Three-tier freshness Pareto ({hard_name})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "03_three_tier_pareto.png"), dpi=150)
    plt.close(fig)

    # Fig4: cost saving of exact dirty suffix vs full
    costs = [all_setting_out[n]["cost_stats"]["mean_relative_suffix_cost"] for n in names]
    dfrac = [all_setting_out[n]["cost_stats"]["mean_dirty_frac"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(names, costs)
    ax.set_ylabel("Suffix replay FLOPs / full FLOPs")
    ax.set_title("Exact dirty-suffix replay cost (same quality as full)")
    for i, (c, d) in enumerate(zip(costs, dfrac)):
        ax.text(i, c, f" dirty={d:.2f}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "04_suffix_cost_saving.png"), dpi=150)
    plt.close(fig)

    print("\n=== PAPER SUMMARY ===")
    print(json.dumps(results["summary"], indent=2))
    for n in names:
        r = all_setting_out[n]["ranking"]
        print(
            f"{n}: stale={r['stale']['oracle_top10_overlap']:.4f} "
            f"side={r['sidecar']['oracle_top10_overlap']:.4f} "
            f"suffix={r['suffix_replay']['oracle_top10_overlap']:.4f} "
            f"rel_cost={all_setting_out[n]['cost_stats']['mean_relative_suffix_cost']:.3f}"
        )


if __name__ == "__main__":
    main()
