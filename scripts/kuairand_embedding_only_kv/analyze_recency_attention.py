#!/usr/bin/env python3
"""Does the sidecar actually use only recent tokens?

Measures attention mass vs recency rank, and a suffix-truncation ablation:
sidecar sees only the last W tokens of delta/current embeddings, while u_stale
stays the full-sequence HSTU vector. If angles barely move, extra old history
is not what drives skip-path quality.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
for path in (PACKAGE_DIR, STALE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from sidecar import apply_correction, normalize
from sidecar_v2 import RecencyDeltaAttentionV2, model_forward_v2

WINDOWS = (8, 16, 32, 64, 128)
MASS_K = (1, 8, 16, 32, 64, 128)
VISITS = (1, 50, 100, 200)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "--from-cache",
        default="results/kuairand27k_embedding_only_kv/"
        "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
    )
    result.add_argument(
        "--sidecar-checkpoint",
        default="results/kuairand27k_embedding_only_kv/"
        "visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt",
    )
    result.add_argument(
        "--output-dir",
        default="results/kuairand27k_embedding_only_kv/adaptive_recompute",
    )
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--batch-size", type=int, default=64)
    return result


def load_sidecar(path: str, dim: int, device: torch.device) -> RecencyDeltaAttentionV2:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sidecar = RecencyDeltaAttentionV2(
        dim=dim,
        hidden=int(payload["hidden"]),
        n_heads=int(payload["n_heads"]),
    )
    sidecar.load_state_dict(payload["state_dict"], strict=True)
    return sidecar.to(device).eval()


@torch.no_grad()
def sidecar_attention(
    model: RecencyDeltaAttentionV2,
    user: torch.Tensor,
    delta: torch.Tensor,
    age_features: torch.Tensor,
    lengths: torch.Tensor,
    tokens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return residual, mean attention [B, T], and per-query attention [B, 2, T]."""
    batch, width, _ = delta.shape
    positions = torch.arange(width, device=delta.device).view(1, -1)
    valid = positions < lengths.view(-1, 1)
    content = torch.cat([delta, tokens], dim=-1)
    ages = model._age(delta, age_features)
    queries = torch.stack(
        [
            model.user_query(user),
            model.drift_query(normalize(delta.abs().mean(dim=1))),
        ],
        dim=1,
    )
    keys = model._split_heads(model.key(torch.cat([content, ages], dim=-1)))
    queries = queries.view(batch, 2, model.n_heads, model.head_dim).transpose(1, 2)
    logits = torch.einsum("bhqd,bhtd->bhqt", queries, keys) / math.sqrt(model.head_dim)
    decay = F.softplus(model.raw_recency_decay)
    logits = logits - decay * age_features[..., 0].view(batch, 1, 1, width)
    logits = logits.masked_fill(~valid.view(batch, 1, 1, width), -1e4)
    attention = torch.softmax(logits, dim=-1)
    values = model.value(content)
    pooled_heads = torch.einsum("bhqt,btd->bhqd", attention, values)
    pooled = pooled_heads.mean(dim=1).reshape(batch, -1)
    gated = model.gate(torch.cat([user, pooled[:, : model.dim]], dim=-1))
    residual = model.output(pooled) * gated
    norms = residual.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    residual = residual * (model.max_residual / norms).clamp(max=1.0)
    per_query = attention.mean(dim=1)
    mean_attn = per_query.mean(dim=1)
    return residual, mean_attn, per_query


def suffix_slice(
    tensor: torch.Tensor, lengths: torch.Tensor, window: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, width, dim = tensor.shape
    device = tensor.device
    new_len = torch.clamp(lengths, max=window)
    out = torch.zeros(batch, window, dim, device=device, dtype=tensor.dtype)
    for i in range(batch):
        length = int(lengths[i].item())
        keep = int(new_len[i].item())
        if keep <= 0:
            continue
        out[i, :keep] = tensor[i, length - keep : length]
    return out, new_len


def rebuild_position_age(age: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Keep hours/valid; recompute position recency on the truncated window."""
    out = age.clone()
    batch, width, _ = age.shape
    positions = torch.arange(width, device=age.device, dtype=age.dtype).view(1, -1)
    denom = (lengths.float() - 1.0).clamp_min(1.0).view(-1, 1)
    pos_age = (lengths.float().view(-1, 1) - 1.0 - positions).clamp_min(0.0) / denom
    valid = positions < lengths.view(-1, 1).float()
    out[..., 0] = pos_age
    if age.shape[-1] >= 3:
        out[..., 2] = valid.float()
    return out


def angle_deg(user: torch.Tensor, oracle: torch.Tensor) -> torch.Tensor:
    cosine = (normalize(user) * normalize(oracle)).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cosine))


def candidate_ndcg(user: torch.Tensor, oracle: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    cand = normalize(candidates.float())
    pred = torch.einsum("bd,bcd->bc", normalize(user), cand)
    gold = torch.einsum("bd,bcd->bc", normalize(oracle), cand)
    k = min(10, cand.shape[1])
    pred_rank = torch.argsort(pred, dim=-1, descending=True)[:, :k]
    gold_rank = torch.argsort(gold, dim=-1, descending=True)
    gold_pos = torch.empty_like(gold_rank)
    gold_pos.scatter_(1, gold_rank, torch.arange(gold_rank.shape[1], device=gold.device).view(1, -1).expand_as(gold_rank))
    ranks = gold_pos.gather(1, pred_rank).float() + 1.0
    gains = 1.0 / torch.log2(torch.arange(1, k + 1, device=user.device).float() + 1.0)
    dcg = (1.0 / torch.log2(ranks + 1.0) * gains.view(1, -1)).sum(dim=-1)
    idcg = gains.sum()
    return dcg / idcg


def recency_mass(attention: torch.Tensor, lengths: torch.Tensor, k: int) -> torch.Tensor:
    batch, width = attention.shape
    masses = []
    for i in range(batch):
        length = int(lengths[i].item())
        take = min(k, length)
        masses.append(float(attention[i, length - take : length].sum()))
    return torch.tensor(masses)


def coverage_k(attention: torch.Tensor, lengths: torch.Tensor, fraction: float) -> torch.Tensor:
    ks = []
    for i in range(attention.shape[0]):
        length = int(lengths[i].item())
        newest_first = attention[i, :length].flip(0)
        cdf = torch.cumsum(newest_first, dim=0)
        hit = int((cdf >= fraction).nonzero(as_tuple=False)[0].item()) + 1
        ks.append(hit)
    return torch.tensor(ks, dtype=torch.float32)


@torch.no_grad()
def run_visit(
    sidecar: RecencyDeltaAttentionV2,
    data,
    indices: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Dict[str, Any]:
    n = int(indices.numel())
    stale_angles: List[float] = []
    full_angles: List[float] = []
    full_ndcg: List[float] = []
    masses = {k: [] for k in MASS_K}
    user_masses = {k: [] for k in MASS_K}
    drift_masses = {k: [] for k in MASS_K}
    cover50: List[float] = []
    cover80: List[float] = []
    delta_new: List[float] = []
    delta_old: List[float] = []
    attn_recency_corr: List[float] = []
    attn_delta_corr: List[float] = []
    trunc_angles = {w: [] for w in WINDOWS}
    trunc_ndcg = {w: [] for w in WINDOWS}
    trunc_reage_angles = {w: [] for w in WINDOWS}

    for start in range(0, n, batch_size):
        batch_idx = indices[start : start + batch_size]
        user = data.u_stale[batch_idx].to(device)
        oracle = data.u_oracle[batch_idx].to(device)
        delta = data.delta[batch_idx].float().to(device)
        ages = data.age_features[batch_idx].float().to(device)
        lengths = data.lengths[batch_idx].to(device)
        tokens = data.tokens[batch_idx].float().to(device)
        candidates = data.candidates[batch_idx].to(device)

        residual, attn, per_query = sidecar_attention(
            sidecar, user, delta, ages, lengths, tokens
        )
        corrected = apply_correction(user, residual)
        stale_angles.extend(angle_deg(user, oracle).cpu().tolist())
        full_angles.extend(angle_deg(corrected, oracle).cpu().tolist())
        full_ndcg.extend(candidate_ndcg(corrected, oracle, candidates).cpu().tolist())

        user_attn = per_query[:, 0]
        drift_attn = per_query[:, 1]
        for k in MASS_K:
            masses[k].extend(recency_mass(attn, lengths, k).tolist())
            user_masses[k].extend(recency_mass(user_attn, lengths, k).tolist())
            drift_masses[k].extend(recency_mass(drift_attn, lengths, k).tolist())
        cover50.extend(coverage_k(attn, lengths, 0.5).tolist())
        cover80.extend(coverage_k(attn, lengths, 0.8).tolist())

        delta_l2 = delta.norm(dim=-1)
        for i in range(user.shape[0]):
            length = int(lengths[i].item())
            recency = 1.0 - ages[i, :length, 0]
            d = delta_l2[i, :length]
            a = attn[i, :length]
            take = min(8, length)
            delta_new.append(float(d[length - take : length].mean()))
            delta_old.append(float(d[:take].mean()))
            if length >= 8:
                rec = recency.cpu().numpy()
                dn = d.cpu().numpy()
                an = a.cpu().numpy()
                attn_recency_corr.append(float(np.corrcoef(an, rec)[0, 1]))
                attn_delta_corr.append(float(np.corrcoef(an, dn)[0, 1]))

        for window in WINDOWS:
            d_w, len_w = suffix_slice(delta, lengths, window)
            t_w, _ = suffix_slice(tokens, lengths, window)
            a_w, _ = suffix_slice(ages, lengths, window)
            residual_w = sidecar(user, d_w, a_w, len_w, tokens=t_w)
            corr_w = apply_correction(user, residual_w)
            trunc_angles[window].extend(angle_deg(corr_w, oracle).cpu().tolist())
            trunc_ndcg[window].extend(
                candidate_ndcg(corr_w, oracle, candidates).cpu().tolist()
            )
            a_re = rebuild_position_age(a_w, len_w)
            residual_re = sidecar(user, d_w, a_re, len_w, tokens=t_w)
            trunc_reage_angles[window].extend(
                angle_deg(apply_correction(user, residual_re), oracle).cpu().tolist()
            )

    def mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    out: Dict[str, Any] = {
        "n": n,
        "mean_length": float(data.lengths[indices].float().mean()),
        "stale_angle_deg": mean(stale_angles),
        "sidecar_angle_deg": mean(full_angles),
        "sidecar_candidate_ndcg10": mean(full_ndcg),
        "attention_mass_last_k": {str(k): mean(masses[k]) for k in MASS_K},
        "user_query_mass_last_k": {str(k): mean(user_masses[k]) for k in MASS_K},
        "drift_query_mass_last_k": {str(k): mean(drift_masses[k]) for k in MASS_K},
        "tokens_for_50pct_mass": mean(cover50),
        "tokens_for_80pct_mass": mean(cover80),
        "delta_l2_newest8": mean(delta_new),
        "delta_l2_oldest8": mean(delta_old),
        "attn_vs_recency_corr": mean(attn_recency_corr),
        "attn_vs_delta_l2_corr": mean(attn_delta_corr),
        "truncation": {
            str(w): {
                "sidecar_angle_deg": mean(trunc_angles[w]),
                "sidecar_candidate_ndcg10": mean(trunc_ndcg[w]),
                "recomputed_age_angle_deg": mean(trunc_reage_angles[w]),
            }
            for w in WINDOWS
        },
    }
    return out


def plot_report(report: Mapping[str, Any], output_path: str) -> None:
    visit200 = report["by_visit"]["200"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), layout="constrained")

    axis = axes[0]
    ks = list(MASS_K)
    length = visit200["mean_length"]
    uniform = [min(k / length, 1.0) for k in ks]
    axis.plot(
        ks,
        [visit200["attention_mass_last_k"][str(k)] for k in ks],
        color="#1769aa",
        marker="o",
        lw=2.3,
        label="mean attention",
    )
    axis.plot(
        ks,
        [visit200["user_query_mass_last_k"][str(k)] for k in ks],
        color="#2ca02c",
        marker="s",
        lw=1.8,
        label="user query",
    )
    axis.plot(
        ks,
        [visit200["drift_query_mass_last_k"][str(k)] for k in ks],
        color="#ff7f0e",
        marker="^",
        lw=1.8,
        label="drift query",
    )
    axis.plot(ks, uniform, color="0.45", ls=":", lw=1.6, label="uniform over L")
    axis.set_xlabel("Most recent k tokens")
    axis.set_ylabel("Attention mass")
    axis.set_title(f"Visit 200 · L≈{length:.0f}: recency concentration")
    axis.set_ylim(0, 1.02)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower right", framealpha=1.0)

    axis = axes[1]
    windows = list(WINDOWS)
    full_angle = visit200["sidecar_angle_deg"]
    stale_angle = visit200["stale_angle_deg"]
    trunc = [visit200["truncation"][str(w)]["sidecar_angle_deg"] for w in windows]
    axis.axhline(full_angle, color="#1769aa", ls="-", lw=1.8, label="full history sidecar")
    axis.axhline(stale_angle, color="#ff7f0e", ls="--", lw=1.6, label="frozen KV (no sidecar)")
    axis.plot(windows, trunc, color="#6a51a3", marker="o", lw=2.2, label="sidecar on last W only")
    axis.set_xlabel("Suffix window W")
    axis.set_ylabel("Angle to oracle (deg)")
    axis.set_title("If old tokens did not matter, last-W ≈ full")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="upper right", framealpha=1.0)

    fig.suptitle(
        "Sidecar recency check · attention mass vs suffix truncation",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def main() -> None:
    args = parser().parse_args()
    from run_seqcsv_visit_angle_sidecar_v2 import _batch_from_cache, load_walk_cache

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cache = load_walk_cache(args.from_cache)
    eval_data = _batch_from_cache(cache["eval_data"])
    del cache
    sidecar = load_sidecar(
        args.sidecar_checkpoint, int(eval_data.u_stale.shape[-1]), device
    )
    decay = float(F.softplus(sidecar.raw_recency_decay))
    print(f"softplus(raw_recency_decay)={decay:.4f}  exp(decay)={math.exp(decay):.3f}", flush=True)

    by_visit = {}
    for visit in VISITS:
        indices = torch.where(eval_data.interaction_indices == visit)[0]
        print(f"visit={visit} n={int(indices.numel())}", flush=True)
        by_visit[str(visit)] = run_visit(
            sidecar, eval_data, indices, device, args.batch_size
        )
        print(json.dumps(by_visit[str(visit)], indent=2), flush=True)

    report = {
        "recency_decay_softplus": decay,
        "newest_vs_oldest_logit_boost": math.exp(decay),
        "note": (
            "Truncation only drops old tokens from the sidecar. u_stale is still "
            "the full-L HSTU vector. Candidate NDCG@10 is among the in-batch "
            "candidate set, not full-catalog ranking."
        ),
        "by_visit": by_visit,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    json_path = os.path.join(args.output_dir, "recency_attention.json")
    plot_path = os.path.join(args.output_dir, "recency_attention.png")
    with open(json_path, "w") as handle:
        json.dump(report, handle, indent=2)
    plot_report(report, plot_path)
    print(json.dumps({"json": os.path.abspath(json_path), "plot": os.path.abspath(plot_path)}), flush=True)


if __name__ == "__main__":
    main()
