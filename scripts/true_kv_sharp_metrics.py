#!/usr/bin/env python3
"""Sharp ranking metrics: when cosine is dull, these measure list/score disagreement."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float() - a.float().mean()
    b = b.float() - b.float().mean()
    denom = a.norm() * b.norm()
    if float(denom) < 1e-12:
        return 1.0
    return float((a * b).sum() / denom)


def _angle_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    c = float(F.cosine_similarity(u.float().unsqueeze(0), v.float().unsqueeze(0)).clamp(-1, 1))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


@torch.no_grad()
def sharp_ranking_metrics(
    u_kv: torch.Tensor,
    u_ora: torch.Tensor,
    emb_table: torch.Tensor,
    k: int = 10,
    union_m: int = 100,
    proj_m: int = 50,
) -> Dict[str, Any]:
    """
    u_*: [B, D], emb_table: [V+1, D] with pad row 0.
    Returns mean metrics + per-user lists.
    """
    catalog = F.normalize(emb_table[1:].float(), dim=-1)
    uk = F.normalize(u_kv.float(), dim=-1)
    uo = F.normalize(u_ora.float(), dim=-1)
    sk = uk @ catalog.T
    so = uo @ catalog.T
    B, N = sk.shape

    topk_kv = sk.topk(k, dim=-1).indices
    topk_ora = so.topk(k, dim=-1).indices
    topm_kv = sk.topk(min(union_m, N), dim=-1).indices
    topm_ora = so.topk(min(union_m, N), dim=-1).indices

    overlaps: List[float] = []
    jaccards: List[float] = []
    spearmans: List[float] = []
    pairwise: List[float] = []
    margins: List[float] = []
    angles: List[float] = []
    du_l2: List[float] = []
    proj_ratio: List[float] = []
    topk_score_l1: List[float] = []

    for b in range(B):
        kv_set = set(int(x) for x in topk_kv[b].tolist())
        ora_set = set(int(x) for x in topk_ora[b].tolist())
        inter = len(kv_set & ora_set)
        uni = len(kv_set | ora_set)
        overlaps.append(inter / max(k, 1))
        jaccards.append(inter / max(uni, 1))

        # full-catalog spearman via rank pearson
        rk = torch.argsort(torch.argsort(sk[b], descending=True)).float()
        ro = torch.argsort(torch.argsort(so[b], descending=True)).float()
        spearmans.append(_pearson(rk, ro))

        # pairwise order agreement on union of top-M (O(|U|^2) but |U|<=2M)
        union = sorted(
            set(int(x) for x in topm_kv[b].tolist())
            | set(int(x) for x in topm_ora[b].tolist())
        )
        agree = 0
        tot = 0
        if len(union) >= 2:
            idx = torch.tensor(union, device=sk.device, dtype=torch.long)
            sk_u = sk[b].index_select(0, idx).cpu()
            so_u = so[b].index_select(0, idx).cpu()
            n_u = sk_u.numel()
            for i in range(n_u):
                for j in range(i + 1, n_u):
                    do = float(so_u[i] - so_u[j])
                    if abs(do) < 1e-12:
                        continue
                    dk = float(sk_u[i] - sk_u[j])
                    tot += 1
                    if (dk > 0) == (do > 0):
                        agree += 1
        pairwise.append(agree / max(tot, 1))

        # oracle top10 margin: 10th - 11th score
        if N > k:
            vals = so[b].topk(k + 1).values
            margins.append(float(vals[k - 1] - vals[k]))
        else:
            margins.append(0.0)

        angles.append(_angle_deg(uk[b], uo[b]))
        du = (uo[b] - uk[b]).float()
        du_norm = float(du.norm())
        du_l2.append(du_norm)

        # project Δu onto span of oracle top-proj_m item embeddings
        m = min(proj_m, N)
        top_idx = so[b].topk(m).indices
        E = catalog.index_select(0, top_idx)  # [m, D]
        # solve min ||E^T alpha - du|| ; proj = E^T alpha
        # E is [m,D], want alpha in R^m: E.T @ alpha ≈ du => lstsq on E.T
        sol = torch.linalg.lstsq(E.T, du.unsqueeze(1)).solution.squeeze(1)
        proj = E.T @ sol
        if du_norm < 1e-12:
            proj_ratio.append(0.0)
        else:
            proj_ratio.append(float(proj.norm() / du_norm))

        # L1 score gap on oracle top-k items
        ora_idx = topk_ora[b]
        topk_score_l1.append(float((sk[b].index_select(0, ora_idx) - so[b].index_select(0, ora_idx)).abs().mean()))

    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    return {
        "top10_overlap": _mean(overlaps),
        "top10_jaccard": _mean(jaccards),
        "spearman_full": _mean(spearmans),
        "pairwise_agree_union_topm": _mean(pairwise),
        "oracle_top10_margin": _mean(margins),
        "angle_deg": _mean(angles),
        "du_l2": _mean(du_l2),
        "du_proj_ratio_top_items": _mean(proj_ratio),
        "topk_score_l1_on_oracle_top10": _mean(topk_score_l1),
        "union_m": union_m,
        "proj_m": proj_m,
        "per_user": {
            "top10_overlap": overlaps,
            "top10_jaccard": jaccards,
            "spearman_full": spearmans,
            "pairwise_agree_union_topm": pairwise,
            "oracle_top10_margin": margins,
            "angle_deg": angles,
            "du_l2": du_l2,
            "du_proj_ratio_top_items": proj_ratio,
            "topk_score_l1_on_oracle_top10": topk_score_l1,
        },
    }


def plot_sharp_metrics(out_dir: str, visits: List[Dict[str, Any]]) -> None:
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    xs = [r["visit"] for r in visits]

    def _g(key: str):
        return [r.get("sharp", {}).get(key, np.nan) for r in visits]

    # E1: cos vs angle vs overlap
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(xs, [r["cosine_true_kv"] for r in visits], "o-", lw=2, label="user cos")
    ax.plot(xs, [r["top10_overlap"] for r in visits], "s--", label="Top10 overlap")
    ax.plot(xs, _g("spearman_full"), "^-", label="Spearman (full)")
    ax.plot(xs, _g("pairwise_agree_union_topm"), "d--", label="pairwise agree@union100")
    ax.set_xlabel("visit")
    ax.set_ylabel("agreement")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("E1: cos is dull — ranking metrics move more")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "E1_sharp_ranking_agreement.png"), dpi=150)
    plt.close(fig)

    # E2: angle + margin twin
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(xs, _g("angle_deg"), "o-", color="C0", label="angle(u_kv,u_ora) deg")
    ax.set_xlabel("visit")
    ax.set_ylabel("angle (deg)", color="C0")
    ax2 = ax.twinx()
    ax2.plot(xs, _g("oracle_top10_margin"), "s--", color="C1", label="oracle Top10 margin")
    ax2.set_ylabel("score(10th)-score(11th)", color="C1")
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax.set_title("E2: small angle vs thin Top10 margin")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "E2_angle_vs_top10_margin.png"), dpi=150)
    plt.close(fig)

    # E3: staleness vs sharp metrics
    st = [r["cache_staleness"]["mean"] for r in visits]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(st, [r["cosine_true_kv"] for r in visits], c="C0", s=60, label="cos")
    ax.scatter(st, [r["top10_overlap"] for r in visits], c="C1", s=60, marker="s", label="overlap")
    ax.scatter(st, _g("spearman_full"), c="C2", s=60, marker="^", label="spearman")
    ax.scatter(st, _g("pairwise_agree_union_topm"), c="C3", s=60, marker="d", label="pairwise")
    for r, s in zip(visits, st):
        ax.annotate(f"v{r['visit']}", (s, r["cosine_true_kv"]), fontsize=7)
    ax.set_xlabel("mean cache staleness ‖e_t - e_birth‖")
    ax.set_ylabel("agreement")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("E3: staleness → sharp ranking metrics")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "E3_staleness_sharp_metrics.png"), dpi=150)
    plt.close(fig)

    # E4: Δu energy in top-item subspace
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(xs, _g("du_l2"), "o-", label="‖Δu‖")
    ax.plot(xs, _g("du_proj_ratio_top_items"), "s--", label="‖P_top Δu‖ / ‖Δu‖")
    ax.plot(xs, _g("topk_score_l1_on_oracle_top10"), "^-", label="mean |Δscore| on ora Top10")
    ax.set_xlabel("visit")
    ax.set_ylabel("value")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("E4: Δu mass on competitive item subspace")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "E4_du_projection_subspace.png"), dpi=150)
    plt.close(fig)
