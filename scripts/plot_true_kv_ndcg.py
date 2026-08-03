#!/usr/bin/env python3
"""
Offline NDCG@K: true_kv vs oracle ranking, using emb_snaps from sharp resume.pt.

Relevance is graded by oracle rank (soft): items in oracle top-K get
rel = K - rank_ora (K..1); others 0. Ideal DCG = oracle's own top-K.
So NDCG=1 iff true_kv ranks the same graded head; partial credit if near-miss.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_spath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
import importlib.util

_spec = importlib.util.spec_from_file_location("kr_truekv_stat", _spath)
assert _spec and _spec.loader
_s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s)

_kvpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_kv_cache_visit_accum.py")
_kvspec = importlib.util.spec_from_file_location("kuai_kv", _kvpath)
assert _kvspec and _kvspec.loader
_kv = importlib.util.module_from_spec(_kvspec)
_kvspec.loader.exec_module(_kv)

build_hstu = _s.build_hstu
encode_with_emb = _s.encode_with_emb
set_seed = _s.set_seed
load_stationary_protocol = _s.load_stationary_protocol
safe_load_checkpoint = _s.safe_load_checkpoint
batch_from_visits = _s.batch_from_visits
encode_prefill_cache = _s.encode_prefill_cache
encode_append_tokens_true_kv = _s.encode_append_tokens_true_kv


def _dcg(rels: np.ndarray) -> float:
    if rels.size == 0:
        return 0.0
    gains = rels.astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float((gains * discounts).sum())


@torch.no_grad()
def ndcg_at_k(
    u: torch.Tensor, u_ora: torch.Tensor, emb: torch.Tensor, k: int = 10
) -> Tuple[float, float]:
    """
    Graded NDCG@k + binary NDCG@k (rel=1 if in oracle top-k).
    Memory-friendly: only ranks items appearing in true_kv top-k (via score compare),
    never materializes full 80k argsort / rank dicts.
    """
    catalog = F.normalize(emb[1:].float(), dim=-1)
    su = F.normalize(u.float(), dim=-1) @ catalog.T
    so = F.normalize(u_ora.float(), dim=-1) @ catalog.T
    B = su.shape[0]
    top_u = su.topk(k, dim=-1).indices
    top_ora = so.topk(k, dim=-1).indices

    graded = []
    binary = []
    ideal_g = np.arange(k, 0, -1, dtype=np.float64)
    ideal_b = np.ones(k, dtype=np.float64)
    idcg_g = _dcg(ideal_g)
    idcg_b = _dcg(ideal_b)

    for b in range(B):
        so_b = so[b]
        ora_set = set(int(x) for x in top_ora[b].tolist())
        # oracle rank among catalog via comparisons only for the k retrieved items
        rel_g = []
        rel_b = []
        for item in top_u[b].tolist():
            item = int(item)
            # rank 0 = best
            r = int((so_b > so_b[item]).sum().item())
            rel_g.append(float(max(k - r, 0)))
            rel_b.append(1.0 if item in ora_set else 0.0)
        graded.append(_dcg(np.asarray(rel_g, dtype=np.float64)) / idcg_g)
        binary.append(_dcg(np.asarray(rel_b, dtype=np.float64)) / idcg_b)
    # free big score mats
    del su, so, catalog
    return float(np.mean(graded)), float(np.mean(binary))


def plot_ndcg(out_dir: str, rows: List[Dict[str, Any]], title_prefix: str) -> None:
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    xs = [r["visit"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax = axes[0]
    ax.plot(xs, [1.0] * len(xs), "k-", lw=2, label="oracle (1.0)")
    ax.plot(xs, [r["ndcg10_graded"] for r in rows], "o-", label="true_kv NDCG@10 (graded)")
    ax.plot(xs, [r["ndcg20_graded"] for r in rows], "s--", label="true_kv NDCG@20 (graded)")
    ax.plot(xs, [r["top10_overlap"] for r in rows], "^:", label="top10 overlap (strict)", alpha=0.7)
    ax.set_xlabel("visit")
    ax.set_ylabel("score")
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title_prefix}: graded NDCG vs strict overlap")

    ax = axes[1]
    ax.plot(xs, [1.0] * len(xs), "k-", lw=2, label="oracle (1.0)")
    ax.plot(xs, [r["ndcg10_binary"] for r in rows], "o-", label="true_kv NDCG@10 (binary)")
    ax.plot(xs, [r["ndcg20_binary"] for r in rows], "s--", label="true_kv NDCG@20 (binary)")
    ax.plot(xs, [r["top10_overlap"] for r in rows], "^:", label="top10 overlap", alpha=0.7)
    ax.set_xlabel("visit")
    ax.set_ylabel("score")
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title_prefix}: binary NDCG vs overlap")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "G_ndcg_vs_visit.png"), dpi=150)
    plt.close(fig)

    # last-visit bars
    last = rows[-1]
    labels = [
        "top10\noverlap",
        "NDCG@10\ngraded",
        "NDCG@10\nbinary",
        "NDCG@20\ngraded",
        "NDCG@20\nbinary",
        "oracle",
    ]
    vals = [
        last["top10_overlap"],
        last["ndcg10_graded"],
        last["ndcg10_binary"],
        last["ndcg20_graded"],
        last["ndcg20_binary"],
        1.0,
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    colors = ["C1", "C0", "C0", "C0", "C0", "C2"]
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("score vs oracle ranking")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"{title_prefix}: visit{last['visit']} ranking agreement")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", "G_ndcg_last_visit_bars.png"), dpi=150)
    plt.close(fig)


def overlap_at_k(a: List[int], b: List[int]) -> float:
    return len(set(a) & set(b)) / max(len(a), 1)


def run_one(
    dataset: str,
    resume_path: str,
    setup_path: str,
    output_dir: str,
    device: torch.device,
    is_ml1m: bool,
) -> None:
    with open(setup_path) as f:
        setup = json.load(f)
    args = setup["args"]
    meta = setup["meta"]

    ck = torch.load(resume_path, map_location="cpu")
    emb_snaps = [t.float() for t in ck["emb_snaps"]]
    assert len(emb_snaps) == int(args["n_visits"])

    set_seed(int(args.get("seed", 20260727)))

    if is_ml1m:
        _ml_path = os.path.join(REPO_ROOT, "scripts", "run_ml1m_true_kv_stationary.py")
        _ml_spec = importlib.util.spec_from_file_location("ml1m_truekv", _ml_path)
        assert _ml_spec and _ml_spec.loader
        _ml = importlib.util.module_from_spec(_ml_spec)
        _ml_spec.loader.exec_module(_ml)
        seq_csv = args.get("seq_csv") or (args.get("log_paths") or [None])[0]
        meta2, _, visits_by_user = _ml.load_ml1m_stationary_protocol(
            [seq_csv],
            10**9,
            _ml.ML1M_MAX_ITEM_ID,
            1,
            args["max_seq_len"],
            args["visit_len"],
            args["n_visits"],
            args["n_probe"],
            args.get("prefixes_per_user", 16),
            args.get("min_probe_tokens", 201),
        )
        safe_load = _ml.safe_load_checkpoint_ml1m
        num_items = meta2["num_items"]
        probe_uids = meta2["probe_user_ids"]
    else:
        meta2, _, visits_by_user = load_stationary_protocol(
            args["log_paths"],
            args["max_users"],
            args["max_items"],
            args["min_item_freq"],
            args["max_seq_len"],
            args["visit_len"],
            args["n_visits"],
            args["n_probe"],
            args.get("prefixes_per_user", 48),
            args.get("min_probe_tokens", 201),
        )
        safe_load = safe_load_checkpoint
        num_items = meta2["num_items"]
        probe_uids = meta2["probe_user_ids"]

    model = build_hstu(
        num_items=num_items,
        max_seq=args["max_seq_len"],
        dim=args.get("dim", 50),
        n_blocks=args.get("n_blocks", 5),
        dropout=args.get("dropout", 0.2),
    ).to(device)
    safe_load(model, os.path.abspath(args["checkpoint"]), device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    visit_len = int(args["visit_len"])
    n_visits = int(args["n_visits"])
    max_seq = int(args["max_seq_len"])

    rows: List[Dict[str, Any]] = []
    cache = None
    cur_lengths = None

    for v in range(n_visits):
        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _ = batch_from_visits(visits_now, max_seq, device)
        emb = emb_snaps[v].to(device)

        if v == 0:
            u_kv, cache = encode_prefill_cache(model, ids, lens, ts, emb)
            cur_lengths = lens.clone()
        else:
            start_len = int(cur_lengths[0].item())
            end_len = int(lens[0].item())
            assert end_len == start_len + visit_len
            u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
                model, cache, cur_lengths, ids, ts, emb,
                start_len=start_len, end_len=end_len,
            )

        u_ora = encode_with_emb(model, ids, lens, ts, emb)
        n10g, n10b = ndcg_at_k(u_kv.cpu(), u_ora.cpu(), emb.cpu(), k=10)
        n20g, n20b = ndcg_at_k(u_kv.cpu(), u_ora.cpu(), emb.cpu(), k=20)

        # strict overlap for reference
        cat = F.normalize(emb[1:].float().cpu(), dim=-1)
        top_kv = (F.normalize(u_kv.float().cpu(), dim=-1) @ cat.T).topk(10, dim=-1).indices
        top_ora = (F.normalize(u_ora.float().cpu(), dim=-1) @ cat.T).topk(10, dim=-1).indices
        ov = float(
            np.mean(
                [
                    overlap_at_k(top_kv[i].tolist(), top_ora[i].tolist())
                    for i in range(top_kv.shape[0])
                ]
            )
        )
        cos = float(
            (
                F.normalize(u_kv.float(), dim=-1) * F.normalize(u_ora.float(), dim=-1)
            )
            .sum(-1)
            .mean()
            .cpu()
        )
        row = {
            "visit": v,
            "prefix_len": int(lens[0].item()),
            "cosine": cos,
            "top10_overlap": ov,
            "ndcg10_graded": n10g,
            "ndcg10_binary": n10b,
            "ndcg20_graded": n20g,
            "ndcg20_binary": n20b,
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    os.makedirs(output_dir, exist_ok=True)
    out = {
        "dataset": dataset,
        "resume": os.path.abspath(resume_path),
        "relevance": {
            "graded": "rel = max(K - oracle_rank, 0) for oracle top-K items",
            "binary": "rel = 1 if in oracle top-K else 0",
        },
        "per_visit": rows,
    }
    with open(os.path.join(output_dir, "ndcg_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    plot_ndcg(output_dir, rows, dataset)
    print("DONE", output_dir, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["kuairand", "ml1m", "both"], default="both")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    jobs = []
    if args.dataset in ("kuairand", "both"):
        jobs.append(
            (
                "KuaiRand",
                "results/freshness_sidecar/kuairand_true_kv_trainer_serving_sharp/resume.pt",
                "results/freshness_sidecar/kuairand_true_kv_trainer_serving_sharp/setup.json",
                "results/freshness_sidecar/kuairand_true_kv_ndcg",
                False,
            )
        )
    if args.dataset in ("ml1m", "both"):
        jobs.append(
            (
                "ML-1M",
                "results/freshness_sidecar/ml1m_true_kv_trainer_serving_sharp/resume.pt",
                "results/freshness_sidecar/ml1m_true_kv_trainer_serving_sharp/setup.json",
                "results/freshness_sidecar/ml1m_true_kv_ndcg",
                True,
            )
        )
    for name, resume, setup, out, is_ml in jobs:
        print(f"=== {name} ===", flush=True)
        run_one(name, resume, setup, out, device, is_ml)


if __name__ == "__main__":
    main()
