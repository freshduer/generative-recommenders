#!/usr/bin/env python3
"""
Measure embedding / KV drift during training and Taylor approximation quality.

Outputs under results/emb_kv_drift/<run_tag>/:
  - metrics.json, *.csv
  - plots/*.png
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import fbgemm_gpu  # noqa: F401
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from generative_recommenders.research.data.eval import (
    _avg,
    eval_metrics_v2_from_tensors,
    get_eval_state,
)
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.inference.global_item_kv import (
    build_all_layer_kv_tables,
    build_layer0_kv_table,
    encode_with_global_item_kv,
)
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.rope import content_kv_modes
from generative_recommenders.research.trainer.data_loader import create_data_loader
from scripts.kv_cache.model_utils import load_hstu_from_gin


@dataclass
class DriftStats:
    emb_l2_mean: float
    emb_l2_median: float
    emb_l2_p95: float
    emb_rel_mean: float
    k_l2_mean: float
    k_rel_mean: float
    v_l2_mean: float
    v_rel_mean: float
    taylor_k_rel_err_mean: float
    taylor_k_rel_err_median: float
    taylor_k_rel_err_p95: float
    taylor_v_rel_err_mean: float
    emb_k_corr: float


def _percentiles(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
    }


def _compute_kv_at_emb(
    model: HSTU,
    item_id: int,
    emb_vec: torch.Tensor,
    layer_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    device = emb_vec.device
    content = emb_vec * math.sqrt(d)
    dummy_full = content.unsqueeze(0)
    pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
    if pos_emb is not None and kv_mode not in ("rope",):
        pos = torch.zeros(1, device=device, dtype=torch.long)
        dummy_full = content.unsqueeze(0) + pos_emb(pos)
    _, v, _, k = layer._compute_uvqk(
        x=dummy_full,
        x_content=content.unsqueeze(0) if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
    )
    return k.squeeze(0).detach(), v.squeeze(0).detach()


def _compute_kv_for_items(
    model: HSTU,
    item_ids: torch.Tensor,
    layer_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    emb = model._embedding_module.get_item_embeddings(item_ids)
    content = emb * math.sqrt(d)
    dummy_full = content
    pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
    if pos_emb is not None and kv_mode not in ("rope",):
        pos = torch.zeros(item_ids.size(0), device=item_ids.device, dtype=torch.long)
        dummy_full = content + pos_emb(pos)
    _, v, _, k = layer._compute_uvqk(
        x=dummy_full,
        x_content=content if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
    )
    return k.detach(), v.detach()


def _taylor_jacobian_k(
    model: HSTU,
    item_id: int,
    layer_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return emb_old, K_old, J_K (K_dim x emb_dim) via autograd."""
    layer = model._hstu._attention_layers[layer_idx]
    kv_mode = layer._kv_cache_mode
    d = model._embedding_dim
    device = next(model.parameters()).device

    raw = model._embedding_module._item_emb.weight[item_id].detach().clone()
    raw.requires_grad_(True)
    content = raw * math.sqrt(d)
    dummy_full = content
    pos_emb = getattr(model._input_features_preproc, "_pos_emb", None)
    if pos_emb is not None and kv_mode not in ("rope",):
        pos = torch.zeros(1, device=device, dtype=torch.long)
        dummy_full = content.unsqueeze(0) + pos_emb(pos)
        content_b = content.unsqueeze(0)
    else:
        content_b = content.unsqueeze(0)
        dummy_full = dummy_full.unsqueeze(0) if dummy_full.dim() == 1 else dummy_full

    _, _, _, k = layer._compute_uvqk(
        x=dummy_full,
        x_content=content_b if kv_mode in content_kv_modes() else None,
        kv_cache_mode=kv_mode if kv_mode in content_kv_modes() else "none",
    )
    k0 = k.squeeze(0)
    jac_rows = []
    for i in range(k0.numel()):
        if raw.grad is not None:
            raw.grad.zero_()
        k0[i].backward(retain_graph=True)
        jac_rows.append(raw.grad.detach().clone())
    j_k = torch.stack(jac_rows, dim=0)
    return raw.detach(), k0.detach(), j_k.detach()


def measure_ckpt_pair_drift(
    gin_config: str,
    ckpt_old: str,
    ckpt_new: str,
    item_ids: torch.Tensor,
    device: torch.device,
    layer_idx: int = 0,
    epochs_between: int = 1,
) -> DriftStats:
    model_old, _ = load_hstu_from_gin(gin_config, ckpt_old, device)
    model_new, _ = load_hstu_from_gin(gin_config, ckpt_new, device)
    model_old.eval()
    model_new.eval()

    emb_o = model_old._embedding_module.get_item_embeddings(item_ids).detach()
    emb_n = model_new._embedding_module.get_item_embeddings(item_ids).detach()
    delta_emb = emb_n - emb_o

    emb_l2 = delta_emb.norm(dim=-1).cpu().numpy()
    emb_norm = emb_o.norm(dim=-1).clamp(min=1e-8)
    emb_rel = (delta_emb.norm(dim=-1) / emb_norm).cpu().numpy()

    k_o, v_o = _compute_kv_for_items(model_old, item_ids, layer_idx)
    k_n, v_n = _compute_kv_for_items(model_new, item_ids, layer_idx)
    delta_k = k_n - k_o
    delta_v = v_n - v_o

    k_l2 = delta_k.norm(dim=-1).cpu().numpy()
    v_l2 = delta_v.norm(dim=-1).cpu().numpy()
    k_rel = (delta_k.norm(dim=-1) / k_o.norm(dim=-1).clamp(min=1e-8)).cpu().numpy()
    v_rel = (delta_v.norm(dim=-1) / v_o.norm(dim=-1).clamp(min=1e-8)).cpu().numpy()

    taylor_k_err = []
    taylor_v_err = []
    sample = item_ids[: min(64, item_ids.numel())]
    for iid in sample.tolist():
        e_old, k_old, j_k = _taylor_jacobian_k(model_old, iid, layer_idx)
        e_new = model_new._embedding_module._item_emb.weight[iid].detach()
        de = e_new - e_old
        k_pred = k_old + j_k @ de
        idx = (item_ids == iid).nonzero(as_tuple=True)[0][0]
        k_true = k_n[idx]
        rel = (k_true - k_pred).norm() / k_true.norm().clamp(min=1e-8)
        taylor_k_err.append(float(rel.cpu()))

    emb_k_l2 = delta_emb.norm(dim=-1).cpu().numpy()
    k_l2_all = delta_k.norm(dim=-1).cpu().numpy()
    if emb_k_l2.std() > 1e-12 and k_l2_all.std() > 1e-12:
        emb_k_corr = float(np.corrcoef(emb_k_l2, k_l2_all)[0, 1])
    else:
        emb_k_corr = 0.0

    tk = np.array(taylor_k_err)
    per_epoch_emb = emb_rel / max(epochs_between, 1)

    return DriftStats(
        emb_l2_mean=float(np.mean(emb_l2)),
        emb_l2_median=float(np.median(emb_l2)),
        emb_l2_p95=float(np.percentile(emb_l2, 95)),
        emb_rel_mean=float(np.mean(emb_rel)),
        k_l2_mean=float(np.mean(k_l2)),
        k_rel_mean=float(np.mean(k_rel)),
        v_l2_mean=float(np.mean(v_l2)),
        v_rel_mean=float(np.mean(v_rel)),
        taylor_k_rel_err_mean=float(np.mean(tk)) if tk.size else 0.0,
        taylor_k_rel_err_median=float(np.median(tk)) if tk.size else 0.0,
        taylor_k_rel_err_p95=float(np.percentile(tk, 95)) if tk.size else 0.0,
        taylor_v_rel_err_mean=0.0,
        emb_k_corr=emb_k_corr,
    )


def scrape_tb_curves(exp_glob: str) -> Dict[str, List[Tuple[int, float]]]:
    dirs = sorted(glob.glob(exp_glob))
    if not dirs:
        return {}
    d = dirs[-1]
    evs = glob.glob(os.path.join(d, "events.out.tfevents.*"))
    if not evs:
        return {}
    ev = max(evs, key=os.path.getmtime)
    ea = EventAccumulator(ev)
    ea.Reload()
    out: Dict[str, List[Tuple[int, float]]] = {}
    for tag in ("eval_epoch/hr@10", "eval_epoch/ndcg@10"):
        if tag in ea.Tags().get("scalars", {}):
            scalars = ea.Scalars(tag)
            out[tag] = [(int(s.step), float(s.value)) for s in scalars]
    return out


def taylor_scale_sweep(
    gin_config: str,
    ckpt: str,
    item_ids: torch.Tensor,
    device: torch.device,
    ckpt_ref: str,
    layer_idx: int = 0,
) -> List[Dict[str, float]]:
    """Sweep Taylor error at fractions of emb delta (ep_ref -> ckpt)."""
    model, _ = load_hstu_from_gin(gin_config, ckpt, device)
    model_ref, _ = load_hstu_from_gin(gin_config, ckpt_ref, device)
    model.eval()
    model_ref.eval()

    emb = model._embedding_module.get_item_embeddings(item_ids)
    emb_ref = model_ref._embedding_module.get_item_embeddings(item_ids)
    full_delta = emb - emb_ref

    scales = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    rows = []
    sample_ids = item_ids[: min(32, item_ids.numel())]
    for scale in scales:
        errs = []
        emb_norms = []
        for iid in sample_ids.tolist():
            e_ref, k_ref, j_k = _taylor_jacobian_k(model_ref, iid, layer_idx)
            e_tgt = e_ref + scale * full_delta[item_ids == iid].squeeze(0)
            de = e_tgt - e_ref
            k_pred = k_ref + j_k @ de
            k_true, _ = _compute_kv_at_emb(model_ref, iid, e_tgt, layer_idx)
            rel = (k_true - k_pred).norm() / k_true.norm().clamp(min=1e-8)
            errs.append(float(rel.cpu()))
            emb_norms.append(float(de.norm().cpu()))
        rows.append(
            {
                "scale": scale,
                "taylor_k_rel_err_mean": float(np.mean(errs)),
                "taylor_k_rel_err_p95": float(np.percentile(errs, 95)),
                "delta_emb_l2_mean": float(np.mean(emb_norms)),
            }
        )
    return rows


@torch.inference_mode()
def _hr10_subset(
    model: torch.nn.Module,
    gin_config: str,
    device: torch.device,
    max_batches: int = 8,
) -> float:
    dataset = get_reco_dataset("ml-1m", max_sequence_length=200, chronological=True)
    _, eval_loader = create_data_loader(
        dataset.eval_dataset, batch_size=128, world_size=1, rank=0, shuffle=False, drop_last=False
    )
    base = model._m if hasattr(model, "_m") else model
    negatives_sampler = LocalNegativesSampler(
        num_items=dataset.max_item_id,
        item_emb=base._embedding_module._item_emb,
        all_item_ids=dataset.all_item_ids,
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    eval_state = get_eval_state(
        model=model,
        all_item_ids=dataset.all_item_ids,
        negatives_sampler=negatives_sampler,
        top_k_module_fn=lambda ie, iids: get_top_k_module(
            "MIPSBruteForceTopK", base, ie, iids
        ),
        device=device,
    )
    all_hr = []
    for i, row in enumerate(eval_loader):
        if i >= max_batches:
            break
        seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
            row, device=device, max_output_length=11
        )
        ev = eval_metrics_v2_from_tensors(
            eval_state, model, seq_features, target_ids=target_ids, target_ratings=target_ratings
        )
        all_hr.append(ev["hr@10"])
    return float(_avg(torch.cat(all_hr, dim=-1), world_size=1))


def stale_table_ablation(
    gin_config: str,
    ckpt_fresh: str,
    ckpt_stale: str,
    device: torch.device,
) -> Dict[str, float]:
    """HR@10: fresh model vs stale global KV table (no Taylor)."""
    model_fresh, _ = load_hstu_from_gin(gin_config, ckpt_fresh, device)
    model_stale, _ = load_hstu_from_gin(gin_config, ckpt_stale, device)
    model_fresh.eval()
    table_stale = build_layer0_kv_table(model_stale, batch_size=512, device=device)

    class StaleWrapper(torch.nn.Module):
        def __init__(self, m: HSTU, t) -> None:
            super().__init__()
            self._m = m
            self._t = t

        def encode(self, past_lengths, past_ids, past_embeddings, past_payloads, **kw):
            del kw
            return encode_with_global_item_kv(
                self._m,
                self._t,
                past_lengths,
                past_ids,
                past_embeddings,
                past_payloads,
                verify_table=False,
            )

        def get_item_embeddings(self, item_ids):
            return self._m.get_item_embeddings(item_ids)

        def forward(self, past_lengths, past_ids, past_embeddings, past_payloads, **kw):
            return self.encode(
                past_lengths, past_ids, past_embeddings, past_payloads, **kw
            )

    wrapper = StaleWrapper(model_fresh, table_stale)
    hr_fresh = _hr10_subset(model_fresh, gin_config, device)
    hr_stale = _hr10_subset(wrapper, gin_config, device)
    return {"hr10_fresh": hr_fresh, "hr10_stale_table": hr_stale, "delta_hr10": hr_stale - hr_fresh}


def attention_by_position(
    model: HSTU,
    device: torch.device,
    num_seqs: int = 32,
) -> Dict[str, Any]:
    """Mean attention mass from query pos=0 to keys at each position."""
    dataset = get_reco_dataset("ml-1m", max_sequence_length=200, chronological=True)
    _, loader = create_data_loader(
        dataset.eval_dataset, batch_size=1, world_size=1, rank=0, shuffle=True, drop_last=False
    )
    model.eval()
    layer0 = model._hstu._attention_layers[0]
    max_len = 200
    masses = torch.zeros(max_len, device=device)
    counts = torch.zeros(max_len, device=device)

    for i, row in enumerate(loader):
        if i >= num_seqs:
            break
        seq_features, _, _ = movielens_seq_features_from_row(row, device=device, max_output_length=11)
        past_lengths = seq_features.past_lengths
        past_ids = seq_features.past_ids
        past_emb = model.get_item_embeddings(past_ids)
        B, N, _ = past_emb.shape
        past_lengths, user_emb, _, *rest = model._input_features_preproc(
            past_lengths, past_ids, past_emb, seq_features.past_payloads
        )
        content = rest[0] if rest else None
        x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(past_lengths)
        float_dtype = user_emb.dtype
        invalid = 1.0 - model._attn_mask[:N, :N].to(float_dtype)
        kv_mode = "itemkv" if layer0._kv_cache_mode in content_kv_modes() else "none"
        with torch.no_grad():
            user_emb_j = user_emb
            if user_emb.dim() == 3:
                user_emb_j = torch.ops.fbgemm.dense_to_jagged(user_emb, [x_offsets])[0]
            if content is not None and content.dim() == 3:
                content = torch.ops.fbgemm.dense_to_jagged(content, [x_offsets])[0]
            u, v, q, k = layer0._compute_uvqk(
                user_emb_j, content, kv_mode if content is not None else "none"
            )
            n = invalid.size(-1)
            padded_q = torch.ops.fbgemm.jagged_to_padded_dense(q, [x_offsets], [n], 0.0)
            padded_k = torch.ops.fbgemm.jagged_to_padded_dense(k, [x_offsets], [n], 0.0)
            qh = padded_q.view(B, n, 1, -1)
            kh = padded_k.view(B, n, 1, -1)
            scores = F.silu(torch.einsum("bnhd,bmhd->bhnm", qh, kh)) / n
            scores = scores * invalid.unsqueeze(0).unsqueeze(0)
            # Use query at the last filled position (chronologically oldest in history).
            qpos = max(int(past_lengths[0].item()) - 1, 0)
            attn_row = scores[0, 0, qpos, :past_lengths[0].item()]
            L = int(past_lengths[0].item())
            masses[:L] += attn_row[:L]
            counts[:L] += 1

    mean_mass = (masses / counts.clamp(min=1)).cpu().numpy()
    return {
        "position": list(range(max_len)),
        "mean_attn_from_pos0": mean_mass.tolist(),
        "near_window_mass": float(np.sum(mean_mass[:20])),
        "far_window_mass": float(np.sum(mean_mass[20:])) if mean_mass.size > 20 else 0.0,
    }


def plot_all(results: Dict[str, Any], out_dir: str) -> None:
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # 1) TB HR curves
    if results.get("tb_curves"):
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, curves in results["tb_curves"].items():
            pts = curves.get("eval_epoch/hr@10", [])
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, label=name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("HR@10")
        ax.set_title("Training eval HR@10")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "01_training_hr10.png"), dpi=150)
        plt.close(fig)

    # 2) Drift ckpt pairs
    if results.get("drift_pairs"):
        labels = []
        emb_rel = []
        k_rel = []
        taylor = []
        for row in results["drift_pairs"]:
            labels.append(row["label"])
            emb_rel.append(row["stats"]["emb_rel_mean"])
            k_rel.append(row["stats"]["k_rel_mean"])
            taylor.append(row["stats"]["taylor_k_rel_err_mean"])
        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w, emb_rel, width=w, label="||Δemb||/||emb||")
        ax.bar(x, k_rel, width=w, label="||ΔK||/||K||")
        ax.bar(x + w, taylor, width=w, label="Taylor rel err (K)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_title("Embedding / KV drift between checkpoints")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "02_ckpt_pair_drift.png"), dpi=150)
        plt.close(fig)

    # 3) Taylor scale sweep
    if results.get("taylor_sweep"):
        for row in results["taylor_sweep"]:
            scales = [r["scale"] for r in row["rows"]]
            errs = [r["taylor_k_rel_err_mean"] for r in row["rows"]]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(scales, errs, "o-")
            ax.set_xlabel("scale × (emb_100 - emb_ref)")
            ax.set_ylabel("Taylor K relative error")
            ax.set_title(f"Taylor sweep: {row['label']}")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            safe = re.sub(r"[^\w]+", "_", row["label"])
            fig.savefig(os.path.join(plot_dir, f"03_taylor_sweep_{safe}.png"), dpi=150)
            plt.close(fig)

    # 4) Attention by position
    if results.get("attention"):
        pos = results["attention"]["position"][:200]
        mass = results["attention"]["mean_attn_from_pos0"][:200]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(pos, mass)
        ax.axvline(20, color="r", linestyle="--", label="near/far split @20")
        ax.set_xlabel("key position (0=recent, higher=older)")
        ax.set_ylabel(f"mean attn mass from query pos=L-1")
        ax.set_title("Attention locality (Layer 0, oldest-side query)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "04_attention_by_position.png"), dpi=150)
        plt.close(fig)

    # 5) Stale table ablation
    if results.get("stale_ablation"):
        sa = results["stale_ablation"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["fresh", "stale KV table"], [sa["hr10_fresh"], sa["hr10_stale_table"]])
        ax.set_ylabel("HR@10 (subset)")
        ax.set_title(f"Stale table ablation Δ={sa['delta_hr10']:+.4f}")
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "05_stale_table_hr10.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/emb_kv_drift")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--num-items", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_tag = args.run_tag or __import__("time").strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output_dir, run_tag)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset = get_reco_dataset("ml-1m", max_sequence_length=200, chronological=True)
    rng = np.random.default_rng(42)
    item_ids = torch.tensor(
        rng.choice(np.arange(1, dataset.max_item_id + 1), size=args.num_items, replace=False),
        device=device,
        dtype=torch.long,
    )

    ckpt_root = "ckpts/ml-1m-l200"
    configs = {
        "itemkv": "configs/ml-1m/hstu-itemkv-final.gin",
        "alllayers": "configs/ml-1m/hstu-rcllm-alllayers-final.gin",
    }
    ckpt_pairs = [
        ("itemkv ep1→ep100", configs["itemkv"],
         f"{ckpt_root}/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep1",
         f"{ckpt_root}/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100", 99),
        ("baseline ep1→ep100", "configs/ml-1m/hstu-baseline-final.gin",
         f"{ckpt_root}/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep1",
         f"{ckpt_root}/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30_ep100", 99),
    ]

    results: Dict[str, Any] = {"run_tag": run_tag, "device": str(device)}

    print("=== TB curves ===")
    results["tb_curves"] = {
        "baseline": scrape_tb_curves(
            "exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30"
        ),
        "itemkv": scrape_tb_curves(
            "exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30"
        ),
        "itemkv_alllayers": scrape_tb_curves(
            "exps/ml-1m-l200/HSTU-b2-h1-dqk50-dv50-lsilud0.2-ad0.0-itemkv-alllayers_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-06-30"
        ),
    }

    print("=== Drift between checkpoints ===")
    drift_rows = []
    for label, gin_c, old, new, gap in ckpt_pairs:
        if not os.path.isfile(old) or not os.path.isfile(new):
            print(f"skip {label}: missing ckpt")
            continue
        print(f"  {label} ...")
        stats = measure_ckpt_pair_drift(gin_c, old, new, item_ids, device, layer_idx=0, epochs_between=gap)
        drift_rows.append({"label": label, "ckpt_old": old, "ckpt_new": new, "stats": asdict(stats)})
    results["drift_pairs"] = drift_rows

    print("=== Taylor scale sweep ===")
    sweep_rows = []
    if os.path.isfile(ckpt_pairs[0][3]) and os.path.isfile(ckpt_pairs[0][2]):
        rows = taylor_scale_sweep(
            configs["itemkv"], ckpt_pairs[0][3], item_ids, device, ckpt_pairs[0][2]
        )
        sweep_rows.append({"label": "itemkv", "rows": rows})
    results["taylor_sweep"] = sweep_rows

    print("=== Stale table ablation ===")
    if os.path.isfile(ckpt_pairs[0][3]) and os.path.isfile(ckpt_pairs[0][2]):
        results["stale_ablation"] = stale_table_ablation(
            configs["itemkv"], ckpt_pairs[0][3], ckpt_pairs[0][2], device
        )

    print("=== Attention by position ===")
    model_itemkv, _ = load_hstu_from_gin(configs["itemkv"], ckpt_pairs[0][3], device)
    results["attention"] = attention_by_position(model_itemkv, device)

    # per-epoch synthetic emb step from ep1→ep100
    if drift_rows and "itemkv" in drift_rows[0]["label"]:
        s = drift_rows[0]["stats"]
        results["per_epoch_synthetic"] = {
            "note": "emb_rel_mean/99 as synthetic single-epoch relative emb change",
            "synthetic_emb_rel_per_epoch": s["emb_rel_mean"] / 99,
            "taylor_k_rel_err_at_full_delta": s["taylor_k_rel_err_mean"],
        }

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    import csv

    if drift_rows:
        with open(os.path.join(out_dir, "drift_pairs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(drift_rows[0]["stats"].keys()) + ["label"])
            w.writeheader()
            for row in drift_rows:
                w.writerow({"label": row["label"], **row["stats"]})

    if sweep_rows:
        with open(os.path.join(out_dir, "taylor_sweep.csv"), "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["label", "scale", "taylor_k_rel_err_mean", "taylor_k_rel_err_p95", "delta_emb_l2_mean"]
            )
            w.writeheader()
            for block in sweep_rows:
                for r in block["rows"]:
                    w.writerow({"label": block["label"], **r})

    if results.get("attention"):
        with open(os.path.join(out_dir, "attention_by_position.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["position", "mean_attn_from_pos0"])
            for p, m in zip(
                results["attention"]["position"],
                results["attention"]["mean_attn_from_pos0"],
            ):
                w.writerow([p, m])

    plot_all(results, out_dir)
    print(f"Done. Results: {out_dir}")


if __name__ == "__main__":
    main()
