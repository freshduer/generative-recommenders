#!/usr/bin/env python3
"""
Train a small Δu sidecar to correct true-KV user embedding direction toward oracle.

Data: reconstruct from sharp resume.pt emb_snaps (no burn-in).
Features: history Δe = e_now[item] - e_birth[item] pooled (recency buckets).
Loss: cosine-to-oracle + head score L1 on oracle top-M + residual L2.
Eval: angle / Top10 overlap / NDCG@10 before vs after on held-out users.
"""

from __future__ import annotations

import argparse
import importlib.util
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
import torch.nn as nn
import torch.nn.functional as F

_spath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
_spec = importlib.util.spec_from_file_location("kr_truekv_stat", _spath)
assert _spec and _spec.loader
_s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s)

_ppath = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_pspec = importlib.util.spec_from_file_location("fresh_pipe", _ppath)
assert _pspec and _pspec.loader
_p = importlib.util.module_from_spec(_pspec)
_pspec.loader.exec_module(_p)

_npath = os.path.join(REPO_ROOT, "scripts", "plot_true_kv_ndcg.py")
_nspec = importlib.util.spec_from_file_location("ndcg_mod", _npath)
assert _nspec and _nspec.loader
_n = importlib.util.module_from_spec(_nspec)
_nspec.loader.exec_module(_n)

build_hstu = _s.build_hstu
encode_with_emb = _s.encode_with_emb
set_seed = _s.set_seed
load_stationary_protocol = _s.load_stationary_protocol
safe_load_checkpoint = _s.safe_load_checkpoint
batch_from_visits = _s.batch_from_visits
encode_prefill_cache = _s.encode_prefill_cache
encode_append_tokens_true_kv = _s.encode_append_tokens_true_kv

MLPSidecar = _p.MLPSidecar
history_delta_features = _p.history_delta_features
apply_correction = _p.apply_correction
normalize_t = _p.normalize_t

ndcg_at_k = _n.ndcg_at_k
overlap_at_k = _n.overlap_at_k


def _angle_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    c = (normalize_t(a) * normalize_t(b)).sum(-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(c))


def _birth_emb_table(
    emb_snaps: List[torch.Tensor], ids: torch.Tensor, lengths: torch.Tensor, visit_len: int
) -> torch.Tensor:
    """
    For each position, look up embedding from the snap at the visit that wrote it.
    Returns [B, N, D] birth embeddings (0 on pads).
    """
    B, N = ids.shape
    device = ids.device
    D = emb_snaps[0].shape[-1]
    out = torch.zeros(B, N, D, device=device, dtype=emb_snaps[0].dtype)
    for b in range(B):
        L = int(lengths[b].item())
        for t in range(L):
            visit_t = t // visit_len
            item = int(ids[b, t].item())
            out[b, t] = emb_snaps[visit_t][item].to(device)
    return out


def _birth_emb_table_fast(
    emb_snaps: List[torch.Tensor], ids: torch.Tensor, lengths: torch.Tensor, visit_len: int
) -> torch.Tensor:
    """Vectorized birth emb: stack snaps [V, Vocab, D], index by visit_id per position."""
    device = ids.device
    snaps = torch.stack([e.to(device) for e in emb_snaps], dim=0)  # [V, Voc, D]
    B, N = ids.shape
    positions = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    visit_ids = (positions // visit_len).clamp(max=snaps.size(0) - 1)
    valid = positions < lengths.unsqueeze(1)
    # snaps[visit, item]
    gathered = snaps[visit_ids, ids.clamp(min=0)]
    return gathered * valid.unsqueeze(-1).to(gathered.dtype)


@torch.no_grad()
def collect_transitions(
    model,
    probe_uids: List[int],
    visits_by_user: Dict[int, List],
    emb_snaps: List[torch.Tensor],
    visit_len: int,
    n_visits: int,
    max_seq: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Rebuild true-kv vs oracle per visit; return CPU tensors."""
    us_old: List[torch.Tensor] = []
    us_new: List[torch.Tensor] = []
    feats: List[torch.Tensor] = []
    visits_out: List[torch.Tensor] = []
    user_idx: List[torch.Tensor] = []
    embs_for_score: List[torch.Tensor] = []  # emb snap index per sample

    cache = None
    cur_lengths = None
    uid_to_i = {u: i for i, u in enumerate(probe_uids)}

    for v in range(n_visits):
        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _ = batch_from_visits(visits_now, max_seq, device)
        emb = emb_snaps[v].to(device)

        if v == 0:
            u_kv, cache = encode_prefill_cache(model, ids, lens, ts, emb)
            cur_lengths = lens.clone()
            continue  # no drift yet

        start_len = int(cur_lengths[0].item())
        end_len = int(lens[0].item())
        u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
            model, cache, cur_lengths, ids, ts, emb,
            start_len=start_len, end_len=end_len,
        )
        u_ora = encode_with_emb(model, ids, lens, ts, emb)

        # Δe features vs birth snap (CPU-friendly: snaps stay on CPU)
        ids_cpu = ids.cpu()
        lens_cpu = lens.cpu()
        e_now = emb.cpu()[ids_cpu]
        e_birth = _birth_emb_table_fast(
            [e.cpu() for e in emb_snaps], ids_cpu, lens_cpu, visit_len
        )
        delta = e_now - e_birth
        feat = history_delta_features(delta, lens_cpu)

        us_old.append(normalize_t(u_kv.float()).cpu())
        us_new.append(normalize_t(u_ora.float()).cpu())
        feats.append(feat.float())
        B = ids.shape[0]
        visits_out.append(torch.full((B,), v, dtype=torch.long))
        user_idx.append(torch.arange(B, dtype=torch.long))
        embs_for_score.append(torch.full((B,), v, dtype=torch.long))
        print(
            f"  collected visit={v} angle={float(_angle_deg(u_kv, u_ora).mean()):.3f} "
            f"cos={float((normalize_t(u_kv)*normalize_t(u_ora)).sum(-1).mean()):.6f}",
            flush=True,
        )
        del e_now, e_birth, delta, feat, u_ora
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "u_old": torch.cat(us_old),
        "u_new": torch.cat(us_new),
        "feat": torch.cat(feats),
        "visit": torch.cat(visits_out),
        "user_i": torch.cat(user_idx),
        "emb_i": torch.cat(embs_for_score),
        "n_probe": len(probe_uids),
    }


def head_score_loss(
    u_hat: torch.Tensor,
    u_ora: torch.Tensor,
    emb: torch.Tensor,
    top_m: int = 50,
) -> torch.Tensor:
    """L1 on scores over union of oracle/stale is expensive; use oracle top-M only."""
    catalog = normalize_t(emb[1:])
    so = normalize_t(u_ora) @ catalog.T
    sh = normalize_t(u_hat) @ catalog.T
    idx = so.topk(min(top_m, catalog.size(0)), dim=-1).indices
    so_h = so.gather(1, idx)
    sh_h = sh.gather(1, idx)
    return (so_h - sh_h).abs().mean()


def train_sidecar(
    data: Dict[str, torch.Tensor],
    emb_snaps: List[torch.Tensor],
    train_users: np.ndarray,
    val_users: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    hidden: int,
    w_score: float,
    w_res: float,
) -> nn.Module:
    feat_dim = data["feat"].shape[1]
    dim = data["u_old"].shape[1]
    model = MLPSidecar(dim + feat_dim, dim, hidden=hidden).to(device)
    # near-zero init last layer → start as identity correction
    with torch.no_grad():
        last = model.net[-1]
        last.weight.zero_()
        last.bias.zero_()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def mask_users(users: np.ndarray) -> torch.Tensor:
        m = torch.zeros(data["u_old"].shape[0], dtype=torch.bool)
        for ui in users:
            m |= data["user_i"] == int(ui)
        return m

    tr = mask_users(train_users)
    va = mask_users(val_users)
    assert int(tr.sum()) > 0 and int(va.sum()) > 0

    best_state = None
    best_val = -1e9
    for ep in range(epochs):
        model.train()
        idx = torch.where(tr)[0][torch.randperm(int(tr.sum()))]
        losses = []
        for s in range(0, idx.numel(), 128):
            b = idx[s : s + 128]
            u_old = data["u_old"][b].to(device)
            u_new = data["u_new"][b].to(device)
            feat = data["feat"][b].to(device)
            emb_i = data["emb_i"][b]
            residual = model(u_old, feat)
            u_hat = apply_correction(u_old, residual)
            loss_cos = (1.0 - (u_hat * u_new).sum(-1)).mean()
            # score loss per unique emb snap in batch
            loss_sc = torch.zeros((), device=device)
            for ei in emb_i.unique().tolist():
                sel = emb_i == ei
                if int(sel.sum()) == 0:
                    continue
                emb = emb_snaps[int(ei)].to(device)
                loss_sc = loss_sc + head_score_loss(
                    u_hat[sel], u_new[sel], emb, top_m=50
                )
            loss_sc = loss_sc / max(1, emb_i.unique().numel())
            loss_res = residual.pow(2).mean()
            loss = loss_cos + w_score * loss_sc + w_res * loss_res
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            u_old = data["u_old"][va].to(device)
            u_new = data["u_new"][va].to(device)
            feat = data["feat"][va].to(device)
            u_hat = apply_correction(u_old, model(u_old, feat))
            val_cos = float((u_hat * u_new).sum(-1).mean())
            val_ang = float(_angle_deg(u_hat, u_new).mean())
            stale_ang = float(_angle_deg(u_old, u_new).mean())
        print(
            f"  [ep {ep+1}/{epochs}] loss={np.mean(losses):.4f} "
            f"val_cos={val_cos:.6f} val_ang={val_ang:.3f} (stale_ang={stale_ang:.3f})",
            flush=True,
        )
        score = val_cos - 0.01 * val_ang
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def eval_per_visit(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    emb_snaps: List[torch.Tensor],
    eval_users: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    rows = []
    for v in sorted(data["visit"].unique().tolist()):
        m = data["visit"] == v
        for ui in eval_users:
            m = m  # keep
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
            n10g, n10b = ndcg_at_k(u.cpu(), u_new.cpu(), emb, k=10)
            n100g, n100b = ndcg_at_k(u.cpu(), u_new.cpu(), emb, k=100)
            cat = F.normalize(emb[1:].float(), dim=-1)
            top_u = (F.normalize(u.float().cpu(), dim=-1) @ cat.T).topk(10, -1).indices
            top_o = (F.normalize(u_new.float().cpu(), dim=-1) @ cat.T).topk(10, -1).indices
            ov = float(
                np.mean(
                    [
                        overlap_at_k(top_u[i].tolist(), top_o[i].tolist())
                        for i in range(top_u.shape[0])
                    ]
                )
            )
            return {
                "cosine": float((normalize_t(u) * normalize_t(u_new)).sum(-1).mean().cpu()),
                "angle_deg": float(_angle_deg(u, u_new).mean().cpu()),
                "top10_overlap": ov,
                "ndcg10_graded": n10g,
                "ndcg10_binary": n10b,
                "ndcg100_graded": n100g,
                "ndcg100_binary": n100b,
            }

        stale = pack(u_old)
        corr = pack(u_hat)
        rows.append({"visit": int(v), "n": int(m.sum()), "stale": stale, "corrected": corr})
        print(
            f"  eval v{v}: ang {stale['angle_deg']:.3f}→{corr['angle_deg']:.3f} "
            f"ndcg10 {stale['ndcg10_graded']:.4f}→{corr['ndcg10_graded']:.4f} "
            f"ov {stale['top10_overlap']:.4f}→{corr['top10_overlap']:.4f}",
            flush=True,
        )
    return rows


def plot_results(out_dir: str, rows: List[Dict[str, Any]], title: str) -> None:
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    xs = [r["visit"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    # angle
    ax = axes[0]
    ax.plot(xs, [r["stale"]["angle_deg"] for r in rows], "o--", label="true_kv")
    ax.plot(xs, [r["corrected"]["angle_deg"] for r in rows], "s-", label="sidecar")
    ax.set_xlabel("visit")
    ax.set_ylabel("angle to oracle (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}: angle recovery")

    ax = axes[1]
    ax.plot(xs, [r["stale"]["ndcg10_graded"] for r in rows], "o--", label="true_kv")
    ax.plot(xs, [r["corrected"]["ndcg10_graded"] for r in rows], "s-", label="sidecar")
    ax.plot(xs, [1.0] * len(xs), "k-", lw=1, alpha=0.5)
    ax.set_ylim(0.7, 1.02)
    ax.set_xlabel("visit")
    ax.set_ylabel("NDCG@10 graded")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}: NDCG@10")

    ax = axes[2]
    ax.plot(xs, [r["stale"]["top10_overlap"] for r in rows], "o--", label="true_kv")
    ax.plot(xs, [r["corrected"]["top10_overlap"] for r in rows], "s-", label="sidecar")
    ax.plot(xs, [1.0] * len(xs), "k-", lw=1, alpha=0.5)
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("visit")
    ax.set_ylabel("Top10 overlap")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"{title}: Top10 overlap")

    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "H_sidecar_angle_ndcg_overlap.png"), dpi=150)
    plt.close(fig)

    # Motivation plot: monotonic-ish relationship between angle and NDCG.
    # (Sorted by angle to visually highlight monotonicity.)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    fig.subplots_adjust(wspace=0.28)

    xs_angle_stale = np.array([r["stale"]["angle_deg"] for r in rows], dtype=np.float64)
    xs_angle_corr = np.array([r["corrected"]["angle_deg"] for r in rows], dtype=np.float64)
    ndcg10_stale = np.array([r["stale"]["ndcg10_graded"] for r in rows], dtype=np.float64)
    ndcg10_corr = np.array([r["corrected"]["ndcg10_graded"] for r in rows], dtype=np.float64)

    def _plot_sorted(ax, x: np.ndarray, y: np.ndarray, color: str, label: str) -> None:
        order = np.argsort(x)
        ax.plot(x[order], y[order], "-", color=color, lw=1.6, alpha=0.9, label=label)
        ax.scatter(x[order], y[order], s=18, color=color, alpha=0.65)

    # left: NDCG@10
    ax = axes[0]
    _plot_sorted(ax, xs_angle_stale, ndcg10_stale, "C0", "true_kv ndcg@10")
    _plot_sorted(ax, xs_angle_corr, ndcg10_corr, "C1", "sidecar ndcg@10")
    ax.set_title("NDCG@10 vs user angle (sorted by angle)")
    ax.set_xlabel("angle to oracle (deg)")
    ax.set_ylabel("NDCG@10 (graded)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # right: NDCG@100 (if present)
    ax = axes[1]
    if "ndcg100_graded" in rows[0]["stale"] and "ndcg100_graded" in rows[0]["corrected"]:
        ndcg100_stale = np.array(
            [r["stale"]["ndcg100_graded"] for r in rows], dtype=np.float64
        )
        ndcg100_corr = np.array(
            [r["corrected"]["ndcg100_graded"] for r in rows], dtype=np.float64
        )
        _plot_sorted(ax, xs_angle_stale, ndcg100_stale, "C0", "true_kv ndcg@100")
        _plot_sorted(ax, xs_angle_corr, ndcg100_corr, "C1", "sidecar ndcg@100")
        ax.set_title("NDCG@100 vs user angle (sorted by angle)")
        ax.set_xlabel("angle to oracle (deg)")
        ax.set_ylabel("NDCG@100 (graded)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    else:
        ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "H_angle_ndcg_monotonic.png"), dpi=160)
    plt.close(fig)

    last = rows[-1]
    labels = ["angle↓", "NDCG@10↑", "overlap↑"]
    stale_v = [
        last["stale"]["angle_deg"],
        last["stale"]["ndcg10_graded"],
        last["stale"]["top10_overlap"],
    ]
    corr_v = [
        last["corrected"]["angle_deg"],
        last["corrected"]["ndcg10_graded"],
        last["corrected"]["top10_overlap"],
    ]
    # normalize angle to 0-1 recovery view for bar: show raw in text; use two groups
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, lab, s, c, ylim in zip(
        axes,
        ["angle (deg)", "NDCG@10 graded", "Top10 overlap"],
        stale_v,
        corr_v,
        [(0, max(6, s * 1.2)), (0.7, 1.02), (0.5, 1.02)],
    ):
        ax.bar([0, 1], [s, c], color=["C1", "C0"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["true_kv", "sidecar"])
        ax.set_ylabel(lab)
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_title(f"visit{last['visit']}")
    fig.suptitle(f"{title}: last-visit correction")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "H_sidecar_last_visit.png"), dpi=150)
    plt.close(fig)


def run_dataset(
    name: str,
    resume_path: str,
    setup_path: str,
    output_dir: str,
    device: torch.device,
    is_ml1m: bool,
    epochs: int,
    lr: float,
    hidden: int,
) -> None:
    with open(setup_path) as f:
        setup = json.load(f)
    args = setup["args"]
    set_seed(int(args.get("seed", 20260727)))

    ck = torch.load(resume_path, map_location="cpu")
    emb_snaps = [t.float().contiguous() for t in ck["emb_snaps"]]

    if is_ml1m:
        _ml_path = os.path.join(REPO_ROOT, "scripts", "run_ml1m_true_kv_stationary.py")
        _ml_spec = importlib.util.spec_from_file_location("ml1m_truekv", _ml_path)
        assert _ml_spec and _ml_spec.loader
        _ml = importlib.util.module_from_spec(_ml_spec)
        _ml_spec.loader.exec_module(_ml)
        seq_csv = args.get("seq_csv") or (args.get("log_paths") or [None])[0]
        meta, _, visits_by_user = _ml.load_ml1m_stationary_protocol(
            [seq_csv], 10**9, _ml.ML1M_MAX_ITEM_ID, 1,
            args["max_seq_len"], args["visit_len"], args["n_visits"],
            args["n_probe"], args.get("prefixes_per_user", 16),
            args.get("min_probe_tokens", 201),
        )
        safe_load = _ml.safe_load_checkpoint_ml1m
    else:
        meta, _, visits_by_user = load_stationary_protocol(
            args["log_paths"], args["max_users"], args["max_items"],
            args["min_item_freq"], args["max_seq_len"], args["visit_len"],
            args["n_visits"], args["n_probe"], args.get("prefixes_per_user", 48),
            args.get("min_probe_tokens", 201),
        )
        safe_load = safe_load_checkpoint

    probe_uids = meta["probe_user_ids"]
    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args["max_seq_len"],
        dim=args.get("dim", 50),
        n_blocks=args.get("n_blocks", 5),
        dropout=args.get("dropout", 0.2),
    ).to(device)
    safe_load(model, os.path.abspath(args["checkpoint"]), device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print("=== collect transitions ===", flush=True)
    data = collect_transitions(
        model, probe_uids, visits_by_user, emb_snaps,
        int(args["visit_len"]), int(args["n_visits"]), int(args["max_seq_len"]), device,
    )
    del model
    torch.cuda.empty_cache()

    n_probe = data["n_probe"]
    rng = np.random.default_rng(int(args.get("seed", 20260727)))
    users = np.arange(n_probe)
    rng.shuffle(users)
    n_val = max(8, n_probe // 5)
    val_users = users[:n_val]
    train_users = users[n_val:]
    print(f"train_users={len(train_users)} val_users={len(val_users)}", flush=True)

    print("=== train sidecar ===", flush=True)
    sidecar = train_sidecar(
        data, emb_snaps, train_users, val_users, device,
        epochs=epochs, lr=lr, hidden=hidden, w_score=0.5, w_res=1e-3,
    )

    print("=== eval held-out users ===", flush=True)
    rows = eval_per_visit(sidecar, data, emb_snaps, val_users, device)

    os.makedirs(output_dir, exist_ok=True)
    torch.save(sidecar.state_dict(), os.path.join(output_dir, "sidecar.pt"))
    out = {
        "dataset": name,
        "train_users": train_users.tolist(),
        "val_users": val_users.tolist(),
        "epochs": epochs,
        "lr": lr,
        "hidden": hidden,
        "per_visit": rows,
    }
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    plot_results(output_dir, rows, name)
    last = rows[-1]
    print(
        json.dumps(
            {
                "last_visit": last["visit"],
                "stale": last["stale"],
                "corrected": last["corrected"],
            },
            indent=2,
        ),
        flush=True,
    )
    print("DONE", output_dir, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["kuairand", "ml1m", "both"], default="kuairand")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256)
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    jobs = []
    if args.dataset in ("kuairand", "both"):
        jobs.append(
            (
                "KuaiRand",
                "results/freshness_sidecar/kuairand_true_kv_trainer_serving_sharp/resume.pt",
                "results/freshness_sidecar/kuairand_true_kv_trainer_serving_sharp/setup.json",
                "results/freshness_sidecar/kuairand_true_kv_angle_sidecar",
                False,
            )
        )
    if args.dataset in ("ml1m", "both"):
        jobs.append(
            (
                "ML-1M",
                "results/freshness_sidecar/ml1m_true_kv_trainer_serving_sharp/resume.pt",
                "results/freshness_sidecar/ml1m_true_kv_trainer_serving_sharp/setup.json",
                "results/freshness_sidecar/ml1m_true_kv_angle_sidecar",
                True,
            )
        )
    for name, resume, setup, out, is_ml in jobs:
        print(f"######## {name} ########", flush=True)
        run_dataset(
            name, resume, setup, out, device, is_ml,
            epochs=args.epochs, lr=args.lr, hidden=args.hidden,
        )


if __name__ == "__main__":
    main()
