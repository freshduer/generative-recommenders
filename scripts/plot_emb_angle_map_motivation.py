#!/usr/bin/env python3
"""
Paper motivation (correct framing):

  Embedding refresh induces a *structured* drift of user representations; that
  drift is *approximable* by a lightweight residual map

      Δu ≈ f(u_stale, φ(Δe_history))
      û  = normalize(u_stale + Δu)

Do NOT claim high R² for regressing the scalar angle from pooled Δe features.
Scalar-angle R² is kept only as a negative-control appendix metric.

Main paper figure (M0):
  (a) population mean angle vs mix ratio α  — e(α)=e0+α(et−e0), nearly linear on α∈[0,1]
  (b) held-out angle after residual correction — learnable map reduces angle

Supporting:
  M1_residual_recovery_hist.png
  M2_residual_angle_bars.png
  M3_appendix_scalar_angle_r2.png   (why NOT to regress scalar angle)
  motivation.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)

_ppath = os.path.join(REPO_ROOT, "scripts", "run_freshness_sidecar_pipeline.py")
_pspec = importlib.util.spec_from_file_location("fresh_pipe", _ppath)
assert _pspec and _pspec.loader
_p = importlib.util.module_from_spec(_pspec)
_pspec.loader.exec_module(_p)

load_hstu = _p.load_hstu
load_embedding_table = _p.load_embedding_table
encode_with_embedding = _p.encode_with_embedding
history_delta_features = _p.history_delta_features
set_seed = _p.set_seed


def angle_deg_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    c = np.clip((a * b).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def linreg_r2(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Return (r2, slope, intercept) for y ≈ slope*x + intercept."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x.mean(), y.mean()
    var = float(((x - xm) ** 2).sum())
    if var < 1e-18:
        return 0.0, 0.0, float(ym)
    slope = float(((x - xm) * (y - ym)).sum() / var)
    intercept = float(ym - slope * xm)
    pred = slope * x + intercept
    return r2_score(y, pred), slope, intercept


@torch.no_grad()
def collect(
    model,
    emb0: torch.Tensor,
    emb_t: torch.Tensor,
    loader,
    device: torch.device,
    max_batches: int,
) -> Dict[str, np.ndarray]:
    us_old: List[np.ndarray] = []
    us_new: List[np.ndarray] = []
    feats: List[np.ndarray] = []
    for i, row in enumerate(loader):
        if i >= max_batches:
            break
        seq_features, _, _ = movielens_seq_features_from_row(
            row,
            device=device.index if device.type == "cuda" else device,
            max_output_length=11,
        )
        ids = seq_features.past_ids
        lengths = seq_features.past_lengths
        payloads = seq_features.past_payloads
        u_old = encode_with_embedding(model, emb0, ids, lengths, payloads)
        u_new = encode_with_embedding(model, emb_t, ids, lengths, payloads)
        delta = emb_t.to(device)[ids] - emb0.to(device)[ids]
        feat = history_delta_features(delta, lengths)
        us_old.append(u_old.float().cpu().numpy())
        us_new.append(u_new.float().cpu().numpy())
        feats.append(feat.float().cpu().numpy())
        if (i + 1) % 5 == 0:
            print(f"  collected batch {i+1}/{max_batches}", flush=True)
    return {
        "u_old": np.concatenate(us_old),
        "u_new": np.concatenate(us_new),
        "feat": np.concatenate(feats),
    }


def standardize_fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x.mean(0, keepdims=True)
    std = np.maximum(x.std(0, keepdims=True), 1e-6)
    return mean, std


def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    if y.ndim == 1:
        y = y[:, None]
        squeeze = True
    else:
        squeeze = False
    coef = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)
    return coef[:, 0] if squeeze else coef


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def apply_residual(u_old: np.ndarray, du: np.ndarray) -> np.ndarray:
    u = u_old + du
    return u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)


def train_mlp_du(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    u_old_va: np.ndarray,
    u_new_va: np.ndarray,
    device: torch.device,
    epochs: int = 120,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
) -> Tuple[ResidualMLP, Dict[str, float]]:
    """Train residual MLP; early-stop on held-out mean angle to oracle."""
    model = ResidualMLP(x_tr.shape[1], y_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.from_numpy(x_tr).float().to(device)
    yt = torch.from_numpy(y_tr).float().to(device)
    xv = torch.from_numpy(x_va).float().to(device)
    best = None
    best_ang = float("inf")
    for _ in range(epochs):
        model.train()
        pred = model(xt)
        loss = ((pred - yt) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            du = model(xv).cpu().numpy()
        ang = float(angle_deg_np(apply_residual(u_old_va, du), u_new_va).mean())
        if ang < best_ang:
            best_ang = ang
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best is not None
    model.load_state_dict(best)
    model.eval()
    return model, {"val_angle_after_corr": best_ang}


def fit_ridge_residual(
    xs_tr: np.ndarray,
    xs_va: np.ndarray,
    du_tr: np.ndarray,
    u_old_va: np.ndarray,
    u_new_va: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    best_lam, best_ang, best_coef = 1.0, float("inf"), None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        coef = ridge(xs_tr, du_tr, lam)
        ang = float(
            angle_deg_np(apply_residual(u_old_va, xs_va @ coef), u_new_va).mean()
        )
        if ang < best_ang:
            best_ang, best_lam, best_coef = ang, lam, coef
    assert best_coef is not None
    return best_coef, best_lam, best_ang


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
        "--snap-dir",
        default="results/freshness_sidecar/emb_angle_sensitivity/emb_snapshots",
    )
    p.add_argument(
        "--sensitivity-json",
        default="results/freshness_sidecar/emb_angle_sensitivity/sensitivity.json",
    )
    p.add_argument(
        "--output-dir",
        default="results/freshness_sidecar/emb_angle_map_motivation",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260810)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=40)
    p.add_argument("--mlp-epochs", type=int, default=150)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    emb0 = load_embedding_table(os.path.join(args.snap_dir, "E000.pt"))
    snaps = sorted(
        f for f in os.listdir(args.snap_dir) if f.startswith("E") and f.endswith(".pt")
    )
    emb_t = load_embedding_table(os.path.join(args.snap_dir, snaps[-1]))
    print(f"E0=E000 Et={snaps[-1]} device={device}", flush=True)

    model, dataset = load_hstu(args.gin, args.anchor_checkpoint, device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    loader = torch.utils.data.DataLoader(
        dataset.eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    print("=== collect ===", flush=True)
    data = collect(model, emb0, emb_t, loader, device, args.max_batches)
    u_old, u_new, feat = data["u_old"], data["u_new"], data["feat"]
    angle = angle_deg_np(u_old, u_new)
    du = u_new - u_old
    n = u_old.shape[0]
    print(f"n={n} feat_dim={feat.shape[1]} mean_angle={angle.mean():.4f}", flush=True)

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    n_tr = int(0.6 * n)
    n_va = int(0.2 * n)
    tr, va, te = idx[:n_tr], idx[n_tr : n_tr + n_va], idx[n_tr + n_va :]

    # ---- primary: residual map (u_stale, feat) → Δu ----
    x_in = np.concatenate([u_old, feat], 1)
    x_mean, x_std = standardize_fit(x_in[tr])
    xs = (x_in - x_mean) / x_std
    xs_tr = np.concatenate([xs[tr], np.ones((len(tr), 1))], 1)
    xs_va = np.concatenate([xs[va], np.ones((len(va), 1))], 1)
    xs_te = np.concatenate([xs[te], np.ones((len(te), 1))], 1)

    coef_u, lam_u, val_ang_lin = fit_ridge_residual(
        xs_tr, xs_va, du[tr], u_old[va], u_new[va]
    )
    u_lin = apply_residual(u_old[te], xs_te @ coef_u)
    ang_stale_te = angle[te]
    ang_lin_corr = angle_deg_np(u_lin, u_new[te])
    cos_lin = float((u_lin * u_new[te]).sum(-1).mean())
    print(
        f"linear Δu: lam={lam_u} val_ang={val_ang_lin:.4f} "
        f"test {ang_stale_te.mean():.4f}→{ang_lin_corr.mean():.4f}",
        flush=True,
    )

    mlp_du, mlp_stats = train_mlp_du(
        xs[tr],
        du[tr],
        xs[va],
        u_old[va],
        u_new[va],
        device,
        epochs=args.mlp_epochs,
    )
    with torch.no_grad():
        du_mlp_te = mlp_du(torch.from_numpy(xs[te]).float().to(device)).cpu().numpy()
    u_mlp = apply_residual(u_old[te], du_mlp_te)
    ang_mlp_corr = angle_deg_np(u_mlp, u_new[te])
    cos_mlp = float((u_mlp * u_new[te]).sum(-1).mean())
    print(
        f"mlp Δu: val_ang={mlp_stats['val_angle_after_corr']:.4f} "
        f"test {ang_stale_te.mean():.4f}→{ang_mlp_corr.mean():.4f}",
        flush=True,
    )

    # ---- negative control: scalar angle from feat(Δe) ----
    f_mean, f_std = standardize_fit(feat[tr])
    xf = (feat - f_mean) / f_std
    xf_tr = np.concatenate([xf[tr], np.ones((len(tr), 1))], 1)
    xf_va = np.concatenate([xf[va], np.ones((len(va), 1))], 1)
    xf_te = np.concatenate([xf[te], np.ones((len(te), 1))], 1)
    best_lam_a, best_r2_a, coef_a = 1.0, -1e9, None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        coef = ridge(xf_tr, angle[tr], lam)
        score = r2_score(angle[va], xf_va @ coef)
        if score > best_r2_a:
            best_r2_a, best_lam_a, coef_a = score, lam, coef
    assert coef_a is not None
    ang_lin_pred = xf_te @ coef_a
    ang_lin_r2 = r2_score(angle[te], ang_lin_pred)
    print(
        f"[neg-control] scalar angle R2: val={best_r2_a:.4f} test={ang_lin_r2:.4f}",
        flush=True,
    )

    # ---- population linearity from sensitivity.json ----
    pop_r2_alpha = None
    pop_r2_norm = None
    r2_fit_alpha = None
    mag = None
    if os.path.isfile(args.sensitivity_json):
        with open(args.sensitivity_json) as f:
            sens = json.load(f)
        mag = sens["magnitude"]
        # Reframe α∈[0,1] as drift FROM oracle: larger ‖e_t−e_α‖ → larger angle.
        # e_α = e_0 + α(e_t−e_0) ⇒ ‖e_t−e_α‖ = (1−α)‖Δe‖, starts at 0 when α=1.
        mag01 = [r for r in mag if 0.0 <= float(r["alpha"]) <= 1.0]
        alphas = np.array([r["alpha"] for r in mag01], dtype=np.float64)
        angs = np.array([r["angle_deg_mean"] for r in mag01], dtype=np.float64)
        norms = np.array([r["mean_abs_delta_norm"] for r in mag01], dtype=np.float64)
        drift_from_oracle = norms.max() - norms  # ≈ (1-α)·‖Δe‖
        pop_r2_alpha, _, _ = linreg_r2(1.0 - alphas, angs)
        pop_r2_norm, _, _ = linreg_r2(drift_from_oracle, angs)
        r2_fit_alpha, _, _ = linreg_r2(alphas, angs)
        print(
            f"population linearity α∈[0,1]: R2(angle~drift)={pop_r2_norm:.4f} "
            f"R2(angle~1-α)={pop_r2_alpha:.4f}",
            flush=True,
        )

    rec_lin = 1.0 - float(ang_lin_corr.mean()) / max(float(ang_stale_te.mean()), 1e-9)
    rec_mlp = 1.0 - float(ang_mlp_corr.mean()) / max(float(ang_stale_te.mean()), 1e-9)

    # ========== plots ==========
    # M0 paper motivation: structured + residual learnable
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    if mag is not None:
        # Mix ratio α: e(α)=e0+α(et−e0) on all history positions.
        # α=0 fully stale (max angle); α=1 fully fresh (angle≈0).
        mag01 = [r for r in mag if 0.0 <= float(r["alpha"]) <= 1.0]
        alphas01 = np.array([r["alpha"] for r in mag01], dtype=np.float64)
        angs01 = np.array([r["angle_deg_mean"] for r in mag01], dtype=np.float64)
        order = np.argsort(alphas01)
        x_a, y_a = alphas01[order], angs01[order]
        r2_a, slope_a, intercept_a = linreg_r2(x_a, y_a)
        axes[0].plot(x_a, y_a, "o-", lw=2.2, color="C0", markersize=6, label="measured")
        x_line = np.linspace(0.0, 1.0, 50)
        axes[0].plot(
            x_line,
            slope_a * x_line + intercept_a,
            color="C0",
            ls=":",
            lw=1.6,
            alpha=0.85,
            label=f"linear fit  $R^2$={r2_a:.3f}",
        )
        axes[0].legend(fontsize=8, loc="upper right")
        axes[0].set_xlabel(r"item-emb mix ratio $\alpha$  ($e(\alpha)=e_0+\alpha(e_t-e_0)$)")
        axes[0].set_ylabel("mean user angle to oracle [deg]")
        axes[0].set_title(r"(a) Larger $\alpha$ (more fresh emb) → smaller user angle")
        axes[0].set_xlim(0.0, 1.0)
        axes[0].set_ylim(bottom=0.0)
        axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "sensitivity.json missing", ha="center", va="center")
        axes[0].set_axis_off()

    # Paper panel: only the successful lightweight map (linear residual).
    # MLP stays in supporting plots / json; it is not the motivation claim.
    labels = ["stale\n(no correction)", "lightweight\nresidual map"]
    vals = [float(ang_stale_te.mean()), float(ang_lin_corr.mean())]
    colors = ["#d97706", "#2563eb"]
    bars = axes[1].bar(labels, vals, color=colors, width=0.55)
    notes = [f"{vals[0]:.3f}", f"{vals[1]:.3f}\nangle ↓{100 * rec_lin:.0f}%"]
    for b, note in zip(bars, notes):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(vals) * 0.02,
            note,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[1].set_ylabel("held-out mean angle to oracle [deg]")
    axes[1].set_title(r"(b) Learnable residual: $(u,\phi(\Delta e))\rightarrow\Delta u$")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].set_ylim(0, max(vals) * 1.28)

    fig.suptitle(
        "Motivation: Δe→user drift is structured and residual-approximable",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "M0_paper_motivation_two_panel.png"), dpi=220)
    plt.close(fig)

    # M1: recovery histogram (stale vs best residual)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    bins = np.linspace(0, max(float(ang_stale_te.max()), 1e-3), 40)
    ax.hist(
        ang_stale_te,
        bins=bins,
        alpha=0.55,
        label=f"stale (mean={ang_stale_te.mean():.3f}°)",
        color="#d97706",
        density=True,
    )
    ax.hist(
        ang_lin_corr,
        bins=bins,
        alpha=0.55,
        label=f"linear Δu (mean={ang_lin_corr.mean():.3f}°, {rec_lin:+.0%})",
        color="#2563eb",
        density=True,
    )
    ax.hist(
        ang_mlp_corr,
        bins=bins,
        alpha=0.40,
        label=f"MLP Δu (mean={ang_mlp_corr.mean():.3f}°, {rec_mlp:+.0%})",
        color="#059669",
        density=True,
    )
    ax.set_xlabel("angle to oracle [deg]")
    ax.set_ylabel("density")
    ax.set_title("Held-out angle distribution after residual correction")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "M1_residual_recovery_hist.png"), dpi=200)
    plt.close(fig)

    # M2: bar-only (same story as paper panel b)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    labels2 = ["stale\n(no correction)", "lightweight\nresidual map"]
    vals2 = [float(ang_stale_te.mean()), float(ang_lin_corr.mean())]
    bars = ax.bar(labels2, vals2, color=["#d97706", "#2563eb"], width=0.55)
    for b, note in zip(
        bars, [f"{vals2[0]:.3f}", f"{vals2[1]:.3f}\nangle ↓{100 * rec_lin:.0f}%"]
    ):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(vals2) * 0.02,
            note,
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("held-out mean angle to oracle [deg]")
    ax.set_title("Residual map reduces user-angle drift")
    ax.set_ylim(0, max(vals2) * 1.28)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "M2_residual_angle_bars.png"), dpi=200)
    plt.close(fig)

    # M3 appendix: scalar-angle regression is a weak / wrong target
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.scatter(angle[te], ang_lin_pred, s=8, alpha=0.35, c="C0")
    lim = max(float(angle[te].max()), float(ang_lin_pred.max()), 1e-3) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("true angle(u_stale, u_oracle) [deg]")
    ax.set_ylabel(r"predicted angle from $\phi(\Delta e)$ [deg]")
    ax.set_title(
        f"Appendix (negative control): scalar angle $R^2$={ang_lin_r2:.3f}\n"
        "→ prefer vector residual Δu, not scalar angle"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "M3_appendix_scalar_angle_r2.png"), dpi=200)
    plt.close(fig)

    out = {
        "n": int(n),
        "n_test": int(len(te)),
        "mean_stale_angle_deg": float(angle.mean()),
        "population_structure": {
            "r2_angle_vs_drift_from_oracle_0_1": pop_r2_norm,
            "r2_angle_vs_one_minus_alpha_0_1": pop_r2_alpha,
            "r2_angle_vs_alpha_0_1": r2_fit_alpha,
            "xaxis": "item-emb mix ratio α with e(α)=e0+α(et−e0); α=0 stale, α=1 fresh",
        },
        "delta_u_correction": {
            "stale_angle_deg": float(ang_stale_te.mean()),
            "linear_angle_deg": float(ang_lin_corr.mean()),
            "mlp_angle_deg": float(ang_mlp_corr.mean()),
            "stale_cosine": float((u_old[te] * u_new[te]).sum(-1).mean()),
            "linear_cosine": float(cos_lin),
            "mlp_cosine": float(cos_mlp),
            "angle_recovery_linear": float(rec_lin),
            "angle_recovery_mlp": float(rec_mlp),
            "ridge_lambda": float(lam_u),
        },
        "negative_control_scalar_angle": {
            "linear_val_r2": float(best_r2_a),
            "linear_test_r2": float(ang_lin_r2),
            "note": "Low R² is expected; do not use as main motivation claim.",
        },
        "claim": (
            "Mixing item embeddings as e(α)=e0+α(et−e0) yields a near-linear "
            "drop in user angle as α→1 (more fresh). This structured response "
            "is approximable by a lightweight residual map "
            "(u_stale, φ(Δe))→Δu that reduces held-out angle. "
            "Scalar angle regression from pooled Δe is a weak target and is "
            "not the motivation claim."
        ),
        "paper_motivation_claim": {
            "panel_a": (
                "Mean user angle falls nearly linearly with item-emb mix "
                "ratio α∈[0,1] (e(α)=e0+α(et−e0); α=1 fully fresh)."
            ),
            "panel_b": (
                "A residual map from (u_stale, history Δe features) to Δu "
                "reduces held-out angle; this motivates a freshness sidecar."
            ),
            "do_not_claim": (
                "High R² for predicting scalar angle from pooled Δe alone."
            ),
        },
    }
    with open(os.path.join(args.output_dir, "motivation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print("DONE", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
