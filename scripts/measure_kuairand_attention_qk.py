#!/usr/bin/env python3
"""
Train a small HSTU on KuaiRand-1K, then extract Q·K attention heatmaps
(same style as scripts/measure_attention_qk_sparsity.py).

Outputs under --output-dir:
  - checkpoint.pt
  - setup.json / metrics.json
  - plots/heatmap_layer{L}_*.png
  - plots/sparsity_summary.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import fbgemm_gpu  # noqa: F401

import generative_recommenders.research.trainer.data_loader  # noqa: F401
import generative_recommenders.research.trainer.train  # noqa: F401
from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.hstu import HSTU
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

# reuse KuaiRand helpers + QK extract/plot helpers
_kr_path = os.path.join(REPO_ROOT, "scripts", "run_kuairand_step_lowrank_monitor.py")
_spec = importlib.util.spec_from_file_location("kr_lowrank", _kr_path)
assert _spec and _spec.loader
_kr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kr)

_qk_path = os.path.join(REPO_ROOT, "scripts", "measure_attention_qk_sparsity.py")
_qspec = importlib.util.spec_from_file_location("qk_sparsity", _qk_path)
assert _qspec and _qspec.loader
_qk = importlib.util.module_from_spec(_qspec)
_qspec.loader.exec_module(_qk)

load_kuairand_click_sequences = _kr.load_kuairand_click_sequences
build_hstu = _kr.build_hstu
collate_batch = _kr.collate_batch
set_seed = _kr.set_seed
extract_layer_attn = _qk.extract_layer_attn
row_sparsity_stats = _qk.row_sparsity_stats
plot_heatmap = _qk.plot_heatmap


def train_model(
    model: HSTU,
    train_examples: List[Dict[str, Any]],
    num_items: int,
    max_seq: int,
    device: torch.device,
    batch_size: int,
    lr: float,
    num_negatives: int,
    max_steps: int,
    seed: int,
) -> List[Dict[str, float]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=num_negatives,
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

    rng = np.random.default_rng(seed)
    logs: List[Dict[str, float]] = []
    t0 = time.time()
    print(f"=== train KuaiRand HSTU for {max_steps} steps ===", flush=True)
    for step in range(1, max_steps + 1):
        idx = rng.choice(len(train_examples), size=batch_size, replace=False)
        batch = collate_batch(
            [train_examples[i] for i in idx], max_seq, device
        )
        if (batch["lengths"] > 0).sum() < 2:
            continue

        model.train()
        past_ids = batch["past_ids"].clone()
        past_ts = batch["past_ts"].clone()
        lengths = batch["lengths"]
        B, N = past_ids.shape
        scatter_index = lengths.clamp(max=N - 1)
        past_ids.scatter_(1, scatter_index.view(-1, 1), batch["targets"].view(-1, 1))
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

        rec = {
            "step": float(step),
            "loss": float(loss.detach().cpu()),
            "elapsed_s": time.time() - t0,
        }
        logs.append(rec)
        if step <= 20 or step % 50 == 0 or step == max_steps:
            print(
                f"[step {step:5d}/{max_steps}] loss={rec['loss']:.4f} "
                f"elapsed={rec['elapsed_s']:.1f}s",
                flush=True,
            )
    return logs


@torch.no_grad()
def extract_heatmaps(
    model: HSTU,
    past_ids: torch.Tensor,
    past_lengths: torch.Tensor,
    past_ts: torch.Tensor,
    output_dir: str,
    layers: Optional[List[int]],
    heatmap_size: int,
    num_sample_heatmaps: int,
    min_sample_len: int,
    max_sample_len: int,
    sparsity_stride: int,
    max_sparsity_rows: int,
    batch_size: int,
    device: torch.device,
    max_output_length: int = 11,
) -> Dict[str, Any]:
    model.eval()
    plot_dir = os.path.join(output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    if layers is None:
        layers = list(range(len(model._hstu._attention_layers)))

    # pad like movielens path
    past_ids_p, past_ts_p, past_lengths_p = _kr.pad_for_hstu(
        past_ids.to(device),
        past_ts.to(device),
        past_lengths.to(device),
        max_output_length,
    )

    sparsity_sum: Dict[int, Dict[str, float]] = {li: {} for li in layers}
    sparsity_sumsq: Dict[int, Dict[str, float]] = {li: {} for li in layers}
    sparsity_count: Dict[int, int] = {li: 0 for li in layers}
    W = heatmap_size
    mean_abs_sum = {li: np.zeros((W, W), dtype=np.float64) for li in layers}
    mean_abs_cnt = {li: np.zeros((W, W), dtype=np.float64) for li in layers}
    sample_heatmaps: Dict[int, List[bool]] = {li: [] for li in layers}
    n_users = 0
    n_batches = 0

    N_total = past_ids_p.size(0)
    for start in range(0, N_total, batch_size):
        end = min(start + batch_size, N_total)
        ids = past_ids_p[start:end]
        lengths = past_lengths_p[start:end]
        ts = past_ts_p[start:end]
        B, N = ids.size()
        float_dtype = model.get_item_embeddings(ids[:, :1]).dtype

        past_embeddings = model.get_item_embeddings(ids)
        lengths_out, user_emb, _ = model._input_features_preproc(
            past_lengths=lengths,
            past_ids=ids,
            past_embeddings=past_embeddings,
            past_payloads={"timestamps": ts},
        )
        x_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths_out)
        invalid_attn_mask = (1.0 - model._attn_mask.to(device=device, dtype=float_dtype))[
            :N, :N
        ]
        x = torch.ops.fbgemm.dense_to_jagged(user_emb, [x_offsets])[0]
        lengths_list = lengths_out.detach().cpu().tolist()
        hstu_layers = model._hstu._attention_layers
        layer_set = set(layers)
        x_cur = x
        for li, layer in enumerate(hstu_layers):
            if li in layer_set:
                attn, _raw = extract_layer_attn(
                    layer=layer,
                    x=x_cur,
                    x_offsets=x_offsets,
                    invalid_attn_mask=invalid_attn_mask,
                    all_timestamps=ts,
                )
                attn_h = attn[:, 0]
                for b in range(B):
                    L = int(lengths_list[b])
                    if L < 4:
                        continue
                    if li == layers[0]:
                        n_users += 1
                    L2 = min(L, W)
                    A_w = attn_h[b, :L2, :L2].detach().float().cpu().numpy()
                    mean_abs_sum[li][:L2, :L2] += np.abs(A_w)
                    for q in range(L2):
                        mean_abs_cnt[li][q, : q + 1] += 1.0

                    if sparsity_count[li] < max_sparsity_rows:
                        A_full = None
                        for q in range(1, L, sparsity_stride):
                            if sparsity_count[li] >= max_sparsity_rows:
                                break
                            if A_full is None:
                                A_full = (
                                    attn_h[b, :L, :L].detach().float().cpu().numpy()
                                )
                            st = row_sparsity_stats(np.abs(A_full[q, : q + 1]))
                            for k, v in st.items():
                                sparsity_sum[li][k] = sparsity_sum[li].get(k, 0.0) + v
                                sparsity_sumsq[li][k] = (
                                    sparsity_sumsq[li].get(k, 0.0) + v * v
                                )
                            sparsity_count[li] += 1
                        del A_full

                    if (
                        L >= min_sample_len
                        and len(sample_heatmaps[li]) < num_sample_heatmaps
                    ):
                        Ls = min(L, max_sample_len)
                        mat = (
                            attn_h[b, :Ls, :Ls]
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                        i = len(sample_heatmaps[li])
                        plot_heatmap(
                            mat,
                            os.path.join(
                                plot_dir, f"heatmap_layer{li}_sample{i}_abs.png"
                            ),
                            title=f"KuaiRand L{li} |A| (sample {i}, L={mat.shape[0]})",
                            use_abs=True,
                        )
                        plot_heatmap(
                            mat,
                            os.path.join(
                                plot_dir, f"heatmap_layer{li}_sample{i}_signed.png"
                            ),
                            title=(
                                f"KuaiRand L{li} A=silu(QK)/N "
                                f"(sample {i}, L={mat.shape[0]})"
                            ),
                            cmap="RdBu_r",
                            use_abs=False,
                        )
                        sample_heatmaps[li].append(True)
                        del mat
                        plt.close("all")
                del attn, attn_h, _raw

            x_cur, _ = layer(
                x=x_cur,
                x_offsets=x_offsets,
                all_timestamps=ts,
                invalid_attn_mask=invalid_attn_mask,
            )

        del x, x_cur, user_emb, past_embeddings
        n_batches += 1
        if device.type == "cuda":
            torch.cuda.empty_cache()

    layers_report: Dict[str, Any] = {}
    layer_mean_abs: Dict[int, np.ndarray] = {}
    for li in layers:
        n = sparsity_count[li]
        if n == 0:
            continue
        agg = {k: sparsity_sum[li][k] / n for k in sparsity_sum[li]}
        agg_std = {
            f"{k}_std": float(
                np.sqrt(
                    max(
                        sparsity_sumsq[li][k] / n - (sparsity_sum[li][k] / n) ** 2,
                        0.0,
                    )
                )
            )
            for k in sparsity_sum[li]
        }
        layers_report[f"layer_{li}"] = {
            "num_query_rows": n,
            "mean": agg,
            "std": agg_std,
        }
        cnt = np.maximum(mean_abs_cnt[li], 1.0)
        mean_abs = mean_abs_sum[li] / cnt
        triu = np.triu_indices(W, k=1)
        mean_abs[triu] = np.nan
        blues = plt.get_cmap("Blues").copy()
        blues.set_bad(color="white")
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        im = ax.imshow(
            mean_abs,
            aspect="equal",
            origin="upper",
            cmap=blues,
            interpolation="nearest",
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_title(f"KuaiRand Layer {li} mean |attention| (first {W})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, f"heatmap_layer{li}_mean_abs.png"), dpi=120
        )
        plt.close(fig)
        np.save(os.path.join(plot_dir, f"heatmap_layer{li}_mean_abs.npy"), mean_abs)
        layer_mean_abs[li] = mean_abs

    if layer_mean_abs:
        blues = plt.get_cmap("Blues").copy()
        blues.set_bad(color="white")
        stack = np.stack(
            [layer_mean_abs[li] for li in layers if li in layer_mean_abs], axis=0
        )
        finite = stack[np.isfinite(stack)]
        shared_vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
        shared_vmax = max(shared_vmax, 1e-12)
        n_show = stack.shape[0]
        fig, axes = plt.subplots(1, n_show, figsize=(3.4 * n_show, 3.6))
        if n_show == 1:
            axes = [axes]
        for ax, li, mat in zip(
            axes, [li for li in layers if li in layer_mean_abs], stack
        ):
            im = ax.imshow(
                mat,
                aspect="equal",
                origin="upper",
                cmap=blues,
                interpolation="nearest",
                vmin=0.0,
                vmax=shared_vmax,
            )
            ax.set_title(f"L{li}")
            ax.set_xlabel("Key")
            ax.set_ylabel("Query")
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
        fig.suptitle(
            f"KuaiRand all layers mean |A| (shared, vmax=p99={shared_vmax:.4g})",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_all_layers_mean_abs_shared.png"), dpi=140
        )
        plt.close(fig)

        fig, axes = plt.subplots(1, n_show, figsize=(3.4 * n_show, 3.6))
        if n_show == 1:
            axes = [axes]
        for ax, li, mat in zip(
            axes, [li for li in layers if li in layer_mean_abs], stack
        ):
            m = mat[np.isfinite(mat)]
            vmax = float(np.percentile(m, 99)) if m.size else 1.0
            im = ax.imshow(
                mat,
                aspect="equal",
                origin="upper",
                cmap=blues,
                interpolation="nearest",
                vmin=0.0,
                vmax=max(vmax, 1e-12),
            )
            ax.set_title(f"L{li}")
            ax.set_xlabel("Key")
            ax.set_ylabel("Query")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("KuaiRand all layers mean |A| (per-layer scale)", fontsize=11)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_all_layers_mean_abs_panel.png"), dpi=140
        )
        plt.close(fig)

        cross = np.nanmean(stack, axis=0)
        np.save(os.path.join(plot_dir, "heatmap_cross_layer_mean_abs.npy"), cross)
        fig, ax = plt.subplots(figsize=(6.0, 5.2))
        im = ax.imshow(
            cross,
            aspect="equal",
            origin="upper",
            cmap=blues,
            interpolation="nearest",
        )
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_title(
            f"KuaiRand cross-layer mean |A| over L{layers[0]}–L{layers[-1]}"
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(
            os.path.join(plot_dir, "heatmap_cross_layer_mean_abs.png"), dpi=140
        )
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    metrics_show = [
        ("sparsity_1_minus_norm_entropy", "1 - H/log(n)"),
        ("hoyer", "Hoyer sparsity"),
        ("top10pct_mass", "Top-10% key mass"),
    ]
    for ax, (key, label) in zip(axes, metrics_show):
        names, vals, errs = [], [], []
        for li in layers:
            rep = layers_report.get(f"layer_{li}")
            if not rep:
                continue
            names.append(f"L{li}")
            vals.append(rep["mean"][key])
            errs.append(rep["std"].get(f"{key}_std", 0.0))
        ax.bar(
            names,
            vals,
            yerr=errs,
            color=["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"][
                : len(names)
            ],
            alpha=0.85,
            capsize=4,
        )
        ax.set_ylim(0, 1.05)
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(
        "KuaiRand Attention Sparsity (higher = more concentrated)", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "sparsity_summary.png"), dpi=120)
    plt.close(fig)

    return {
        "num_batches": n_batches,
        "approx_user_layer_pairs": n_users,
        "layers": layers,
        "heatmap_size": W,
        "layers_report": layers_report,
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
        default="results/attention_qk_heatmap/kuairand_b5",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--max-users-train", type=int, default=200)
    p.add_argument("--n-probe", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-items", type=int, default=50000)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-negatives", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--heatmap-size", type=int, default=64)
    p.add_argument("--num-sample-heatmaps", type=int, default=2)
    p.add_argument("--min-sample-len", type=int, default=40)
    p.add_argument("--max-sample-len", type=int, default=80)
    p.add_argument("--sparsity-stride", type=int, default=8)
    p.add_argument("--max-sparsity-rows", type=int, default=8000)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device} host={os.uname().nodename}", flush=True)

    train_examples, meta, probe_ids, probe_lengths, probe_ts = (
        load_kuairand_click_sequences(
            args.log_paths,
            args.max_users_train,
            args.n_probe,
            args.max_seq_len,
            args.min_item_freq,
            args.max_items,
        )
    )
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump({"args": vars(args), "meta": meta}, f, indent=2)

    num_items = meta["num_items"]
    model = build_hstu(
        num_items=num_items,
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    print(f"model={model.debug_str()}", flush=True)

    ckpt_path = args.checkpoint or os.path.join(args.output_dir, "checkpoint.pt")
    train_logs: List[Dict[str, float]] = []
    if args.skip_train:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        print(f"loading checkpoint {ckpt_path}", flush=True)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
    else:
        if len(train_examples) < args.batch_size:
            raise RuntimeError(f"too few train examples: {len(train_examples)}")
        train_logs = train_model(
            model=model,
            train_examples=train_examples,
            num_items=num_items,
            max_seq=args.max_seq_len,
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            num_negatives=args.num_negatives,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "meta": meta,
                "args": vars(args),
                "train_logs_tail": train_logs[-20:],
            },
            ckpt_path,
        )
        print(f"saved {ckpt_path}", flush=True)

    print("=== extract QK heatmaps on probe users ===", flush=True)
    report = extract_heatmaps(
        model=model,
        past_ids=probe_ids,
        past_lengths=probe_lengths,
        past_ts=probe_ts,
        output_dir=args.output_dir,
        layers=args.layers,
        heatmap_size=args.heatmap_size,
        num_sample_heatmaps=args.num_sample_heatmaps,
        min_sample_len=args.min_sample_len,
        max_sample_len=args.max_sample_len,
        sparsity_stride=args.sparsity_stride,
        max_sparsity_rows=args.max_sparsity_rows,
        batch_size=args.eval_batch_size,
        device=device,
    )

    metrics = {
        "dataset": "kuairand-1k",
        "model": model.debug_str(),
        "checkpoint": ckpt_path,
        "hostname": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_steps": args.max_steps if not args.skip_train else None,
        "final_train_loss": train_logs[-1]["loss"] if train_logs else None,
        "attn_definition": (
            "A = silu(Q·K + RAB) / N * causal_mask; heatmap x=key, y=query"
        ),
        **report,
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Attention Sparsity (KuaiRand) ===", flush=True)
    for li in report["layers"]:
        rep = report["layers_report"].get(f"layer_{li}")
        if not rep:
            continue
        m = rep["mean"]
        print(
            f"layer_{li}: sparsity(1-H/logn)={m['sparsity_1_minus_norm_entropy']:.3f}  "
            f"hoyer={m['hoyer']:.3f}  top10%mass={m['top10pct_mass']:.3f}  "
            f"eff_n={m['effective_n']:.2f}/{m['n_keys']:.1f}",
            flush=True,
        )
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
