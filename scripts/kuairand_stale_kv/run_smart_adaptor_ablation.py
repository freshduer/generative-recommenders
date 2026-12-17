#!/usr/bin/env python3
"""Train SmartAdaptor ablations on a frozen-KV walk cache.

Loads the existing visit-angle TransitionBatch (u_stale, Δe, age, u_oracle)
and compares position / recency / encoding / pooling variants on angle-to-oracle.

Does not touch HSTU weights or KV cache; the adaptor is a post-hoc correction
of the stale user vector, matching the sidecar serving path.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
EMB_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_embedding_only_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, PACKAGE_DIR, EMB_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from sidecar import TransitionBatch, apply_correction, normalize  # noqa: E402
from sidecar_v2 import RecencyDeltaAttentionV2, drift_order, model_forward_v2  # noqa: E402
from smart_adaptor import (  # noqa: E402
    ABLATION_CONFIGS,
    SmartAdaptor,
    build_smart_adaptor,
    model_forward_smart,
    select_changed_items,
)


DEFAULT_CACHE = os.path.join(
    REPO_ROOT,
    "results/kuairand27k_embedding_only_kv/"
    "visit_angle_sidecar_v2_u300_e50_v200_shared/walk_cache.pt",
)
DEFAULT_V2 = os.path.join(
    REPO_ROOT,
    "results/kuairand27k_embedding_only_kv/"
    "visit_angle_sidecar_v2_u300_e50_v200_shared/attention_sidecar_v2.pt",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--from-cache", default=DEFAULT_CACHE)
    result.add_argument(
        "--output-dir",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/smart_adaptor_ablation",
        ),
    )
    result.add_argument("--v2-checkpoint", default=DEFAULT_V2)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--train-visit-end", type=int, default=160)
    result.add_argument("--epochs", type=int, default=15)
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--lr", type=float, default=1e-3)
    result.add_argument("--patience", type=int, default=4)
    result.add_argument("--top-k", type=int, default=64)
    result.add_argument("--token-dim", type=int, default=32)
    result.add_argument("--attn-dim", type=int, default=32)
    result.add_argument("--mlp-hidden", type=int, default=64)
    result.add_argument("--angle-aux-weight", type=float, default=0.25)
    result.add_argument(
        "--variants",
        default="mean_none,attn_none,attn_pos_add,attn_rec_add,attn_both_add,attn_pos_mul,attn_both_mul,mean_both_add,attn_both_mul_global",
    )
    result.add_argument("--max-train-samples", type=int, default=0)
    result.add_argument("--seed", type=int, default=20260909)
    result.add_argument("--quick", action="store_true")
    return result


def json_dump(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def _batch_from_cache(payload: Mapping[str, Any]) -> TransitionBatch:
    batch = TransitionBatch.from_dict(
        {field: payload[field] for field in TransitionBatch.__dataclass_fields__}
    )
    batch.tokens = payload.get("tokens")
    return batch


def load_walk_cache(path: str) -> Dict[str, Any]:
    print(f"loading walk cache {path}", flush=True)
    t0 = time.time()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    print(f"loaded in {time.time() - t0:.1f}s keys={list(payload.keys())}", flush=True)
    return payload


def changed_item_stats(data: TransitionBatch, top_k: int, max_rows: int = 2048) -> Dict[str, float]:
    n = min(len(data), max_rows)
    index = torch.linspace(0, len(data) - 1, n).long()
    delta = data.delta[index].float()
    ages = data.age_features[index].float()
    lengths = data.lengths[index]
    _, _, _, valid, n_changed = select_changed_items(
        delta, ages, lengths, top_k=top_k
    )
    width = float(delta.shape[1])
    return {
        "n_rows": float(n),
        "mean_length": float(lengths.float().mean()),
        "mean_n_changed": float(n_changed.float().mean()),
        "p50_n_changed": float(n_changed.float().median()),
        "p90_n_changed": float(torch.quantile(n_changed.float(), 0.9)),
        "mean_selected": float(valid.float().sum(dim=1).mean()),
        "seq_width": width,
        "top_k": float(top_k),
        "changed_frac_of_length": float(
            (n_changed.float() / lengths.float().clamp_min(1)).mean()
        ),
    }


def _loss(
    model: SmartAdaptor,
    data: TransitionBatch,
    indices: torch.Tensor,
    device: torch.device,
    angle_aux_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    user = data.u_stale[indices].to(device)
    oracle = normalize(data.u_oracle[indices].to(device))
    residual, aux = model_forward_smart(
        model, data, indices, device, return_aux=True
    )
    corrected = apply_correction(user, residual)
    user_n = normalize(user)
    cosine = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
    cosine_loss = (1.0 - cosine).mean()
    angle_rad = torch.acos(cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    angle_loss = angle_rad.mean()
    user_oracle_cosine = (user_n * oracle).sum(dim=-1, keepdim=True).clamp_min(0.1)
    desired_tangent = oracle / user_oracle_cosine - user_n
    predicted_tangent = residual - (residual * user_n).sum(
        dim=-1, keepdim=True
    ) * user_n
    vector_loss = (predicted_tangent - desired_tangent).pow(2).sum(dim=-1).mean()
    true_stale_angle = torch.acos(
        (user_n * oracle).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    )
    pred_angle_loss = F.mse_loss(aux["predicted_angle"], true_stale_angle)
    candidates = normalize(data.candidates[indices].float().to(device))
    predicted_scores = torch.einsum("bd,bcd->bc", corrected, candidates)
    oracle_scores = torch.einsum("bd,bcd->bc", oracle, candidates)
    score_loss = F.mse_loss(predicted_scores, oracle_scores)
    total = (
        cosine_loss
        + 0.5 * angle_loss
        + vector_loss
        + 0.5 * score_loss
        + angle_aux_weight * pred_angle_loss
    )
    stats = {
        "loss": float(total.detach()),
        "cosine": float(cosine.mean().detach()),
        "angle_deg": float(torch.rad2deg(angle_rad).mean().detach()),
        "n_tokens": float(aux["n_tokens"].mean().detach()),
    }
    return total, stats


def train_one(
    model: SmartAdaptor,
    data: TransitionBatch,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    angle_aux_weight: float,
) -> Tuple[SmartAdaptor, Dict[str, Any]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_state = copy.deepcopy(model.state_dict())
    best_cosine = -float("inf")
    bad_epochs = 0
    history: List[Dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = drift_order(data, train_idx)
        train_stats = []
        for start in range(0, order.numel(), batch_size):
            indices = order[start : start + batch_size]
            loss, stats = _loss(model, data, indices, device, angle_aux_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_stats.append(stats)
        model.eval()
        val_chunks = []
        with torch.no_grad():
            for start in range(0, val_idx.numel(), batch_size):
                _, val_stats = _loss(
                    model,
                    data,
                    val_idx[start : start + batch_size],
                    device,
                    angle_aux_weight,
                )
                val_chunks.append(val_stats)
        val_stats = {
            key: float(np.mean([chunk[key] for chunk in val_chunks]))
            for key in val_chunks[0]
        }
        row = {
            "epoch": float(epoch),
            "train_loss": float(np.mean([x["loss"] for x in train_stats])),
            "train_angle_deg": float(np.mean([x["angle_deg"] for x in train_stats])),
            "val_cosine": val_stats["cosine"],
            "val_angle_deg": val_stats["angle_deg"],
            "val_n_tokens": val_stats["n_tokens"],
        }
        history.append(row)
        improved = val_stats["cosine"] > best_cosine + 1e-6
        if improved:
            best_cosine = val_stats["cosine"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 5 == 0 or improved:
            print(
                f"    ep={epoch:02d} train={row['train_loss']:.4f} "
                f"val_cos={row['val_cosine']:.6f} "
                f"val_angle={row['val_angle_deg']:.3f} "
                f"n_tok={row['val_n_tokens']:.1f}",
                flush=True,
            )
        if bad_epochs >= patience:
            break
    model.load_state_dict(best_state)
    return model, {
        "best_val_cosine": best_cosine,
        "epochs_ran": len(history),
        "history": history,
    }


@torch.no_grad()
def evaluate_angles(
    model: torch.nn.Module,
    data: TransitionBatch,
    device: torch.device,
    *,
    batch_size: int,
    kind: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    model.eval()
    rows: List[Dict[str, Any]] = []
    for start in range(0, len(data), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(data)))
        user = data.u_stale[indices].to(device)
        oracle = normalize(data.u_oracle[indices].to(device))
        if kind == "smart":
            residual, aux = model_forward_smart(
                model, data, indices, device, return_aux=True
            )
            n_tokens = aux["n_tokens"]
        elif kind == "v2":
            residual = model_forward_v2(model, data, indices, device)
            n_tokens = data.lengths[indices].float().to(device)
        else:
            raise ValueError(kind)
        corrected = apply_correction(user, residual)
        stale_cos = (normalize(user) * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        corr_cos = (corrected * oracle).sum(dim=-1).clamp(-1.0, 1.0)
        stale_angle = torch.rad2deg(torch.acos(stale_cos))
        corr_angle = torch.rad2deg(torch.acos(corr_cos))
        for offset, index in enumerate(indices.tolist()):
            rows.append(
                {
                    "user_id": int(data.user_ids[index]),
                    "visit": int(data.interaction_indices[index]),
                    "stale_angle_deg": float(stale_angle[offset]),
                    "sidecar_angle_deg": float(corr_angle[offset]),
                    "n_tokens": float(n_tokens[offset]),
                }
            )
    summary = {
        "stale_angle_deg": float(np.mean([r["stale_angle_deg"] for r in rows])),
        "sidecar_angle_deg": float(np.mean([r["sidecar_angle_deg"] for r in rows])),
        "recovery_deg": float(
            np.mean(
                [r["stale_angle_deg"] - r["sidecar_angle_deg"] for r in rows]
            )
        ),
        "n_tokens": float(np.mean([r["n_tokens"] for r in rows])),
        "n": float(len(rows)),
    }
    last = [r for r in rows if int(r["visit"]) == 200]
    if last:
        summary["visit200_stale_angle_deg"] = float(
            np.mean([r["stale_angle_deg"] for r in last])
        )
        summary["visit200_sidecar_angle_deg"] = float(
            np.mean([r["sidecar_angle_deg"] for r in last])
        )
    return rows, summary


def mean_by_visit(rows: Sequence[Mapping[str, Any]], key: str) -> Tuple[List[int], List[float]]:
    grouped: Dict[int, List[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["visit"])].append(float(row[key]))
    xs = sorted(grouped)
    return xs, [float(np.mean(grouped[x])) for x in xs]


def plot_ablation(
    results: Mapping[str, Mapping[str, Any]],
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    stale_drawn = False
    for name, payload in results.items():
        rows = payload.get("rows")
        if not rows:
            continue
        if not stale_drawn:
            xs, ys = mean_by_visit(rows, "stale_angle_deg")
            axes[0].plot(xs, ys, color="#7f7f7f", linestyle="--", label="frozen KV")
            stale_drawn = True
        xs, ys = mean_by_visit(rows, "sidecar_angle_deg")
        axes[0].plot(xs, ys, label=name, linewidth=1.6)
    axes[0].set_xlabel("visit")
    axes[0].set_ylabel("angle to oracle (deg)")
    axes[0].set_title("SmartAdaptor ablations")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].grid(True, alpha=0.25)

    names = [name for name, payload in results.items() if "quality" in payload]
    overall = [results[name]["quality"]["sidecar_angle_deg"] for name in names]
    recover = [results[name]["quality"]["recovery_deg"] for name in names]
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, overall, width=0.36, label="corrected angle")
    axes[1].bar(x + 0.18, recover, width=0.36, label="recovered deg")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    axes[1].set_ylabel("degrees")
    axes[1].set_title("overall eval")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"wrote {output_path}", flush=True)


def maybe_load_v2(path: str, dim: int, device: torch.device) -> Optional[RecencyDeltaAttentionV2]:
    if not path or not os.path.isfile(path):
        print(f"skip v2 reference, missing {path}", flush=True)
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = RecencyDeltaAttentionV2(
        dim=dim,
        hidden=int(payload.get("hidden", 128)),
        n_heads=int(payload.get("n_heads", 4)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


def main() -> None:
    args = parser().parse_args()
    if args.quick:
        args.epochs = min(args.epochs, 6)
        args.max_train_samples = args.max_train_samples or 8000
        args.patience = min(args.patience, 3)
        args.variants = "mean_none,attn_none,attn_pos_mul,attn_both_mul"
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    cache = load_walk_cache(args.from_cache)
    train_data = _batch_from_cache(cache["train_data"])
    eval_data = _batch_from_cache(cache["eval_data"])
    seq_len = int(eval_data.delta.shape[1])
    dim = int(train_data.u_stale.shape[-1])
    del cache
    # SmartAdaptor does not use e_now; drop train tokens to free RAM.
    train_data.tokens = None

    train_idx = torch.where(train_data.interaction_indices <= args.train_visit_end)[0]
    val_idx = torch.where(train_data.interaction_indices > args.train_visit_end)[0]
    if args.max_train_samples and args.max_train_samples < int(train_idx.numel()):
        perm = torch.randperm(train_idx.numel())[: args.max_train_samples]
        train_idx = train_idx[perm]
    token_stats = changed_item_stats(eval_data, args.top_k)
    print(
        f"dim={dim} seq={seq_len} n_train={int(train_idx.numel())} "
        f"n_val={int(val_idx.numel())} n_eval={len(eval_data)} "
        f"changed={token_stats}",
        flush=True,
    )

    variant_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    results: Dict[str, Any] = {}
    for name in variant_names:
        print(f"=== train {name} ===", flush=True)
        model = build_smart_adaptor(
            dim,
            name,
            top_k=args.top_k,
            token_dim=args.token_dim,
            attn_dim=args.attn_dim,
            mlp_hidden=args.mlp_hidden,
        )
        complexity = model.complexity(seq_len=seq_len)
        print(
            f"  params={complexity['parameters']} "
            f"flops={complexity['adaptor_flops']} "
            f"vs_hstu={complexity['flops_ratio_vs_hstu']:.0f}x "
            f"{complexity['attention_complexity']}",
            flush=True,
        )
        model, report = train_one(
            model,
            train_data,
            train_idx,
            val_idx,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            angle_aux_weight=args.angle_aux_weight,
        )
        rows, quality = evaluate_angles(
            model, eval_data, device, batch_size=args.batch_size, kind="smart"
        )
        print(
            f"  eval stale={quality['stale_angle_deg']:.3f} "
            f"corrected={quality['sidecar_angle_deg']:.3f} "
            f"recovery={quality['recovery_deg']:.3f} "
            f"v200={quality.get('visit200_sidecar_angle_deg', float('nan')):.3f}",
            flush=True,
        )
        torch.save(
            {
                "name": name,
                "state_dict": model.state_dict(),
                "config": {
                    "dim": dim,
                    "top_k": args.top_k,
                    "token_dim": args.token_dim,
                    "attn_dim": args.attn_dim,
                    "mlp_hidden": args.mlp_hidden,
                    **ABLATION_CONFIGS[name],
                },
                "complexity": complexity,
                "quality": quality,
            },
            os.path.join(args.output_dir, f"{name}.pt"),
        )
        results[name] = {
            "complexity": complexity,
            "report": {
                "best_val_cosine": report["best_val_cosine"],
                "epochs_ran": report["epochs_ran"],
                "history": report["history"],
            },
            "quality": quality,
            "rows": rows,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    v2 = maybe_load_v2(args.v2_checkpoint, dim, device)
    if v2 is not None:
        print("=== eval RecencyDeltaAttentionV2 reference ===", flush=True)
        rows, quality = evaluate_angles(
            v2, eval_data, device, batch_size=args.batch_size, kind="v2"
        )
        print(
            f"  v2 stale={quality['stale_angle_deg']:.3f} "
            f"corrected={quality['sidecar_angle_deg']:.3f} "
            f"recovery={quality['recovery_deg']:.3f}",
            flush=True,
        )
        results["attention_v2_ref"] = {
            "complexity": {
                "parameters": sum(p.numel() for p in v2.parameters()),
                "attention_complexity": "V2: 2 queries, 4 heads, attend over full L",
            },
            "quality": quality,
            "rows": rows,
        }
        del v2

    plot_ablation(results, os.path.join(args.output_dir, "ablation.png"))
    serializable = {}
    for name, payload in results.items():
        serializable[name] = {
            "complexity": payload["complexity"],
            "quality": payload["quality"],
            "report": payload.get("report"),
        }
    summary = {
        "cache": args.from_cache,
        "protocol": {
            "train_visit_end": args.train_visit_end,
            "epochs": args.epochs,
            "top_k": args.top_k,
            "n_train": int(train_idx.numel()),
            "n_eval": len(eval_data),
            "quick": args.quick,
        },
        "changed_item_stats": token_stats,
        "variants": serializable,
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print("=== summary ===", flush=True)
    print(
        f"{'variant':22s} {'params':>8s} {'flops':>10s} {'angle':>8s} {'recover':>8s} {'v200':>8s}"
    )
    for name, payload in serializable.items():
        quality = payload["quality"]
        complexity = payload["complexity"]
        print(
            f"{name:22s} {complexity.get('parameters', 0):8d} "
            f"{complexity.get('adaptor_flops', 0):10d} "
            f"{quality['sidecar_angle_deg']:8.3f} "
            f"{quality['recovery_deg']:8.3f} "
            f"{quality.get('visit200_sidecar_angle_deg', float('nan')):8.3f}"
        )
    print(f"wrote {os.path.join(args.output_dir, 'summary.json')}", flush=True)


if __name__ == "__main__":
    main()
