#!/usr/bin/env python3
"""Sweep SmartAdaptor top-k on attn_both_mul, then catalog-rank."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
EMB_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_embedding_only_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, PACKAGE_DIR, EMB_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch

from eval_smart_adaptor_ranking import (  # noqa: E402
    corrected_users,
    load_smart_ckpt,
    plot_ranking,
    rank_all,
    summarize,
)
from run_smart_adaptor_ablation import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_V2,
    _batch_from_cache,
    evaluate_angles,
    json_dump,
    load_walk_cache,
    maybe_load_v2,
    train_one,
)
from smart_adaptor import ABLATION_CONFIGS, build_smart_adaptor  # noqa: E402


K64_CKPT = os.path.join(
    REPO_ROOT,
    "results/kuairand27k_embedding_only_kv/smart_adaptor_ablation/attn_both_mul.pt",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--from-cache", default=DEFAULT_CACHE)
    result.add_argument(
        "--output-dir",
        default=os.path.join(
            REPO_ROOT,
            "results/kuairand27k_embedding_only_kv/smart_adaptor_topk_sweep",
        ),
    )
    result.add_argument("--v2-checkpoint", default=DEFAULT_V2)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--top-ks", default="64,128,256,328")
    result.add_argument("--train-visit-end", type=int, default=160)
    result.add_argument("--epochs", type=int, default=12)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--lr", type=float, default=1e-3)
    result.add_argument("--patience", type=int, default=4)
    result.add_argument("--ndcg-k", type=int, default=50)
    result.add_argument("--seed", type=int, default=20260909)
    return result


def name_for(k: int) -> str:
    return f"attn_both_mul_k{k}"


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    top_ks = [int(x) for x in args.top_ks.split(",") if x.strip()]
    print(f"device={device} top_ks={top_ks}", flush=True)

    cache = load_walk_cache(args.from_cache)
    train_data = _batch_from_cache(cache["train_data"])
    eval_data = _batch_from_cache(cache["eval_data"])
    eval_rank = cache["eval_rank"]
    sparse_log = cache["sparse_log"]
    initial_table = cache["initial_table"]
    dim = int(train_data.u_stale.shape[-1])
    seq_len = int(eval_data.delta.shape[1])
    del cache
    train_data.tokens = None

    train_idx = torch.where(train_data.interaction_indices <= args.train_visit_end)[0]
    val_idx = torch.where(train_data.interaction_indices > args.train_visit_end)[0]
    print(
        f"dim={dim} seq={seq_len} n_train={int(train_idx.numel())} "
        f"n_eval={len(eval_data)}",
        flush=True,
    )

    results: Dict[str, Any] = {}
    models: Dict[str, torch.nn.Module] = {}
    for k in top_ks:
        name = name_for(k)
        reuse = k == 64 and os.path.isfile(K64_CKPT)
        if reuse:
            print(f"=== reuse k=64 from {K64_CKPT} ===", flush=True)
            model = load_smart_ckpt(K64_CKPT, device)
            complexity = model.complexity(seq_len=seq_len)
            report = {"reused": True, "source": K64_CKPT}
        else:
            print(f"=== train {name} ===", flush=True)
            model = build_smart_adaptor(
                dim,
                "attn_both_mul",
                top_k=k,
                token_dim=32,
                attn_dim=32,
                mlp_hidden=64,
            )
            complexity = model.complexity(seq_len=seq_len)
            print(
                f"  params={complexity['parameters']} "
                f"flops={complexity['adaptor_flops']} "
                f"vs_hstu={complexity['flops_ratio_vs_hstu']:.0f}x "
                f"K={complexity['attention_tokens']}",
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
                angle_aux_weight=0.25,
            )
        rows, quality = evaluate_angles(
            model, eval_data, device, batch_size=args.batch_size, kind="smart"
        )
        print(
            f"  k={k} stale={quality['stale_angle_deg']:.3f} "
            f"corrected={quality['sidecar_angle_deg']:.3f} "
            f"recovery={quality['recovery_deg']:.3f} "
            f"v200={quality.get('visit200_sidecar_angle_deg', float('nan')):.3f} "
            f"n_tok={quality['n_tokens']:.1f}",
            flush=True,
        )
        torch.save(
            {
                "name": name,
                "state_dict": model.state_dict(),
                "config": {
                    "dim": dim,
                    "top_k": k,
                    "token_dim": 32,
                    "attn_dim": 32,
                    "mlp_hidden": 64,
                    **ABLATION_CONFIGS["attn_both_mul"],
                },
                "complexity": complexity,
                "quality": quality,
            },
            os.path.join(args.output_dir, f"{name}.pt"),
        )
        results[name] = {
            "top_k": k,
            "complexity": complexity,
            "quality": quality,
            "report": {
                key: report[key]
                for key in report
                if key != "history"
            },
        }
        models[name] = model

    print("=== forward V2 ===", flush=True)
    v2 = maybe_load_v2(args.v2_checkpoint, dim, device)
    if v2 is not None:
        models["attention_v2"] = v2

    print("=== catalog ranking ===", flush=True)
    corrected = {}
    for name, model in models.items():
        kind = "v2" if name == "attention_v2" else "smart"
        print(f"  corrected {name}", flush=True)
        corrected[name] = corrected_users(
            model, eval_data, device, args.batch_size, kind
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del train_data, models, v2

    per_model = rank_all(
        corrected,
        eval_data,
        eval_rank,
        sparse_log,
        initial_table,
        device,
        args.ndcg_k,
    )
    ranking: Dict[str, Any] = {}
    print(
        f"{'variant':22s} {'K':>5s} {'angle':>7s} {'v200':>7s} "
        f"{'fid@50':>8s} {'Δfid':>8s} {'ndcg@50':>8s} {'samp@50':>8s} {'v200fid':>8s}"
    )
    first_rows = next(iter(per_model.values()))
    stale_fid = float(np.mean([r["stale_fidelity_ndcg50"] for r in first_rows]))
    print(
        f"{'frozen_kv':22s} {'-':>5s} "
        f"{results[name_for(top_ks[0])]['quality']['stale_angle_deg']:7.3f} "
        f"{results[name_for(top_ks[0])]['quality']['visit200_stale_angle_deg']:7.3f} "
        f"{stale_fid:8.4f} {0.0:8.4f} "
        f"{float(np.nanmean([r['stale_ndcg50'] for r in first_rows])):8.4f} "
        f"{float(np.mean([r['stale_sampled_ndcg50'] for r in first_rows])):8.4f} "
        f"{float(np.mean([r['stale_fidelity_ndcg50'] for r in first_rows if int(r['visit'])==200])):8.4f}"
    )
    for name, rows in per_model.items():
        quality = summarize(rows)
        angle = (
            results.get(name, {}).get("quality", {})
            if name != "attention_v2"
            else {}
        )
        if name == "attention_v2":
            # evaluate_angles already ran only for smart models; use ranking-side stale
            angle_deg = float("nan")
            v200_angle = float("nan")
            k_show = "L"
        else:
            angle_deg = float(results[name]["quality"]["sidecar_angle_deg"])
            v200_angle = float(
                results[name]["quality"]["visit200_sidecar_angle_deg"]
            )
            k_show = str(int(results[name]["top_k"]))
        ranking[name] = {"top_k": k_show, "angle_deg": angle_deg, **quality}
        ov = quality["overall"]
        v200 = quality.get("visit200", {})
        print(
            f"{name:22s} {k_show:>5s} {angle_deg:7.3f} {v200_angle:7.3f} "
            f"{ov['sidecar_fidelity_ndcg50']:8.4f} "
            f"{ov['sidecar_fidelity_ndcg50'] - ov['stale_fidelity_ndcg50']:8.4f} "
            f"{ov['sidecar_ndcg50']:8.4f} "
            f"{ov['sidecar_sampled_ndcg50']:8.4f} "
            f"{v200.get('sidecar_fidelity_ndcg50', float('nan')):8.4f}"
        )

    # Fill V2 angle from a cheap pass already in corrected vs oracle
    if "attention_v2" in corrected:
        v2_u = corrected["attention_v2"]
        oracle = eval_data.u_oracle.float()
        stale = eval_data.u_stale.float()
        def ang(a, b):
            c = (torch.nn.functional.normalize(a, dim=-1) * torch.nn.functional.normalize(b, dim=-1)).sum(-1).clamp(-1, 1)
            return torch.rad2deg(torch.acos(c))
        v2_angle = float(ang(v2_u, oracle).mean())
        visits = eval_data.interaction_indices
        v2_v200 = float(ang(v2_u[visits == 200], oracle[visits == 200]).mean())
        ranking["attention_v2"]["angle_deg"] = v2_angle
        ranking["attention_v2"]["visit200_angle_deg"] = v2_v200
        print(f"attention_v2 angle={v2_angle:.3f} v200={v2_v200:.3f}", flush=True)

    plot_ranking(per_model, os.path.join(args.output_dir, "ranking.png"))
    summary = {
        "protocol": {
            "top_ks": top_ks,
            "epochs": args.epochs,
            "variant": "attn_both_mul",
        },
        "models": results,
        "ranking": ranking,
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(f"wrote {os.path.join(args.output_dir, 'summary.json')}", flush=True)


if __name__ == "__main__":
    main()
