#!/usr/bin/env python3
"""
HSTU dense vs embedding two-timescale ablation (KuaiRand).

Proves (or falsifies) the design assumption that dense can update less
frequently than item embeddings during streaming fine-tuning.

Arms
----
  joint            both groups every step at emb_lr
  emb_only         dense frozen; emb every step
  dual_lr          both every step; dense_lr << emb_lr
  periodic_dense   emb every step; dense unfrozen for M steps every K steps
  freeze_all       no parameter updates (lower bound)

Protocol
--------
  - load read-only anchor checkpoint (same as true-KV scripts)
  - streaming train for --train-steps; eval every --eval-every
  - probe users excluded from training (no leakage)
  - metrics: full-catalog HR@K / NDCG@K, loss, grad norms, param drift,
    optional leave-one-group single-step loss improvement

Does NOT modify the anchor checkpoint.
See also: docs/hstu_dense_two_timescale_claim.md
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (
    LocalNegativesSampler,
)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (
    SampledSoftmaxLoss,
)

_spath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_stationary.py")
_spec = importlib.util.spec_from_file_location("kr_truekv_stat", _spath)
assert _spec and _spec.loader
_s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s)

build_hstu = _s.build_hstu
set_seed = _s.set_seed
file_md5 = _s.file_md5
safe_load_checkpoint = _s.safe_load_checkpoint
collate_batch = _s.collate_batch
ANCHOR_MD5_EXPECTED = _s.ANCHOR_MD5_EXPECTED

_train_path = os.path.join(REPO_ROOT, "scripts", "train_kuairand_hstu_b5_full.py")
_train_spec = importlib.util.spec_from_file_location("kr_train_full", _train_path)
assert _train_spec and _train_spec.loader
_train = importlib.util.module_from_spec(_train_spec)
_train_spec.loader.exec_module(_train)
load_kuairand_full = _train.load_kuairand_full

ARMS = ("joint", "emb_only", "dual_lr", "periodic_dense", "freeze_all")


def split_params(
    model: torch.nn.Module,
) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    emb, dense = [], []
    for name, p in model.named_parameters():
        if "item_emb" in name:
            emb.append(p)
        else:
            dense.append(p)
    return emb, dense


def set_requires_grad(params: Sequence[torch.nn.Parameter], flag: bool) -> None:
    for p in params:
        p.requires_grad = flag


def snapshot_params(params: Sequence[torch.nn.Parameter]) -> List[torch.Tensor]:
    return [p.detach().float().cpu().clone() for p in params]


def param_l2_vs_snap(
    params: Sequence[torch.nn.Parameter], snap: Sequence[torch.Tensor]
) -> float:
    sq = 0.0
    for p, s in zip(params, snap):
        d = p.detach().float().cpu() - s
        sq += float(d.pow(2).sum())
    return sq**0.5


def grad_l2(params: Sequence[torch.nn.Parameter]) -> float:
    sq = 0.0
    any_g = False
    for p in params:
        if p.grad is None:
            continue
        any_g = True
        sq += float(p.grad.detach().float().pow(2).sum())
    return sq**0.5 if any_g else 0.0


@torch.no_grad()
def ranking_metrics(
    model: torch.nn.Module,
    eval_examples: List[Dict[str, Any]],
    max_seq: int,
    device: torch.device,
    ks: Sequence[int] = (10, 50),
    batch_size: int = 64,
    sampled_negatives: int = 999,
    eval_seed: int = 20260725,
) -> Dict[str, float]:
    """
    Match the anchor checkpoint's leave-last-out protocol exactly.

    Reports full-catalog and sampled metrics. Sampled metrics are the primary
    signal because full HR@10 has high variance even with ~1K users.
    """
    if not eval_examples:
        return {}
    model.eval()
    item_emb = torch.nn.functional.normalize(
        model._embedding_module._item_emb.weight.float(), dim=-1
    )
    catalog = item_emb[1:]
    num_items = int(catalog.size(0))
    rng = np.random.default_rng(eval_seed)
    all_ranks: List[torch.Tensor] = []
    all_sampled_ranks: List[torch.Tensor] = []

    for start in range(0, len(eval_examples), batch_size):
        batch = collate_batch(eval_examples[start : start + batch_size], max_seq, device)
        valid = batch["lengths"] >= 3
        if not bool(valid.any()):
            continue
        past_ids = batch["past_ids"][valid]
        past_ts = batch["past_ts"][valid]
        lengths = batch["lengths"][valid]
        targets = batch["targets"][valid]
        emb = model.get_item_embeddings(past_ids)
        u = model.encode(
            past_lengths=lengths,
            past_ids=past_ids,
            past_embeddings=emb,
            past_payloads={"timestamps": past_ts},
        )
        u = torch.nn.functional.normalize(u.float(), dim=-1)
        scores = u @ catalog.T
        target_idx = (targets - 1).clamp(min=0)
        target_scores = scores.gather(1, target_idx.view(-1, 1)).squeeze(1)
        ranks = (scores > target_scores.unsqueeze(1)).sum(dim=1) + 1

        batch_n = int(u.size(0))
        neg_idx = torch.zeros(
            batch_n, sampled_negatives, dtype=torch.long, device=device
        )
        for b in range(batch_n):
            target = int(target_idx[b])
            choice = rng.integers(0, num_items - 1, size=sampled_negatives)
            choice = np.where(choice >= target, choice + 1, choice)
            neg_idx[b] = torch.as_tensor(choice, device=device)
        neg_scores = scores.gather(1, neg_idx)
        sampled_ranks = (neg_scores > target_scores.unsqueeze(1)).sum(dim=1) + 1
        all_ranks.append(ranks.cpu())
        all_sampled_ranks.append(sampled_ranks.cpu())

    ranks = torch.cat(all_ranks).float()
    sampled_ranks = torch.cat(all_sampled_ranks).float()
    out: Dict[str, float] = {
        "n_eval": float(ranks.numel()),
        "mean_rank": float(ranks.mean()),
        "mrr": float((1.0 / ranks).mean()),
        "sampled_mrr": float((1.0 / sampled_ranks).mean()),
        "sampled_negatives": float(sampled_negatives),
    }
    for k in ks:
        out[f"hr@{k}"] = float((ranks <= k).float().mean())
        out[f"ndcg@{k}"] = float(
            torch.where(
                ranks <= k,
                1.0 / torch.log2(ranks + 1.0),
                torch.zeros_like(ranks),
            ).mean()
        )
        out[f"sampled_hr@{k}"] = float((sampled_ranks <= k).float().mean())
        sampled_ndcg = torch.where(
            sampled_ranks <= k,
            1.0 / torch.log2(sampled_ranks + 1.0),
            torch.zeros_like(sampled_ranks),
        )
        out[f"sampled_ndcg@{k}"] = float(sampled_ndcg.mean())
    return out


def build_optimizer(
    arm: str,
    emb_params: List[torch.nn.Parameter],
    dense_params: List[torch.nn.Parameter],
    emb_lr: float,
    dense_lr: float,
    weight_decay: float,
) -> Optional[torch.optim.Optimizer]:
    if arm == "freeze_all":
        set_requires_grad(emb_params, False)
        set_requires_grad(dense_params, False)
        return None
    if arm == "emb_only":
        set_requires_grad(emb_params, True)
        set_requires_grad(dense_params, False)
        return torch.optim.AdamW(
            [{"params": emb_params, "lr": emb_lr}],
            weight_decay=weight_decay,
        )
    set_requires_grad(emb_params, True)
    set_requires_grad(dense_params, True)
    dlr = emb_lr if arm == "joint" else dense_lr
    if arm == "periodic_dense":
        dlr = 0.0
    return torch.optim.AdamW(
        [
            {"params": emb_params, "lr": emb_lr},
            {"params": dense_params, "lr": dlr},
        ],
        weight_decay=weight_decay,
    )


def set_dense_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    if len(opt.param_groups) >= 2:
        opt.param_groups[1]["lr"] = lr


def supervision_forward(
    model,
    ar_loss,
    negatives,
    batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    past_ids = batch["past_ids"].clone()
    past_ts = batch["past_ts"].clone()
    lengths = batch["lengths"]
    _, N = past_ids.shape
    scatter_index = lengths.clamp(max=N - 1)
    past_ids.scatter_(1, scatter_index.view(-1, 1), batch["targets"].view(-1, 1))
    last_ts = past_ts.gather(1, (lengths - 1).clamp(min=0).view(-1, 1))
    past_ts.scatter_(1, scatter_index.view(-1, 1), last_ts + 1)
    lengths_sup = (lengths + 1).clamp(max=N)

    input_emb = model.get_item_embeddings(past_ids)
    seq_emb = model(
        past_lengths=lengths_sup,
        past_ids=past_ids,
        past_embeddings=input_emb,
        past_payloads={"timestamps": past_ts},
    )
    negatives._item_emb = model._embedding_module._item_emb
    ar_mask = past_ids[:, 1:] != 0
    loss, _ = ar_loss(
        lengths=lengths_sup,
        output_embeddings=seq_emb[:, :-1, :],
        supervision_ids=past_ids[:, 1:],
        supervision_embeddings=input_emb[:, 1:, :],
        supervision_weights=ar_mask.float(),
        negatives_sampler=negatives,
        timestamps=past_ts,
    )
    return loss


def leave_one_group_delta(
    model,
    ar_loss,
    negatives,
    batch: Dict[str, torch.Tensor],
    emb_lr: float,
    dense_lr: float,
    num_negatives: int,
    softmax_temperature: float,
    num_items: int,
) -> Dict[str, float]:
    """Clone-based one-step SGD leave-one-group ablation."""
    device = next(model.parameters()).device
    with torch.no_grad():
        loss0 = float(supervision_forward(model, ar_loss, negatives, batch).detach())

    def run(update_emb: bool, update_dense: bool) -> float:
        m = copy.deepcopy(model)
        e_p, d_p = split_params(m)
        set_requires_grad(e_p, update_emb)
        set_requires_grad(d_p, update_dense)
        groups = []
        if update_emb:
            groups.append({"params": e_p, "lr": emb_lr})
        if update_dense:
            groups.append({"params": d_p, "lr": dense_lr})
        if not groups:
            return 0.0
        ar = SampledSoftmaxLoss(
            num_to_sample=num_negatives,
            softmax_temperature=softmax_temperature,
            model=m,
        ).to(device)
        negs = LocalNegativesSampler(
            num_items=num_items,
            item_emb=m._embedding_module._item_emb,
            all_item_ids=list(range(1, num_items + 1)),
            l2_norm=True,
            l2_norm_eps=1e-6,
        ).to(device)
        sgd = torch.optim.SGD(groups)
        sgd.zero_grad(set_to_none=True)
        loss = supervision_forward(m, ar, negs, batch)
        l0 = float(loss.detach())
        loss.backward()
        sgd.step()
        with torch.no_grad():
            l1 = float(supervision_forward(m, ar, negs, batch).detach())
        return l0 - l1

    try:
        return {
            "loss0": loss0,
            "delta_both": run(True, True),
            "delta_emb_only": run(True, False),
            "delta_dense_only": run(False, True),
        }
    except Exception as e:
        return {
            "loss0": loss0,
            "delta_both": float("nan"),
            "delta_emb_only": float("nan"),
            "delta_dense_only": float("nan"),
            "error": str(e),
        }


def train_loop(
    model,
    opt: Optional[torch.optim.Optimizer],
    ar_loss,
    negatives,
    train_examples: List[Dict[str, Any]],
    eval_examples: List[Dict[str, Any]],
    rng: np.random.Generator,
    args: argparse.Namespace,
    emb_params: List[torch.nn.Parameter],
    dense_params: List[torch.nn.Parameter],
    out_dir: str,
) -> Dict[str, Any]:
    emb_snap0 = snapshot_params(emb_params)
    dense_snap0 = snapshot_params(dense_params)

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    mech_path = os.path.join(out_dir, "mechanism.jsonl")
    if os.path.isfile(mech_path):
        os.remove(mech_path)

    loss_log: List[Dict[str, Any]] = []
    eval_log: List[Dict[str, Any]] = []
    mech_log: List[Dict[str, Any]] = []

    device = next(model.parameters()).device
    m0 = ranking_metrics(
        model,
        eval_examples,
        args.max_seq_len,
        device,
        sampled_negatives=args.eval_sampled_negatives,
        eval_seed=args.eval_seed,
    )
    row0 = {"global_step": 0, "phase": "init", "loss": None, **m0}
    eval_log.append(row0)
    with open(metrics_path, "w") as f:
        f.write(json.dumps(row0) + "\n")

    gstep = 0
    dense_lr_active = args.emb_lr if args.arm == "joint" else args.dense_lr
    loss_v: Optional[float] = None
    g_emb = g_dense = 0.0
    last_batch: Optional[Dict[str, torch.Tensor]] = None

    while gstep < args.train_steps:
        if args.arm == "periodic_dense" and opt is not None:
            pos = gstep % args.dense_period
            dense_active = pos < args.dense_active
            set_requires_grad(dense_params, dense_active)
            set_dense_lr(opt, dense_lr_active if dense_active else 0.0)

        if opt is None:
            gstep += 1
            loss_v = None
            g_emb = g_dense = 0.0
        else:
            if len(train_examples) < args.batch_size:
                raise RuntimeError("too few train examples")
            idx = rng.choice(len(train_examples), size=args.batch_size, replace=False)
            batch = collate_batch(
                [train_examples[int(i)] for i in idx], args.max_seq_len, device
            )
            last_batch = batch
            # Keep stochastic training behavior identical across all updating
            # arms; requires_grad alone controls which parameter group moves.
            model.train()

            opt.zero_grad(set_to_none=True)
            loss = supervision_forward(model, ar_loss, negatives, batch)
            loss.backward()
            g_emb = grad_l2(emb_params)
            g_dense = grad_l2(dense_params)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            gstep += 1
            loss_v = float(loss.detach())
            if gstep == 1 or gstep == args.train_steps or gstep % 100 == 0:
                print(
                    f"  [{args.arm}] step={gstep}/{args.train_steps} "
                    f"loss={loss_v:.4f} g_emb={g_emb:.3e} g_dense={g_dense:.3e}",
                    flush=True,
                )
            if gstep == 1 or gstep % 50 == 0 or gstep == args.train_steps:
                loss_log.append(
                    {
                        "global_step": gstep,
                        "loss": loss_v,
                        "grad_emb_l2": g_emb,
                        "grad_dense_l2": g_dense,
                        "grad_ratio_dense_over_emb": (
                            g_dense / g_emb if g_emb > 1e-12 else float("inf")
                        ),
                        "dense_lr": (
                            float(opt.param_groups[1]["lr"])
                            if len(opt.param_groups) >= 2
                            else 0.0
                        ),
                    }
                )

            if args.mech_every > 0 and (
                gstep == 1 or gstep % args.mech_every == 0 or gstep == args.train_steps
            ):
                mech: Dict[str, Any] = {
                    "global_step": gstep,
                    "emb_param_l2_from_start": param_l2_vs_snap(emb_params, emb_snap0),
                    "dense_param_l2_from_start": param_l2_vs_snap(
                        dense_params, dense_snap0
                    ),
                    "grad_emb_l2": g_emb,
                    "grad_dense_l2": g_dense,
                }
                if args.leave_one_group and last_batch is not None:
                    mech.update(
                        leave_one_group_delta(
                            model,
                            ar_loss,
                            negatives,
                            last_batch,
                            args.emb_lr,
                            dense_lr_active if dense_lr_active > 0 else args.emb_lr,
                            args.num_negatives,
                            args.softmax_temperature,
                            args._num_items,
                        )
                    )
                mech_log.append(mech)
                with open(mech_path, "a") as f:
                    f.write(json.dumps(mech) + "\n")

        if gstep % args.eval_every == 0 or gstep == args.train_steps:
            model.eval()
            m = ranking_metrics(
                model,
                eval_examples,
                args.max_seq_len,
                device,
                ks=(10, 50),
                sampled_negatives=args.eval_sampled_negatives,
                eval_seed=args.eval_seed,
            )
            erow = {
                "global_step": gstep,
                "phase": "stream",
                "loss": loss_v,
                "emb_param_l2_from_start": param_l2_vs_snap(emb_params, emb_snap0),
                "dense_param_l2_from_start": param_l2_vs_snap(dense_params, dense_snap0),
                **m,
            }
            eval_log.append(erow)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(erow) + "\n")
            print(
                f"  [eval {args.arm}] step={gstep} "
                f"HR@10={m.get('hr@10', float('nan')):.4f} "
                f"sHR@10={m.get('sampled_hr@10', float('nan')):.4f} "
                f"sNDCG@10={m.get('sampled_ndcg@10', float('nan')):.4f} "
                f"dense_L2={erow['dense_param_l2_from_start']:.3e} "
                f"emb_L2={erow['emb_param_l2_from_start']:.3e}",
                flush=True,
            )

    with open(os.path.join(out_dir, "loss_log.json"), "w") as f:
        json.dump(loss_log, f, indent=2)
    with open(os.path.join(out_dir, "eval_log.json"), "w") as f:
        json.dump(eval_log, f, indent=2)

    return {
        "eval_log": eval_log,
        "loss_log": loss_log,
        "mech_log": mech_log,
        "final": eval_log[-1] if eval_log else {},
        "init": eval_log[0] if eval_log else {},
    }


def plot_arm(out_dir: str, arm: str, eval_log: List[Dict[str, Any]]) -> None:
    if len(eval_log) < 2:
        return
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    steps = [r["global_step"] for r in eval_log]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(
        steps, [r.get("sampled_hr@10", 0) for r in eval_log], marker="o"
    )
    ax[0].set_title(f"{arm} sampled HR@10")
    ax[0].set_xlabel("step")
    ax[0].grid(True, alpha=0.3)
    ax[1].plot(
        steps,
        [r.get("sampled_ndcg@10", 0) for r in eval_log],
        marker="o",
        color="C1",
    )
    ax[1].set_title(f"{arm} sampled NDCG@10")
    ax[1].set_xlabel("step")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", f"{arm}_quality.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        steps,
        [r.get("dense_param_l2_from_start", 0) for r in eval_log],
        label="dense",
    )
    ax.plot(
        steps,
        [r.get("emb_param_l2_from_start", 0) for r in eval_log],
        label="emb",
    )
    ax.set_title(f"{arm} param L2 from stream start")
    ax.set_xlabel("step")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plots", f"{arm}_param_drift.png"), dpi=140)
    plt.close(fig)


def plot_compare(root_out: str, summaries: Dict[str, Any]) -> None:
    os.makedirs(os.path.join(root_out, "plots"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, s in summaries.items():
        elog = s.get("eval_log", [])
        if not elog:
            continue
        ax.plot(
            [r["global_step"] for r in elog],
            [r.get("sampled_hr@10", 0) for r in elog],
            marker="o",
            label=arm,
        )
    ax.set_xlabel("step")
    ax.set_ylabel("Sampled HR@10")
    ax.set_title("Dense timescale ablation — sampled HR@10")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(root_out, "plots", "compare_sampled_hr10.png"), dpi=140
    )
    plt.close(fig)

    if "joint" not in summaries:
        return
    joint_final = summaries["joint"]["final"].get("sampled_hr@10")
    if joint_final is None:
        return
    arms, gaps = [], []
    for arm, s in summaries.items():
        hr = s["final"].get("sampled_hr@10")
        if hr is None:
            continue
        arms.append(arm)
        gaps.append(hr - joint_final)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(arms, gaps, color=["C0" if g >= -1e-6 else "C3" for g in gaps])
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_ylabel("Δ sampled HR@10 vs joint")
    ax.set_title("Final sampled-quality gap vs joint")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(root_out, "plots", "sampled_gap_vs_joint.png"), dpi=140
    )
    plt.close(fig)


def run_one_arm(
    arm: str,
    args: argparse.Namespace,
    meta: Dict[str, Any],
    train_examples: List[Dict[str, Any]],
    eval_examples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    out_dir = os.path.join(args.output_dir, f"arm_{arm}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_hstu(
        num_items=meta["num_items"],
        max_seq=args.max_seq_len,
        dim=args.dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
    ).to(device)
    safe_load_checkpoint(model, args.checkpoint, device)

    emb_params, dense_params = split_params(model)
    local = copy.copy(args)
    local.arm = arm
    local._num_items = meta["num_items"]

    opt = build_optimizer(
        arm, emb_params, dense_params, args.emb_lr, args.dense_lr, args.weight_decay
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.softmax_temperature,
        model=model,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=meta["num_items"],
        item_emb=model._embedding_module._item_emb,
        all_item_ids=list(range(1, meta["num_items"] + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    # Every arm must consume exactly the same sequence of training batches.
    rng = np.random.default_rng(args.seed)

    n_emb = sum(p.numel() for p in emb_params if p.requires_grad)
    n_dense = sum(p.numel() for p in dense_params if p.requires_grad)
    print(
        f"=== arm={arm} trainable emb={n_emb} dense={n_dense} "
        f"steps={args.train_steps} ===",
        flush=True,
    )

    setup = {
        "arm": arm,
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "trainable_emb": n_emb,
        "trainable_dense": n_dense,
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
    }
    with open(os.path.join(out_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)

    result = train_loop(
        model,
        opt,
        ar_loss,
        negatives,
        train_examples,
        eval_examples,
        rng,
        local,
        emb_params,
        dense_params,
        out_dir,
    )
    plot_arm(out_dir, arm, result["eval_log"])

    init_hr = result["init"].get("hr@10")
    final_hr = result["final"].get("hr@10")
    init_sampled_hr = result["init"].get("sampled_hr@10")
    final_sampled_hr = result["final"].get("sampled_hr@10")
    summary = {
        "arm": arm,
        "init_hr@10": init_hr,
        "final_hr@10": final_hr,
        "delta_hr@10": (
            None if init_hr is None or final_hr is None else final_hr - init_hr
        ),
        "init_ndcg@10": result["init"].get("ndcg@10"),
        "final_ndcg@10": result["final"].get("ndcg@10"),
        "init_sampled_hr@10": init_sampled_hr,
        "final_sampled_hr@10": final_sampled_hr,
        "delta_sampled_hr@10": (
            None
            if init_sampled_hr is None or final_sampled_hr is None
            else final_sampled_hr - init_sampled_hr
        ),
        "final_sampled_ndcg@10": result["final"].get("sampled_ndcg@10"),
        "final_dense_l2": result["final"].get("dense_param_l2_from_start"),
        "final_emb_l2": result["final"].get("emb_param_l2_from_start"),
        "eval_log": result["eval_log"],
        "final": result["final"],
        "init": result["init"],
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({k: v for k, v in summary.items() if k != "eval_log"}, f, indent=2)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="HSTU dense two-timescale ablation")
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
        default="results/dense_timescale_ablation/kuairand_v1",
    )
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260803)
    p.add_argument("--max-users", type=int, default=1000)
    p.add_argument("--max-items", type=int, default=80000)
    p.add_argument("--min-item-freq", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=200)
    p.add_argument("--visit-len", type=int, default=20)
    p.add_argument("--n-visits", type=int, default=10)
    p.add_argument("--n-probe", type=int, default=40)
    p.add_argument("--min-probe-tokens", type=int, default=201)
    p.add_argument("--prefixes-per-user", type=int, default=48)
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--n-blocks", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-negatives", type=int, default=2048)
    p.add_argument("--softmax-temperature", type=float, default=0.05)
    p.add_argument("--emb-lr", type=float, default=1e-4)
    p.add_argument("--dense-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-sampled-negatives", type=int, default=999)
    p.add_argument("--eval-seed", type=int, default=20260725)
    p.add_argument("--dense-period", type=int, default=400, help="K for periodic_dense")
    p.add_argument("--dense-active", type=int, default=20, help="M active steps per K")
    p.add_argument("--mech-every", type=int, default=200)
    p.add_argument(
        "--leave-one-group",
        action="store_true",
        help="expensive deepcopy leave-one-group loss deltas",
    )
    p.add_argument(
        "--arms",
        nargs="+",
        default=list(ARMS),
        choices=list(ARMS),
    )
    p.add_argument("--expected-ckpt-md5", default=ANCHOR_MD5_EXPECTED)
    p.add_argument(
        "--eval-visit-index",
        type=int,
        default=-1,
        help="which visit prefix to eval on (-1 = last)",
    )
    args = p.parse_args()

    if "periodic_dense" in args.arms and args.dense_active > args.dense_period:
        raise SystemExit("dense_active must be <= dense_period")

    out_abs = os.path.abspath(args.output_dir)
    ckpt_abs = os.path.abspath(args.checkpoint)
    ckpt_dir = os.path.dirname(ckpt_abs)
    if out_abs == ckpt_dir or out_abs.startswith(ckpt_dir + os.sep):
        raise SystemExit(f"refuse to write under checkpoint dir {ckpt_dir}")
    if not os.path.isfile(ckpt_abs):
        raise SystemExit(f"checkpoint not found: {ckpt_abs}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    set_seed(args.seed)

    md5_before = file_md5(ckpt_abs)
    print(f"checkpoint md5: {md5_before}", flush=True)
    if args.expected_ckpt_md5 and md5_before != args.expected_ckpt_md5:
        raise SystemExit(
            f"checkpoint md5 mismatch: got {md5_before}, expected {args.expected_ckpt_md5}"
        )

    (
        all_train_examples,
        eval_examples,
        meta,
        _probe_ids,
        _probe_lengths,
        _probe_ts,
    ) = load_kuairand_full(
        args.log_paths,
        args.max_users,
        args.max_seq_len,
        args.min_item_freq,
        args.max_items,
        args.prefixes_per_user,
        args.n_probe,
    )
    probe_uids = set(int(uid) for uid in meta["probe_user_ids"])
    # Preserve the freshness protocol's no-probe-leakage constraint while
    # evaluating on the exact leave-last-out set used by the anchor checkpoint.
    train_examples = [
        ex for ex in all_train_examples if int(ex["user_id"]) not in probe_uids
    ]
    print(
        f"train_examples={len(train_examples)} eval_examples={len(eval_examples)} "
        f"num_items={meta['num_items']}",
        flush=True,
    )

    global_setup = {
        "protocol": "dense_timescale_ablation_v1",
        "claim_doc": "docs/hstu_dense_two_timescale_claim.md",
        "checkpoint": ckpt_abs,
        "checkpoint_md5": md5_before,
        "arms": args.arms,
        "args": vars(args),
        "meta": {k: meta[k] for k in meta if k != "probe_user_ids"},
        "n_probe_excluded_from_stream_train": len(probe_uids),
        "n_eval_examples": len(eval_examples),
        "n_train_examples": len(train_examples),
    }
    # Avoid array-job races on shared files when launching one arm per Slurm task.
    setup_name = (
        "setup.json"
        if len(args.arms) > 1
        else f"setup_arm_{args.arms[0]}.json"
    )
    with open(os.path.join(args.output_dir, setup_name), "w") as f:
        json.dump(global_setup, f, indent=2)

    summaries: Dict[str, Any] = {}
    for arm in args.arms:
        summaries[arm] = run_one_arm(
            arm, args, meta, train_examples, eval_examples
        )

    # Multi-arm local run: write full table. Single-arm (Slurm array): arm dir only;
    # use scripts/summarize_dense_timescale_ablation.py after all tasks finish.
    if len(args.arms) > 1:
        table = []
        joint_sampled_hr = summaries.get("joint", {}).get("final_sampled_hr@10")
        for arm, s in summaries.items():
            table.append(
                {
                    "arm": arm,
                    "init_hr@10": s.get("init_hr@10"),
                    "final_hr@10": s.get("final_hr@10"),
                    "delta_hr@10": s.get("delta_hr@10"),
                    "final_ndcg@10": s.get("final_ndcg@10"),
                    "init_sampled_hr@10": s.get("init_sampled_hr@10"),
                    "final_sampled_hr@10": s.get("final_sampled_hr@10"),
                    "delta_sampled_hr@10": s.get("delta_sampled_hr@10"),
                    "final_sampled_ndcg@10": s.get("final_sampled_ndcg@10"),
                    "gap_vs_joint_sampled_hr@10": (
                        None
                        if joint_sampled_hr is None
                        or s.get("final_sampled_hr@10") is None
                        else s["final_sampled_hr@10"] - joint_sampled_hr
                    ),
                    "final_dense_l2": s.get("final_dense_l2"),
                    "final_emb_l2": s.get("final_emb_l2"),
                }
            )
        with open(os.path.join(args.output_dir, "summary_table.json"), "w") as f:
            json.dump(table, f, indent=2)
        plot_compare(args.output_dir, summaries)
        print("=== summary_table ===", flush=True)
        print(json.dumps(table, indent=2), flush=True)
    print(f"done. outputs under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
