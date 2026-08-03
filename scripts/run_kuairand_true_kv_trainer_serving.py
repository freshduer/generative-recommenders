#!/usr/bin/env python3
"""
Trainer + Serving dual-model true-KV freshness protocol (KuaiRand).

Story:
  - Trainer: continues training after anchor ckpt; dense + item emb both update.
  - Serving: dense pinned at anchor; never backprops. Item emb is periodically
    synced FROM trainer (hot update into inference HSTU).
  - User KV lives on Serving. Old K/V frozen; only new tokens encoded with the
    synced emb. Oracle = full recompute on Serving with same pinned dense +
    latest synced emb.

This separates "training-time dense drift" from "serving-time emb freshness",
unlike the single-model emb-only stationary script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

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
encode_with_emb = _s.encode_with_emb
set_seed = _s.set_seed
file_md5 = _s.file_md5
load_stationary_protocol = _s.load_stationary_protocol
safe_load_checkpoint = _s.safe_load_checkpoint
batch_from_visits = _s.batch_from_visits
cos_mean = _s.cos_mean
l2_mean = _s.l2_mean
per_user_cos = _s.per_user_cos
per_user_l2 = _s.per_user_l2
full_catalog_topk = _s.full_catalog_topk
jaccard_sets = _s.jaccard_sets
overlap_at_k = _s.overlap_at_k
rank_of_target = _s.rank_of_target
emb_delta_stats = _s.emb_delta_stats
probe_history_emb_delta = _s.probe_history_emb_delta
relevant_item_emb_delta = _s.relevant_item_emb_delta
cache_staleness_stats = _s.cache_staleness_stats
check_prefix_immutability = _s.check_prefix_immutability
kv_discrepancy_by_cohort = _s.kv_discrepancy_by_cohort
encode_full_cache = _s.encode_full_cache
run_train_steps = _s.run_train_steps
make_birth_visit = _s.make_birth_visit
plot_results = _s.plot_results
encode_prefill_cache = _s.encode_prefill_cache
encode_append_tokens_true_kv = _s.encode_append_tokens_true_kv
_clone_cache = _s._clone_cache
ANCHOR_MD5_EXPECTED = _s.ANCHOR_MD5_EXPECTED

_spath_metrics = os.path.join(REPO_ROOT, "scripts", "true_kv_sharp_metrics.py")
_mspec = importlib.util.spec_from_file_location("true_kv_sharp_metrics", _spath_metrics)
assert _mspec and _mspec.loader
_m = importlib.util.module_from_spec(_mspec)
_mspec.loader.exec_module(_m)
sharp_ranking_metrics = _m.sharp_ranking_metrics
plot_sharp_metrics = _m.plot_sharp_metrics


def freeze_all(model: torch.nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_all(model: torch.nn.Module) -> int:
    n = 0
    for p in model.parameters():
        p.requires_grad = True
        n += p.numel()
    return n


@torch.no_grad()
def sync_item_emb(trainer: torch.nn.Module, serving: torch.nn.Module) -> torch.Tensor:
    """Copy trainer item emb → serving. Returns CPU clone snapshot."""
    src = trainer._embedding_module._item_emb.weight
    dst = serving._embedding_module._item_emb.weight
    dst.data.copy_(src.data)
    return src.detach().cpu().clone()


def dense_state_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if "item_emb" in name:
            continue
        out[name] = param.detach().float().cpu().clone()
    return out


def dense_param_l2_vs_state(model: torch.nn.Module, pinned: Dict[str, torch.Tensor]) -> float:
    """Global L2 over non-embedding params vs a CPU pinned state."""
    sq = 0.0
    for name, param in model.named_parameters():
        if "item_emb" in name:
            continue
        d = param.detach().float().cpu() - pinned[name]
        sq += float(d.pow(2).sum())
    return sq ** 0.5


def dense_param_l2(a: torch.nn.Module, b: torch.nn.Module) -> float:
    """Global L2 over non-embedding params between two models."""
    sq = 0.0
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        if "item_emb" in na:
            continue
        d = pa.detach().float() - pb.detach().float()
        sq += float(d.pow(2).sum())
    return sq ** 0.5


def main() -> None:
    p = argparse.ArgumentParser(
        description="Trainer+Serving dual-model true KV under emb sync."
    )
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
        default="results/freshness_sidecar/kuairand_true_kv_trainer_serving_v20x10",
    )
    p.add_argument(
        "--checkpoint",
        default="results/attention_qk_heatmap/kuairand_b5_full_v2/checkpoint_best.pt",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20260727)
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
    p.add_argument("--burn-in-steps", type=int, default=1000)
    p.add_argument("--gap", type=int, default=400)
    p.add_argument("--rebuild-every", type=int, default=2)
    p.add_argument("--sanity-cos-threshold", type=float, default=0.995)
    p.add_argument("--immutability-atol", type=float, default=1e-5)
    p.add_argument("--expected-ckpt-md5", default=ANCHOR_MD5_EXPECTED)
    args = p.parse_args()

    assert args.max_seq_len == args.visit_len * args.n_visits
    assert args.min_probe_tokens > args.max_seq_len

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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    md5_before = file_md5(ckpt_abs)
    print(f"checkpoint md5 before load: {md5_before}", flush=True)
    if args.expected_ckpt_md5 and md5_before != args.expected_ckpt_md5:
        raise SystemExit(
            f"checkpoint md5 mismatch: got {md5_before}, expected {args.expected_ckpt_md5}"
        )

    meta, train_examples, visits_by_user = load_stationary_protocol(
        args.log_paths,
        args.max_users,
        args.max_items,
        args.min_item_freq,
        args.max_seq_len,
        args.visit_len,
        args.n_visits,
        args.n_probe,
        args.prefixes_per_user,
        args.min_probe_tokens,
    )
    probe_uids = meta["probe_user_ids"]

    setup = {
        "args": vars(args),
        "meta": meta,
        "protocol": {
            "name": "true_kv_trainer_serving_dual",
            "description": (
                "Dual model: Trainer continues full (dense+emb) SampledSoftmax "
                "updates from anchor. Serving keeps dense pinned at anchor and "
                "only receives item-emb syncs from Trainer. True KV / oracle / "
                "staleness are measured on Serving only."
            ),
            "checkpoint": ckpt_abs,
            "checkpoint_readonly": True,
            "checkpoint_md5_before": md5_before,
            "trainer_updates_dense": True,
            "serving_dense_pinned": True,
            "emb_sync_trainer_to_serving": True,
            "probe_excluded_from_train": True,
            "serving_lengths": [args.visit_len * (i + 1) for i in range(args.n_visits)],
            "no_left_truncation": True,
        },
    }
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)

    def _make_model():
        return build_hstu(
            num_items=meta["num_items"],
            max_seq=args.max_seq_len,
            dim=args.dim,
            n_blocks=args.n_blocks,
            dropout=args.dropout,
        ).to(device)

    trainer = _make_model()
    ckpt_info = safe_load_checkpoint(trainer, ckpt_abs, device)
    serving = _make_model()
    safe_load_checkpoint(serving, ckpt_abs, device)
    md5_after_load = file_md5(ckpt_abs)
    if md5_after_load != md5_before:
        raise SystemExit("FATAL: checkpoint file changed during load")

    n_train = unfreeze_all(trainer)
    freeze_all(serving)
    serving.eval()
    print(
        f"trainer trainable params={n_train}; serving fully frozen "
        f"(emb only via sync)",
        flush=True,
    )

    emb_params = []
    dense_params = []
    for name, param in trainer.named_parameters():
        if "item_emb" in name:
            emb_params.append(param)
        else:
            dense_params.append(param)
    opt = torch.optim.AdamW(
        [
            {"params": emb_params, "lr": args.emb_lr},
            {"params": dense_params, "lr": args.dense_lr},
        ],
        weight_decay=args.weight_decay,
    )
    ar_loss = SampledSoftmaxLoss(
        num_to_sample=args.num_negatives,
        softmax_temperature=args.softmax_temperature,
        model=trainer,
    ).to(device)
    negatives = LocalNegativesSampler(
        num_items=meta["num_items"],
        item_emb=trainer._embedding_module._item_emb,
        all_item_ids=list(range(1, meta["num_items"] + 1)),
        l2_norm=True,
        l2_norm_eps=1e-6,
    ).to(device)
    rng = np.random.default_rng(args.seed)
    loss_log: List[Dict[str, Any]] = []
    global_step = 0
    dense_drift_log: List[Dict[str, Any]] = []
    resume_path = os.path.join(args.output_dir, "resume.pt")

    # pinned dense reference captured once after serving load (CPU)
    pinned_dense = dense_state_cpu(serving)

    if os.path.isfile(resume_path):
        print(f"Found resume file; skip burn-in/sanity and jump to main loop", flush=True)
        e0 = serving._embedding_module._item_emb.weight.detach().cpu().clone()
        emb_snaps = [e0]
        no_update_sanity = {"passed": True, "min_cosine": 1.0, "note": "skipped on resume"}
        # placeholders; overwritten when loading resume in main section
        ids0 = lens0 = ts0 = tgt0 = u_ora0 = None
    else:
        print(
            f"=== trainer burn-in {args.burn_in_steps} steps (dense+emb) ===",
            flush=True,
        )
        global_step = run_train_steps(
            trainer,
            opt,
            ar_loss,
            negatives,
            train_examples,
            rng,
            args.burn_in_steps,
            args.batch_size,
            args.max_seq_len,
            device,
            "burn_in",
            loss_log,
            global_step,
        )
        # sync after burn-in → define serving e0
        e0 = sync_item_emb(trainer, serving)
        emb_snaps = [e0]
        dense_drift_log.append(
            {
                "visit": 0,
                "global_step": global_step,
                "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
                "serving_vs_pinned_dense_l2": dense_param_l2_vs_state(serving, pinned_dense),
            }
        )
        print(
            f"  synced emb after burn-in; serving_vs_pinned_dense_l2="
            f"{dense_drift_log[-1]['serving_vs_pinned_dense_l2']:.6e}",
            flush=True,
        )

        # ---- no-update sanity on Serving with frozen e0 ----
        print("=== serving no-update sanity (true KV vs oracle @ frozen emb) ===", flush=True)
        v0 = [visits_by_user[u][0] for u in probe_uids]
        ids0, lens0, ts0, tgt0 = batch_from_visits(v0, args.max_seq_len, device)
        u_pre, cache_nu = encode_prefill_cache(serving, ids0, lens0, ts0, e0)
        u_ora0 = encode_with_emb(serving, ids0, lens0, ts0, e0)
        prefill_cos = cos_mean(u_pre, u_ora0)
        print(f"  prefill vs oracle cos={prefill_cos:.8f}", flush=True)
        if prefill_cos < args.sanity_cos_threshold:
            raise SystemExit(f"FAIL: prefill cosine {prefill_cos}")

        nu_rows = [{"visit": 0, "cosine": prefill_cos, "l2": l2_mean(u_pre.cpu(), u_ora0.cpu())}]
        cur_len_nu = lens0.clone()
        cache_nu_run = cache_nu
        for v in range(1, args.n_visits):
            visits_now = [visits_by_user[u][v] for u in probe_uids]
            ids, lens, ts, _ = batch_from_visits(visits_now, args.max_seq_len, device)
            start_len = int(cur_len_nu[0].item())
            end_len = int(lens[0].item())
            cache_before = _clone_cache(cache_nu_run)
            old_lengths = cur_len_nu.clone()
            u_kv, cache_nu_run, cur_len_nu = encode_append_tokens_true_kv(
                serving,
                cache_nu_run,
                cur_len_nu,
                ids,
                ts,
                e0,
                start_len=start_len,
                end_len=end_len,
            )
            imm = check_prefix_immutability(
                cache_before, cache_nu_run, old_lengths, cur_len_nu, atol=args.immutability_atol
            )
            if not imm["ok"]:
                raise SystemExit(f"FAIL: immutability in sanity: {imm}")
            u_ora = encode_with_emb(serving, ids, lens, ts, e0)
            c = cos_mean(u_kv.cpu(), u_ora.cpu())
            print(f"  no-update visit{v} cos={c:.8f}", flush=True)
            nu_rows.append({"visit": v, "cosine": c, "l2": l2_mean(u_kv.cpu(), u_ora.cpu()), "immutability": imm})
            if c < args.sanity_cos_threshold:
                raise SystemExit(f"FAIL: no-update sanity cos {c} at visit {v}")
        no_update_sanity = {
            "passed": True,
            "min_cosine": float(min(r["cosine"] for r in nu_rows)),
            "prefill_cosine": prefill_cos,
            "per_visit": nu_rows,
            "note": "serving frozen emb; true-KV append must match full oracle (~1)",
        }
        print(f"no-update sanity PASSED min_cos={no_update_sanity['min_cosine']:.8f}", flush=True)

    start_visit = 1
    per_visit: List[Dict[str, Any]] = []

    # ---- main: trainer updates → sync emb → serving true KV ----
    print("=== main: trainer(dense+emb) → sync emb → serving true KV ===", flush=True)
    if os.path.isfile(resume_path):
        print(f"RESUMING from {resume_path}", flush=True)
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        trainer.load_state_dict(ck["trainer"])
        serving._embedding_module._item_emb.weight.data.copy_(ck["serving_emb"].to(device))
        opt.load_state_dict(ck["opt"])
        emb_snaps = [t.cpu() for t in ck["emb_snaps"]]
        e0 = emb_snaps[0]
        per_visit = ck["per_visit"]
        loss_log = ck["loss_log"]
        dense_drift_log = ck["dense_drift_log"]
        global_step = int(ck["global_step"])
        start_visit = int(ck["next_visit"])
        cur_lengths = ck["cur_lengths"].to(device)
        birth = ck["birth"].to(device)
        cache = ck["cache"]
        no_update_sanity = ck["no_update_sanity"]
        print(f"  resume at visit={start_visit}, gstep={global_step}", flush=True)
        ids0, lens0, ts0, tgt0 = batch_from_visits(
            [visits_by_user[u][0] for u in probe_uids], args.max_seq_len, device
        )
    else:
        u_kv, cache = encode_prefill_cache(serving, ids0, lens0, ts0, e0)
        cur_lengths = lens0.clone()
        birth = make_birth_visit(
            len(probe_uids), args.max_seq_len, args.visit_len, 0, device
        )

        top_kv0 = full_catalog_topk(u_kv.cpu(), e0, k=10)
        top_ora0 = full_catalog_topk(u_ora0.cpu(), e0, k=10)
        ranks_kv0 = rank_of_target(u_kv, e0.to(device), tgt0).cpu()
        ranks_ora0 = rank_of_target(u_ora0, e0.to(device), tgt0).cpu()
        overlaps0 = [
            overlap_at_k(top_kv0[i].tolist(), top_ora0[i].tolist())
            for i in range(len(probe_uids))
        ]
        jacs0 = [
            jaccard_sets(top_kv0[i].tolist(), top_ora0[i].tolist())
            for i in range(len(probe_uids))
        ]
        sharp0 = sharp_ranking_metrics(u_kv.cpu(), u_ora0.cpu(), e0, k=10, union_m=100, proj_m=50)
        stale0 = cache_staleness_stats(ids0.cpu(), lens0.cpu(), birth.cpu(), e0, emb_snaps)
        row0 = {
            "visit": 0,
            "prefix_len": args.visit_len,
            "cosine_true_kv": 1.0,
            "l2_true_kv": 0.0,
            "per_user_cosine": [1.0] * len(probe_uids),
            "per_user_l2": [0.0] * len(probe_uids),
            "top10_overlap": float(np.mean(overlaps0)),
            "top10_jaccard": float(np.mean(jacs0)),
            "per_user_top10_overlap": overlaps0,
            "per_user_top10_jaccard": jacs0,
            "sharp": sharp0,
            "hr10_true_kv": float((ranks_kv0 <= 10).float().mean()),
            "hr10_oracle": float((ranks_ora0 <= 10).float().mean()),
            "mean_rank_true_kv": float(ranks_kv0.float().mean()),
            "mean_rank_oracle": float(ranks_ora0.float().mean()),
            "per_user_rank_true_kv": [int(x) for x in ranks_kv0],
            "per_user_rank_oracle": [int(x) for x in ranks_ora0],
            "emb_delta_step": {"mean": 0.0},
            "emb_delta_vs_e0": {"mean": 0.0},
            "probe_history_delta_vs_e0": {"mean": 0.0, "n": 0},
            "relevant_item_delta_vs_e0": {"mean": 0.0, "n": 0},
            "cache_staleness": stale0,
            "kv_discrepancy": None,
            "immutability": {"ok": True, "note": "prefill"},
            "cosine_rebuild": 1.0,
            "trainer_vs_serving_dense_l2": dense_drift_log[-1]["trainer_vs_serving_dense_l2"],
            "serving_vs_pinned_dense_l2": dense_drift_log[-1]["serving_vs_pinned_dense_l2"],
        }
        per_visit.append(row0)
        print(
            json.dumps(
                {
                    k: row0[k]
                    for k in (
                        "visit",
                        "cosine_true_kv",
                        "top10_overlap",
                        "serving_vs_pinned_dense_l2",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
        torch.save(
            {
                "next_visit": 1,
                "global_step": global_step,
                "trainer": trainer.state_dict(),
                "serving_emb": serving._embedding_module._item_emb.weight.detach().cpu(),
                "opt": opt.state_dict(),
                "emb_snaps": emb_snaps,
                "per_visit": per_visit,
                "loss_log": loss_log,
                "dense_drift_log": dense_drift_log,
                "no_update_sanity": no_update_sanity,
                "cur_lengths": cur_lengths.detach().cpu(),
                "birth": birth.detach().cpu(),
                "cache": _clone_cache(cache),
            },
            resume_path,
        )

    for v in range(start_visit, args.n_visits):
        print(
            f"--- trainer gap {args.gap} steps → sync e_{v} (gstep={global_step}) ---",
            flush=True,
        )
        global_step = run_train_steps(
            trainer,
            opt,
            ar_loss,
            negatives,
            train_examples,
            rng,
            args.gap,
            args.batch_size,
            args.max_seq_len,
            device,
            f"gap_v{v}",
            loss_log,
            global_step,
        )
        emb_now = sync_item_emb(trainer, serving)
        emb_snaps.append(emb_now)
        dlog = {
            "visit": v,
            "global_step": global_step,
            "trainer_vs_serving_dense_l2": dense_param_l2(trainer, serving),
            "serving_vs_pinned_dense_l2": dense_param_l2_vs_state(serving, pinned_dense),
        }
        dense_drift_log.append(dlog)
        print(
            f"  synced emb; trainer_vs_serving_dense_l2="
            f"{dlog['trainer_vs_serving_dense_l2']:.6f} "
            f"serving_vs_pinned_dense_l2={dlog['serving_vs_pinned_dense_l2']:.6e}",
            flush=True,
        )
        if dlog["serving_vs_pinned_dense_l2"] > 1e-5:
            raise SystemExit("FAIL: serving dense drifted from pinned anchor")

        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, targets = batch_from_visits(visits_now, args.max_seq_len, device)
        start_len = int(cur_lengths[0].item())
        end_len = int(lens[0].item())
        assert end_len == start_len + args.visit_len

        cache_before = _clone_cache(cache)
        old_lengths = cur_lengths.clone()
        print(f"  serving true-KV append [{start_len},{end_len}) with synced e_{v}...", flush=True)
        u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
            serving,
            cache,
            cur_lengths,
            ids,
            ts,
            emb_now,
            start_len=start_len,
            end_len=end_len,
        )
        imm = check_prefix_immutability(
            cache_before, cache, old_lengths, cur_lengths, atol=args.immutability_atol
        )
        print(f"  immutability: {imm}", flush=True)
        if not imm["ok"]:
            raise SystemExit(f"FAIL: cache immutability: {imm}")
        birth[:, start_len:end_len] = v

        u_kv_cpu = u_kv.cpu()
        u_oracle = encode_with_emb(serving, ids, lens, ts, emb_now).cpu()
        _, oracle_cache = encode_full_cache(serving, ids, lens, ts, emb_now)
        disc = kv_discrepancy_by_cohort(
            cache, oracle_cache, cur_lengths, birth, args.visit_len
        )

        top_kv = full_catalog_topk(u_kv_cpu, emb_now, k=10)
        top_ora = full_catalog_topk(u_oracle, emb_now, k=10)
        ranks_kv = rank_of_target(u_kv, emb_now.to(device), targets).cpu()
        ranks_ora = rank_of_target(
            encode_with_emb(serving, ids, lens, ts, emb_now),
            emb_now.to(device),
            targets,
        ).cpu()
        overlaps = [
            overlap_at_k(top_kv[i].tolist(), top_ora[i].tolist())
            for i in range(len(probe_uids))
        ]
        jacs = [
            jaccard_sets(top_kv[i].tolist(), top_ora[i].tolist())
            for i in range(len(probe_uids))
        ]
        sharp = sharp_ranking_metrics(
            u_kv_cpu, u_oracle, emb_now, k=10, union_m=100, proj_m=50
        )
        stale = cache_staleness_stats(
            ids.cpu(), lens.cpu(), birth.cpu(), emb_now, emb_snaps
        )
        d_step = emb_delta_stats(emb_now, emb_snaps[v - 1])
        d_e0 = emb_delta_stats(emb_now, emb_snaps[0])
        d_hist = probe_history_emb_delta(emb_now, emb_snaps[0], visits_now)
        d_rel = relevant_item_emb_delta(emb_now, emb_snaps[0], visits_now)

        row: Dict[str, Any] = {
            "visit": v,
            "prefix_len": end_len,
            "cosine_true_kv": cos_mean(u_kv_cpu, u_oracle),
            "l2_true_kv": l2_mean(u_kv_cpu, u_oracle),
            "per_user_cosine": per_user_cos(u_kv_cpu, u_oracle),
            "per_user_l2": per_user_l2(u_kv_cpu, u_oracle),
            "top10_overlap": float(np.mean(overlaps)),
            "top10_jaccard": float(np.mean(jacs)),
            "per_user_top10_overlap": overlaps,
            "per_user_top10_jaccard": jacs,
            "sharp": sharp,
            "hr10_true_kv": float((ranks_kv <= 10).float().mean()),
            "hr10_oracle": float((ranks_ora <= 10).float().mean()),
            "mean_rank_true_kv": float(ranks_kv.float().mean()),
            "mean_rank_oracle": float(ranks_ora.float().mean()),
            "per_user_rank_true_kv": [int(x) for x in ranks_kv],
            "per_user_rank_oracle": [int(x) for x in ranks_ora],
            "emb_delta_step": d_step,
            "emb_delta_vs_e0": d_e0,
            "probe_history_delta_vs_e0": d_hist,
            "relevant_item_delta_vs_e0": d_rel,
            "cache_staleness": stale,
            "kv_discrepancy": disc,
            "immutability": imm,
            "global_step": global_step,
            "trainer_vs_serving_dense_l2": dlog["trainer_vs_serving_dense_l2"],
            "serving_vs_pinned_dense_l2": dlog["serving_vs_pinned_dense_l2"],
        }
        if args.rebuild_every > 0 and v % args.rebuild_every == 0:
            u_reb, _ = encode_prefill_cache(serving, ids, lens, ts, emb_now)
            row["cosine_rebuild"] = cos_mean(u_reb.cpu(), u_oracle)
            row["l2_rebuild"] = l2_mean(u_reb.cpu(), u_oracle)
            print(
                f"  periodic rebuild cos vs oracle={row['cosine_rebuild']:.6f}",
                flush=True,
            )
        per_visit.append(row)
        print(
            json.dumps(
                {
                    "visit": v,
                    "cosine_true_kv": row["cosine_true_kv"],
                    "l2_true_kv": row["l2_true_kv"],
                    "top10_overlap": row["top10_overlap"],
                    "spearman_full": sharp["spearman_full"],
                    "pairwise_agree_union_topm": sharp["pairwise_agree_union_topm"],
                    "oracle_top10_margin": sharp["oracle_top10_margin"],
                    "angle_deg": sharp["angle_deg"],
                    "du_proj_ratio_top_items": sharp["du_proj_ratio_top_items"],
                    "staleness_mean": stale["mean"],
                    "emb_delta_vs_e0_mean": d_e0["mean"],
                    "trainer_vs_serving_dense_l2": row["trainer_vs_serving_dense_l2"],
                },
                indent=2,
            ),
            flush=True,
        )
        torch.save(
            {
                "next_visit": v + 1,
                "global_step": global_step,
                "trainer": trainer.state_dict(),
                "serving_emb": serving._embedding_module._item_emb.weight.detach().cpu(),
                "opt": opt.state_dict(),
                "emb_snaps": emb_snaps,
                "per_visit": per_visit,
                "loss_log": loss_log,
                "dense_drift_log": dense_drift_log,
                "no_update_sanity": no_update_sanity,
                "cur_lengths": cur_lengths.detach().cpu(),
                "birth": birth.detach().cpu(),
                "cache": _clone_cache(cache),
            },
            resume_path,
        )
        print(f"  saved resume → next_visit={v+1}", flush=True)

    # remove duplicate old loop body by jumping to finalize
    md5_end = file_md5(ckpt_abs)
    if md5_end != md5_before:
        raise SystemExit("FATAL: checkpoint file changed during experiment")

    results = {
        "protocol": setup["protocol"],
        "checkpoint_info": ckpt_info,
        "checkpoint_md5_before": md5_before,
        "checkpoint_md5_after_load": md5_after_load,
        "checkpoint_md5_end": md5_end,
        "checkpoint_readonly": True,
        "training": {
            "burn_in_steps": args.burn_in_steps,
            "gap": args.gap,
            "emb_lr": args.emb_lr,
            "dense_lr": args.dense_lr,
            "weight_decay": args.weight_decay,
            "num_negatives": args.num_negatives,
            "softmax_temperature": args.softmax_temperature,
            "batch_size": args.batch_size,
            "trainer_updates_dense": True,
            "n_train_examples": meta["n_train_examples"],
            "n_train_users": meta["n_train_users"],
            "final_global_step": global_step,
        },
        "no_update_sanity": no_update_sanity,
        "loss_trajectory": loss_log,
        "dense_drift_log": dense_drift_log,
        "per_visit": per_visit,
        "probe_user_ids": probe_uids,
        "interpretation_note": (
            "Serving dense is pinned; only emb syncs from Trainer. "
            "True-KV error is vs Serving full-recompute oracle (same pinned dense). "
            "trainer_vs_serving_dense_l2 should grow; serving_vs_pinned_dense_l2 ~ 0."
        ),
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    plot_results(args.output_dir, results)
    plot_sharp_metrics(args.output_dir, per_visit)
    print("DONE", flush=True)
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "min_no_update_cos": no_update_sanity["min_cosine"],
                "visits": [
                    {
                        "v": r["visit"],
                        "cos": r["cosine_true_kv"],
                        "overlap": r["top10_overlap"],
                        "staleness": r["cache_staleness"]["mean"],
                        "trainer_dense_l2": r.get("trainer_vs_serving_dense_l2"),
                    }
                    for r in per_visit
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
