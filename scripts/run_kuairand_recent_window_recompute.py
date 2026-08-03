#!/usr/bin/env python3
"""
Recent-window suffix recompute vs true-KV vs full oracle (KuaiRand dual protocol).

At each visit on Serving:
  - true_kv: freeze historical KV; only newly appended tokens use current emb
  - window_W: keep stale prefix KV; recompute suffix [L-W, L) via delta append
              with CURRENT emb. Delta path is patched to LayerNorm the *full*
              jagged hidden first, then select only the recompute positions for
              UVQK (not a full prefill).
              When W>=L: full rebuild via prefill (== oracle).
  - oracle: full recompute with current emb

Reports Top10 overlap / angle / cosine vs oracle for each W.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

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

_tspath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_true_kv_trainer_serving.py")
_tspec = importlib.util.spec_from_file_location("kr_dual", _tspath)
assert _tspec and _tspec.loader
_ts = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(_ts)

_kvpath = os.path.join(REPO_ROOT, "scripts", "run_kuairand_kv_cache_visit_accum.py")
_kvspec = importlib.util.spec_from_file_location("kuai_kv", _kvpath)
assert _kvspec and _kvspec.loader
_kv = importlib.util.module_from_spec(_kvspec)
_kvspec.loader.exec_module(_kv)

build_hstu = _s.build_hstu
encode_with_emb = _s.encode_with_emb
set_seed = _s.set_seed
file_md5 = _s.file_md5
load_stationary_protocol = _s.load_stationary_protocol
safe_load_checkpoint = _s.safe_load_checkpoint
batch_from_visits = _s.batch_from_visits
cos_mean = _s.cos_mean
overlap_at_k = _s.overlap_at_k
jaccard_sets = _s.jaccard_sets
full_catalog_topk = _s.full_catalog_topk
run_train_steps = _s.run_train_steps
encode_prefill_cache = _s.encode_prefill_cache
encode_append_tokens_true_kv = _s.encode_append_tokens_true_kv
_clone_cache = _s._clone_cache
check_prefix_immutability = _s.check_prefix_immutability
ANCHOR_MD5_EXPECTED = _s.ANCHOR_MD5_EXPECTED

freeze_all = _ts.freeze_all
unfreeze_all = _ts.unfreeze_all
sync_item_emb = _ts.sync_item_emb
dense_state_cpu = _ts.dense_state_cpu
dense_param_l2_vs_state = _ts.dense_param_l2_vs_state

CacheLayers = _kv.CacheLayers
pad_for_hstu = _kv.pad_for_hstu
normalize_t = _kv.normalize_t


def _truncate_cache(
    cache: CacheLayers, old_lengths: torch.Tensor, new_lengths: torch.Tensor
) -> CacheLayers:
    """Keep only the first new_lengths[b] tokens of each row."""
    assert int((new_lengths <= old_lengths).all().item()) == 1
    device = new_lengths.device
    B = int(new_lengths.numel())
    old_off = torch.ops.fbgemm.asynchronous_complete_cumsum(old_lengths)
    new_off = torch.ops.fbgemm.asynchronous_complete_cumsum(new_lengths)
    out: CacheLayers = []
    for v, pq, pk, o in cache:
        nv = torch.zeros(
            int(new_off[-1].item()), v.shape[-1], device=device, dtype=v.dtype
        )
        no = torch.zeros(
            int(new_off[-1].item()), o.shape[-1], device=device, dtype=o.dtype
        )
        npq = pq.clone()
        npk = pk.clone()
        for b in range(B):
            Lnew = int(new_lengths[b].item())
            o0 = int(old_off[b].item())
            n0 = int(new_off[b].item())
            if Lnew > 0:
                nv[n0 : n0 + Lnew] = v[o0 : o0 + Lnew]
                no[n0 : n0 + Lnew] = o[o0 : o0 + Lnew]
            if Lnew < npk.size(1):
                npk[b, Lnew:] = 0
                npq[b, Lnew:] = 0
        out.append((nv, npq, npk, no))
    return out


def _patch_hstu_delta_norm_full_then_select(model) -> None:
    """
    Patch HSTU layers: on delta path, LayerNorm *full* jagged x first, then
    select recompute rows for UVQK. Residual still uses the selected (pre-norm) x.
    Does NOT full-prefill; prefix KV stays whatever is in cache.
    """
    import torch.nn.functional as F
    from generative_recommenders.research.modeling.sequential.hstu import (
        SequentialTransductionUnitJagged,
        _hstu_attention_maybe_from_cache,
    )

    def _forward_patched(
        self,
        x,
        x_offsets,
        all_timestamps,
        invalid_attn_mask,
        delta_x_offsets=None,
        cache=None,
        return_cache_states=False,
    ):
        n: int = invalid_attn_mask.size(-1)
        cached_q = None
        cached_k = None
        cached_v = None
        cached_outputs = None
        x_res = x
        if delta_x_offsets is not None:
            assert cache is not None
            cached_v, cached_q, cached_k, cached_outputs = cache
            # full-seq norm, then select only recompute positions for UVQK
            normed_x = self._norm_input(x)
            normed_x = normed_x[delta_x_offsets[0], :]
            x_res = x[delta_x_offsets[0], :]
        else:
            normed_x = self._norm_input(x)

        if self._linear_config == "uvqk":
            batched_mm_output = torch.mm(normed_x, self._uvqk)
            if self._linear_activation == "silu":
                batched_mm_output = F.silu(batched_mm_output)
            elif self._linear_activation == "none":
                pass
            else:
                raise ValueError(self._linear_activation)
            u, v, q, k = torch.split(
                batched_mm_output,
                [
                    self._linear_dim * self._num_heads,
                    self._linear_dim * self._num_heads,
                    self._attention_dim * self._num_heads,
                    self._attention_dim * self._num_heads,
                ],
                dim=1,
            )
        else:
            raise ValueError(f"Unknown self._linear_config {self._linear_config}")

        if delta_x_offsets is not None:
            v = cached_v.index_copy_(dim=0, index=delta_x_offsets[0], source=v)

        if self._normalization == "rel_bias" or self._normalization == "hstu_rel_bias":
            assert self._rel_attn_bias is not None
            attn_output, padded_q, padded_k = _hstu_attention_maybe_from_cache(
                num_heads=self._num_heads,
                attention_dim=self._attention_dim,
                linear_dim=self._linear_dim,
                q=q,
                k=k,
                v=v,
                cached_q=cached_q,
                cached_k=cached_k,
                delta_x_offsets=delta_x_offsets,
                x_offsets=x_offsets,
                all_timestamps=all_timestamps,
                invalid_attn_mask=invalid_attn_mask,
                rel_attn_bias=self._rel_attn_bias,
            )
        else:
            raise ValueError(f"Unknown normalization method {self._normalization}")

        attn_output = (
            attn_output
            if delta_x_offsets is None
            else attn_output[delta_x_offsets[0], :]
        )
        if self._concat_ua:
            a = self._norm_attn_output(attn_output)
            o_input = torch.cat([u, a, u * a], dim=-1)
        else:
            o_input = u * self._norm_attn_output(attn_output)

        new_outputs = (
            self._o(
                F.dropout(
                    o_input,
                    p=self._dropout_ratio,
                    training=self.training,
                )
            )
            + x_res
        )

        if delta_x_offsets is not None:
            new_outputs = cached_outputs.index_copy_(
                dim=0, index=delta_x_offsets[0], source=new_outputs
            )

        if return_cache_states and delta_x_offsets is None:
            v = v.contiguous()

        return new_outputs, (v, padded_q, padded_k, new_outputs)

    for layer in model._hstu._attention_layers:
        assert isinstance(layer, SequentialTransductionUnitJagged)
        layer.forward = _forward_patched.__get__(layer, SequentialTransductionUnitJagged)


@torch.no_grad()
def encode_suffix_recompute(
    model,
    cache: CacheLayers,
    cur_lengths: torch.Tensor,
    past_ids: torch.Tensor,
    past_ts: torch.Tensor,
    emb_table: torch.Tensor,
    window_w: int,
    max_output_length: int = 11,
) -> Tuple[torch.Tensor, CacheLayers, torch.Tensor]:
    """
    Stale-prefix + suffix delta replay (NOT full prefill).
    When W >= L, fall back to prefill (== oracle rebuild).
    """
    end_len = int(cur_lengths[0].item())
    assert torch.all(cur_lengths == end_len)
    w_eff = min(int(window_w), end_len)
    start_len = end_len - w_eff

    if start_len <= 0:
        # full-length window: must rebuild entire cache
        u, cache_full = encode_prefill_cache(
            model, past_ids, cur_lengths, past_ts, emb_table, max_output_length
        )
        return u, cache_full, cur_lengths.clone()

    new_lengths = torch.full_like(cur_lengths, start_len)
    cache_pref = _truncate_cache(cache, cur_lengths, new_lengths)
    return encode_append_tokens_true_kv(
        model,
        cache_pref,
        new_lengths,
        past_ids,
        past_ts,
        emb_table,
        start_len=start_len,
        end_len=end_len,
        max_output_length=max_output_length,
    )

def _angle_deg_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    c = (F.normalize(a.float(), dim=-1) * F.normalize(b.float(), dim=-1)).sum(-1).clamp(-1, 1)
    return float(torch.rad2deg(torch.acos(c)).mean())


def eval_vs_oracle(
    u: torch.Tensor, u_ora: torch.Tensor, emb: torch.Tensor, k: int = 10
) -> Dict[str, float]:
    top_u = full_catalog_topk(u.cpu(), emb, k=k)
    top_o = full_catalog_topk(u_ora.cpu(), emb, k=k)
    B = top_u.shape[0]
    overlaps = [
        overlap_at_k(top_u[i].tolist(), top_o[i].tolist()) for i in range(B)
    ]
    jacs = [jaccard_sets(top_u[i].tolist(), top_o[i].tolist()) for i in range(B)]
    return {
        "cosine": cos_mean(u.cpu(), u_ora.cpu()),
        "angle_deg": _angle_deg_mean(u, u_ora),
        "top10_overlap": float(np.mean(overlaps)),
        "top10_jaccard": float(np.mean(jacs)),
    }


def plot_window_results(out_dir: str, per_visit: List[Dict[str, Any]], windows: Sequence[int]) -> None:
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    xs = [r["visit"] for r in per_visit]

    # F1: Top10 overlap vs visit for each method
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(xs, [r["oracle"]["top10_overlap"] for r in per_visit], "k-", lw=2, label="oracle (1.0)")
    ax.plot(
        xs,
        [r["true_kv"]["top10_overlap"] for r in per_visit],
        "o--",
        label="true_kv (no recompute)",
    )
    for w in windows:
        if w <= 0:
            continue
        key = f"window_{w}"
        ax.plot(
            xs,
            [r[key]["top10_overlap"] for r in per_visit],
            "s-",
            label=f"recompute last {w}",
        )
    ax.set_xlabel("visit")
    ax.set_ylabel("Top10 overlap vs oracle")
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("F1: suffix delta (full-LN then select) → Top10 recovery")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "F1_window_top10_overlap.png"), dpi=150)
    plt.close(fig)

    # F2: angle vs visit
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(xs, [r["true_kv"]["angle_deg"] for r in per_visit], "o--", label="true_kv")
    for w in windows:
        if w <= 0:
            continue
        key = f"window_{w}"
        ax.plot(xs, [r[key]["angle_deg"] for r in per_visit], "s-", label=f"last {w}")
    ax.set_xlabel("visit")
    ax.set_ylabel("angle(u, u_oracle) deg")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("F2: suffix delta (full-LN then select) → angle recovery")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "F2_window_angle.png"), dpi=150)
    plt.close(fig)

    # F3: last visit bar — overlap recovered
    last = per_visit[-1]
    labels = ["true_kv"] + [f"W={w}" for w in windows if w > 0] + ["oracle"]
    vals = [last["true_kv"]["top10_overlap"]]
    for w in windows:
        if w > 0:
            vals.append(last[f"window_{w}"]["top10_overlap"])
    vals.append(1.0)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.bar(range(len(labels)), vals, color=["C1"] + ["C0"] * (len(labels) - 2) + ["C2"])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Top10 overlap vs oracle")
    ax.set_ylim(0.5, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(f"F3: visit{last['visit']} Top10 recovery by window")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "F3_last_visit_top10_bars.png"), dpi=150)
    plt.close(fig)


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
        default="results/freshness_sidecar/kuairand_recent_window_recompute_v3",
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
    p.add_argument("--sanity-cos-threshold", type=float, default=0.995)
    p.add_argument(
        "--windows",
        type=int,
        nargs="+",
        default=[5, 10, 20, 40, 80],
        help="suffix recompute widths (true_kv and full oracle always included)",
    )
    p.add_argument("--expected-ckpt-md5", default=ANCHOR_MD5_EXPECTED)
    args = p.parse_args()

    assert args.max_seq_len == args.visit_len * args.n_visits
    windows = sorted(set(int(w) for w in args.windows if int(w) > 0))

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt_abs = os.path.abspath(args.checkpoint)
    md5_before = file_md5(ckpt_abs)
    if args.expected_ckpt_md5 and md5_before != args.expected_ckpt_md5:
        raise SystemExit(f"md5 mismatch {md5_before}")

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
            "name": "recent_window_delta_full_ln_then_select",
            "windows": windows,
            "description": (
                "Trainer dense+emb; Serving pins dense and syncs emb. "
                "Window: truncate stale prefix + delta-replay suffix. "
                "Delta path LayerNorms full jagged x then selects recompute rows "
                "for UVQK (not full prefill). W>=L uses prefill (==oracle)."
            ),
        },
    }
    with open(os.path.join(args.output_dir, "setup.json"), "w") as f:
        json.dump(setup, f, indent=2)

    def _make():
        return build_hstu(
            num_items=meta["num_items"],
            max_seq=args.max_seq_len,
            dim=args.dim,
            n_blocks=args.n_blocks,
            dropout=args.dropout,
        ).to(device)

    trainer = _make()
    safe_load_checkpoint(trainer, ckpt_abs, device)
    serving = _make()
    safe_load_checkpoint(serving, ckpt_abs, device)
    unfreeze_all(trainer)
    freeze_all(serving)
    serving.eval()
    _patch_hstu_delta_norm_full_then_select(serving)
    pinned = dense_state_cpu(serving)

    emb_params, dense_params = [], []
    for n, param in trainer.named_parameters():
        (emb_params if "item_emb" in n else dense_params).append(param)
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

    print(f"=== burn-in {args.burn_in_steps} ===", flush=True)
    global_step = run_train_steps(
        trainer, opt, ar_loss, negatives, train_examples, rng,
        args.burn_in_steps, args.batch_size, args.max_seq_len, device,
        "burn_in", loss_log, global_step,
    )
    e0 = sync_item_emb(trainer, serving)

    v0 = [visits_by_user[u][0] for u in probe_uids]
    ids0, lens0, ts0, _ = batch_from_visits(v0, args.max_seq_len, device)
    u_kv, cache = encode_prefill_cache(serving, ids0, lens0, ts0, e0)
    cur_lengths = lens0.clone()
    u_ora = encode_with_emb(serving, ids0, lens0, ts0, e0)
    assert cos_mean(u_kv, u_ora) >= args.sanity_cos_threshold

    per_visit: List[Dict[str, Any]] = []
    row0 = {
        "visit": 0,
        "prefix_len": args.visit_len,
        "true_kv": eval_vs_oracle(u_kv, u_ora, e0),
        "oracle": {"cosine": 1.0, "angle_deg": 0.0, "top10_overlap": 1.0, "top10_jaccard": 1.0},
    }
    for w in windows:
        # at visit0 everything fresh
        row0[f"window_{w}"] = dict(row0["oracle"])
    per_visit.append(row0)
    print(json.dumps({"visit": 0, "true_kv": row0["true_kv"]}, indent=2), flush=True)

    for v in range(1, args.n_visits):
        print(f"--- gap → sync e_{v} (gstep={global_step}) ---", flush=True)
        global_step = run_train_steps(
            trainer, opt, ar_loss, negatives, train_examples, rng,
            args.gap, args.batch_size, args.max_seq_len, device,
            f"gap_v{v}", loss_log, global_step,
        )
        emb_now = sync_item_emb(trainer, serving)
        assert dense_param_l2_vs_state(serving, pinned) <= 1e-5

        visits_now = [visits_by_user[u][v] for u in probe_uids]
        ids, lens, ts, _ = batch_from_visits(visits_now, args.max_seq_len, device)
        start_len = int(cur_lengths[0].item())
        end_len = int(lens[0].item())
        assert end_len == start_len + args.visit_len

        u_kv, cache, cur_lengths = encode_append_tokens_true_kv(
            serving, cache, cur_lengths, ids, ts, emb_now,
            start_len=start_len, end_len=end_len,
        )
        u_ora = encode_with_emb(serving, ids, lens, ts, emb_now)

        row: Dict[str, Any] = {
            "visit": v,
            "prefix_len": end_len,
            "true_kv": eval_vs_oracle(u_kv, u_ora, emb_now),
            "oracle": {"cosine": 1.0, "angle_deg": 0.0, "top10_overlap": 1.0, "top10_jaccard": 1.0},
            "global_step": global_step,
        }
        for w in windows:
            w_eff = min(w, end_len)
            u_w, _, _ = encode_suffix_recompute(
                serving, cache, cur_lengths, ids, ts, emb_now, window_w=w_eff
            )
            row[f"window_{w}"] = eval_vs_oracle(u_w, u_ora, emb_now)
            row[f"window_{w}"]["W_eff"] = w_eff

        per_visit.append(row)
        summary = {
            "visit": v,
            "true_kv_overlap": row["true_kv"]["top10_overlap"],
            "true_kv_angle": row["true_kv"]["angle_deg"],
        }
        for w in windows:
            summary[f"W{w}_overlap"] = row[f"window_{w}"]["top10_overlap"]
            summary[f"W{w}_angle"] = row[f"window_{w}"]["angle_deg"]
        print(json.dumps(summary, indent=2), flush=True)

    results = {
        "protocol": setup["protocol"],
        "checkpoint_md5": md5_before,
        "windows": windows,
        "per_visit": per_visit,
        "loss_trajectory": loss_log,
        "training": {
            "burn_in_steps": args.burn_in_steps,
            "gap": args.gap,
            "emb_lr": args.emb_lr,
            "dense_lr": args.dense_lr,
            "final_global_step": global_step,
        },
    }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    plot_window_results(args.output_dir, per_visit, windows)
    print("DONE", flush=True)
    last = per_visit[-1]
    print(
        json.dumps(
            {
                "visit": last["visit"],
                "true_kv": last["true_kv"],
                **{f"window_{w}": last[f"window_{w}"] for w in windows},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
