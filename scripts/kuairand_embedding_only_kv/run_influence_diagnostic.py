#!/usr/bin/env python3
"""Influence-concentration diagnostic for token-granular KV refresh.

Runs the same embedding-only walk as run_visit_angle_sidecar.py (dense weights
frozen, shared item table by default, eval users interleaved with train users).
Before each eval-user click is appended, the frozen KV state is compared with
the oracle full recompute after refreshing a chosen row subset. The last valid
row is always refreshed because it produces the user vector.

Visit convention (same as the walk): visit v is the state after v-1 appends,
so visit 1 is the prefill state and must have zero stale angle.

Variants (K = round(L / den) rows in total, den in --budget-denominators):
  drift_d{den}        top-(K-1) rows by ||current table - birth embedding||
  attn_d{den}         top-(K-1) rows by attention mass of the last query (frozen cache)
  attn_x_drift_d{den} top-(K-1) rows by attention mass x drift
  random_d{den}       uniform random rows
  recent_d{den}       the K-1 newest rows before the last one
  oldest_d{den}       the K-1 oldest rows
  greedy_d{den}       top-(K-1) by single-row refresh gain (only on --greedy-visits)
  prev2 / last        fixed sets {L-2, L-1} and {L-1}

Per visit (all angles from float64 cosines):
  stale64_angle       stale vs oracle (exact-precision version of the walk's angle)
  all_angle           refresh of every row vs oracle (must be ~0)
  ts_part_angle       stale vs full recompute with birth inputs and current timestamps
  drift_part_angle    birth-input recompute vs oracle
  num_oracle32_vs64   float32 walk oracle vs dense float64 reference (numerical noise)
  num_all32_vs64      float32 refresh-all vs dense float64 reference (numerical noise)
  gain_share_d{den}   share of positive single-row gain captured by the greedy top-(K-1)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any, Dict, List, Sequence

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
STALE_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, "..", "kuairand_stale_kv"))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for path in (REPO_ROOT, SCRIPTS_DIR, STALE_DIR, PACKAGE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import torch
import torch.nn.functional as F

from data import (  # noqa: E402
    DEFAULT_ANCHOR_LOG,
    DEFAULT_ONLINE_LOG,
    load_manifest,
    load_positive_clicks,
)
from metrics import evaluate_embedding  # noqa: E402
from partial_refresh import (  # noqa: E402
    angle_deg64,
    birth_user,
    build_context,
    dense_fp64_user,
    refresh_rows,
    verify_refresh,
)
from run_visit_angle import (  # noqa: E402
    build_trainables,
    json_dump,
    mapped_clicks,
    select_users,
)
from run_visit_angle_sidecar import (  # noqa: E402
    PINNED_EVAL_USERS,
    parser as base_parser,
    split_users,
    walk_and_collect,
)

NON_VARIANT_KEYS = {
    "ts_part",
    "drift_part",
    "all",
    "stale64",
    "stale64_vs_exact",
}
RECOVERY_MIN_DEG = 0.1  # float32 noise floor is ~0.02 deg; recovery is only meaningful above it


def _int_list(text: str) -> List[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def parser() -> argparse.ArgumentParser:
    base = base_parser()
    result = argparse.ArgumentParser(parents=[base], conflict_handler="resolve")
    result.add_argument(
        "--output-dir",
        default="results/kuairand_embedding_only_kv/influence_diagnostic",
    )
    result.add_argument("--budget-denominators", type=_int_list, default=[16, 8, 4, 2])
    result.add_argument(
        "--greedy-visits",
        type=_int_list,
        default=[25, 50, 100, 150, 200],
        help="Visits (1-based) where single-row greedy gains are computed (L-1 extra passes each)",
    )
    # The identities compare float32 paths (walk oracle, return_cache_states encode,
    # dense refresh). Their mutual noise floor is ~0.015 deg at visit 1, so the
    # tolerance sits above that floor. Structural bugs (e.g. shifted rel-bias
    # timestamps) produce errors of order 0.3 deg or more.
    result.add_argument("--sanity-tol-deg", type=float, default=0.05)
    result.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Skip the walk; aggregate probe_rows.jsonl from --output-dir (e.g. after a timeout)",
    )
    return result


class InfluenceProbe:
    """Read-only per-visit hook passed to walk_and_collect(visit_hook=...)."""

    def __init__(
        self,
        *,
        ndcg_k: int,
        denominators: Sequence[int],
        greedy_visits: Sequence[int],
        seed: int,
        tol_deg: float,
        jsonl_path: str | None = None,
    ) -> None:
        self.ndcg_k = int(ndcg_k)
        self.denominators = [int(d) for d in denominators]
        self.greedy_visits = {int(v) for v in greedy_visits}
        self.seed = int(seed)
        self.tol_deg = float(tol_deg)
        # Rows are appended as they are produced so that a walk cut short by the
        # Slurm time limit still leaves usable per-visit data behind.
        self.jsonl_path = jsonl_path
        self.sanity_report: Dict[str, float] | None = None
        self.model64 = None
        self.calls = 0

    @staticmethod
    def _extras(length: int, den: int) -> int:
        return max(0, int(round(length / den)) - 1)

    def _fidelity(self, user, oracle, item_id: int, embedding_table) -> float:
        metrics = evaluate_embedding(
            user, oracle, int(item_id), embedding_table, k=self.ndcg_k
        )
        return float(metrics["fidelity_ndcg10_vs_oracle"])

    @torch.no_grad()
    def _attention_mass(self, model, state, ctx: Dict) -> torch.Tensor:
        """Sum over layers of |SiLU(q_last . k + rab) / M| on the frozen cache, per key."""
        length = ctx["length"]
        padded_len = int(ctx["ids"].shape[1])
        mass = torch.zeros(length, dtype=torch.float32, device=ctx["ids"].device)
        for layer, rab, (_values, padded_q, padded_k, _outputs) in zip(
            model._hstu._attention_layers, ctx["rabs"], state.cache
        ):
            scores = padded_q[0, length - 1] @ padded_k[0].T + rab[length - 1]
            weights = F.silu(scores) / padded_len * ctx["invalid"][length - 1]
            mass = mass + weights[:length].abs()
        return mass

    def _check_sanity(self, model, state, embedding_table, ctx, oracle, visit: int) -> None:
        report = verify_refresh(model, state, embedding_table, ctx, oracle)
        self.sanity_report = report
        bad = {k: v for k, v in report.items() if not (v <= self.tol_deg)}
        print(f"  sanity (visit {visit}, L={ctx['length']}): {report}", flush=True)
        if bad:
            raise RuntimeError(f"refresh identity failed beyond {self.tol_deg} deg: {bad}")

    @torch.no_grad()
    def __call__(
        self,
        *,
        model,
        state,
        embedding_table: torch.Tensor,
        oracle: torch.Tensor,
        item_id: int,
        visit: int,
        **_kwargs,
    ) -> Dict[str, float]:
        model.eval()
        if self.model64 is None:
            self.model64 = copy.deepcopy(model).double().eval()
        ctx = build_context(model, state, embedding_table)
        length = ctx["length"]
        if length < 3:
            return {}
        stale = state.last_user_embedding
        if self.sanity_report is None:
            self._check_sanity(model, state, embedding_table, ctx, oracle, visit)

        row: Dict[str, float] = {}
        stale_angle = angle_deg64(stale, oracle)
        row["stale64_angle"] = stale_angle
        row["stale_fid"] = self._fidelity(stale, oracle, item_id, embedding_table)

        ref64 = dense_fp64_user(self.model64, state, embedding_table)
        row["num_oracle32_vs64"] = angle_deg64(oracle, ref64)
        row["stale64_vs_exact_angle"] = angle_deg64(stale, ref64)

        birth = birth_user(model, ctx)
        row["ts_part_angle"] = angle_deg64(stale, birth)
        row["drift_part_angle"] = angle_deg64(birth, oracle)
        if visit == 1 and row["ts_part_angle"] > self.tol_deg:
            raise RuntimeError(
                f"visit-1 stale state differs from birth-input recompute: {row['ts_part_angle']}"
            )
        all_user = refresh_rows(model, state, ctx, range(length))
        row["all_angle"] = angle_deg64(all_user, oracle)
        row["num_all32_vs64"] = angle_deg64(all_user, ref64)

        def record(name: str, positions: Sequence[int]) -> torch.Tensor:
            user = refresh_rows(model, state, ctx, positions)
            row[f"{name}_angle"] = angle_deg64(user, oracle)
            row[f"{name}_fid"] = self._fidelity(user, oracle, item_id, embedding_table)
            return user

        drift = (ctx["current"][0, :length] - ctx["birth"][0, :length]).norm(dim=-1)
        mass = self._attention_mass(model, state, ctx)
        cand_drift = drift[: length - 1]
        cand_mass = mass[: length - 1]
        scores = {
            "drift": cand_drift,
            "attn": cand_mass,
            "attn_x_drift": cand_mass * cand_drift,
        }
        rng = np.random.default_rng(self.seed + 7919 * int(state.user_id) + int(visit))
        for den in self.denominators:
            extras = self._extras(length, den)
            for rule, score in scores.items():
                chosen = (
                    torch.topk(score, k=extras).indices.tolist() if extras else []
                )
                record(f"{rule}_d{den}", chosen)
            random_pick = (
                rng.choice(length - 1, size=extras, replace=False).tolist()
                if extras
                else []
            )
            record(f"random_d{den}", random_pick)
            record(f"recent_d{den}", list(range(length - 1 - extras, length - 1)))
            record(f"oldest_d{den}", list(range(0, extras)))

        record("prev2", [length - 2])
        record("last", [])

        if visit in self.greedy_visits:
            # Every refresh set already contains the last row, so the marginal gain
            # of row j is measured against the last-row-only refresh.
            base_angle = row["last_angle"]
            gains = np.zeros(length - 1, dtype=np.float64)
            for j in range(length - 1):
                user_j = refresh_rows(model, state, ctx, [j])
                gains[j] = base_angle - angle_deg64(user_j, oracle)
            positive = np.clip(gains, 0.0, None)
            total_positive = float(positive.sum())
            order = np.argsort(-gains, kind="stable")
            for den in self.denominators:
                extras = self._extras(length, den)
                chosen = order[:extras].tolist()
                record(f"greedy_d{den}", chosen)
                row[f"gain_share_d{den}"] = (
                    float(positive[order[:extras]].sum() / total_positive)
                    if total_positive > 0
                    else float("nan")
                )

        self.calls += 1
        if self.jsonl_path:
            payload = {
                "user_id": int(state.user_id),
                "visit": int(visit),
                "item_id": int(item_id),
                **row,
            }
            with open(self.jsonl_path, "a") as handle:
                handle.write(json.dumps(payload) + "\n")
        return row


def aggregate(rows: Sequence[Dict[str, Any]], names: Sequence[str], max_visits: int) -> Dict[str, Any]:
    def mean(values: Sequence[float]) -> float:
        finite = [v for v in values if v == v]
        return float(np.mean(finite)) if finite else float("nan")

    def summarize(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "n_rows": len(subset),
            "stale_angle_mean": mean([r["stale64_angle"] for r in subset]),
            "stale_fidelity_mean": mean([r["stale_fid"] for r in subset]),
            "ts_part_angle_mean": mean([r["ts_part_angle"] for r in subset]),
            "drift_part_angle_mean": mean([r["drift_part_angle"] for r in subset]),
            "all_angle_max": float(max(r["all_angle"] for r in subset)) if subset else float("nan"),
            "num_oracle32_vs64_max": float(max(r["num_oracle32_vs64"] for r in subset)) if subset else float("nan"),
            "num_all32_vs64_max": float(max(r["num_all32_vs64"] for r in subset)) if subset else float("nan"),
            "variants": {},
            "gain_share": {},
        }
        for key in sorted({k for r in subset for k in r if k.startswith("gain_share_d")}):
            out["gain_share"][key] = mean([r[key] for r in subset if key in r])
        for name in names:
            usable = [r for r in subset if f"{name}_angle" in r]
            if not usable:
                continue
            # Rows whose stale angle is at the float32 noise floor (~0.02 deg, e.g.
            # visit 1) would give meaningless ratios, so they are excluded here.
            informative = [r for r in usable if r["stale64_angle"] > RECOVERY_MIN_DEG]
            recovery = [
                (r["stale64_angle"] - r[f"{name}_angle"]) / r["stale64_angle"]
                for r in informative
            ]
            stale_sum = sum(r["stale64_angle"] for r in informative)
            pooled = (
                sum(r["stale64_angle"] - r[f"{name}_angle"] for r in informative) / stale_sum
                if stale_sum > 0
                else float("nan")
            )
            out["variants"][name] = {
                "angle_mean": mean([r[f"{name}_angle"] for r in usable]),
                "fidelity_mean": mean([r[f"{name}_fid"] for r in usable]),
                "recovery_mean": mean(recovery),
                "recovery_pooled": float(pooled),
                "n": len(usable),
                "n_informative": len(informative),
            }
        return out

    late = [r for r in rows if int(r["visit"]) > max_visits // 2]
    return {"all": summarize(rows), "late_visits": summarize(late)}


def print_table(agg: Dict[str, Any]) -> None:
    for section in ("all", "late_visits"):
        block = agg[section]
        print(
            f"\n[{section}] n={block['n_rows']} stale angle={block['stale_angle_mean']:.3f} deg "
            f"stale fid={block['stale_fidelity_mean']:.4f} "
            f"ts_part={block['ts_part_angle_mean']:.3f} deg drift_part={block['drift_part_angle_mean']:.3f} deg "
            f"| max |all-oracle|={block['all_angle_max']:.2e} deg "
            f"| max numerical err oracle32={block['num_oracle32_vs64_max']:.2e} "
            f"all32={block['num_all32_vs64_max']:.2e} deg",
            flush=True,
        )
        print(
            f"{'variant':<24}{'angle':>10}{'fidelity':>11}{'recov_row':>11}{'recov_pool':>12}{'n':>8}",
            flush=True,
        )
        for name, stats in sorted(block["variants"].items()):
            print(
                f"{name:<24}{stats['angle_mean']:>10.3f}{stats['fidelity_mean']:>11.4f}"
                f"{stats['recovery_mean']:>11.3f}{stats['recovery_pooled']:>12.3f}{stats['n']:>8d}",
                flush=True,
            )


def variant_names(rows: Sequence[Dict[str, Any]]) -> List[str]:
    return sorted(
        {
            key[: -len("_angle")]
            for row in rows
            for key in row
            if key.endswith("_angle")
            and key[: -len("_angle")] not in NON_VARIANT_KEYS
            and key != "angle_deg"
        }
    )


def aggregate_only(args) -> None:
    """Rebuild the summary from probe_rows.jsonl without re-running the walk."""
    path = os.path.join(args.output_dir, "probe_rows.jsonl")
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    names = variant_names(rows)
    agg = aggregate(rows, names, args.max_visits)
    print(f"rows={len(rows)} users={len({r['user_id'] for r in rows})}", flush=True)
    print_table(agg)
    json_dump(
        os.path.join(args.output_dir, "summary_from_probe_rows.json"),
        {"n_rows": len(rows), "variant_names": names, "aggregate": agg},
    )


def main() -> None:
    args = parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.aggregate_only:
        aggregate_only(args)
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    item2id, meta = load_manifest(args.manifest)
    max_seq_len = int(meta["max_seq_len"])
    if args.prefill_len + args.max_visits > max_seq_len:
        raise ValueError("prefill + visits exceed max_seq_len")

    print("loading clicks", flush=True)
    anchor = mapped_clicks(load_positive_clicks(args.anchor_log), item2id)
    online = mapped_clicks(load_positive_clicks(args.online_log), item2id)
    ranked = select_users(
        anchor,
        online,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        n_users=args.n_train_users + args.n_eval_users,
    )
    train_users, eval_users = split_users(
        ranked,
        n_train=args.n_train_users,
        n_eval=args.n_eval_users,
        seed=args.seed,
        pinned=PINNED_EVAL_USERS,
    )
    walk_users = train_users + eval_users
    print(
        f"eligible_used={len(walk_users)} train={len(train_users)} "
        f"eval={len(eval_users)} denominators={args.budget_denominators} "
        f"greedy_visits={args.greedy_visits} isolated={args.isolated_users}",
        flush=True,
    )

    model, optimizer, loss_module, sampler = build_trainables(
        args, int(meta["num_items"]), max_seq_len, device
    )
    probe_jsonl = os.path.join(args.output_dir, "probe_rows.jsonl")
    open(probe_jsonl, "w").close()  # truncate rows left over from an earlier run
    probe = InfluenceProbe(
        ndcg_k=args.ndcg_k,
        denominators=args.budget_denominators,
        greedy_visits=args.greedy_visits,
        seed=args.seed,
        tol_deg=args.sanity_tol_deg,
        jsonl_path=probe_jsonl,
    )
    print("=== embedding update walk with influence probe on eval users ===", flush=True)
    records, _samples, _rank, _sparse = walk_and_collect(
        model=model,
        optimizer=optimizer,
        loss_module=loss_module,
        sampler=sampler,
        anchor=anchor,
        online=online,
        user_ids=walk_users,
        prefill_len=args.prefill_len,
        max_visits=args.max_visits,
        max_seq_len=max_seq_len,
        device=device,
        train=True,
        collect_for=(),
        rank_for=eval_users,
        candidate_count=args.candidate_count,
        sampled_rank_count=args.sampled_rank_count,
        ndcg_k=args.ndcg_k,
        rng=np.random.default_rng(args.seed + 1),
        log_embedding_updates=False,
        isolated_users=args.isolated_users,
        visit_hook=probe,
    )

    eval_set = set(eval_users)
    rows = [
        row
        for row in records
        if int(row["user_id"]) in eval_set and "all_angle" in row
    ]
    names = variant_names(rows)
    agg = aggregate(rows, names, args.max_visits)
    print_table(agg)

    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "visit_convention": "visit v = state after v-1 appends (prefill is visit 1)",
        "eval_users": eval_users,
        "train_users": train_users,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "isolated_users": bool(args.isolated_users),
        "budget_denominators": args.budget_denominators,
        "greedy_visits": args.greedy_visits,
        "sanity_report": probe.sanity_report,
        "sanity_tol_deg": args.sanity_tol_deg,
        "probe_calls": probe.calls,
        "variant_names": names,
        "aggregate": agg,
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
