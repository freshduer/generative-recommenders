#!/usr/bin/env python3
"""Equal-cost KV refresh strategies on the live embedding-only walk (plan C).

One shared item-table walk (same protocol as run_influence_diagnostic.py).
Each eval user keeps a forked ProbeState per policy. Before the click is
appended, the policy may rebuild or partially refresh its own cache; the
resulting user vector is scored against the walk oracle. The click is then
appended into every fork so subsequent visits start from the post-refresh
state. Training users are untouched.

Cost is token-work: a full rebuild of length L costs L, a partial refresh of
K rows costs K. Periodic-P, drift-P and partial-P all target amortized cost
L/P per visit:

  periodic_p{P}  full rebuild when visit % P == 0 (skip visit 1, already fresh)
  drift_p{P}     same average rate, spent on visits whose attn-weighted embedding
                 drift is above the policy EMA (force-spend if credits pile up)
  axd_p{P}       every visit, refresh K = round(L/P) rows by attention x drift
  random_p{P} / recent_p{P}   same K, control selection rules
  always         full rebuild every visit after visit 1
  frozen         the walk's unforked stale cache (cost 0)

Visit convention: visit v is the state after v-1 appends; visit 1 is prefill.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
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

from metrics import evaluate_embedding  # noqa: E402
from modeling import append_probe, rebuild_probe  # noqa: E402
from partial_refresh import (  # noqa: E402
    angle_deg64,
    attention_mass,
    build_context,
    clone_probe,
    commit_refresh,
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
from data import load_manifest, load_positive_clicks  # noqa: E402

RECOVERY_MIN_DEG = 0.1
NON_POLICY_KEYS = {"stale64", "attn_drift", "mean_drift", "frozen"}


def _int_list(text: str) -> List[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def parser() -> argparse.ArgumentParser:
    base = base_parser()
    result = argparse.ArgumentParser(parents=[base], conflict_handler="resolve")
    result.add_argument(
        "--output-dir",
        default="results/kuairand_embedding_only_kv/refresh_strategies",
    )
    result.add_argument("--periods", type=_int_list, default=[8, 16, 32, 64])
    result.add_argument(
        "--control-periods",
        type=_int_list,
        default=[32],
        help="Periods at which random/recent partial-refresh controls are forked",
    )
    result.add_argument("--sanity-tol-deg", type=float, default=0.05)
    result.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Skip the walk; aggregate probe_rows.jsonl from --output-dir",
    )
    return result


@dataclass
class Policy:
    name: str
    kind: str
    period: int
    credits: float = 0.0
    ema_drift: float = 0.0
    fired: int = 0


def build_policies(periods: Sequence[int], control_periods: Sequence[int]) -> List[Policy]:
    out = [Policy("always", "always", 1)]
    for period in periods:
        out.append(Policy(f"periodic_p{period}", "periodic", period))
        out.append(Policy(f"drift_p{period}", "drift", period))
        out.append(Policy(f"axd_p{period}", "axd", period))
    for period in control_periods:
        out.append(Policy(f"random_p{period}", "random", period))
        out.append(Policy(f"recent_p{period}", "recent", period))
    names = [p.name for p in out]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate policy names: {names}")
    return out


class StrategyProbe:
    """Forked-cache serving hook. Mutates only the per-policy copies."""

    def __init__(
        self,
        *,
        ndcg_k: int,
        periods: Sequence[int],
        control_periods: Sequence[int],
        seed: int,
        tol_deg: float,
        jsonl_path: str | None = None,
    ) -> None:
        self.ndcg_k = int(ndcg_k)
        self.seed = int(seed)
        self.tol_deg = float(tol_deg)
        self.jsonl_path = jsonl_path
        self.template = build_policies(periods, control_periods)
        self.states: Dict[int, Dict[str, Any]] = {}
        self.policies: Dict[int, List[Policy]] = {}
        self.sanity_report: Dict[str, float] | None = None
        self.calls = 0

    def _fidelity(self, user, oracle, item_id: int, embedding_table) -> float:
        metrics = evaluate_embedding(
            user, oracle, int(item_id), embedding_table, k=self.ndcg_k
        )
        return float(metrics["fidelity_ndcg10_vs_oracle"])

    def _ensure(self, state) -> None:
        uid = int(state.user_id)
        if uid in self.states:
            return
        self.states[uid] = {p.name: clone_probe(state) for p in self.template}
        self.policies[uid] = [
            Policy(p.name, p.kind, p.period) for p in self.template
        ]

    def _check_sanity(self, model, state, embedding_table, ctx, oracle, visit: int) -> None:
        clone_all = clone_probe(state)
        committed, n_rows = commit_refresh(model, clone_all, ctx, range(ctx["length"]))
        clone_full = clone_probe(state)
        rebuilt = rebuild_probe(model, clone_full, embedding_table)
        report = {
            "commit_all_vs_oracle_deg": angle_deg64(committed, oracle),
            "rebuild_vs_oracle_deg": angle_deg64(rebuilt, oracle),
            "commit_all_vs_rebuild_deg": angle_deg64(committed, rebuilt),
            "n_rows": float(n_rows),
        }
        self.sanity_report = report
        print(f"  sanity (visit {visit}, L={ctx['length']}): {report}", flush=True)
        bad = {
            k: v
            for k, v in report.items()
            if k.endswith("_deg") and not (v <= self.tol_deg)
        }
        if bad:
            raise RuntimeError(f"strategy identity failed beyond {self.tol_deg} deg: {bad}")

    def _select_partial(
        self,
        policy: Policy,
        length: int,
        drift: torch.Tensor,
        mass: torch.Tensor,
        rng: np.random.Generator,
    ) -> List[int]:
        extras = max(0, int(round(length / policy.period)) - 1)
        if extras == 0:
            return []
        cand = length - 1
        extras = min(extras, cand)
        if policy.kind == "axd":
            score = mass[:cand] * drift[:cand]
            return torch.topk(score, k=extras).indices.tolist()
        if policy.kind == "recent":
            return list(range(cand - extras, cand))
        if policy.kind == "random":
            return rng.choice(cand, size=extras, replace=False).tolist()
        raise ValueError(f"not a partial policy: {policy.kind}")

    def _apply_full_or_partial(
        self,
        *,
        policy: Policy,
        model,
        pst,
        pctx: Dict[str, Any],
        embedding_table: torch.Tensor,
        visit: int,
        length: int,
        drift: torch.Tensor,
        mass: torch.Tensor,
        stat: float,
        rng: np.random.Generator,
    ) -> int:
        """Return token-work spent this visit. Updates pst in place."""
        if policy.kind in ("always", "periodic", "drift"):
            fire = False
            if policy.kind == "always":
                fire = visit > 1
            elif policy.kind == "periodic":
                fire = visit > 1 and visit % policy.period == 0
            else:
                policy.credits += 1.0 / policy.period
                if policy.ema_drift == 0.0:
                    policy.ema_drift = stat
                else:
                    policy.ema_drift = 0.9 * policy.ema_drift + 0.1 * stat
                fire = (
                    visit > 1
                    and policy.credits >= 1.0
                    and (stat >= policy.ema_drift or policy.credits >= 2.0)
                )
                if fire:
                    policy.credits -= 1.0
            if not fire:
                return 0
            rebuild_probe(model, pst, embedding_table)
            policy.fired += 1
            return length

        positions = self._select_partial(policy, length, drift, mass, rng)
        _user, cost = commit_refresh(model, pst, pctx, positions)
        policy.fired += 1
        return int(cost)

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
        timestamp: int | None = None,
        **_kwargs,
    ) -> Dict[str, float]:
        model.eval()
        if timestamp is None:
            raise RuntimeError("StrategyProbe requires timestamp from the walk hook")
        self._ensure(state)
        ctx = build_context(model, state, embedding_table)
        length = ctx["length"]
        if length < 3:
            return {}
        if self.sanity_report is None:
            self._check_sanity(model, state, embedding_table, ctx, oracle, visit)

        frozen = state.last_user_embedding
        drift_main = (ctx["current"][0, :length] - ctx["birth"][0, :length]).norm(dim=-1)
        mass_main = attention_mass(model, state, ctx)
        row: Dict[str, float] = {
            "length": float(length),
            "frozen_angle": angle_deg64(frozen, oracle),
            "frozen_fid": self._fidelity(frozen, oracle, item_id, embedding_table),
            "mean_drift": float(drift_main.mean()),
            "attn_drift": float((mass_main[: length - 1] * drift_main[: length - 1]).sum()),
        }

        uid = int(state.user_id)
        for policy in self.policies[uid]:
            pst = self.states[uid][policy.name]
            if int(pst.length[0]) != length:
                raise RuntimeError(
                    f"{policy.name} fork length {int(pst.length[0])} != main {length} "
                    f"user={uid} visit={visit}"
                )
            pctx = build_context(model, pst, embedding_table)
            drift = (pctx["current"][0, :length] - pctx["birth"][0, :length]).norm(dim=-1)
            mass = attention_mass(model, pst, pctx)
            stat = float((mass[: length - 1] * drift[: length - 1]).sum())
            rng = np.random.default_rng(
                self.seed + 7919 * uid + 104729 * visit + 17 * policy.period
            )
            cost = self._apply_full_or_partial(
                policy=policy,
                model=model,
                pst=pst,
                pctx=pctx,
                embedding_table=embedding_table,
                visit=visit,
                length=length,
                drift=drift,
                mass=mass,
                stat=stat,
                rng=rng,
            )
            user = pst.last_user_embedding
            row[f"{policy.name}_angle"] = angle_deg64(user, oracle)
            row[f"{policy.name}_fid"] = self._fidelity(
                user, oracle, item_id, embedding_table
            )
            row[f"{policy.name}_cost"] = float(cost)
            row[f"{policy.name}_fired"] = (
                1.0
                if policy.kind in ("axd", "random", "recent") or cost > 0
                else 0.0
            )
            row[f"{policy.name}_driftstat"] = stat
            append_probe(
                model,
                pst,
                int(item_id),
                int(timestamp),
                embedding_table,
                check_immutability=False,
            )

        self.calls += 1
        if self.jsonl_path:
            payload = {
                "user_id": uid,
                "visit": int(visit),
                "item_id": int(item_id),
                **row,
            }
            with open(self.jsonl_path, "a") as handle:
                handle.write(json.dumps(payload) + "\n")
        return row


def policy_names(rows: Sequence[Dict[str, Any]]) -> List[str]:
    names = sorted(
        {
            key[: -len("_angle")]
            for row in rows
            for key in row
            if key.endswith("_angle") and key[: -len("_angle")] not in NON_POLICY_KEYS
        }
    )
    return names


def aggregate(
    rows: Sequence[Dict[str, Any]], names: Sequence[str], max_visits: int
) -> Dict[str, Any]:
    def mean(values: Sequence[float]) -> float:
        finite = [v for v in values if v == v]
        return float(np.mean(finite)) if finite else float("nan")

    def summarize(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "n_rows": len(subset),
            "frozen_angle_mean": mean([r["frozen_angle"] for r in subset]),
            "frozen_fidelity_mean": mean([r["frozen_fid"] for r in subset]),
            "mean_drift_mean": mean([r["mean_drift"] for r in subset]),
            "attn_drift_mean": mean([r["attn_drift"] for r in subset]),
            "policies": {
                "frozen": {
                    "angle_mean": mean([r["frozen_angle"] for r in subset]),
                    "fidelity_mean": mean([r["frozen_fid"] for r in subset]),
                    "recovery_mean": 0.0,
                    "recovery_pooled": 0.0,
                    "cost_mean": 0.0,
                    "cost_frac_mean": 0.0,
                    "fire_rate": 0.0,
                    "n": len(subset),
                    "n_informative": sum(1 for r in subset if r["frozen_angle"] > RECOVERY_MIN_DEG),
                }
            },
        }
        for name in names:
            usable = [r for r in subset if f"{name}_angle" in r]
            if not usable:
                continue
            informative = [r for r in usable if r["frozen_angle"] > RECOVERY_MIN_DEG]
            recovery = [
                (r["frozen_angle"] - r[f"{name}_angle"]) / r["frozen_angle"]
                for r in informative
            ]
            stale_sum = sum(r["frozen_angle"] for r in informative)
            pooled = (
                sum(r["frozen_angle"] - r[f"{name}_angle"] for r in informative) / stale_sum
                if stale_sum > 0
                else float("nan")
            )
            lengths = [r["length"] for r in usable]
            costs = [r[f"{name}_cost"] for r in usable]
            out["policies"][name] = {
                "angle_mean": mean([r[f"{name}_angle"] for r in usable]),
                "fidelity_mean": mean([r[f"{name}_fid"] for r in usable]),
                "recovery_mean": mean(recovery),
                "recovery_pooled": float(pooled),
                "cost_mean": mean(costs),
                "cost_frac_mean": mean(
                    [c / L if L else float("nan") for c, L in zip(costs, lengths)]
                ),
                "fire_rate": mean([r.get(f"{name}_fired", 0.0) for r in usable]),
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
            f"\n[{section}] n={block['n_rows']} frozen angle={block['frozen_angle_mean']:.3f} deg "
            f"frozen fid={block['frozen_fidelity_mean']:.4f} "
            f"mean_drift={block['mean_drift_mean']:.4f} attn_drift={block['attn_drift_mean']:.4f}",
            flush=True,
        )
        print(
            f"{'policy':<20}{'angle':>10}{'fidelity':>11}{'recov_pool':>12}"
            f"{'cost_frac':>11}{'fire':>8}{'n':>8}",
            flush=True,
        )
        for name, stats in sorted(
            block["policies"].items(),
            key=lambda kv: kv[1]["cost_frac_mean"],
        ):
            print(
                f"{name:<20}{stats['angle_mean']:>10.3f}{stats['fidelity_mean']:>11.4f}"
                f"{stats['recovery_pooled']:>12.3f}{stats['cost_frac_mean']:>11.4f}"
                f"{stats['fire_rate']:>8.3f}{stats['n']:>8d}",
                flush=True,
            )


def aggregate_only(args) -> None:
    path = os.path.join(args.output_dir, "probe_rows.jsonl")
    with open(path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    names = policy_names(rows)
    agg = aggregate(rows, names, args.max_visits)
    print(f"rows={len(rows)} users={len({r['user_id'] for r in rows})}", flush=True)
    print_table(agg)
    json_dump(
        os.path.join(args.output_dir, "summary_from_probe_rows.json"),
        {"n_rows": len(rows), "policy_names": names, "aggregate": agg},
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
        f"eval={len(eval_users)} periods={args.periods} "
        f"control_periods={args.control_periods} isolated={args.isolated_users}",
        flush=True,
    )

    model, optimizer, loss_module, sampler = build_trainables(
        args, int(meta["num_items"]), max_seq_len, device
    )
    probe_jsonl = os.path.join(args.output_dir, "probe_rows.jsonl")
    open(probe_jsonl, "w").close()
    probe = StrategyProbe(
        ndcg_k=args.ndcg_k,
        periods=args.periods,
        control_periods=args.control_periods,
        seed=args.seed,
        tol_deg=args.sanity_tol_deg,
        jsonl_path=probe_jsonl,
    )
    print("=== embedding update walk with refresh-strategy forks on eval users ===", flush=True)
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
        if int(row["user_id"]) in eval_set and "frozen_angle" in row
    ]
    names = policy_names(rows)
    agg = aggregate(rows, names, args.max_visits)
    print_table(agg)

    with open(os.path.join(args.output_dir, "per_visit.jsonl"), "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "visit_convention": "visit v = state after v-1 appends (prefill is visit 1)",
        "cost_model": "token-work: full rebuild = L, partial refresh = K, target amortized L/P",
        "eval_users": eval_users,
        "train_users": train_users,
        "n_train_users": len(train_users),
        "n_eval_users": len(eval_users),
        "max_visits": args.max_visits,
        "prefill_len": args.prefill_len,
        "isolated_users": bool(args.isolated_users),
        "periods": args.periods,
        "control_periods": args.control_periods,
        "policy_names": names,
        "sanity_report": probe.sanity_report,
        "sanity_tol_deg": args.sanity_tol_deg,
        "probe_calls": probe.calls,
        "aggregate": agg,
    }
    json_dump(os.path.join(args.output_dir, "summary.json"), summary)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
