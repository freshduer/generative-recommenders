#!/usr/bin/env python3
"""Compare Baseline vs ItemKV accuracy from TensorBoard / logs."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


EVAL_TAGS = [
    "eval/hr@10",
    "eval/hr@50",
    "eval/hr@200",
    "eval/ndcg@10",
    "eval/ndcg@50",
    "eval/ndcg@200",
]


def _load_tb_metrics(run_dir: str) -> Dict[str, float]:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    events = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    if not events:
        return {}
    ea = EventAccumulator(events[-1])
    ea.Reload()
    scalars = ea.Tags().get("scalars", [])
    out: Dict[str, float] = {}
    for tag in EVAL_TAGS + ["loss/train", "losses/main_loss"]:
        if tag in scalars:
            vals = ea.Scalars(tag)
            if vals:
                out[tag] = float(vals[-1].value)
                out[f"{tag}_step"] = int(vals[-1].step)
    return out


def _find_run(
    exps_subdir: str,
    name_hint: str,
    since_ts: float = 0.0,
    exclude_hint: Optional[str] = None,
    require_hint: Optional[str] = None,
) -> Optional[str]:
    pattern = os.path.join(REPO_ROOT, "exps", exps_subdir, f"*{name_hint}*")
    cands = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    if exclude_hint:
        cands = [p for p in cands if exclude_hint not in os.path.basename(p)]
    if require_hint:
        cands = [p for p in cands if require_hint in os.path.basename(p)]
    if since_ts > 0:
        recent = [p for p in cands if os.path.getmtime(p) >= since_ts - 120]
        if recent:
            cands = recent
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def _go_no_go(
    baseline: Dict[str, float],
    itemkv: Dict[str, float],
    indep: Dict[str, Any],
) -> Dict[str, Any]:
    hr_b = baseline.get("eval/hr@10")
    hr_i = itemkv.get("eval/hr@10")
    ndcg_b = baseline.get("eval/ndcg@10")
    ndcg_i = itemkv.get("eval/ndcg@10")
    cos_mean = indep.get("pairwise_cosine_mean", 0.0)

    verdict = "NO-GO"
    reasons: List[str] = []

    if hr_b is None or hr_i is None:
        reasons.append("missing HR@10 metrics")
    else:
        rel_drop = (hr_b - hr_i) / max(hr_b, 1e-9)
        abs_drop = hr_b - hr_i
        hr_ok = rel_drop <= 0.01 or abs_drop <= 0.003
        if not hr_ok:
            reasons.append(
                f"HR@10 drop rel={rel_drop:.4f} abs={abs_drop:.4f}"
            )

    if ndcg_b is not None and ndcg_i is not None:
        rel_drop = (ndcg_b - ndcg_i) / max(ndcg_b, 1e-9)
        abs_drop = ndcg_b - ndcg_i
        ndcg_ok = rel_drop <= 0.01 or abs_drop <= 0.003
        if not ndcg_ok:
            reasons.append(
                f"NDCG@10 drop rel={rel_drop:.4f} abs={abs_drop:.4f}"
            )
    else:
        ndcg_ok = True

    indep_ok = indep.get("pass", False) or cos_mean > 0.99
    if not indep_ok:
        reasons.append(f"Layer-0 cosine mean={cos_mean:.4f} <= 0.99")

    if hr_b is not None and hr_i is not None:
        hr_ok = (hr_b - hr_i) / max(hr_b, 1e-9) <= 0.01 or (hr_b - hr_i) <= 0.003
    else:
        hr_ok = False

    if hr_ok and ndcg_ok and indep_ok:
        verdict = "GO"
        reasons = ["ItemKV meets accuracy + independence criteria → Phase C eligible"]

    return {
        "verdict": verdict,
        "reasons": reasons,
        "hr@10_baseline": hr_b,
        "hr@10_itemkv": hr_i,
        "ndcg@10_baseline": ndcg_b,
        "ndcg@10_itemkv": ndcg_i,
        "layer0_cosine_mean": cos_mean,
    }


def build_markdown(
    baseline_run: str,
    itemkv_run: str,
    baseline_m: Dict[str, float],
    itemkv_m: Dict[str, float],
    indep: Dict[str, Any],
    go: Dict[str, Any],
    job_id: str,
) -> str:
    lines = [
        "# ItemKV Accuracy Comparison",
        "",
        f"- **Job ID**: {job_id}",
        f"- **Time**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Runs",
        f"- Baseline: `{baseline_run}`",
        f"- ItemKV: `{itemkv_run}`",
        "",
        "## Metrics (last eval)",
        "",
        "| Metric | Baseline | ItemKV | Δ (ItemKV - Base) |",
        "|--------|----------|--------|-------------------|",
    ]
    for tag in EVAL_TAGS:
        b = baseline_m.get(tag)
        i = itemkv_m.get(tag)
        if b is not None and i is not None:
            lines.append(f"| {tag} | {b:.4f} | {i:.4f} | {i - b:+.4f} |")
        else:
            lines.append(f"| {tag} | {b} | {i} | — |")

    lines.extend(
        [
            "",
            "## Layer-0 Independence (ItemKV)",
            f"- pairwise cosine mean: **{indep.get('pairwise_cosine_mean', 'N/A')}**",
            f"- pass (>0.99): **{indep.get('pass', False)}**",
            "",
            f"## Go/No-Go: **{go['verdict']}**",
        ]
    )
    for r in go.get("reasons", []):
        lines.append(f"- {r}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/itemkv_ab")
    parser.add_argument("--since-ts", type=float, default=0.0)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    parser.add_argument(
        "--independence-json",
        default="results/itemkv_ab/itemkv_independence.json",
    )
    parser.add_argument(
        "--output",
        default="results/itemkv_ab/ACCURACY_COMPARISON.md",
    )
    args = parser.parse_args()

    baseline_run = _find_run(
        "ml-1m-l200", "HSTU-b2-h1", args.since_ts, exclude_hint="itemkv"
    )
    itemkv_run = _find_run(
        "ml-1m-l200", "HSTU-b2-h1", args.since_ts, require_hint="itemkv"
    )

    baseline_m = _load_tb_metrics(baseline_run) if baseline_run else {}
    itemkv_m = _load_tb_metrics(itemkv_run) if itemkv_run else {}

    indep: Dict[str, Any] = {}
    if os.path.isfile(args.independence_json):
        with open(args.independence_json) as f:
            indep = json.load(f)

    go = _go_no_go(baseline_m, itemkv_m, indep)
    md = build_markdown(
        baseline_run or "NOT_FOUND",
        itemkv_run or "NOT_FOUND",
        baseline_m,
        itemkv_m,
        indep,
        go,
        args.job_id,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write(md)

    summary_path = os.path.join(args.results_dir, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write(md)

    print(md)
    meta = {
        "baseline_run": baseline_run,
        "itemkv_run": itemkv_run,
        "go_no_go": go,
    }
    with open(os.path.join(args.results_dir, "comparison.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
