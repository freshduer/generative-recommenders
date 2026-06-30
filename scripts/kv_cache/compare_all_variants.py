#!/usr/bin/env python3
"""Compare all KV-cache variants vs baseline from TensorBoard runs."""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

VARIANTS = [
    ("baseline", "none", None),
    ("itemkv", "itemkv", "-itemkv"),
    ("rope", "rope", "-rope"),
    ("delta_k", "delta_k", "-delta_k"),
    ("strong_bias", "strong_bias", "-strong_bias"),
]

EVAL_TAGS = [
    "eval/hr@10",
    "eval/hr@50",
    "eval/hr@200",
    "eval/ndcg@10",
    "eval/ndcg@50",
    "eval/ndcg@200",
]


def _load_tb(run_dir: str) -> Dict[str, float]:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    events = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    if not events:
        return {}
    ea = EventAccumulator(events[-1])
    ea.Reload()
    out: Dict[str, float] = {}
    for tag in EVAL_TAGS + ["loss/train"]:
        if tag in ea.Tags().get("scalars", []):
            vals = ea.Scalars(tag)
            if vals:
                out[tag] = float(vals[-1].value)
    return out


def _find_run(
    hint: str,
    exclude: Optional[str] = None,
    since_ts: float = 0.0,
) -> Optional[str]:
    pattern = os.path.join(REPO_ROOT, "exps", "ml-1m-l200", f"*{hint}*")
    cands = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    if exclude:
        cands = [p for p in cands if exclude not in os.path.basename(p)]
    if hint == "baseline":
        cands = [
            p
            for p in cands
            if not any(
                x in os.path.basename(p)
                for x in ("itemkv", "rope", "delta_k", "strong_bias")
            )
        ]
    if since_ts > 0:
        recent = [p for p in cands if os.path.getmtime(p) >= since_ts - 300]
        if recent:
            cands = recent
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/kv_variants")
    parser.add_argument("--since-ts", type=float, default=0.0)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for name, _mode, path_hint in VARIANTS:
        if name == "baseline":
            run = _find_run("HSTU-b2-h1", since_ts=args.since_ts)
        elif path_hint:
            all_cands = glob.glob(
                os.path.join(REPO_ROOT, "exps", "ml-1m-l200", f"*HSTU-b2-h1{path_hint}*")
            )
            all_cands = [p for p in all_cands if os.path.isdir(p)]
            if args.since_ts > 0:
                recent = [p for p in all_cands if os.path.getmtime(p) >= args.since_ts - 300]
                if recent:
                    all_cands = recent
            run = max(all_cands, key=os.path.getmtime) if all_cands else None
        else:
            run = None
        metrics = _load_tb(run) if run else {}
        rows.append({"variant": name, "run_dir": run, "metrics": metrics})

    baseline = rows[0]["metrics"]
    lines = [
        "# KV Variant Accuracy Comparison (101 epoch)",
        "",
        f"- Job ID: {args.job_id}",
        f"- Time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Metrics vs Baseline",
        "",
        "| Variant | HR@10 | NDCG@10 | ΔHR@10 | ΔNDCG@10 | run |",
        "|---------|-------|---------|--------|----------|-----|",
    ]
    best_hr = ("baseline", baseline.get("eval/hr@10", 0) or 0)
    for row in rows:
        m = row["metrics"]
        hr = m.get("eval/hr@10")
        ndcg = m.get("eval/ndcg@10")
        d_hr = (hr - baseline.get("eval/hr@10")) if hr is not None and baseline.get("eval/hr@10") is not None else None
        d_ndcg = (
            (ndcg - baseline.get("eval/ndcg@10"))
            if ndcg is not None and baseline.get("eval/ndcg@10") is not None
            else None
        )
        if hr is not None and hr > best_hr[1]:
            best_hr = (row["variant"], hr)
        hr_s = f"{hr:.4f}" if hr is not None else "N/A"
        ndcg_s = f"{ndcg:.4f}" if ndcg is not None else "N/A"
        d_hr_s = f"{d_hr:+.4f}" if d_hr is not None else "—"
        d_ndcg_s = f"{d_ndcg:+.4f}" if d_ndcg is not None else "—"
        run_name = os.path.basename(row["run_dir"]) if row["run_dir"] else "MISSING"
        lines.append(
            f"| {row['variant']} | {hr_s} | {ndcg_s} | {d_hr_s} | {d_ndcg_s} | `{run_name}` |"
        )

    lines.extend(
        [
            "",
            f"## Best HR@10: **{best_hr[0]}** ({best_hr[1]:.4f})",
            "",
            "## Go/No-Go (per variant, vs baseline)",
        ]
    )
    for row in rows[1:]:
        m = row["metrics"]
        hr_b = baseline.get("eval/hr@10")
        hr_v = m.get("eval/hr@10")
        if hr_b and hr_v:
            rel = (hr_b - hr_v) / hr_b
            abs_d = hr_b - hr_v
            ok = rel <= 0.01 or abs_d <= 0.003
            lines.append(
                f"- **{row['variant']}**: {'GO' if ok else 'NO-GO'} "
                f"(HR@10 rel_drop={rel:.2%}, abs={abs_d:.4f})"
            )
        else:
            lines.append(f"- **{row['variant']}**: MISSING metrics")

    md = "\n".join(lines) + "\n"
    out_md = os.path.join(args.results_dir, "ACCURACY_COMPARISON.md")
    with open(out_md, "w") as f:
        f.write(md)
    with open(os.path.join(args.results_dir, "comparison.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
