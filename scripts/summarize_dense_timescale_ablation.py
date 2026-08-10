#!/usr/bin/env python3
"""Aggregate per-arm outputs from dense timescale ablation into summary + plots."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ("joint", "emb_only", "dual_lr", "periodic_dense", "freeze_all")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output-dir",
        default="results/dense_timescale_ablation/kuairand_v1",
    )
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    args = p.parse_args()

    summaries: Dict[str, Any] = {}
    for arm in args.arms:
        path = os.path.join(args.output_dir, f"arm_{arm}", "summary.json")
        elog = os.path.join(args.output_dir, f"arm_{arm}", "eval_log.json")
        if not os.path.isfile(path):
            print(f"missing {path}", flush=True)
            continue
        with open(path) as f:
            s = json.load(f)
        if os.path.isfile(elog):
            with open(elog) as f:
                s["eval_log"] = json.load(f)
        else:
            s["eval_log"] = []
        s.setdefault(
            "final", {"sampled_hr@10": s.get("final_sampled_hr@10")}
        )
        summaries[arm] = s

    if not summaries:
        raise SystemExit("no arm summaries found")

    joint_sampled_hr = summaries.get("joint", {}).get("final_sampled_hr@10")
    table = []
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

    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)
    with open(os.path.join(args.output_dir, "summary_table.json"), "w") as f:
        json.dump(table, f, indent=2)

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
        os.path.join(args.output_dir, "plots", "compare_sampled_hr10.png"),
        dpi=140,
    )
    plt.close(fig)

    if joint_sampled_hr is not None:
        arms, gaps = [], []
        for row in table:
            if row["gap_vs_joint_sampled_hr@10"] is None:
                continue
            arms.append(row["arm"])
            gaps.append(row["gap_vs_joint_sampled_hr@10"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(arms, gaps, color=["C0" if g >= -1e-6 else "C3" for g in gaps])
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_ylabel("Δ sampled HR@10 vs joint")
        ax.set_title("Final sampled-quality gap vs joint")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            os.path.join(args.output_dir, "plots", "sampled_gap_vs_joint.png"),
            dpi=140,
        )
        plt.close(fig)

    print(json.dumps(table, indent=2))
    print(f"wrote {args.output_dir}/summary_table.json")


if __name__ == "__main__":
    main()
