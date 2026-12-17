#!/usr/bin/env python3
"""Plot the influence-concentration diagnostic (run_influence_diagnostic.py outputs).

Panel A: pooled angle recovery vs refresh budget (late visits) for each selection rule.
Panel B: stale angle decomposed into timestamp-structural and drift parts over visits.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_DIR = "results/kuairand_embedding_only_kv/influence_diagnostic_u300_e50_v200"
RULES = [
    ("attn_x_drift", "attention x drift"),
    ("attn", "attention mass"),
    ("drift", "drift only"),
    ("oldest", "oldest rows"),
    ("random", "random"),
    ("recent", "newest rows"),
    ("greedy", "greedy (oracle gains)"),
]
DENOMINATORS = [16, 8, 4, 2]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--input-dir", default=DEFAULT_DIR)
    result.add_argument("--output", default=None, help="PNG path (default: <input-dir>/influence_diagnostic.png)")
    return result


def main() -> None:
    args = parser().parse_args()
    summary_path = os.path.join(args.input_dir, "summary.json")
    rows_path = os.path.join(args.input_dir, "probe_rows.jsonl")
    output = args.output or os.path.join(args.input_dir, "influence_diagnostic.png")
    with open(summary_path) as handle:
        summary = json.load(handle)
    with open(rows_path) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    late = summary["aggregate"]["late_visits"]["variants"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    budgets = [1.0 / den for den in DENOMINATORS]
    for key, label in RULES:
        ys = [late[f"{key}_d{den}"]["recovery_pooled"] for den in DENOMINATORS]
        style = {"linestyle": ":", "marker": "x"} if key == "greedy" else {"marker": "o"}
        ax_a.plot(budgets, ys, label=label, **style)
    ax_a.plot(budgets, budgets, color="0.6", linestyle="--", linewidth=1.0, label="proportional to budget")
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(budgets)
    ax_a.set_xticklabels(["1/16", "1/8", "1/4", "1/2"])
    ax_a.set_xlabel("refreshed fraction of KV rows (log scale)")
    ax_a.set_ylabel("pooled angle recovery, visits 101-200")
    ax_a.set_title("Recovery vs budget (greedy = oracle, not deployable)")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(fontsize=8)

    visits = sorted({int(r["visit"]) for r in rows})
    def per_visit(key: str) -> np.ndarray:
        return np.array(
            [np.mean([r[key] for r in rows if int(r["visit"]) == v]) for v in visits]
        )
    ax_b.plot(visits, per_visit("stale64_angle"), color="C0", label="stale angle (total)")
    ax_b.plot(visits, per_visit("drift_part_angle"), color="C1", linestyle="--", label="drift part")
    ax_b.plot(visits, per_visit("ts_part_angle"), color="C2", linestyle="-.", label="timestamp-structural part")
    ax_b.set_xlabel("visit (1 = prefill state)")
    ax_b.set_ylabel("mean angle to oracle (deg)")
    ax_b.set_title("Stale KV error: drift dominates the structural part")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
