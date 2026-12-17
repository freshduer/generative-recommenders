#!/usr/bin/env python3
"""Plot equal-cost KV refresh strategies (run_refresh_strategies.py outputs).

Panel A: Pareto of amortized token-work vs pooled angle recovery (late visits).
Panel B: mean angle over visits for frozen / periodic / drift / axd / always.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_DIR = "results/kuairand_embedding_only_kv/refresh_strategies_u300_e50_v200"
MARKERS = {
    "always": "*",
    "periodic": "o",
    "drift": "s",
    "axd": "D",
    "random": "x",
    "recent": "^",
    "frozen": "P",
}
COLORS = {
    "always": "C2",
    "periodic": "C0",
    "drift": "C1",
    "axd": "C3",
    "random": "0.35",
    "recent": "C4",
    "frozen": "0.5",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--input-dir", default=DEFAULT_DIR)
    result.add_argument("--output", default=None)
    return result


def family(name: str) -> str:
    if name == "always":
        return "always"
    if name.startswith("periodic_"):
        return "periodic"
    if name.startswith("drift_"):
        return "drift"
    if name.startswith("axd_"):
        return "axd"
    if name.startswith("random_"):
        return "random"
    if name.startswith("recent_"):
        return "recent"
    if name == "frozen":
        return "frozen"
    return name


def main() -> None:
    args = parser().parse_args()
    summary = json.load(open(os.path.join(args.input_dir, "summary.json")))
    rows = [json.loads(line) for line in open(os.path.join(args.input_dir, "probe_rows.jsonl")) if line.strip()]
    output = args.output or os.path.join(args.input_dir, "refresh_strategies.png")
    late = summary["aggregate"]["late_visits"]["policies"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    seen = set()
    ax_a.scatter(
        [0.0],
        [0.0],
        color=COLORS["frozen"],
        marker=MARKERS["frozen"],
        s=50,
        label="frozen KV",
        zorder=3,
    )
    for name, stats in sorted(late.items(), key=lambda kv: kv[1]["cost_frac_mean"]):
        fam = family(name)
        label = fam if fam not in seen else None
        seen.add(fam)
        ax_a.scatter(
            stats["cost_frac_mean"],
            stats["recovery_pooled"],
            color=COLORS.get(fam, "C5"),
            marker=MARKERS.get(fam, "o"),
            s=55,
            label=label,
            zorder=3,
        )
        ax_a.annotate(name.replace("periodic_", "P").replace("drift_", "D").replace("axd_", "A"),
                      (stats["cost_frac_mean"], stats["recovery_pooled"]),
                      textcoords="offset points", xytext=(4, 4), fontsize=7, color="0.3")
    ax_a.set_xlabel("amortized token-work (rows refreshed / L)")
    ax_a.set_ylabel("pooled angle recovery, visits 101-200")
    ax_a.set_title("Equal-cost Pareto: periodic vs drift vs partial")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(fontsize=8)

    visits = sorted({int(r["visit"]) for r in rows})
    series = [
        ("frozen_angle", "frozen KV", COLORS["frozen"], "-"),
        ("periodic_p32_angle", "periodic P=32", COLORS["periodic"], "-"),
        ("drift_p32_angle", "drift P=32", COLORS["drift"], "--"),
        ("axd_p32_angle", "attn×drift P=32", COLORS["axd"], "-"),
        ("always_angle", "always rebuild", COLORS["always"], ":"),
    ]
    for key, label, color, ls in series:
        if key not in rows[0]:
            continue
        ys = [np.mean([r[key] for r in rows if int(r["visit"]) == v]) for v in visits]
        ax_b.plot(visits, ys, color=color, linestyle=ls, label=label)
    ax_b.set_xlabel("visit (1 = prefill state)")
    ax_b.set_ylabel("mean angle to oracle (deg)")
    ax_b.set_title("Angle over the walk at matched period 32")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
