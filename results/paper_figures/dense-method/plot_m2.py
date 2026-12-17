#!/usr/bin/env python3
"""M2: users are not equal — request skew and rebuild cost both vary."""

from __future__ import annotations

import json
import os

import numpy as np

from _style import C, DATA, FIGS, ROOT, save, style

SKEW = os.path.join(ROOT, "results/paper_figures/background_motivation/user-request-skew/data.json")
VALUE = os.path.join(ROOT, "results/paper_figures/background_motivation/dense-user-value/data.json")
LOCAL = os.path.join(DATA, "m2.json")
STYLE = {
    "kuairand27k": (C["blue"], "o", "KuaiRand"),
    "kuairec": (C["green"], "D", "KuaiRec"),
    "recflow": (C["orange"], "s", "RecFlow"),
    "KuaiRand": (C["blue"], "o", "KuaiRand"),
    "KuaiRec": (C["green"], "D", "KuaiRec"),
    "RecFlow": (C["orange"], "s", "RecFlow"),
}


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    skew = json.load(open(SKEW))
    value = json.load(open(VALUE))
    local = json.load(open(LOCAL)) if os.path.isfile(LOCAL) else {"series": []}
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6))

    ax = axes[0, 0]
    ax.plot([0, 100], [0, 100], color=C["mute"], lw=1.0, ls="--", label="Uniform")
    for item in skew["series"]:
        color, marker, label = STYLE.get(item["key"], (C["gray"], "o", item["key"]))
        o = item["oracle"]
        ax.plot(o["user_pct"], o["request_pct"], color=color, lw=1.9, label=label)
        pick = [0, 10, 20, 40, 60, 80, 100]
        x = np.asarray(o["user_pct"])
        y = np.asarray(o["request_pct"])
        idx = [int(np.argmin(np.abs(x - t))) for t in pick]
        ax.plot(x[idx], y[idx], ls="None", marker=marker, color=color, ms=5, markeredgecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title("(a) Next-hour requests are highly skewed")
    ax.set_xlabel("Recency users (%)")
    ax.set_ylabel("Future requests (%)")
    ax.legend(loc="lower right")

    ax = axes[0, 1]
    labels, users, traf, colors = [], [], [], []
    for item in value["series"]:
        labels.append(item["label"])
        users.append(100 * item["oneshot_user_frac"])
        traf.append(100 * item["oneshot_traffic_frac"])
        colors.append(STYLE.get(item.get("key") or item["label"], (C["gray"], "o", ""))[0])
    x = np.arange(len(labels))
    ax.bar(x - 0.18, users, 0.36, color="#C9B8A6", label="One-shot users")
    ax.bar(x + 0.18, traf, 0.36, color=C["blue"], label="Their traffic")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share (%)")
    ax.set_title("(b) One-shot users are cheap to skip")
    ax.legend(loc="upper right")

    ax = axes[1, 0]
    if local["series"]:
        for s in local["series"]:
            color, marker, label = STYLE.get(s["key"], STYLE.get(s["label"], (C["gray"], "o", s["label"])))
            qs = [5, 25, 50, 75, 90, 95, 99]
            ys = [s["cost_ms"][f"p{q}"] for q in qs]
            ax.plot(qs, ys, color=color, marker=marker, lw=1.7, label=label)
        ax.set_xlabel("User percentile")
        ax.set_ylabel("CPU rebuild (ms / user)")
        ax.set_title("(c) Longer histories cost much more")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "run build_m2.py", ha="center", transform=ax.transAxes)
        ax.set_title("(c) Rebuild cost spans more than 10×")

    ax = axes[1, 1]
    pol_style = {
        "value_cost": (C["blue"], "value / cost"),
        "value": (C["green"], "value only"),
        "recency": (C["gold"], "recency"),
        "random": (C["mute"], "random"),
    }
    if local["series"]:
        item = next((s for s in local["series"] if s["key"] == "kuairand27k"), local["series"][0])
        for name, (color, lab) in pol_style.items():
            pts = item["coverage"][name]
            ax.plot(
                [p["budget_core_s"] for p in pts],
                [100 * p["traffic_frac"] for p in pts],
                color=color,
                lw=1.8,
                marker="o",
                ms=4,
                label=lab,
            )
        ax.set_xlabel("CPU budget (core-seconds)")
        ax.set_ylabel("Next-hour traffic covered (%)")
        ax.set_title(f"(d) {item['label']}: spend cores on high value/cost")
        ax.set_xlim(0, 300)
        ax.legend(loc="lower right")
    else:
        ax.text(0.5, 0.5, "run build_m2.py", ha="center", transform=ax.transAxes)
        ax.set_title("(d) Spend cores on high value/cost")

    fig.suptitle("Why the rebuild queue is ranked, not FIFO", x=0.02, ha="left")
    fig.tight_layout()
    save(fig, FIGS, "fig_m2_user_value")


if __name__ == "__main__":
    main()
