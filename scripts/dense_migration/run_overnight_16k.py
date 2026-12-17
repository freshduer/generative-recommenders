#!/usr/bin/env python3
"""Overnight: 16k P99–QPS sweep, then rebuild online_metric at the 30 ms point.

Does not wait for confirmation. Writes STATUS.txt as it goes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG_LOAD = os.path.join(REPO, "results/paper_figures/background_motivation/dense-load-latency")
FIG_METRIC = os.path.join(REPO, "results/paper_figures/background_motivation/dense-batch-cost")
EVAL = os.path.join(REPO, "results/paper_figures/eval/recompute-timing")
STATUS = os.path.join(FIG_LOAD, "STATUS.txt")
DATA_16K = os.path.join(FIG_LOAD, "data_16k.json")
EXISTING_BATCH = os.path.join(EVAL, "batch_cost_tok16k.json")
NEW_BATCH = os.path.join(EVAL, "batch_cost_tok16k_from_sweep.json")
PY = sys.executable


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as handle:
        handle.write(line + "\n")


def run(cmd: list[str], cwd: str | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd or REPO, check=True)


def intercept_kuairand() -> dict:
    with open(DATA_16K) as handle:
        payload = json.load(handle)
    for ds in payload["datasets"]:
        if ds["key"] == "kuairand":
            return ds["intercept_30ms"]
    raise SystemExit("no kuairand intercept in data_16k.json")


def existing_hold_qps() -> float:
    if not os.path.isfile(EXISTING_BATCH):
        return float("nan")
    with open(EXISTING_BATCH) as handle:
        d = json.load(handle)
    return float(d.get("replay", {}).get("offered_qps") or d["operating_point"]["offered_qps"])


def main() -> None:
    os.makedirs(FIG_LOAD, exist_ok=True)
    with open(STATUS, "w") as handle:
        handle.write(f"started {datetime.now(timezone.utc).isoformat()}\n")
    log(f"python={PY}")

    log("1/5 KuaiRand 16k P99–QPS sweep")
    run([
        PY, "-u", os.path.join(HERE, "load_p99_16k.py"),
        "--datasets", "kuairand",
        "--workers", "8",
        "--repeats", "2",
        "--out", DATA_16K,
    ])
    run([PY, "-u", os.path.join(FIG_LOAD, "plot_16k.py")])
    inter = intercept_kuairand()
    log(f"KuaiRand 30 ms QPS ≈ {inter['offered_qps']:.1f}  load={inter['load']:.3f}")

    old = existing_hold_qps()
    rel = abs(inter["offered_qps"] - old) / max(old, 1.0)
    log(f"existing tok16k hold QPS={old:.1f}  rel_diff={rel:.3f}")

    batch = EXISTING_BATCH
    if not os.path.isfile(EXISTING_BATCH) or rel > 0.08:
        log("2/5 hold+pack replay at the new knee (existing timeline too far)")
        run([
            PY, "-u", os.path.join(HERE, "recompute_batch_cost.py"),
            "--max-prefill-tokens", "16384",
            "--find-knee",
            "--policies", "pack_always",
            "--workers", "8",
            "--out", NEW_BATCH,
        ])
        batch = NEW_BATCH
    else:
        log("2/5 reuse existing batch_cost_tok16k.json")

    log("3/5 fit online_metric signals (GBM)")
    run([
        PY, "-u", os.path.join(FIG_METRIC, "build_online_metric_16k.py"),
        "--batch", batch,
        "--out", os.path.join(FIG_METRIC, "online_metric_16k.json"),
    ])
    log("4/5 draw online_metric_16k")
    run([PY, "-u", os.path.join(FIG_METRIC, "plot_online_metric_16k.py")])

    log("5/5 three-dataset 16k sweep (figure matches the old 3-panel layout)")
    try:
        run([
            PY, "-u", os.path.join(HERE, "load_p99_16k.py"),
            "--datasets", "kuairand,kuairec,recflow",
            "--workers", "8",
            "--repeats", "2",
            "--out", DATA_16K,
        ])
        run([PY, "-u", os.path.join(FIG_LOAD, "plot_16k.py")])
    except subprocess.CalledProcessError as exc:
        log(f"three-dataset sweep failed: {exc}  (KuaiRand figure + online_metric already written)")

    log("DONE")
    with open(STATUS, "a") as handle:
        handle.write(f"finished {datetime.now(timezone.utc).isoformat()}\n")


if __name__ == "__main__":
    main()
