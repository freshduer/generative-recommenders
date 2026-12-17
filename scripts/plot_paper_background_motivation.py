#!/usr/bin/env python3
"""Rebuild and draw every background_motivation figure folder.

Each figure lives in results/paper_figures/background_motivation/<name>/
  build_data.py  — dump data.json from experiment outputs
  plot.py        — draw from data.json only (edit this to change format)
  data.json
  *.png / *.pdf
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.join(REPO, "results", "paper_figures", "background_motivation")
FIGURES = (
    "hstu-structure",
    "online-update",
    "emb-dense-update",
    "dense-period",
    "emb-kv-cost",
    "dense-kv-spike",
    "dense-kv-mitigation",
    "dense-batch-cost",
    "dense-motivation",
    "dense-update-time",
    "dense-qos-latency",
    "dense-request-pressure",
    "dense-slack-qps",
    "dense-user-value",
    "dense-slack-value",
    "dense-tgs-schedule",
    "kv-cost",
    "delta-quality",
    "delta-pos-mag",
    "adapter-motivation",
    "delta-fit",
    "recompute-k",
)


def run_script(path: str) -> None:
    subprocess.check_call([sys.executable, path], cwd=os.path.dirname(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="only re-draw from existing data.json",
    )
    args = parser.parse_args()
    for name in FIGURES:
        folder = os.path.join(ROOT, name)
        plot = os.path.join(folder, "plot.py")
        if not os.path.isfile(plot):
            print(f"skip {name}: no plot.py")
            continue
        if not args.skip_extract:
            build = os.path.join(folder, "build_data.py")
            if os.path.isfile(build):
                run_script(build)
        run_script(plot)


if __name__ == "__main__":
    main()
