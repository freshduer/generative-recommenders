#!/usr/bin/env python3
"""Collect Phase 0 training smoke report from log + exps directory."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional


def _gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
        )
        return out.strip().split("\n")[0]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _parse_train_losses(log_path: str) -> List[Dict[str, Any]]:
    pattern = re.compile(
        r"batch-stat \(train\): step (\d+) \(epoch (\d+).*?\): ([\d.]+)"
    )
    losses: List[Dict[str, Any]] = []
    if not os.path.isfile(log_path):
        return losses
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                losses.append(
                    {
                        "step": int(m.group(1)),
                        "epoch": int(m.group(2)),
                        "loss": float(m.group(3)),
                    }
                )
    return losses


def _latest_exps_dir(repo_root: str, since_ts: float) -> Optional[str]:
    pattern = os.path.join(repo_root, "exps", "ml-1m-l200", "HSTU-*")
    candidates = glob.glob(pattern)
    recent = [
        p
        for p in candidates
        if os.path.isdir(p) and os.path.getmtime(p) >= since_ts - 60
    ]
    if not recent:
        recent = candidates
    if not recent:
        return None
    return max(recent, key=os.path.getmtime)


def _parse_loss_from_tensorboard(exps_dir: Optional[str]) -> List[Dict[str, Any]]:
    if not exps_dir or not os.path.isdir(exps_dir):
        return []
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        events = sorted(glob.glob(os.path.join(exps_dir, "events.out.tfevents.*")))
        if not events:
            return []
        ea = EventAccumulator(events[-1])
        ea.Reload()
        for tag in ("loss/train", "losses/main_loss", "losses/ar_loss"):
            if tag in ea.Tags().get("scalars", []):
                return [
                    {"step": int(s.step), "epoch": None, "loss": float(s.value)}
                    for s in ea.Scalars(tag)
                ]
    except Exception:
        pass
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-ts", type=float, default=0.0)
    parser.add_argument("--elapsed", type=float, default=0.0)
    parser.add_argument("--status", default="pass")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_ok = all(
        os.path.exists(p)
        for p in [
            "tmp/ml-1m/sasrec_format.csv",
            "tmp/processed/ml-1m/movies.csv",
        ]
    )

    losses = _parse_train_losses(args.log)
    if not losses:
        losses = _parse_loss_from_tensorboard(exps_dir := _latest_exps_dir(repo_root, args.start_ts))
    else:
        exps_dir = _latest_exps_dir(repo_root, args.start_ts)
    final_losses = losses[-5:] if losses else []

    training_ok = bool(final_losses) or (
        exps_dir is not None
        and os.path.isdir(exps_dir)
        and bool(glob.glob(os.path.join(exps_dir, "events.out.tfevents.*")))
    )

    report: Dict[str, Any] = {
        "status": "pass" if data_ok and training_ok else "fail",
        "hostname": os.uname().nodename,
        "gpu_name": _gpu_name(),
        "data_files_ok": data_ok,
        "final_train_loss": final_losses,
        "last_train_loss": final_losses[-1]["loss"] if final_losses else None,
        "exps_log_dir": exps_dir,
        "elapsed_seconds": args.elapsed,
        "train_log": os.path.abspath(args.log),
    }

    if not data_ok:
        report["status"] = "fail"
        report["error"] = "missing data files under tmp/"
    elif not training_ok:
        report["status"] = "fail"
        report["error"] = "no train loss in log or tensorboard events"

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
