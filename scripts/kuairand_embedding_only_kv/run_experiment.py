#!/usr/bin/env python3
"""Isolated entry point for the embedding-only frozen-KV experiment."""

from __future__ import annotations

import os
import sys

PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(PACKAGE_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
BASE_DIR = os.path.join(SCRIPTS_DIR, "kuairand_stale_kv")
for path in (REPO_ROOT, SCRIPTS_DIR, BASE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import run_experiment as base


DEFAULTS = {
    "--dense-lr": "0",
    "--output-dir": "results/kuairand_embedding_only_kv/experiment_l1024",
    "--prefill-len": "128",
    "--cohort-size": "10",
    "--calibration-observations": "32",
    "--test-observations": "64",
    "--n-probe": "128",
    "--candidate-count": "1000",
    "--update-every": "256",
    "--train-batch-size": "8",
    "--weight-decay": "0",
    "--sidecar-hidden": "128",
    "--sidecar-epochs": "50",
}


def inject_defaults() -> None:
    present = {
        argument.split("=", 1)[0]
        for argument in sys.argv[1:]
        if argument.startswith("--")
    }
    for name, value in DEFAULTS.items():
        if name not in present:
            sys.argv.extend([name, value])


if __name__ == "__main__":
    inject_defaults()
    base.main()
