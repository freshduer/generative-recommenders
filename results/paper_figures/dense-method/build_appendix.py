#!/usr/bin/env python3
"""Collect already-measured CPU dense-update outputs into data.json.

Does not run benches, the simulator, or GPU jobs. Re-measure with
scripts/cpu_dense_update/bench_*.py and sim.py, then re-run this file.
"""

from __future__ import annotations

import json
import os

from _style import DATA, ROOT

REPO = ROOT
EXP = os.path.join(REPO, "scripts", "cpu_dense_update")
OUT = os.path.join(DATA, "appendix.json")

SOURCES = {
    "kernels": "kernel_bench.json",
    "isolation": "isolation_bench.json",
    "sim": "sim_data.json",
}


def load(name: str):
    path = os.path.join(EXP, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"missing {path}; run the matching script in scripts/cpu_dense_update/"
        )
    with open(path) as handle:
        return json.load(handle)


def main() -> None:
    payload = {
        "schema": "cpu-dense-update-figure-v1",
        "source_dir": os.path.relpath(EXP, REPO),
        "kernels": load(SOURCES["kernels"]),
        "isolation": load(SOURCES["isolation"]),
        "sim": load(SOURCES["sim"]),
    }
    with open(OUT, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(OUT)


if __name__ == "__main__":
    main()
