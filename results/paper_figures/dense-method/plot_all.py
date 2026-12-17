#!/usr/bin/env python3
"""Draw every dense-method figure into figs/. Does not re-run benches."""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.abspath(os.path.dirname(__file__))
FIGURES = (
    "plot_m1.py",
    "plot_m2.py",
    "plot_c1.py",
    "plot_c2.py",
    "plot_8gpu.py",
    "plot_pipeline.py",
    "plot_timeline.py",
    "plot_appendix_kernels.py",
    "plot_appendix_bench.py",
)


def main() -> None:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    for rel in FIGURES:
        path = os.path.join(HERE, rel)
        if not os.path.isfile(path):
            print("skip missing", rel, flush=True)
            continue
        print("==>", rel, flush=True)
        subprocess.check_call([sys.executable, path], cwd=HERE, env=env)


if __name__ == "__main__":
    main()
