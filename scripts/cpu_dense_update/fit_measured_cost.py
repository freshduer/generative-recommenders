#!/usr/bin/env python3
"""Fit a + b L + c L^2 to a rebuild_profile.json (fp32, preferred thread count)."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="fp32")
    args = p.parse_args()
    rows = [r for r in json.load(open(args.profile)).get("rows", []) if r.get("dtype") == args.dtype]
    if not rows:
        raise SystemExit("no rows")
    # Prefer the thread count with the best per-core efficiency.
    by_t = {}
    for r in rows:
        by_t.setdefault(r["threads"], []).append(r)
    def score(t):
        rs = by_t[t]
        return min(r["total_ms"] / max(t, 1) for r in rs)
    threads = min(by_t, key=score)
    pts = sorted(by_t[threads], key=lambda r: r["length"])
    x = np.array([r["length"] for r in pts], dtype=np.float64)
    y = np.array([r["total_ms"] for r in pts], dtype=np.float64)
    a = np.vstack([np.ones_like(x), x, x * x]).T
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    payload = {
        "threads": int(threads),
        "layers": 5,
        "a": float(coef[0]),
        "b": float(coef[1]),
        "c": float(max(coef[2], 0.0)),
        "points": [{"length": int(r["length"]), "ms": float(r["total_ms"])} for r in pts],
        "source": os.path.abspath(args.profile),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(payload)


if __name__ == "__main__":
    main()
