#!/usr/bin/env python3
"""Dump per-request KV recompute vs new-visit append latency."""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = os.path.join(
    REPO, "results/paper_figures/background_motivation/mot_kv_latency_cropped.json"
)


def main() -> str:
    with open(SRC) as handle:
        measured = json.load(handle)
    default_batch = float(measured.get("batch_size") or 64)
    rows = measured["rows"]
    x = np.asarray([row["sequence_length"] for row in rows], dtype=np.float64)
    batch = np.asarray(
        [row.get("batch_size", default_batch) for row in rows], dtype=np.float64
    )
    full = np.asarray([row["full_ms"] for row in rows], dtype=np.float64) / batch
    append = np.asarray([row["append_ms"] for row in rows], dtype=np.float64) / batch
    payload = {
        "sequence_length": x.tolist(),
        "unit": "ms per request",
        "series": {
            "always": {"label": "Always recompute", "y": full.tolist()},
            "k8": {
                "label": "Every 8 visits",
                "y": (full / 8.0 + append * 7.0 / 8.0).tolist(),
            },
            "k32": {
                "label": "Every 32 visits",
                "y": (full / 32.0 + append * 31.0 / 32.0).tolist(),
            },
            "never": {"label": "Never recompute", "y": append.tolist()},
        },
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
