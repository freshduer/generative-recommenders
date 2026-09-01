#!/usr/bin/env python3
"""Dump full-KV recompute period vs ranking fidelity."""

from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def main() -> str:
    with open(
        os.path.join(
            REPO,
            "results/kuairand27k_embedding_only_kv/adaptive_recompute/summary.json",
        )
    ) as handle:
        summary = json.load(handle)["fixed_period_policies"]
    ks = [1]
    fids = [1.0]
    for name, row in summary.items():
        ks.append(int(name.split("=")[1]))
        fids.append(float(row["mean_fidelity"]))
    order = np.argsort(ks)
    payload = {
        "k": np.asarray(ks, dtype=np.float64)[order].tolist(),
        "fidelity": np.asarray(fids)[order].tolist(),
    }
    out = os.path.join(HERE, "data.json")
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(out)
    return out


if __name__ == "__main__":
    main()
