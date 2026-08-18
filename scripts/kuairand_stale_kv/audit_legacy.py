#!/usr/bin/env python3
"""Write a reproducible audit of legacy KuaiRand freshness artifacts."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List


KNOWN_FINDINGS = {
    "kuairand_april_may_roll_attn": {
        "status": "invalid_for_main_claim",
        "reasons": [
            "generator source is absent from the repository",
            "NDCG is oracle-referenced fidelity, not real next-click NDCG",
            "H_fill1024 plot uses fill stream_pos 40-1020 instead of 1044-2024",
            "val set has only 10 users so visit13 collapse is sampling noise",
        ],
        "action": "retain logs as evidence; do not cite plots; prefer p128 JSON if needed",
    },
    "kuairand_april_may_roll_attn_p128": {
        "status": "diagnostic_only_not_canonical",
        "reasons": [
            "generator source is absent from the repository",
            "NDCG is oracle-referenced fidelity, not real next-click NDCG",
            "H_fill1024 plot repeats the angle panel and mislabels stream_pos",
            "late angle decline can be caused by 1024-token window replacement",
            "direction of stale vs sidecar is consistent and more stable than n=10",
        ],
        "action": "keep JSON/logs; do not reuse H_fill1024 plots; superseded by kuairand_stale_kv",
    },
    "kuairand_fill1024_sidecar": {
        "status": "invalid_for_true_kv_claim",
        "reasons": [
            "stale path uses birth-embedding one-shot prefill, not true multilayer KV",
            "trainer dense parameters continue updating after burn-in",
        ],
        "action": "supersede with canonical true-KV pipeline",
    },
    "kuairand_true_kv_rolling200_s2000": {
        "status": "approximation_only",
        "reasons": [
            "default stale_mode birth_emb_prefill is explicitly approximate",
            "trainer dense parameters update while serving dense is pinned",
        ],
        "action": "retain only as an approximation ablation",
    },
    "kuairand_temporal_itemwise_kv": {
        "status": "failed_run",
        "reasons": [
            "Slurm job 61386 was killed before producing a validated summary",
            "no sidecar or complete rebuild/latency sweep",
        ],
        "action": "supersede with memory-bounded canonical pipeline",
    },
}


EXTRA_PATHS = {
    "l200_seed20260814/calibration": {
        "root": "results/kuairand_stale_kv",
        "status": "superseded_protocol",
        "reasons": [
            "this calibration froze dense during online training",
            "canonical protocol trains dense+emb on Trainer and pins dense only on Serving",
        ],
        "action": "keep logs; replace with l200_dual_seed* results",
    },
}


def directory_summary(path: str) -> Dict[str, Any]:
    files: List[str] = []
    total_bytes = 0
    if os.path.isdir(path):
        for root, _directories, names in os.walk(path):
            for name in names:
                full = os.path.join(root, name)
                files.append(os.path.relpath(full, path))
                total_bytes += os.path.getsize(full)
    return {
        "exists": os.path.isdir(path),
        "n_files": len(files),
        "total_bytes": total_bytes,
        "files": sorted(files),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--legacy-root", default="results/freshness_sidecar"
    )
    parser.add_argument(
        "--output",
        default="results/kuairand_stale_kv/legacy_audit.json",
    )
    args = parser.parse_args()
    entries = []
    for name, finding in KNOWN_FINDINGS.items():
        path = os.path.join(args.legacy_root, name)
        entries.append(
            {
                "name": name,
                "path": os.path.abspath(path),
                **finding,
                **directory_summary(path),
            }
        )
    for name, finding in EXTRA_PATHS.items():
        path = os.path.join(finding["root"], name)
        entries.append(
            {
                "name": name,
                "path": os.path.abspath(path),
                "status": finding["status"],
                "reasons": finding["reasons"],
                "action": finding["action"],
                **directory_summary(path),
            }
        )
    payload = {
        "version": 1,
        "policy": (
            "Legacy artifacts are classified, not silently reused. Raw logs and "
            "unique evidence are retained; replaceable plots are eligible for "
            "deletion only after canonical results pass all sanity checks."
        ),
        "entries": entries,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()

