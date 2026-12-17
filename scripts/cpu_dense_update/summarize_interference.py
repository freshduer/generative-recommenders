#!/usr/bin/env python3
"""Median-over-repeats table for interference_bench.json."""

from __future__ import annotations

import argparse
import json
import os
import statistics

HERE = os.path.abspath(os.path.dirname(__file__))
STAGES = ("cpu_gather", "xfer", "gpu", "host_other", "e2e")
BASE = {"torch": "base", "nt": "nt-base", "uva": "uva-base"}


def med(rows, key):
    return statistics.median(r[key] for r in rows)


def summarize(payload):
    scen = {s["name"]: s for s in payload["scenarios"]}
    table = {}
    for name, rows in payload["results"].items():
        if not rows:
            continue
        row = {f"{st}_{q}": med(rows, f"{st}_{q}") for st in STAGES for q in ("p50", "p99")}
        workers = [w for r in rows for w in r.get("workers", []) if w.get("role") == "rebuild"]
        if workers:
            row["rebuild_users_per_s"] = statistics.median(w["users_per_s"] for w in workers)
            row["rebuild_prefill_ms"] = statistics.median(w["prefill_ms"] for w in workers)
        bw = [w for r in rows for w in r.get("workers", []) if w.get("role") == "membw"]
        if bw:
            row["membw_gbps"] = statistics.median(w["gbps"] for w in bw)
        copies = [r["copy"] for r in rows if "copy" in r]
        if copies:
            row["copy_gbps"] = statistics.median(c["achieved_gbps"] for c in copies)
        table[name] = row
    for name, row in table.items():
        base = table.get(BASE[scen[name]["gather"]])
        if base is None:
            continue
        for st in STAGES:
            for q in ("p50", "p99"):
                row[f"d_{st}_{q}"] = row[f"{st}_{q}"] - base[f"{st}_{q}"]
    return table


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inp", default=os.path.join(HERE, "interference_bench.json"))
    p.add_argument("--out", default=os.path.join(HERE, "interference_summary.json"))
    args = p.parse_args()
    payload = json.load(open(args.inp))
    table = summarize(payload)
    hdr = (
        f"{'scenario':>18s} | {'e2e p50':>7s} {'Δ':>6s} {'p99':>6s} {'Δ':>6s} | "
        f"{'gather':>6s} {'xfer':>6s} {'gpu':>6s} {'host':>5s} (p50) | "
        f"{'gath99':>6s} {'xfer99':>6s} | {'rb u/s':>6s} {'copyGB/s':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in table.items():
        print(
            f"{name:>18s} | {r['e2e_p50']:7.2f} {r.get('d_e2e_p50', 0):+6.2f} {r['e2e_p99']:6.2f} "
            f"{r.get('d_e2e_p99', 0):+6.2f} | {r['cpu_gather_p50']:6.2f} {r['xfer_p50']:6.2f} "
            f"{r['gpu_p50']:6.2f} {r['host_other_p50']:5.2f}       | {r['cpu_gather_p99']:6.2f} "
            f"{r['xfer_p99']:6.2f} | {r.get('rebuild_users_per_s', 0):6.2f} {r.get('copy_gbps', 0):8.2f}"
        )
    with open(args.out, "w") as fh:
        json.dump(table, fh, indent=1)


if __name__ == "__main__":
    main()
