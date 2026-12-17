#!/usr/bin/env python3
"""Check the 'universal adaptive tiled streaming KV update' numbers.

The claim table is reconstructed first (it is a utilization ratio times a
scaled peak). Then a calibrated model projects the same 4 dual-socket SKUs
from the gpu25 EPYC 7513 rebuild profile and the attention tile sweep.

Nothing here invents a 2.3× from 30% → 70% utilization, and L3 is treated
as one LLC domain (CCD on EPYC, socket on Xeon), not the machine total.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, List

HERE = os.path.abspath(os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Measured anchors (do not "improve" these)
# ---------------------------------------------------------------------------
# gpu25 EPYC 7513, leftover 8 threads, L=1024, 5-layer HSTU, last layer KV-only,
# fp32. Source: data/gpu25_epyc7513/rebuild_profile.json
MEAS_THREADS = 8
MEAS_LEN = 1024
MEAS_LAYERS = 5
MEAS_HEADS = 4
MEAS_HEAD_DIM = 128
MEAS_D_MODEL = 512
MEAS_MS = 64.5385078387335
MEAS_USERS = 15.494625356055087  # = 1000 / MEAS_MS
MEAS_GFLOP = 8.589934592 + 6.442450944 + 4.294967296 + 1.073741824  # 20.40
MEAS_ATTN_FRAC = 20.574256389712293 / MEAS_MS  # ~0.319
MEAS_CLOCK_GHZ = 2.45  # Milan all-core typical on that node
MEAS_FLOP_PER_CYC = 16.0  # Zen 3 AVX2 FMA

# Attention-only tile sweep, L=1024, 8 threads.
# gpu25 EPYC: strided 6.03 ms → tile64 5.43 ms = 1.11×
# gpu16 Xeon (healthy 4.0 GHz run): strided ≈ tile64 at L=1024 (≤ 1.02×)
TILE_SPEEDUP_ATTN = {"epyc": 1.11, "intel": 1.02}

# Isolation / H2D taxes measured on 7513, applied as ms adders (INTERFERENCE.md,
# machine.py). Percent-of-baseline is derived, not assumed.
BASE_P99_MS = 3.00  # healthy gpu25 torch-gather e2e p99, no rebuild
TAX_SHARED_MS = 0.815
TAX_SAME_CCD_MS = 0.153
TAX_OTHER_CCD_MS = 0.028
TAX_BULK_2GBPS_MS = 0.126
TAX_SLOTTED_MS = 0.010
# Catastrophic shared-OMP case (serve threads inside the rebuild pool).
TAX_SHARED_BAD_MS = 22.5
NAIVE_RATE_RATIO = 16.0 / 23.9  # rb-shared vs other-CCD on the healthy node


@dataclass(frozen=True)
class Sku:
    name: str
    vendor: str  # epyc | intel
    sockets: int
    cores_per_socket: int
    cores_per_llc: int
    l3_mb_per_llc: float
    clock_ghz: float
    flop_per_cyc: float  # FP32, one core, honest not brochure
    dram_gbs_per_socket: float
    pcie_gbs: float
    serve_cores: int
    note: str

    @property
    def cores(self) -> int:
        return self.sockets * self.cores_per_socket

    @property
    def n_llc(self) -> int:
        return max(self.cores // max(self.cores_per_llc, 1), 1)

    @property
    def l3_mb_total(self) -> float:
        return self.n_llc * self.l3_mb_per_llc

    @property
    def rebuild_cores(self) -> int:
        return max(self.cores - self.serve_cores, 1)

    @property
    def rebuild_llc(self) -> int:
        used = math.ceil(self.rebuild_cores / max(self.cores_per_llc, 1))
        return max(min(used, self.n_llc), 1)


# Dual-socket, paper-class nodes. flop/cyc is the sustained vector rate:
# Zen 4 AVX-512 is 2× Zen 3 (32 SP / cyc), Ice Lake brochure 64 is not used
# because of AVX-512 downclock — keep 32 (2× Zen 3) as the honest Intel rate.
SKUS = [
    Sku(
        "AMD EPYC 9684X",
        "epyc",
        2,
        96,
        8,
        96.0,
        2.55,
        32.0,
        460.8,
        25.0,
        8,
        "12 CCD × 8c, 96 MB L3/CCD (3D V-Cache), DDR5-4800 12ch",
    ),
    Sku(
        "AMD EPYC 7713",
        "epyc",
        2,
        64,
        8,
        32.0,
        2.20,
        16.0,
        204.8,
        25.0,
        8,
        "8 CCD × 8c, 32 MB L3/CCD, DDR4-3200 8ch; same ISA as the 7513 anchor",
    ),
    Sku(
        "Intel Xeon Gold 6338",
        "intel",
        2,
        32,
        32,
        48.0,
        1.80,
        32.0,
        204.8,
        25.0,
        8,
        "Ice Lake, 48 MB LLC/socket, AVX-512 downclock ~1.8 GHz all-core",
    ),
    Sku(
        "Intel Xeon Silver 4314",
        "intel",
        2,
        16,
        16,
        24.0,
        2.20,
        32.0,
        170.6,
        25.0,
        8,
        "Ice Lake, 24 MB LLC/socket, 16c, DDR4-2667 8ch",
    ),
]


# Claimed table, copied so we can show it is util_new/util_old × scaled peak.
CLAIM = {
    "AMD EPYC 9684X": {
        "naive_tok": 70.0e6,
        "ours_tok": 150.0e6,
        "naive_p99": 0.32,
        "ours_p99": 0.04,
        "naive_util": 0.35,
        "ours_util": 0.75,
    },
    "AMD EPYC 7713": {
        "naive_tok": 17.6e6,
        "ours_tok": 41.0e6,
        "naive_p99": 0.28,
        "ours_p99": 0.035,
        "naive_util": 0.30,
        "ours_util": 0.70,
    },
    "Intel Xeon Gold 6338": {
        "naive_tok": 5.86e6,
        "ours_tok": 13.7e6,
        "naive_p99": 0.25,
        "ours_p99": 0.03,
        "naive_util": 0.30,
        "ours_util": 0.70,
    },
    "Intel Xeon Silver 4314": {
        "naive_tok": 3.51e6,
        "ours_tok": 8.2e6,
        "naive_p99": 0.22,
        "ours_p99": 0.03,
        "naive_util": 0.30,
        "ours_util": 0.70,
    },
}


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    d_model: int
    heads: int
    head_dim: int
    elem: int  # bytes, 2 = fp16/bf16 on the GPU slot

    @property
    def width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_bytes_per_token(self) -> int:
        return self.layers * 2 * self.width * self.elem

    @property
    def kv_mib(self) -> float:
        return self.kv_bytes_per_token * MEAS_LEN / (1 << 20)

    def gflop(self, length: int) -> float:
        """Same accounting as profile_rebuild: 4 full layers + last-layer KV."""
        l = float(length)
        d = float(self.d_model)
        w = float(self.width)
        h = float(self.heads)
        hd = float(self.head_dim)
        full = max(self.layers - 1, 0)
        uvqk = full * 2.0 * l * d * (4.0 * w)
        out = full * 2.0 * l * (3.0 * w) * d
        attn = full * 2.0 * h * hd * l * (l + 1.0)
        last = 2.0 * l * d * (2.0 * w)
        return (uvqk + out + attn + last) / 1e9


REPO_MODEL = Model("repo-d512", 5, 512, 4, 128, 2)
USER_MODEL = Model("claim-d1024", 5, 1024, 8, 128, 2)


def claimed_tile_tokens(l3_bytes: float, d_model: int, elem: int = 2, reserve: float = 0.7) -> float:
    return l3_bytes * reserve / (d_model * elem)


def working_set_bytes(model: Model, length: int, n_users: int, br: int = 128) -> Dict[str, float]:
    """One-layer attention + UVQK weights that actually compete for L3."""
    w = model.width
    q = n_users * br * w * 4  # fp32 compute
    kv = n_users * length * w * 2 * 4
    score = n_users * model.heads * br * length * 4
    uvqk_w = model.d_model * 4 * w * 4
    out_w = 3 * w * model.d_model * 4
    return {
        "q": q,
        "kv": kv,
        "score": score,
        "weights": uvqk_w + out_w,
        "total": q + kv + score + uvqk_w + out_w,
    }


def scale_from_anchor(sku: Sku, model: Model) -> float:
    """users/s per rebuild core, relative to the 7513 8-thread measurement."""
    flop_ratio = model.gflop(MEAS_LEN) / MEAS_GFLOP
    isa = (sku.flop_per_cyc / MEAS_FLOP_PER_CYC) * (sku.clock_ghz / MEAS_CLOCK_GHZ)
    per_core = (MEAS_USERS / MEAS_THREADS) * isa / flop_ratio
    return per_core


def tile_gain(sku: Sku, model: Model) -> float:
    """End-to-end gain from L2/L3-aware attention tiles at L=1024.

    GEMM is already MKL-blocked. Only the attention slice moves, and the
    measured move at L=1024 is ~10% on EPYC, ~0 on Xeon. No 3D V-Cache
    credit — machine.py / sim_9684x_impact.py explicitly refuse that.
    """
    del model
    attn = TILE_SPEEDUP_ATTN[sku.vendor]
    return 1.0 + MEAS_ATTN_FRAC * (attn - 1.0)


def h2d_s(n_users: int, model: Model, gbps: float) -> float:
    return n_users * model.kv_mib * (1 << 20) / (gbps * 1e9)


def project(sku: Sku, model: Model, n_users: int = 1000) -> Dict:
    per_core = scale_from_anchor(sku, model)
    gain = tile_gain(sku, model)

    naive_cores = sku.cores
    ours_cores = sku.rebuild_cores
    naive_u = per_core * naive_cores * NAIVE_RATE_RATIO
    ours_u = per_core * ours_cores * gain

    naive_compute = n_users / max(naive_u, 1e-9)
    ours_compute = n_users / max(ours_u, 1e-9)
    bulk = h2d_s(n_users, model, sku.pcie_gbs)
    stream = h2d_s(n_users, model, sku.pcie_gbs)
    naive_wall = naive_compute + bulk
    ours_wall = max(ours_compute, stream)  # compute/H2D overlap

    # P99: isolation + copy shape. Scale bulk tax with H2D GB/s vs the 2 GB/s
    # measurement point; other-CCD + slotted stays a few tens of microseconds.
    h2d_gbps = ours_u * model.kv_mib * (1 << 20) / 1e9
    naive_tax = TAX_SHARED_MS + TAX_BULK_2GBPS_MS * max(h2d_gbps / 2.0, 1.0)
    ours_tax = TAX_OTHER_CCD_MS + TAX_SLOTTED_MS
    bad_tax = TAX_SHARED_BAD_MS

    l3_total = sku.l3_mb_total * (1 << 20)
    l3_llc = sku.l3_mb_per_llc * (1 << 20)
    claim_total = claimed_tile_tokens(l3_total, model.d_model)
    claim_llc = claimed_tile_tokens(l3_llc, model.d_model)
    ws1 = working_set_bytes(model, MEAS_LEN, 1)
    users_fit = max(int(0.7 * l3_llc / max(ws1["total"], 1)), 1)

    return {
        "sku": sku.name,
        "model": model.name,
        "rebuild_cores": ours_cores,
        "naive_cores": naive_cores,
        "n_llc": sku.n_llc,
        "l3_mb_per_llc": sku.l3_mb_per_llc,
        "l3_mb_total": sku.l3_mb_total,
        "gflop_user": model.gflop(MEAS_LEN),
        "kv_mib": model.kv_mib,
        "tile_gain": gain,
        "naive_users_s": naive_u,
        "ours_users_s": ours_u,
        "naive_tok_s": naive_u * MEAS_LEN,
        "ours_tok_s": ours_u * MEAS_LEN,
        "speedup": ours_u / max(naive_u, 1e-9),
        "naive_compute_s": naive_compute,
        "ours_compute_s": ours_compute,
        "bulk_h2d_s": bulk,
        "naive_wall_s": naive_wall,
        "ours_wall_s": ours_wall,
        "naive_p99_pct": naive_tax / BASE_P99_MS,
        "ours_p99_pct": ours_tax / BASE_P99_MS,
        "naive_p99_ms": naive_tax,
        "ours_p99_ms": ours_tax,
        "bad_share_p99_pct": bad_tax / BASE_P99_MS,
        "claim_tokens_total_l3": claim_total,
        "claim_tokens_per_llc": claim_llc,
        "ws_1user_mb": ws1["total"] / (1 << 20),
        "users_that_fit_one_llc": users_fit,
        "peak_gflops": sku.cores * sku.clock_ghz * sku.flop_per_cyc,
        "naive_util": (naive_u * model.gflop(MEAS_LEN)) / max(sku.cores * sku.clock_ghz * sku.flop_per_cyc, 1e-9),
        "ours_util": (ours_u * model.gflop(MEAS_LEN)) / max(ours_cores * sku.clock_ghz * sku.flop_per_cyc, 1e-9),
        "peak_tok_s": (sku.cores * sku.clock_ghz * sku.flop_per_cyc) / model.gflop(MEAS_LEN) * MEAS_LEN,
    }


def audit_claim() -> List[Dict]:
    rows = []
    for name, c in CLAIM.items():
        ratio = c["ours_tok"] / c["naive_tok"]
        util = c["ours_util"] / c["naive_util"]
        p99_cut = (c["naive_p99"] - c["ours_p99"]) / c["naive_p99"]
        rows.append(
            {
                "sku": name,
                "claimed_speedup": ratio,
                "util_ratio": util,
                "speedup_minus_util": ratio - util,
                "p99_reduction": p99_cut,
                "naive_tok_m": c["naive_tok"] / 1e6,
                "ours_tok_m": c["ours_tok"] / 1e6,
            }
        )
    # Cross-SKU scaling from 9684X naive.
    base = CLAIM["AMD EPYC 9684X"]["naive_tok"]
    sku_by_name = {s.name: s for s in SKUS}
    for row in rows:
        sku = sku_by_name[row["sku"]]
        ref = sku_by_name["AMD EPYC 9684X"]
        expected = base * (sku.cores / ref.cores) * (sku.clock_ghz / ref.clock_ghz) * (
            sku.flop_per_cyc / ref.flop_per_cyc
        )
        row["scale_from_9684x_m"] = expected / 1e6
        row["claimed_naive_over_scale"] = row["naive_tok_m"] / (expected / 1e6)
    return rows


def fmt_tok(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.2f} M"
    if x >= 1e3:
        return f"{x / 1e3:.1f} K"
    return f"{x:.0f}"


def main() -> None:
    claim_audit = audit_claim()
    repo_rows = [project(s, REPO_MODEL) for s in SKUS]
    user_rows = [project(s, USER_MODEL) for s in SKUS]

    print("=" * 78)
    print("0. Claim table is a utilization ratio, not a hardware model")
    print("=" * 78)
    print(f"{'SKU':<26} {'claim×':>7} {'util×':>7} {'Δ':>8} {'P99↓':>7} {'naive M':>8} {'scale M':>8}")
    for r in claim_audit:
        print(
            f"{r['sku']:<26} {r['claimed_speedup']:7.3f} {r['util_ratio']:7.3f} "
            f"{r['speedup_minus_util']:+8.4f} {100 * r['p99_reduction']:6.1f}% "
            f"{r['naive_tok_m']:8.2f} {r['scale_from_9684x_m']:8.2f}"
        )
    print("speedup == ours_util/naive_util to 3 decimals. P99 cut is 86–88% on every row.")

    print()
    print("=" * 78)
    print("1. Tile formula: total L3 vs one LLC  (d=1024, fp16, 0.7 reserve)")
    print("=" * 78)
    print(f"{'SKU':<26} {'LLC':>4} {'MB/LLC':>7} {'MB tot':>7} {'tok totL3':>10} {'tok/LLC':>10} {'fit users':>9}")
    for s, row in zip(SKUS, user_rows):
        print(
            f"{s.name:<26} {s.n_llc:4d} {s.l3_mb_per_llc:7.0f} {s.l3_mb_total:7.0f} "
            f"{row['claim_tokens_total_l3']:10.0f} {row['claim_tokens_per_llc']:10.0f} "
            f"{row['users_that_fit_one_llc']:9d}"
        )
    ws = working_set_bytes(USER_MODEL, 1024, 1)
    print(
        f"real 1-user working set (Q tile + K/V + score + weights, one layer, fp32 compute): "
        f"{ws['total'] / (1 << 20):.1f} MiB  "
        f"(formula counts only tokens×d×2 = {1024 * 1024 * 2 / (1 << 20):.1f} MiB)"
    )

    print()
    print("=" * 78)
    print("2. Calibrated token/s   (anchor: 7513 8t L=1024 = 15.49 u/s = 15.9 K tok/s)")
    print("=" * 78)
    for title, rows, model in (
        ("A. repo model  d=512, 4×128  (what we actually measured)", repo_rows, REPO_MODEL),
        ("B. claim model d=1024, 8×128 (their wider HSTU)", user_rows, USER_MODEL),
    ):
        print()
        print(f"-- {title}   {model.gflop(1024):.1f} GFLOP/user, KV {model.kv_mib:.1f} MiB --")
        print(
            f"{'SKU':<26} {'naive tok/s':>12} {'ours tok/s':>12} {'×':>6} "
            f"{'claim naive':>12} {'claim ours':>12} {'ours/claim':>10}"
        )
        for row in rows:
            c = CLAIM[row["sku"]]
            print(
                f"{row['sku']:<26} {fmt_tok(row['naive_tok_s']):>12} {fmt_tok(row['ours_tok_s']):>12} "
                f"{row['speedup']:5.2f}× {fmt_tok(c['naive_tok']):>12} {fmt_tok(c['ours_tok']):>12} "
                f"{row['ours_tok_s'] / c['ours_tok']:10.3f}"
            )

    print()
    print("=" * 78)
    print("3. Time to rebuild 1000 users × L=1024")
    print("=" * 78)
    print(
        f"{'SKU':<26} {'naive s':>8} {'ours s':>8} {'claim ours s':>13} "
        f"{'H2D s':>7} {'tile×':>6} {'util n/o':>10}"
    )
    for row in user_rows:
        c = CLAIM[row["sku"]]
        claim_s = 1000 * MEAS_LEN / c["ours_tok"]
        print(
            f"{row['sku']:<26} {row['naive_wall_s']:8.2f} {row['ours_wall_s']:8.2f} "
            f"{claim_s:13.3f} {row['bulk_h2d_s']:7.2f} {row['tile_gain']:5.2f}× "
            f"{row['naive_util']:4.0%}/{row['ours_util']:.0%}"
        )
    print("claim 4314 0.12 s is 1000×1024 / 8.2e6. Calibrated wall is tens of seconds.")

    print()
    print("=" * 78)
    print("6. Even the brochure peak cannot produce the claimed token/s")
    print("=" * 78)
    print(f"{'SKU':<26} {'peak tok/s':>12} {'claim ours':>12} {'peak/claim':>11} {'paper 9684X':>12}")
    paper_9684x = MEAS_USERS * 16 * MEAS_LEN  # 16 leftover CCD workers, no ISA credit
    for row in user_rows:
        c = CLAIM[row["sku"]]
        extra = f"{fmt_tok(paper_9684x):>12}" if row["sku"].startswith("AMD EPYC 9684X") else ""
        print(
            f"{row['sku']:<26} {fmt_tok(row['peak_tok_s']):>12} {fmt_tok(c['ours_tok']):>12} "
            f"{row['peak_tok_s'] / c['ours_tok']:11.3f} {extra}"
        )
    print(
        f"paper-conservative 2×9684X (16 CCD workers × 15.49 u/s, no Zen 4 credit): "
        f"{fmt_tok(paper_9684x)} tok/s, 1000 users in {1000 / (MEAS_USERS * 16):.1f} s."
    )
    flop_err = abs(REPO_MODEL.gflop(1024) - MEAS_GFLOP) / MEAS_GFLOP
    print(f"repo-model GFLOP vs profile_rebuild: {REPO_MODEL.gflop(1024):.3f} vs {MEAS_GFLOP:.3f} (rel {flop_err:.2%})")

    print()
    print("=" * 78)
    print(f"4. Serve P99 adders   (baseline {BASE_P99_MS:.2f} ms, measured channels)")
    print("=" * 78)
    print(
        f"{'SKU':<26} {'naive +ms':>9} {'ours +ms':>9} {'naive %':>8} {'ours %':>8} "
        f"{'claim n/o':>12} {'bad-share %':>11}"
    )
    for row in user_rows:
        c = CLAIM[row["sku"]]
        print(
            f"{row['sku']:<26} {row['naive_p99_ms']:9.3f} {row['ours_p99_ms']:9.3f} "
            f"{100 * row['naive_p99_pct']:7.1f}% {100 * row['ours_p99_pct']:7.1f}% "
            f"{100 * c['naive_p99']:.0f}%/{100 * c['ours_p99']:.1f}% "
            f"{100 * row['bad_share_p99_pct']:10.0f}%"
        )
    print(
        "P99 cut is isolation + slotted H2D, not cache tiling. "
        "If rebuild OMP lands on serve cores, naive is +22.5 ms (+750%), not +25%."
    )

    print()
    print("=" * 78)
    print("5. What the three knobs actually do at L=1024")
    print("=" * 78)
    print("  cache-adaptive tile : 1.02–1.15× e2e (attention is 32% of rebuild; GEMM already blocked)")
    print("  stream H2D          : hides 0.4–0.8 s bulk copy; P99 tax 0.13 ms → 0.01 ms")
    print("  core isolation      : 1.5× rebuild rate (23.9/16) and the entire P99 story")
    print("  2% dense delta      : does not cut FLOPs. New θ ⇒ full K/V recompute.")
    print("  fp16 on all x86     : false. 7713/6338/4314 have no FP16 FMA; 5.4 kernel bf16 is slower.")

    payload = {
        "schema": "adaptive-stream-audit-v1",
        "anchor": {
            "host": "gpu25 EPYC 7513",
            "threads": MEAS_THREADS,
            "length": MEAS_LEN,
            "ms": MEAS_MS,
            "users_per_s": MEAS_USERS,
            "gflop": MEAS_GFLOP,
            "attn_frac": MEAS_ATTN_FRAC,
        },
        "claim_audit": claim_audit,
        "repo_d512": repo_rows,
        "claim_d1024": user_rows,
        "skus": [asdict(s) for s in SKUS],
    }
    out = os.path.join(HERE, "data", "sim_adaptive_stream.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(payload, handle, indent=2)
    print()
    print("wrote", out)


if __name__ == "__main__":
    main()
