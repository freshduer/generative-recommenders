#!/usr/bin/env python3
"""One figure: 8-GPU serve-iteration breakdown vs rebuild cores on 2×9684X.

AMD EPYC 9684X: 96 cores = 12 CCD × 8 cores, 96 MB L3 / CCD (3D V-Cache).
Dual socket, 8 GPUs (4 per socket). CCD-aware fencing keeps a whole 8-core
CCD per GPU for serve (4 serve threads + 4 same-L3 cores left idle). Leftover
rebuild cores = (24 − 8) CCD × 8 = 128. 8-thread workers = 128 // 8 = 16.

Idle gather / H2D / GPU from gpu25 EPYC (other-CCD is a no-op). Same-CCD steal
shape from gpu24 nopolicy 0–8 t on one shared L3. 9684X 12-channel DDR5 is not
the limiter; landing on the serve CCD is.
"""

from __future__ import annotations

import json
import os
import statistics

import numpy as np

from _style import C, DATA as FIGDATA, FIGS, ROOT, save, style

BENCH = os.path.join(ROOT, "scripts", "cpu_dense_update")
DATA = os.path.join(BENCH, "data")

# 2 × EPYC 9684X
CORES_PER_CCD = 8
CCD_PER_SOCKET = 12
SOCKETS = 2
GPUS = 8
GPUS_PER_SOCKET = 4
SERVE_CCD_PER_GPU = 1
TOTAL_CORES = SOCKETS * CCD_PER_SOCKET * CORES_PER_CCD  # 192
SERVE_CCDS = GPUS * SERVE_CCD_PER_GPU  # 8
LEFTOVER_CCDS = SOCKETS * CCD_PER_SOCKET - SERVE_CCDS  # 16
LEFTOVER_CORES = LEFTOVER_CCDS * CORES_PER_CCD  # 128
WORKERS = LEFTOVER_CORES // CORES_PER_CCD  # 16 × 8-thread processes

# gpu25 EPYC other-CCD / idle (A100-class ranker, one request on one GPU)
G0, H0, U0 = 0.351, 0.368, 1.341
# gpu24 nopolicy: Δ vs threads packed onto the serve L3 (CCD-blind)
STEAL_T = np.array([0.0, 4.0, 8.0, 16.0, 24.0])
STEAL_DG = np.array([0.0, 0.170, 0.179, 0.335, 0.536])
STEAL_DH = np.array([0.0, 0.031, 0.030, 0.038, 0.039])


def _median(rows: list, key: str) -> float:
    return float(statistics.median(r[key] for r in rows))


def load_epyc_idle() -> tuple[float, float, float]:
    path = os.path.join(DATA, "gpu25_epyc7513", "interference_summary.json")
    if not os.path.isfile(path):
        return G0, H0, U0
    table = json.load(open(path))
    other = table.get("rb-other-ccd") or table.get("base") or {}
    return (
        float(other.get("cpu_gather_p50", G0)),
        float(other.get("xfer_p50", H0)),
        float(other.get("gpu_p50", U0)),
    )


def steal(threads_on_serve_ccd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.clip(threads_on_serve_ccd, 0, float(STEAL_T[-1]))
    return np.interp(t, STEAL_T, STEAL_DG), np.interp(t, STEAL_T, STEAL_DH)


def t_same_ccd_aware(cores: np.ndarray) -> np.ndarray:
    """Fill 16 leftover CCDs first; overflow splits across 8 serve CCDs."""
    overflow = np.maximum(cores - LEFTOVER_CORES, 0.0)
    return np.minimum(overflow / SERVE_CCDS, float(CORES_PER_CCD))


def t_same_blind(cores: np.ndarray) -> np.ndarray:
    """GPU-local socket, CPU order: this GPU's serve CCD is cores 0–7."""
    return np.minimum(np.maximum(cores, 0.0), float(CORES_PER_CCD))


def breakdown(g0: float, h0: float, u0: float, t_same: np.ndarray):
    dg, dh = steal(t_same)
    return g0 + dg, h0 + dh, np.full_like(t_same, u0, dtype=float)


def main() -> None:
    style()
    import matplotlib.pyplot as plt

    g0, h0, u0 = load_epyc_idle()
    cores = np.arange(0, TOTAL_CORES + 1, 1)
    g_iso, h_iso, u_iso = breakdown(g0, h0, u0, t_same_ccd_aware(cores))
    g_bad, h_bad, u_bad = breakdown(g0, h0, u0, t_same_blind(cores))

    os.makedirs(FIGDATA, exist_ok=True)
    sim_path = os.path.join(FIGDATA, "pressure_core_sim.json")
    with open(sim_path, "w") as fh:
        json.dump(
            {
                "cpu": "2x EPYC 9684X",
                "gpus": GPUS,
                "cores_per_ccd": CORES_PER_CCD,
                "ccd_per_socket": CCD_PER_SOCKET,
                "total_cores": TOTAL_CORES,
                "serve_ccds": SERVE_CCDS,
                "leftover_cores": LEFTOVER_CORES,
                "workers_8t": WORKERS,
                "idle_ms": {"gather": g0, "xfer": h0, "gpu": u0},
                "cores": cores.tolist(),
                "ccd_aware": {
                    "cpu_gather_p50": g_iso.tolist(),
                    "xfer_p50": h_iso.tolist(),
                    "gpu_p50": u_iso.tolist(),
                },
                "ccd_blind_local": {
                    "cpu_gather_p50": g_bad.tolist(),
                    "xfer_p50": h_bad.tolist(),
                    "gpu_p50": u_bad.tolist(),
                },
            },
            fh,
        )

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.axvspan(0, LEFTOVER_CORES, color=C["green"], alpha=0.08, zorder=0)
    ax.axvspan(LEFTOVER_CORES, TOTAL_CORES, color=C["red"], alpha=0.08, zorder=0)
    ax.stackplot(
        cores,
        g_iso,
        h_iso,
        u_iso,
        colors=[C["gold"], C["blue"], C["gray"]],
        labels=["CPU gather", "H2D", "GPU ranker"],
        alpha=0.95,
        lw=0,
        zorder=2,
    )
    ax.plot(
        cores,
        g_bad + h_bad + u_bad,
        color=C["red"],
        ls="--",
        lw=1.5,
        label="CCD-blind (serve CCD first)",
        zorder=4,
    )
    ax.axvline(CORES_PER_CCD, color=C["mute"], ls=":", lw=0.85, zorder=1)
    ax.axvline(LEFTOVER_CORES, color=C["mute"], ls=":", lw=0.85, zorder=1)
    ax.set_xlim(0, TOTAL_CORES)
    ymax = max(float(np.max(g_iso + h_iso + u_iso)), float(np.max(g_bad + h_bad + u_bad))) * 1.28
    ax.set_ylim(0, ymax)
    ax.text(
        LEFTOVER_CORES / 2,
        ymax * 0.96,
        "leftover CCDs  ·  16 × 8-thread workers",
        ha="center",
        va="top",
        fontsize=8.0,
        color=C["green"],
    )
    ax.text(
        (LEFTOVER_CORES + TOTAL_CORES) / 2,
        ymax * 0.96,
        "serve CCDs",
        ha="center",
        va="top",
        fontsize=8.0,
        color=C["red"],
    )
    ax.set_xlabel("CPU cores occupied by Green-KV rebuild")
    ax.set_ylabel("ms / serve iteration  (one GPU)")
    ax.set_title("8-GPU inference breakdown vs rebuild cores   (2× EPYC 9684X)")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y")
    ax.set_xticks([0, 8, 32, 64, 96, 128, 160, 192])
    fig.text(
        0.01,
        0.01,
        "12 CCD × 8 cores / 9684X, 4 GPUs / socket, 1 serve CCD / GPU. "
        f"Green: leftover CCDs ({LEFTOVER_CORES} cores). Red: overflow onto 8 serve CCDs. "
        "Same-CCD steal from measured shared-L3 sweep; other CCD does not move H2D / GPU.",
        fontsize=7.3,
        color=C["mute"],
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, FIGS, "fig_pressure_sweep")
    print(
        f"leftover={LEFTOVER_CORES} workers={WORKERS} "
        f"iso@128 {g_iso[128]:.2f}+{h_iso[128]:.2f}+{u_iso[128]:.2f} "
        f"blind@8 {g_bad[8]:.2f}+{h_bad[8]:.2f}+{u_bad[8]:.2f}",
        flush=True,
    )
    print("wrote", sim_path, flush=True)


if __name__ == "__main__":
    main()
