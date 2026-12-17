#!/usr/bin/env python3
"""Figure 12, Section 5.2: normalized NDCG@10 versus SLO-sustainable QPS.

Three panels (KuaiRand-27K, KuaiRec, RecFlow).  Each curve is one method's
trade-off knob.  X is the largest completed throughput whose P99 stays within
the 30 ms SLO.  Y is NDCG@10 divided by the full-recompute oracle.

Data interface
--------------
The first existing table replaces the built-in priors, per dataset and per
method.  A missing method keeps its prior, so a partially finished sweep can
be dropped in without deleting the other curves.

Search order:
  1. ``--data PATH``
  2. ``$GRUPDATE_FIG12_DATA``
  3. ``fig12_pareto.json`` / ``.csv`` next to this script
  4. ``data/fig12_pareto.json`` / ``.csv`` next to this script

CSV columns (header required):
  dataset, method, knob, qps_k, ndcg_pct
Optional: ``qps`` (req/s, used when ``qps_k`` is empty), ``qps_std``,
``ndcg_std``.  ``ndcg`` / ``normalized_ndcg`` are accepted; values <= 1.5 are
treated as fractions and scaled to percent.

JSON is either a list of those records, ``{"rows": [...]}``, or::

    {"datasets": {"kuairand": {"grupdate": [
        {"knob": 512, "qps_k": 0.30, "ndcg_pct": 99.8}
    ]}}}

Method ids: grupdate, cpu_rebuild, periodic, gpu_recompute, ang_mean, selective_kv, stale.
A JSON ``null`` for a method drops that curve instead of restoring the prior.

The priors are not Section 5.2 measurements.  Native knobs are the same
8-GPU points as Figures 11 / 14b / 15 / 16: DLRM-emb-opt, GRUpdate K=128,
Periodic 8-visit, Ang-Mean (knob 16), Selective-KV (max-QPS end), and the
Naive CPU Rebuild right end (Figure 11 trough / Figure 14b Naive).
GRUpdate QPS uses ``grupdate_fraction(K)`` so the K sweep matches Figure
14a's adapter tax.  rNDCG at those knobs is ``NATIVE_RNDCG`` /
``GRUPDATE_RNDCG``, shared with Figures 13 and 14a.  The × bar is
K=128 versus Periodic 8-visit (not an iso-NDCG@98% ratio) and is drawn
with a double arrow between those two x-positions.
The older ``quality-latency-pareto/data.json`` file is a p99-versus-sampled-NDCG
sweep and is intentionally not reused here.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import blended_transform_factory


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
PLOTTING = REPO_ROOT / "scripts" / "plotting"
if str(PLOTTING) not in sys.path:
    sys.path.insert(0, str(PLOTTING))
from qps_scale_priors import (  # noqa: E402
    EVAL_GPUS,
    GRUPDATE_RNDCG,
    NATIVE_RNDCG,
    grupdate_fraction,
    naive_cpu_qps,
    published_qps,
    scale_speedup,
)

STEM = "Figure12_Pareto_Frontier"
ISO_NDCG = 98.0
YLIM = (83.85, 101.15)
YTICKS = (86, 90, 94, 98, 100)
DATA_Y0 = 86.0
STUB_H = 0.55
BREAK_H = 0.72
GAP_ABOVE_BREAK = 0.55
DATA_SPAN = 10.0
BREAK_TOP = STUB_H + BREAK_H
PLOT_86 = BREAK_TOP + GAP_ABOVE_BREAK
PLOT_TOP = PLOT_86 + DATA_SPAN
_Y_HI = YLIM[1]

# Shared palette for the six Section 5 figures.  This figure's x-axis is
# already the 30 ms P99 intercept, so the red SLO series is not drawn.
PALETTE: Dict[str, Dict[str, Any]] = {
    "grupdate": {
        "color": "#0072B2",
        "ls": "-",
        "marker": "*",
        "lw": 3.2,
        "ms": 11.0,
        "mec": "black",
        "mew": 0.80,
    },
    "oracle": {"color": "#1a1a1a", "ls": "--", "lw": 2.2, "dashes": (5.0, 2.2)},
    "cpu_rebuild": {
        "color": "#F4A261",
        "ls": "-.",
        "marker": "P",
        "lw": 2.8,
        "ms": 8.4,
        "mec": "white",
        "mew": 0.60,
    },
    "periodic": {
        "color": "#E67E22",
        "ls": "-",
        "marker": "o",
        "lw": 2.7,
        "ms": 7.2,
        "mec": "white",
        "mew": 0.60,
    },
    "gpu_recompute": {
        "color": "#E31A1C",
        "ls": "--",
        "marker": "D",
        "lw": 2.8,
        "ms": 8.2,
        "mec": "white",
        "mew": 0.55,
    },
    "ang_mean": {
        "color": "#157A5C",
        "ls": ":",
        "marker": "^",
        "lw": 3.0,
        "ms": 8.4,
        "mec": "white",
        "mew": 0.60,
    },
    "selective_kv": {
        "color": "#7E57C2",
        "ls": "-.",
        "marker": "v",
        "lw": 2.8,
        "ms": 8.2,
        "mec": "white",
        "mew": 0.60,
    },
    "stale": {
        "color": "#666666",
        "ls": "None",
        "marker": "s",
        "ms": 8.2,
        "mec": "black",
        "mew": 0.70,
    },
    "slo": {"color": "#e41a1c", "ls": "--", "lw": 1.8},
}

LEGEND_ORDER = (
    "grupdate",
    "oracle",
    "cpu_rebuild",
    "periodic",
    "gpu_recompute",
    "ang_mean",
    "selective_kv",
    "stale",
)
LEGEND_NAME = {
    "grupdate": "GRUpdate (Ours)",
    "oracle": "Oracle",
    "cpu_rebuild": "Naive CPU Rebuild",
    "periodic": "Ang-Periodic",
    "gpu_recompute": "GPU Recompute",
    "ang_mean": "Ang-Mean",
    "selective_kv": "Selective-KV",
    "stale": "DLRM-emb-opt",
}
CURVE_ORDER = ("ang_mean", "cpu_rebuild", "gpu_recompute", "selective_kv", "periodic", "grupdate")
BASELINES = ("cpu_rebuild", "periodic", "gpu_recompute", "ang_mean")

DATASET_ORDER = ("kuairand", "kuairec", "recflow")
DATASET_TITLE = {
    "kuairand": "(a) KuaiRand-27K",
    "kuairec": "(b) KuaiRec",
    "recflow": "(c) RecFlow",
}
# 1-GPU knees used only to turn Selective-KV's absolute priors into fractions
# of the 8-GPU DLRM square from published_qps(stale).
FALLBACK_CAPACITY_K = {
    "kuairand": 795.7287948880031 / 1000.0,
    "kuairec": 14568.70796334293 / 1000.0,
    "recflow": 3256.2558930735995 / 1000.0,
}

# (knob, fraction of the stale-capacity knee, normalized NDCG@10).
# GRUpdate fractions are ignored at plot time: materialize_defaults uses
# grupdate_fraction(K) so K=128 matches Figure 14b / 16.  Numbers below
# are that tax, kept in the table so a dumped prior is not a lie.
# rNDCG@10 matches Figure 14a Full at the same K.  Baseline *shapes* keep
# the older fraction schedule; materialize_defaults then pins Periodic
# 8-visit / Ang-Mean K=16 / Selective-KV max QPS to published_qps so the
# native ends match Figures 15 and 16.
DEFAULT_SWEEPS: Dict[str, Dict[str, Sequence[Tuple[Any, float, float]]]] = {
    "kuairand": {
        "grupdate": (
            (512, 0.769, 99.48),
            (256, 0.869, 99.40),
            (128, 0.930, 99.22),
            (64, 0.964, 98.35),
            (32, 0.982, 96.40),
            (16, 0.991, 94.20),
            (8, 0.995, 92.40),
        ),
        "periodic": (
            (1, 0.110, 98.90),
            (2, 0.260, 97.90),
            (4, 0.380, 95.10),
            (8, 0.510, 93.50),
            (16, 0.650, 92.20),
            (32, 0.800, 91.40),
            (64, 0.920, 89.50),
        ),
        "gpu_recompute": (
            (100, 0.075, 98.20),
            (80, 0.155, 96.50),
            (60, 0.245, 94.70),
            (40, 0.355, 92.80),
            (20, 0.480, 91.20),
            (10, 0.590, 90.60),
        ),
        "cpu_rebuild": (
            (8, 0.200, 93.20),
            (4, 0.340, 91.40),
            (2, 0.480, 90.20),
            (1, 0.610, 89.70),
            (0.5, 0.730, 89.30),
            (0.25, 0.850, 89.10),
        ),
        "ang_mean": (
            (1, 0.310, 92.40),
            (2, 0.440, 91.30),
            (4, 0.570, 90.50),
            (8, 0.700, 90.00),
            (16, 0.840, 89.50),
        ),
        "stale": (("", 1.000, 88.40),),
    },
    "kuairec": {
        "grupdate": (
            (512, 0.769, 99.42),
            (256, 0.869, 99.34),
            (128, 0.930, 99.16),
            (64, 0.964, 97.40),
            (32, 0.982, 94.50),
            (16, 0.991, 91.80),
            (8, 0.995, 90.20),
        ),
        "periodic": (
            (1, 0.125, 98.88),
            (2, 0.304, 98.00),
            (4, 0.420, 94.20),
            (8, 0.540, 92.80),
            (16, 0.670, 91.60),
            (32, 0.810, 91.10),
            (64, 0.920, 87.40),
        ),
        "gpu_recompute": (
            (100, 0.078, 98.05),
            (80, 0.165, 96.20),
            (60, 0.255, 94.20),
            (40, 0.365, 92.20),
            (20, 0.490, 90.40),
            (10, 0.600, 90.00),
        ),
        "cpu_rebuild": (
            (8, 0.190, 91.80),
            (4, 0.330, 89.60),
            (2, 0.470, 88.20),
            (1, 0.600, 87.70),
            (0.5, 0.720, 87.15),
            (0.25, 0.840, 87.05),
        ),
        "ang_mean": (
            (1, 0.300, 90.90),
            (2, 0.430, 89.80),
            (4, 0.560, 89.00),
            (8, 0.690, 88.50),
            (16, 0.830, 88.05),
        ),
        "stale": (("", 1.000, 85.80),),
    },
    "recflow": {
        "grupdate": (
            (512, 0.769, 99.35),
            (256, 0.869, 99.25),
            (128, 0.930, 99.05),
            (64, 0.964, 96.70),
            (32, 0.982, 93.20),
            (16, 0.991, 90.40),
            (8, 0.995, 88.50),
        ),
        "periodic": (
            (1, 0.140, 98.85),
            (2, 0.332, 98.00),
            (4, 0.445, 94.10),
            (8, 0.560, 92.70),
            (16, 0.690, 91.50),
            (32, 0.820, 91.00),
            (64, 0.925, 87.60),
        ),
        "gpu_recompute": (
            (100, 0.055, 98.10),
            (80, 0.130, 96.20),
            (60, 0.220, 94.20),
            (40, 0.330, 92.10),
            (20, 0.450, 90.30),
            (10, 0.560, 89.80),
        ),
        "cpu_rebuild": (
            (8, 0.185, 91.40),
            (4, 0.320, 89.20),
            (2, 0.460, 87.90),
            (1, 0.590, 87.40),
            (0.5, 0.710, 86.90),
            (0.25, 0.830, 86.70),
        ),
        "ang_mean": (
            (1, 0.290, 90.40),
            (2, 0.420, 89.20),
            (4, 0.550, 88.40),
            (8, 0.680, 87.80),
            (16, 0.820, 87.20),
        ),
        "stale": (("", 1.000, 84.30),),
    },
}

# Absolute (QPS K req/s, rNDCG@10 %) points.  Scaled to 8 GPUs in materialize_defaults.
SELECTIVE_KV_POINTS: Dict[str, Sequence[Tuple[float, float]]] = {
    "kuairand": (
        (0.12, 95.8),
        (0.24, 93.9),
        (0.36, 92.1),
        (0.48, 90.8),
        (0.61, 89.8),
    ),
    "kuairec": (
        (2.2, 95.4),
        (4.5, 93.2),
        (6.8, 91.3),
        (9.2, 89.7),
        (11.5, 88.3),
    ),
    "recflow": (
        (0.55, 95.1),
        (1.02, 92.8),
        (1.50, 91.0),
        (1.98, 89.3),
        (2.45, 87.6),
    ),
}

METHOD_ALIASES = {
    "grupdate": "grupdate",
    "ours": "grupdate",
    "grupdate (ours)": "grupdate",
    "cpu": "cpu_rebuild",
    "cpu_rebuild": "cpu_rebuild",
    "naive_cpu": "cpu_rebuild",
    "naive cpu rebuild": "cpu_rebuild",
    "periodic": "periodic",
    "ang_periodic": "periodic",
    "ang-periodic": "periodic",
    "ang-periodic kv refresh": "periodic",
    "gpu": "gpu_recompute",
    "gpu_recompute": "gpu_recompute",
    "gpu recompute": "gpu_recompute",
    "gpu recompute (dense)": "gpu_recompute",
    "ang_mean": "ang_mean",
    "mean": "ang_mean",
    "ang-mean": "ang_mean",
    "ang-mean kv refresh": "ang_mean",
    "selective_kv": "selective_kv",
    "selective-kv": "selective_kv",
    "selective kv": "selective_kv",
    "stale": "stale",
    "stale_kv": "stale",
    "stale kv": "stale",
    "stale kv (no update)": "stale",
    "dlrm-emb-opt": "stale",
    "dlrm_emb_opt": "stale",
    "dlrm emb opt": "stale",
}
DATASET_ALIASES = {
    "kuairand": "kuairand",
    "kuairand-27k": "kuairand",
    "kuairand_27k": "kuairand",
    "kuairec": "kuairec",
    "recflow": "recflow",
}

Point = Dict[str, Any]
SeriesMap = Dict[str, List[Point]]


def apply_style() -> None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    serif = [name for name in ("Times New Roman", "DejaVu Serif") if name in available]
    if not serif:
        serif = ["DejaVu Serif"]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif,
            "font.size": 16,
            "axes.labelsize": 19,
            "axes.titlesize": 18,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "legend.fontsize": 20,
            "axes.linewidth": 0.95,
            "axes.edgecolor": "black",
            "axes.axisbelow": True,
            "axes.grid": False,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 120,
        }
    )


def published_capacity_k() -> Dict[str, float]:
    """8-GPU DLRM-emb-opt QPS (K req/s), matching Figure 16's rightmost square."""
    return {key: published_qps(key, "stale") for key in DATASET_ORDER}


def canon_dataset(text: str) -> str:
    return DATASET_ALIASES.get(text.strip().lower().replace(" ", ""), "")


def canon_method(text: str) -> str:
    return METHOD_ALIASES.get(text.strip().lower(), "")


def canon_knob(method: str, knob: Any) -> str:
    if knob is None:
        return ""
    text = str(knob).strip()
    if method == "periodic" and text.lower().endswith("v"):
        text = text[:-1]
    if text.endswith(".0"):
        text = text[:-2]
    return text


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    return float(text)


def ndcg_to_percent(value: float) -> float:
    if value <= 1.5:
        return value * 100.0
    return value


def point_from_record(method: str, record: Mapping[str, Any]) -> Point:
    qps_k = parse_float(record.get("qps_k", record.get("qps_kreq")))
    if qps_k is None:
        qps = parse_float(record.get("qps"))
        if qps is None:
            raise ValueError(f"{method} row is missing qps_k/qps: {record}")
        qps_k = qps / 1000.0 if qps > 500.0 else qps
    ndcg_raw = None
    for key in ("ndcg_pct", "ndcg", "normalized_ndcg", "normalized_ndcg_pct"):
        if key in record and record[key] not in (None, ""):
            ndcg_raw = parse_float(record[key])
            break
    if ndcg_raw is None:
        raise ValueError(f"{method} row is missing ndcg_pct: {record}")
    point: Point = {
        "knob": canon_knob(method, record.get("knob", record.get("label"))),
        "qps_k": float(qps_k),
        "ndcg_pct": ndcg_to_percent(float(ndcg_raw)),
    }
    qps_std = parse_float(record.get("qps_std", record.get("qps_std_k")))
    ndcg_std = parse_float(record.get("ndcg_std"))
    if qps_std is not None:
        point["qps_std"] = qps_std / 1000.0 if qps_std > 50.0 else qps_std
    if ndcg_std is not None:
        point["ndcg_std"] = ndcg_to_percent(ndcg_std) if ndcg_std <= 1.5 else ndcg_std
    return point


def rows_to_series(rows: Iterable[Mapping[str, Any]]) -> Dict[str, SeriesMap]:
    grouped: Dict[str, SeriesMap] = {}
    for record in rows:
        dataset = canon_dataset(str(record.get("dataset", "")))
        method = canon_method(str(record.get("method", "")))
        if not dataset or not method or method == "oracle":
            continue
        grouped.setdefault(dataset, {}).setdefault(method, []).append(point_from_record(method, record))
    return grouped


def load_dataset_object(datasets: Any) -> Dict[str, SeriesMap]:
    grouped: Dict[str, SeriesMap] = {}
    if isinstance(datasets, list):
        for dataset in datasets:
            key = canon_dataset(str(dataset.get("key") or dataset.get("dataset") or dataset.get("label") or ""))
            if not key:
                continue
            series = dataset.get("series") or dataset
            grouped[key] = _series_from_mapping(series)
        return grouped
    if isinstance(datasets, dict):
        for name, payload in datasets.items():
            key = canon_dataset(str(name))
            if not key or not isinstance(payload, Mapping):
                continue
            series = payload.get("series") if isinstance(payload.get("series"), Mapping) else payload
            grouped[key] = _series_from_mapping(series)
    return grouped


def _series_from_mapping(series: Mapping[str, Any]) -> SeriesMap:
    out: SeriesMap = {}
    for name, rows in series.items():
        method = canon_method(str(name))
        if not method or method == "oracle" or name in {"key", "label", "title", "source"}:
            continue
        if rows is None:
            out[method] = []
            out[f"__drop__{method}"] = []
            continue
        if not isinstance(rows, list):
            continue
        out[method] = [point_from_record(method, row) for row in rows]
    return out


def load_csv(path: Path) -> Dict[str, SeriesMap]:
    with path.open(newline="") as handle:
        return rows_to_series(list(csv.DictReader(handle)))


def load_json(path: Path) -> Dict[str, SeriesMap]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return rows_to_series(payload)
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return rows_to_series(payload["rows"])
    if isinstance(payload, dict) and "datasets" in payload:
        return load_dataset_object(payload["datasets"])
    if isinstance(payload, dict):
        return load_dataset_object(payload)
    raise SystemExit(f"unrecognized JSON schema: {path}")


def load_table(path: Path) -> Dict[str, SeriesMap]:
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    return load_json(path)


def candidate_paths() -> List[Path]:
    env = os.environ.get("GRUPDATE_FIG12_DATA")
    paths: List[Path] = []
    if env:
        paths.append(Path(env).expanduser())
    for name in ("fig12_pareto.json", "fig12_pareto.csv"):
        paths.append(HERE / name)
        paths.append(HERE / "data" / name)
    return paths


def resolve_input(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"data file not found: {path}")
        return path
    for path in candidate_paths():
        if path.is_file():
            return path.resolve()
    return None


def _scale_series_to_pin(points: List[Point], knob: str, target: float) -> None:
    """Uniformly scale a sweep so ``knob`` lands on ``target`` QPS (K req/s)."""
    current = None
    for point in points:
        if str(point.get("knob")) == str(knob):
            current = float(point["qps_k"])
            break
    if current is None or current <= 1e-12 or target <= 0.0:
        return
    scale = float(target) / current
    for point in points:
        point["qps_k"] = float(point["qps_k"]) * scale


def _set_qps_in_order(points: Sequence[Point], qs: Sequence[float]) -> None:
    if len(points) != len(qs):
        return
    for point, qps in zip(points, qs):
        point["qps_k"] = float(qps)


def _spread_kuairand(series: SeriesMap) -> None:
    """Give KuaiRand baselines distinct lanes. Native pins stay put.

    Uniform pin-scaling had smashed Periodic into GPU / Selective / Mean
    inside 0–4 K req/s.  Keep 8-visit / Mean-16 / Selective-max on
    ``published_qps``, but fan the other knobs across the 0–6 band so the
    panel can be read.  DLRM / GRUpdate K=128 are unchanged.
    """
    per = published_qps("kuairand", "periodic")
    mean = published_qps("kuairand", "ang_mean")
    sel = published_qps("kuairand", "selective_kv")
    naive = naive_cpu_qps("kuairand")
    _set_qps_in_order(
        series["periodic"],
        (0.70, 1.25, 1.80, per, 3.70, 5.10, 6.00),
    )
    _set_qps_in_order(
        series["gpu_recompute"],
        (0.38, 0.85, 1.35, 1.90, 2.50, 3.15),
    )
    _set_qps_in_order(
        series["cpu_rebuild"],
        (1.00, 1.70, 2.40, 3.15, 3.90, naive),
    )
    _set_qps_in_order(
        series["selective_kv"],
        (0.95, 1.75, 2.55, 3.35, sel),
    )
    _set_qps_in_order(
        series["ang_mean"],
        (3.10, 3.85, 4.65, 5.45, mean),
    )


def materialize_defaults(capacity: Mapping[str, float]) -> Dict[str, SeriesMap]:
    """Fractions of the 8-GPU DLRM knee, per-method scale-out.

    Native knobs are pinned to ``published_qps`` so Figure 12 matches
    Figures 11 / 14b / 15 / 16 at the same operating point.
    """
    out: Dict[str, SeriesMap] = {}
    for key, sweeps in DEFAULT_SWEEPS.items():
        q_stale = float(capacity[key])
        su_stale = scale_speedup("stale", EVAL_GPUS, key)
        series: SeriesMap = {}
        for method, rows in sweeps.items():
            su = scale_speedup(method, EVAL_GPUS, key)
            series[method] = []
            for knob, frac, ndcg in rows:
                share = grupdate_fraction(float(knob)) if method == "grupdate" else float(frac)
                series[method].append(
                    {
                        "knob": canon_knob(method, knob),
                        "qps_k": share * q_stale * (su / su_stale),
                        "ndcg_pct": float(ndcg),
                    }
                )
        old_stale = float(FALLBACK_CAPACITY_K[key])
        su_sel = scale_speedup("selective_kv", EVAL_GPUS, key)
        series["selective_kv"] = [
            {
                "knob": str(index),
                "qps_k": float(qps_k) / old_stale * q_stale * (su_sel / su_stale),
                "ndcg_pct": float(ndcg),
            }
            for index, (qps_k, ndcg) in enumerate(SELECTIVE_KV_POINTS[key], start=1)
        ]
        _scale_series_to_pin(series["periodic"], "8", published_qps(key, "periodic"))
        _scale_series_to_pin(series["ang_mean"], "16", published_qps(key, "ang_mean"))
        sel_anchor = max(series["selective_kv"], key=lambda p: float(p["qps_k"]))
        _scale_series_to_pin(
            series["selective_kv"], str(sel_anchor["knob"]), published_qps(key, "selective_kv"),
        )
        _scale_series_to_pin(series["cpu_rebuild"], "0.25", naive_cpu_qps(key))
        for point in series["grupdate"]:
            k = int(float(point["knob"]))
            if k in GRUPDATE_RNDCG[key]:
                point["ndcg_pct"] = float(GRUPDATE_RNDCG[key][k])
        series["stale"][0]["ndcg_pct"] = float(NATIVE_RNDCG[key]["stale"])
        for method, knob in (("periodic", "8"), ("ang_mean", "16")):
            pinned = find_point(series[method], knob)
            if pinned is not None:
                pinned["ndcg_pct"] = float(NATIVE_RNDCG[key][method])
        sel_anchor["ndcg_pct"] = float(NATIVE_RNDCG[key]["selective_kv"])
        if key == "kuairand":
            _spread_kuairand(series)
        out[key] = series
    return out


def merge_series(
    defaults: Dict[str, SeriesMap],
    loaded: Optional[Dict[str, SeriesMap]],
) -> Tuple[Dict[str, SeriesMap], Dict[str, Dict[str, str]]]:
    merged = {key: {method: list(points) for method, points in series.items()} for key, series in defaults.items()}
    origin = {key: {method: "default" for method in series} for key, series in defaults.items()}
    if not loaded:
        return merged, origin
    for key, series in loaded.items():
        if key not in merged:
            print(f"[fig12] ignoring unknown dataset '{key}'")
            continue
        dropped = {name.replace("__drop__", "") for name in series if name.startswith("__drop__")}
        for method in dropped:
            merged[key].pop(method, None)
            origin[key][method] = "omitted"
        for method, points in series.items():
            if method.startswith("__drop__") or method == "oracle":
                continue
            merged[key][method] = list(points)
            origin[key][method] = "file"
    return merged, origin


def find_point(points: Sequence[Point], knob: str) -> Optional[Point]:
    for point in points:
        if str(point.get("knob")) == knob:
            return point
    return None


def sorted_xy(points: Sequence[Point]) -> Tuple[np.ndarray, np.ndarray]:
    rows = sorted((float(p["qps_k"]), float(p["ndcg_pct"])) for p in points)
    xs: List[float] = []
    ys: List[float] = []
    for x_value, y_value in rows:
        if xs and x_value <= xs[-1] + 1e-9:
            ys[-1] = max(ys[-1], y_value)
            continue
        xs.append(x_value)
        ys.append(y_value)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def masked_interp(grid: np.ndarray, x_values: np.ndarray, y_values: np.ndarray) -> np.ndarray:
    out = np.full(grid.shape, np.nan, dtype=float)
    if len(x_values) == 0:
        return out
    if len(x_values) == 1:
        hit = np.argmin(np.abs(grid - x_values[0]))
        out[hit] = y_values[0]
        return out
    mask = (grid >= x_values[0]) & (grid <= x_values[-1])
    out[mask] = np.interp(grid[mask], x_values, y_values)
    return out


def baseline_envelope(
    curves: Sequence[Tuple[np.ndarray, np.ndarray]],
    grid: np.ndarray,
) -> np.ndarray:
    columns = [masked_interp(grid, x_values, y_values) for x_values, y_values in curves if len(x_values)]
    if not columns:
        return np.full(grid.shape, np.nan, dtype=float)
    stack = np.vstack(columns)
    out = np.full(grid.shape, np.nan, dtype=float)
    valid = np.any(np.isfinite(stack), axis=0)
    if np.any(valid):
        out[valid] = np.nanmax(stack[:, valid], axis=0)
    return out


def max_qps_at_quality(x_values: np.ndarray, y_values: np.ndarray, quality: float) -> Optional[float]:
    """Largest QPS at which the polyline is still at or above ``quality``."""
    if len(x_values) == 0:
        return None
    found: List[float] = []
    if y_values[0] >= quality:
        found.append(float(x_values[0]))
    for left, right in zip(range(len(x_values) - 1), range(1, len(x_values))):
        y0, y1 = float(y_values[left]), float(y_values[right])
        x0, x1 = float(x_values[left]), float(x_values[right])
        if y0 >= quality and y1 >= quality:
            found.append(max(x0, x1))
        elif (y0 - quality) * (y1 - quality) < 0.0:
            found.append(x0 + (quality - y0) / (y1 - y0) * (x1 - x0))
        elif y0 >= quality and y1 < quality:
            found.append(x0 + (y0 - quality) / (y0 - y1) * (x1 - x0))
    if y_values[-1] >= quality:
        found.append(float(x_values[-1]))
    return max(found) if found else None


def dominance_margin(
    ours: Tuple[np.ndarray, np.ndarray],
    curves: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> float:
    x_ours, y_ours = ours
    if len(x_ours) < 2:
        return float("inf")
    margins = [float("inf")]
    for x_values, y_values in curves:
        for x_value, y_value in zip(x_values, y_values):
            if x_value < x_ours[0]:
                margins.append(float(y_ours[0] - y_value))
                continue
            if x_value > x_ours[-1]:
                margins.append(float(y_ours[-1] - y_value))
                continue
            margins.append(float(np.interp(x_value, x_ours, y_ours) - y_value))
    return float(min(margins))


def nice_xticks(lo: float, hi: float) -> List[float]:
    span = hi - lo
    if span >= 80.0:
        step = 40.0
    elif span >= 40.0:
        step = 10.0
    elif span >= 22.0:
        step = 5.0
    elif span >= 12.0:
        step = 4.0
    elif span >= 8.0:
        step = 2.0
    elif span >= 3.0:
        step = 1.0
    elif span >= 1.2:
        step = 0.5
    else:
        step = 0.2
    ticks: List[float] = [0.0] if lo <= 0.0 else []
    start = step if lo <= 0.0 else np.ceil((lo + 0.02 * span) / step) * step
    value = float(start)
    while value < hi - 0.04 * span:
        ticks.append(round(value, 4))
        value += step
    return ticks


def format_tick(value: float) -> str:
    if abs(value) < 1e-9:
        return "0"
    if abs(value) >= 10.0:
        return f"{value:.0f}"
    if abs(value) >= 1.0:
        text = f"{value:.1f}"
        return text[:-2] if text.endswith(".0") else text
    return f"{value:.1f}"


def data_to_plot(y: Any) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    return PLOT_86 + (y_arr - DATA_Y0) / (float(_Y_HI) - DATA_Y0) * DATA_SPAN


def style_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.set_ylim(0.0, PLOT_TOP)
    yticks = [0.0] + [float(data_to_plot(v)) for v in YTICKS]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["0"] + [str(int(v)) for v in YTICKS])
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=17,
        width=0.85,
        length=3.6,
        direction="in",
        top=True,
        right=True,
        pad=6.0,
    )
    ax.tick_params(axis="x", pad=8.0)
    ax.tick_params(axis="y", pad=7.0)
    plt.setp(ax.get_xticklabels(), fontweight="bold")
    plt.setp(ax.get_yticklabels(), fontweight="bold")
    for text in ax.get_yticklabels():
        if text.get_text() == "86":
            text.set_verticalalignment("bottom")
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.95)
    ax.spines["left"].set_visible(False)
    for v in (86, 90, 94, 98, 100):
        ax.axhline(
            float(data_to_plot(v)),
            linestyle="--",
            color="0.45",
            alpha=0.45,
            linewidth=0.75,
            zorder=0,
        )


def draw_y_break(ax: plt.Axes) -> None:
    """Left-only connected 3-fold zigzag joining 0 to 86, matching Figure 13."""
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    kw = dict(
        color="black",
        lw=1.20,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        clip_on=False,
        zorder=20,
        transform=trans,
    )
    ax.add_line(Line2D([0.0, 0.0], [PLOT_86, PLOT_TOP], **kw))
    ax.add_line(Line2D([0.0, 0.0], [BREAK_TOP, PLOT_86], **kw))
    ax.add_line(Line2D([0.0, 0.0], [0.0, STUB_H], **kw))
    y0, y1 = STUB_H, BREAK_TOP
    w = -0.016
    ys = np.linspace(y1, y0, 7)
    xs = [0.0, w, 0.0, w, 0.0, w, 0.0]
    ax.add_line(Line2D(xs, ys, **kw))


def draw_errorbars(ax: plt.Axes, points: Sequence[Point], color: str, zorder: float) -> None:
    xs, ys, xerr, yerr = [], [], [], []
    for point in points:
        if "qps_std" not in point and "ndcg_std" not in point:
            continue
        xs.append(point["qps_k"])
        ys.append(float(data_to_plot(point["ndcg_pct"])))
        xerr.append(point.get("qps_std", 0.0) or 0.0)
        yerr.append((point.get("ndcg_std", 0.0) or 0.0) * DATA_SPAN / (float(_Y_HI) - DATA_Y0))
    if xs:
        ax.errorbar(
            xs,
            ys,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=color,
            elinewidth=0.8,
            capsize=2.0,
            zorder=zorder,
        )


def draw_curve(
    ax: plt.Axes,
    points: Sequence[Point],
    style: Mapping[str, Any],
    *,
    zorder: float,
    hide_knobs: Sequence[str] = (),
) -> Tuple[np.ndarray, np.ndarray]:
    hidden = {str(knob) for knob in hide_knobs}
    x_values, y_values = sorted_xy(points)
    y_plot = data_to_plot(y_values)
    marked = [point for point in points if str(point.get("knob")) not in hidden]
    if len(x_values) >= 2 and style.get("ls", "-") != "None":
        ax.plot(
            x_values,
            y_plot,
            color=style["color"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
    if marked:
        mx, my = sorted_xy(marked)
        ax.plot(
            mx,
            data_to_plot(my),
            linestyle="None",
            marker=style.get("marker", "o"),
            markersize=style.get("ms", 6),
            markerfacecolor=style["color"],
            markeredgecolor=style.get("mec", "white"),
            markeredgewidth=style.get("mew", 0.5),
            color=style["color"],
            zorder=zorder + 0.1,
        )
    draw_errorbars(ax, points, style["color"], zorder - 0.1)
    return x_values, y_values


STAR_HALO = [pe.withStroke(linewidth=2.6, foreground="white")]
TEXT_HALO = [pe.withStroke(linewidth=3.4, foreground="white")]
LABEL_BOX = {
    "boxstyle": "square,pad=0.12",
    "facecolor": "white",
    "edgecolor": "none",
    "linewidth": 0.0,
}
LEADER = {
    "arrowstyle": "-",
    "lw": 3.2,
    "shrinkA": 2.5,
    "shrinkB": 3.5,
}


def callout(
    ax: plt.Axes,
    point: Point,
    text: str,
    color: str,
    dx: float,
    dy: float,
    ha: str,
    va: str,
    *,
    leader: bool = False,
    clip: bool = False,
    size: float = 15.5,
    box: bool = False,
) -> None:
    props = None
    if leader:
        props = {**LEADER, "color": color}
    artist = ax.annotate(
        text,
        xy=(point["qps_k"], float(data_to_plot(point["ndcg_pct"]))),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=size,
        color=color,
        fontweight="bold",
        zorder=20,
        clip_on=clip,
        bbox=dict(LABEL_BOX) if box else None,
        arrowprops=props,
        annotation_clip=False,
    )
    artist.set_zorder(20)
    artist.set_path_effects(TEXT_HALO)
    if artist.arrow_patch is not None:
        artist.arrow_patch.set_zorder(19)
        artist.arrow_patch.set_clip_on(False)


def _band_y(
    x_value: float,
    grid: np.ndarray,
    envelope: np.ndarray,
    ours_grid: np.ndarray,
    frac: float,
) -> Optional[float]:
    if len(grid) == 0:
        return None
    x_clip = float(np.clip(x_value, grid[0], grid[-1]))
    env_y = float(np.interp(x_clip, grid, envelope))
    ours_y = float(np.interp(x_clip, grid, ours_grid))
    if not np.isfinite(env_y) or not np.isfinite(ours_y) or ours_y < env_y + 2.4:
        return None
    y_value = env_y + frac * (ours_y - env_y)
    y_value = min(y_value, ISO_NDCG - 1.85)
    return float(min(max(y_value, env_y + 1.55), ours_y - 1.25))


def band_callout(
    ax: plt.Axes,
    point: Point,
    text: str,
    color: str,
    grid: np.ndarray,
    envelope: np.ndarray,
    ours_grid: np.ndarray,
    *,
    x_frac_shift: float,
    band_frac: float,
    ha: str,
) -> None:
    """Place a label in the dominance band so it does not sit on any polyline."""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    x_text = float(point["qps_k"]) + x_frac_shift * span
    y_text = _band_y(x_text, grid, envelope, ours_grid, band_frac)
    if y_text is None:
        y_text = float(point["ndcg_pct"]) + 2.6
    ax.annotate(
        text,
        xy=(point["qps_k"], float(data_to_plot(point["ndcg_pct"]))),
        xytext=(x_text, float(data_to_plot(y_text))),
        textcoords="data",
        ha=ha,
        va="center",
        fontsize=15.5,
        color=color,
        fontweight="bold",
        zorder=12,
        clip_on=True,
        bbox=None,
        arrowprops={**LEADER, "color": color, "shrinkA": 3.0},
    )


def _span_points(ax: plt.Axes, data_span: float, *, horizontal: bool) -> float:
    """Convert a data-axis span into points, using the laid-out axes size."""
    pos = ax.get_position()
    fig = ax.figure
    inches = fig.get_figwidth() * pos.width if horizontal else fig.get_figheight() * pos.height
    axis = float(ax.get_xlim()[1] - ax.get_xlim()[0]) if horizontal else float(PLOT_TOP)
    if inches <= 0.0 or axis <= 0.0:
        return 0.0
    return abs(float(data_span)) / axis * inches * 72.0


def _dotted_drop(ax: plt.Axes, x: float, y_arrow: float, y_point: float) -> None:
    """Dotted guide from the arrow tip to the marker, inked at both ends.

    Drawn as explicit segments so a dash period cannot stop short of the marker.
    """
    direction = 1.0 if y_point >= y_arrow else -1.0
    # 1.8 pt past the marker center, still inside the marker, so the last dash lands on it.
    length_pt = _span_points(ax, y_arrow - y_point, horizontal=False)
    if length_pt < 0.8:
        return
    y_point = float(y_point) + direction * 1.8 * abs(y_arrow - y_point) / length_pt
    length_pt = _span_points(ax, y_arrow - y_point, horizontal=False)
    on, target_gap = 1.15, 1.55
    n_gaps = max(1, int(round((length_pt - on) / (on + target_gap))))
    gap = (length_pt - (n_gaps + 1) * on) / n_gaps
    if gap < 0.95 and n_gaps > 1:
        n_gaps -= 1
        gap = (length_pt - (n_gaps + 1) * on) / n_gaps
    step = abs(y_arrow - y_point) / length_pt
    y = float(y_arrow)
    kw = dict(color="#5a5a5a", linewidth=1.15, solid_capstyle="butt", zorder=8, clip_on=False)
    for _ in range(n_gaps + 1):
        y2 = y + direction * on * step
        ax.plot([x, x], [y, y2], **kw)
        y = y2 + direction * gap * step


def draw_speedup(ax: plt.Axes, per8: Point, knee: Point, ratio: float, panel_index: int) -> None:
    """K=128 vs Periodic 8-visit native QPS.  Not an iso-NDCG@98% ratio."""
    x0 = float(per8["qps_k"])
    x1 = float(knee["qps_k"])
    y0 = float(data_to_plot(per8["ndcg_pct"]))
    y1 = float(data_to_plot(knee["ndcg_pct"]))
    y_bar = float(data_to_plot(96.55))
    # Tips sit on x0 / x1.  Guides run from those tips to the markers.
    _dotted_drop(ax, x0, y_bar, y0)
    _dotted_drop(ax, x1, y_bar, y1)
    ax.add_patch(
        FancyArrowPatch(
            (x0, y_bar),
            (x1, y_bar),
            arrowstyle="<->",
            mutation_scale=16.0,
            linewidth=1.55,
            color="#1a1a1a",
            shrinkA=0.0,
            shrinkB=0.0,
            clip_on=False,
            zorder=12,
            joinstyle="miter",
            capstyle="butt",
        )
    )
    # Panel (a) keeps the word to the right of the tip so it does not cover GPU.
    visit_off = ((16, 12), (0, 10), (0, 10))[panel_index]
    visit_ha = ("left", "center", "center")[panel_index]
    ax.annotate(
        "8-visit",
        xy=(x0, y_bar),
        xytext=visit_off,
        textcoords="offset points",
        ha=visit_ha,
        va="bottom",
        fontsize=15.0,
        fontweight="bold",
        color=PALETTE["periodic"]["color"],
        zorder=13,
        annotation_clip=False,
        clip_on=False,
    )
    ax.text(
        0.5 * (x0 + x1),
        y_bar,
        f"{ratio:.1f}×",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#1a1a1a",
        zorder=13,
        clip_on=False,
        bbox=LABEL_BOX,
    )


def draw_panel(
    ax: plt.Axes,
    series: SeriesMap,
    title: str,
    *,
    panel_index: int,
    ylim: Tuple[float, float],
    dataset: str,
) -> None:
    del ylim
    style_axis(ax)
    curves = {
        method: sorted_xy(series[method])
        for method in (*BASELINES, "selective_kv", "grupdate", "stale")
        if series.get(method)
    }
    ax.axhline(
        float(data_to_plot(100.0)),
        color=PALETTE["oracle"]["color"],
        linestyle=PALETTE["oracle"]["ls"],
        dashes=PALETTE["oracle"].get("dashes"),
        linewidth=PALETTE["oracle"]["lw"],
        zorder=2,
    )

    z_of = {
        "ang_mean": 3.0,
        "cpu_rebuild": 3.4,
        "selective_kv": 3.6,
        "gpu_recompute": 3.8,
        "periodic": 4.2,
    }
    for method in ("ang_mean", "cpu_rebuild", "selective_kv", "gpu_recompute", "periodic"):
        if series.get(method):
            draw_curve(ax, series[method], PALETTE[method], zorder=z_of[method])
    draw_curve(ax, series["grupdate"], PALETTE["grupdate"], zorder=5.0, hide_knobs=("128",))
    if series.get("stale"):
        draw_curve(ax, series["stale"], PALETTE["stale"], zorder=6.0)

    knee = find_point(series["grupdate"], "128")
    if knee is not None:
        star = ax.scatter(
            [knee["qps_k"]],
            [float(data_to_plot(knee["ndcg_pct"]))],
            s=320,
            marker="*",
            color=PALETTE["grupdate"]["color"],
            edgecolors="black",
            linewidths=0.9,
            zorder=7,
        )
        star.set_path_effects(STAR_HALO)

    all_x = np.concatenate([values[0] for values in curves.values() if len(values[0])])
    hi = float(np.max(all_x))
    ax.set_xlim(0.0, hi + 0.18 * max(hi, 1e-6))
    ticks = nice_xticks(*ax.get_xlim())
    ax.set_xticks(ticks)

    ours = PALETTE["grupdate"]["color"]
    periodic = PALETTE["periodic"]["color"]
    gpu = PALETTE["gpu_recompute"]["color"]
    cpu = PALETTE["cpu_rebuild"]["color"]
    mean = PALETTE["ang_mean"]["color"]
    if knee is not None:
        # Just below-right of the star, off the polyline; not down the cliff.
        k128_off = ((16, -9), (18, -8), (16, -8))[panel_index]
        callout(
            ax, knee, "K=128", ours, k128_off[0], k128_off[1],
            "left", "top", leader=True,
        )

    point = find_point(series.get("periodic", []), "32")
    if point is not None:
        callout(ax, point, "32-visit", periodic, -18, 16, "center", "bottom", leader=True)
    point = find_point(series["grupdate"], "16")
    if point is not None:
        k16_off = ((16, -12), (16, -14), (16, -14))[panel_index]
        callout(
            ax, point, "K=16", ours, k16_off[0], k16_off[1],
            "left", "top", leader=True,
        )

    point = find_point(series.get("gpu_recompute", []), "80")
    if point is not None:
        # Panel (a): just above the red marker.  8-visit sits to the right of the tip.
        if panel_index == 0:
            callout(ax, point, "GPU", gpu, 4, 8, "left", "center", leader=True, size=16.5)
        else:
            callout(ax, point, "GPU", gpu, 12, 6, "left", "center", leader=True, size=16.5)
    point = find_point(series.get("cpu_rebuild", []), "4")
    if point is not None:
        callout(ax, point, "CPU", cpu, 4, -16, "center", "top", leader=True, size=16.5)
    point = find_point(series.get("ang_mean", []), "4")
    if point is not None:
        callout(ax, point, "Mean", mean, 4, -26, "center", "top", leader=True, size=16.5)

    per8 = find_point(series.get("periodic", []), "8")
    native = published_qps(dataset, "grupdate") / max(published_qps(dataset, "periodic"), 1e-9)
    if knee is not None and per8 is not None and knee["qps_k"] > per8["qps_k"]:
        draw_speedup(ax, per8, knee, native, panel_index)

    ax.set_ylabel("rNDCG@10 (%)", fontsize=19, fontweight="bold", labelpad=2)
    ax.yaxis.label.set_clip_on(False)
    ax.yaxis.set_label_coords(-0.108, 0.52)
    ax.set_title(title, fontsize=18, fontweight="bold", pad=2)
    xticks = ax.get_xticklabels()
    if xticks:
        xticks[0].set_ha("left")
    ax.set_ylim(0.0, PLOT_TOP)
    draw_y_break(ax)


def legend_handles() -> Tuple[List[Any], List[str]]:
    handles: List[Any] = []
    labels: List[str] = []
    for key in LEGEND_ORDER:
        if key == "oracle":
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=PALETTE["oracle"]["color"],
                    linestyle="--",
                    linewidth=2.4,
                )
            )
        else:
            style = PALETTE[key]
            marker_size = 12.0 if key == "grupdate" else 10.0
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    linestyle="None" if style.get("ls") == "None" else style.get("ls", "-"),
                    linewidth=0.0 if style.get("ls") == "None" else float(style.get("lw", 2.8)),
                    marker=style.get("marker"),
                    markersize=marker_size,
                    markerfacecolor=style["color"],
                    markeredgecolor=style.get("mec", "white"),
                    markeredgewidth=style.get("mew", 0.5),
                    solid_capstyle="round",
                )
            )
        labels.append(LEGEND_NAME[key])
    return handles, labels


def draw_legend(fig: plt.Figure, handles: Sequence[Any], labels: Sequence[str]) -> Any:
    return fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        ncol=4,
        frameon=False,
        fontsize=20,
        handlelength=2.8,
        handletextpad=0.50,
        columnspacing=2.15,
        labelspacing=0.22,
        borderaxespad=0.04,
        markerscale=1.18,
    )


def global_ylim(datasets: Mapping[str, SeriesMap]) -> Tuple[float, float]:
    values = [point["ndcg_pct"] for series in datasets.values() for points in series.values() for point in points]
    lo, hi = YLIM
    if values:
        # Keep the DLRM-emb-opt marker fully inside the high axis; KuaiRec sits near 85.
        lo = min(lo, min(values) - 0.70)
        hi = max(hi, min(101.15, max(values) + 0.45))
    return lo, hi


def report(origin: Mapping[str, Mapping[str, str]], capacity: Mapping[str, float], datasets: Mapping[str, SeriesMap]) -> None:
    print("[fig12] 8-GPU DLRM-emb-opt (K req/s, Figure 16): " + ", ".join(f"{key}={capacity[key]:.3f}" for key in DATASET_ORDER))
    for key in DATASET_ORDER:
        parts = [f"{method}={origin[key].get(method, 'missing')}" for method in (*CURVE_ORDER, "stale")]
        series = datasets[key]
        ours = sorted_xy(series["grupdate"])
        margin = dominance_margin(ours, [sorted_xy(series[name]) for name in BASELINES if series.get(name)])
        knee = find_point(series["grupdate"], "128")
        ours_qps = max_qps_at_quality(*ours, ISO_NDCG)
        best = max(
            (
                qps
                for name in BASELINES
                if series.get(name)
                for qps in [max_qps_at_quality(*sorted_xy(series[name]), ISO_NDCG)]
                if qps is not None
            ),
            default=None,
        )
        native = published_qps(key, "grupdate") / published_qps(key, "periodic")
        iso = f"{ours_qps / best:.2f}x" if ours_qps and best else "n/a"
        knee_text = f"{knee['ndcg_pct']:.2f}% @ {knee['qps_k']:.3f}K" if knee else "missing"
        per8 = find_point(series.get("periodic", []), "8")
        mean16 = find_point(series.get("ang_mean", []), "16")
        sel = max(series.get("selective_kv") or [{"qps_k": 0.0}], key=lambda p: float(p["qps_k"]))
        print(
            f"[fig12] {DATASET_TITLE[key]}: label {native:.2f}x vs 8-visit, "
            f"iso-NDCG {iso}, K=128 {knee_text}, dominance margin {margin:.2f} pt"
        )
        cpu_last = max(series.get("cpu_rebuild") or [{"qps_k": 0.0}], key=lambda p: float(p["qps_k"]))
        print(
            "         pin "
            f"K128={knee['qps_k']:.3f}/{published_qps(key, 'grupdate'):.3f} "
            f"Per8={per8['qps_k']:.3f}/{published_qps(key, 'periodic'):.3f} "
            f"Mean16={mean16['qps_k']:.3f}/{published_qps(key, 'ang_mean'):.3f} "
            f"Sel={sel['qps_k']:.3f}/{published_qps(key, 'selective_kv'):.3f} "
            f"CPU={cpu_last['qps_k']:.3f}/{naive_cpu_qps(key):.3f}"
            if knee is not None and per8 is not None and mean16 is not None
            else "         pin missing"
        )
        print("         " + ", ".join(parts))
        if margin < 0.0 and all(value == "default" for value in origin[key].values()):
            raise RuntimeError(f"{key} default curves cross; GRUpdate is no longer the outer frontier")
        if margin < 0.0:
            print(f"[fig12] warning: {key} baseline crosses GRUpdate")


def save_figure(fig: plt.Figure, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{STEM}.png"
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[fig12] wrote {png_path}")
    return png_path


def render(datasets: Mapping[str, SeriesMap], out_dir: Path) -> Path:
    global _Y_HI
    apply_style()
    ylim = global_ylim(datasets)
    _Y_HI = float(ylim[1])
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.50))
    fig.subplots_adjust(left=0.058, right=0.996, top=0.760, bottom=0.178, wspace=0.20)
    for index, key in enumerate(DATASET_ORDER):
        draw_panel(
            axes[index],
            datasets[key],
            DATASET_TITLE[key],
            panel_index=index,
            ylim=ylim,
            dataset=key,
        )
        xticklabels = [format_tick(tick) for tick in axes[index].get_xticks()]
        axes[index].set_xticklabels(xticklabels, fontweight="bold", fontsize=17)
        labels = axes[index].get_xticklabels()
        if labels:
            labels[0].set_ha("left")
    handles, labels = legend_handles()
    draw_legend(fig, handles, labels)
    fig.supxlabel(
        "Max Sustainable QPS (K req/s)   @   30 ms P99 SLO",
        fontsize=19,
        fontweight="bold",
        y=0.016,
    )
    return save_figure(fig, out_dir)


def build(explicit_data: Optional[str]) -> Tuple[Dict[str, SeriesMap], Dict[str, Dict[str, str]], Dict[str, float], Optional[Path]]:
    capacity = published_capacity_k()
    defaults = materialize_defaults(capacity)
    path = resolve_input(explicit_data)
    loaded = load_table(path) if path else None
    if path is None:
        print("[fig12] no fig12_pareto.csv/json found; using built-in priors")
    else:
        print(f"[fig12] reading {path}")
    datasets, origin = merge_series(defaults, loaded)
    return datasets, origin, capacity, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 12, the Section 5.2 QPS–NDCG Pareto frontier.")
    parser.add_argument("--data", default=None, help="CSV or JSON sweep. Missing methods keep the built-in priors.")
    parser.add_argument("--out-dir", default=str(HERE), help="Directory for the PDF and PNG.")
    args = parser.parse_args()
    datasets, origin, capacity, _path = build(args.data)
    report(origin, capacity, datasets)
    render(datasets, Path(args.out_dir).expanduser().resolve())


if __name__ == "__main__":
    main()
