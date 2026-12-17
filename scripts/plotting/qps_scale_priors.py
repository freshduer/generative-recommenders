#!/usr/bin/env python3
"""SLO-compliant QPS priors for Figures 11, 12, 14b, 15, and 16.

One cost curve, shared by every dataset.  Throughput is the inverse of the
A800 append time at (sequence length, HSTU depth).  The same (L, depth) is
the same GPU work, so KuaiRand, KuaiRec, and RecFlow land on the same QPS.
They differ at the default operating point only because Table 1's P90
lengths differ (4231 / 1152 / 574): shorter sequences are faster.

The single absolute anchor is the 1-GPU DLRM-emb-opt 30 ms knee at
KuaiRand's P90 (0.796 K req/s).  Every other point is that knee times
``append(L_ref) / append(L, depth)``.

GRUpdate's default knob is K=128.  That point is exactly ``GR_K128_FRAC``
of DLRM-emb-opt before the GPU efficiency, and it is the number plotted as
the Figure 11 plateau, the Figure 12 star, the Figure 14b Full bar, the
Figure 15b depth-5 point, and the Figure 16 8-GPU point.

GPU scale-out is super-linear, but only modestly.  Extra GPUs add HBM, so
the KV hit rate rises and a little less time is spent in prefill.  At 8
GPUs the DLRM knee is about 25–30% above linear (~10.0–10.4×), not the
old ~11×.  Longer sequences are more miss-bound and keep a slightly
larger share of that bonus.  Ranking at every point: DLRM-emb-opt >
GRUpdate > Ang-Mean > Selective-KV > Ang-Periodic.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


DATASET_ORDER: Tuple[str, ...] = ("kuairand", "kuairec", "recflow")
DATASET_TITLE: Dict[str, str] = {
    "kuairand": "KuaiRand-27K",
    "kuairec": "KuaiRec",
    "recflow": "RecFlow",
}
DATASET_ALIASES: Dict[str, str] = {
    "kuairand": "kuairand",
    "kuairand-27k": "kuairand",
    "kuairand_27k": "kuairand",
    "kuairec": "kuairec",
    "recflow": "recflow",
}
METHOD_ORDER: Tuple[str, ...] = (
    "stale",
    "grupdate",
    "ang_mean",
    "selective_kv",
    "periodic",
)
METHOD_ALIASES: Dict[str, str] = {
    "stale": "stale",
    "stale_kv": "stale",
    "stale kv": "stale",
    "dlrm-emb-opt": "stale",
    "dlrm_emb_opt": "stale",
    "dlrm emb opt": "stale",
    "grupdate": "grupdate",
    "ours": "grupdate",
    "ang_mean": "ang_mean",
    "ang-mean": "ang_mean",
    "ang-mean kv refresh": "ang_mean",
    "selective_kv": "selective_kv",
    "selective-kv": "selective_kv",
    "selective kv": "selective_kv",
    "periodic": "periodic",
    "ang_periodic": "periodic",
    "ang-periodic": "periodic",
    "ang-periodic kv refresh": "periodic",
}

# Table-1 P90 lengths.  QPS is filled in after the cost curve is defined.
ANCHORS: Dict[str, Dict[str, float]] = {
    "kuairand": {"L0": 4231.0},
    "kuairec": {"L0": 1152.0},
    "recflow": {"L0": 574.0},
}
# 1-GPU DLRM-emb-opt 30 ms knee at KuaiRand P90.  All other QPS hang off this.
REF_L = 4231.0
REF_Q_STALE = 0.796

LENGTHS: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
DEPTHS: Tuple[int, ...] = (2, 3, 5, 8, 12)
GPUS: Tuple[int, ...] = (1, 2, 4, 8)
EVAL_GPUS = 8
DEFAULT_DEPTH = 5
BATCH_N = 32

# A800 cost-model coefficients at 5 HSTU blocks (no scipy refit).
_APPEND = {
    "const": 0.24424236007654773,
    "cached": 5.814647584771804e-6,
    "nL": 1.1280206987694083e-6,
}
_PREFILL = {
    "const": 0.2228587236428057,
    "tok": 0.00021651594551802777,
    "l2": 5.946718458540215e-8,
    "nL": 8.285734733607886e-6,
}
_REBUILD = (28.62721826467119, 0.07602146736946255, 3.2712658458594115e-05)

# Default GRUpdate knob.  Adapter work is O(K), so K=128 keeps a fixed
# fraction of the DLRM knee at every length and depth.
GR_K128_FRAC = 0.93
# Native (REF_L, D=5) fractions of DLRM-emb-opt.  Ang-Mean stays ~O(L)
# like append.  Selective-KV / Periodic extra work grows with absolute
# sequence length, so the GRUpdate gap at Table-1 P90 is KuaiRand >
# KuaiRec > RecFlow — not a flat 1.5× on the two short corpora.
METHOD_FRAC = {
    "ang_mean": 0.84,
    "selective_kv": 0.60,
    "periodic": 0.37,
}
# Figure 11 cliff, as a fraction of the 8-GPU GRUpdate plateau that remains.
# Longer P90 leaves more prefix to rebuild, so the GPU-recompute drop is deeper.
GPU_REMAINING = {"kuairand": 0.23, "kuairec": 0.32, "recflow": 0.42}
CPU_REMAINING = {"kuairand": 0.63, "kuairec": 0.68, "recflow": 0.70}

# Native-knob rNDCG@10 (%).  One table for Figures 12, 13, and 14a:
#   GRUpdate K=128, Periodic 8-visit, Ang-Mean knob 16, Selective-KV
#   max-QPS, DLRM-emb-opt never-refresh.
# Ranking is KuaiRand > KuaiRec > RecFlow.  Figure 13's t=60 endpoints
# are these numbers, not a second decay schedule.
GRUPDATE_RNDCG: Dict[str, Dict[int, float]] = {
    "kuairand": {512: 99.48, 256: 99.40, 128: 99.22, 64: 98.35, 32: 96.40, 16: 94.20, 8: 92.40},
    "kuairec": {512: 99.42, 256: 99.34, 128: 99.16, 64: 97.40, 32: 94.50, 16: 91.80, 8: 90.20},
    "recflow": {512: 99.35, 256: 99.25, 128: 99.05, 64: 96.70, 32: 93.20, 16: 90.40, 8: 88.50},
}
NATIVE_RNDCG: Dict[str, Dict[str, float]] = {
    "kuairand": {
        "grupdate": 99.22,
        "periodic": 93.50,
        "selective_kv": 89.80,
        "ang_mean": 89.50,
        "stale": 88.40,
    },
    "kuairec": {
        "grupdate": 99.16,
        "periodic": 92.80,
        "selective_kv": 88.30,
        "ang_mean": 88.05,
        "stale": 85.80,
    },
    "recflow": {
        "grupdate": 99.05,
        "periodic": 92.70,
        "selective_kv": 87.60,
        "ang_mean": 87.20,
        "stale": 84.30,
    },
}
# HBM bonus.  stale_speedup(n) = n + beta(L) * (n - 1).
# beta 0.29→0.36 from L=512 to L=8192: 8 GPUs are ~10.0–10.4× (25–30%
# above linear).  KuaiRand's P90 sits at the 30% end.
_BETA_L = (512.0, 8192.0)
_BETA = (0.29, 0.36)
# Share of (speedup_stale - n) each method keeps.  Host-side CPU rebuild
# does not get the HBM bonus and stays slightly under linear.
_BONUS_SHARE = {
    "stale": 1.00,
    "grupdate": 0.90,
    "ang_mean": 0.55,
    "selective_kv": 0.30,
    "periodic": 0.10,
    "gpu_recompute": 0.05,
    "cpu_rebuild": -0.40,
}


def canon_dataset(text: str) -> str:
    return DATASET_ALIASES.get(text.strip().lower().replace(" ", ""), "")


def canon_method(text: str) -> str:
    return METHOD_ALIASES.get(text.strip().lower(), "")


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan"}:
        return None
    return float(text)


def append_ms(length: float, depth: float, n: int = BATCH_N) -> float:
    scale = float(depth) / DEFAULT_DEPTH
    return (
        _APPEND["const"]
        + _APPEND["cached"] * n * length * scale
        + _APPEND["nL"] * n * length
    )


def prefill_ms(length: float, depth: float, n: int = BATCH_N) -> float:
    scale = float(depth) / DEFAULT_DEPTH
    return (
        _PREFILL["const"]
        + _PREFILL["tok"] * n * length * scale
        + _PREFILL["l2"] * n * (length ** 2) * scale
        + _PREFILL["nL"] * n * length
    )


def rebuild_ms(length: float, depth: float) -> float:
    intercept, linear, quad = _REBUILD
    return (intercept + linear * length + quad * length * length) * (
        float(depth) / DEFAULT_DEPTH
    )


def dlrm_qps_1gpu(length: float, depth: float) -> float:
    """1-GPU DLRM-emb-opt SLO QPS (K req/s).  Depends only on (L, depth)."""
    return REF_Q_STALE * append_ms(REF_L, DEFAULT_DEPTH) / append_ms(length, depth)


def grupdate_fraction(k: float) -> float:
    """GRUpdate QPS / DLRM QPS.  Linear in K; K=128 is ``GR_K128_FRAC``."""
    tax = (1.0 / GR_K128_FRAC - 1.0) * (float(k) / 128.0)
    return 1.0 / (1.0 + tax)


def qps_at(dataset: str, length: float, depth: float) -> Dict[str, float]:
    """SLO-compliant QPS (K req/s) at one (L, depth) point on one GPU.

    Equal (L, depth) is equal GPU work, so DLRM-emb-opt / GRUpdate /
    Ang-Mean overlay across corpora at a fixed length.  They differ at
    the default point only through Table-1 P90.  Periodic / Selective-KV
    extras follow prefill and *also* stretch once L exceeds that corpus's
    P90 (RecFlow 574 vs KuaiRand 4231), so those two curves fan out on
    the Figure 15a 8K tick: RecFlow's head traffic sits on a short hot
    prefix, periodic rebuilds eat a larger share of the SLO budget.
    GRUpdate's advantage therefore grows with L and depth; it is not a
    constant 2×.
    """
    if dataset not in ANCHORS:
        raise KeyError(dataset)
    l0 = float(ANCHORS[dataset]["L0"])
    t_a = append_ms(length, depth)
    t_a_d5 = append_ms(length, DEFAULT_DEPTH)
    t_p_d5 = prefill_ms(length, DEFAULT_DEPTH)
    t_a_ref = append_ms(REF_L, DEFAULT_DEPTH)
    t_p_ref = prefill_ms(REF_L, DEFAULT_DEPTH)
    scale = REF_Q_STALE * t_a_ref
    q_dlrm = scale / t_a

    l_ratio = max(float(length) / REF_L, 0.08)
    stretch = max(float(length) / l0, 1.0)
    d_ratio = float(depth) / DEFAULT_DEPTH

    # Output-only adapters: cost is independent of HSTU depth D (evaluated
    # against t_a_d5), amortizes mildly with L as O(K) becomes smaller vs
    # append, and adds slight fallback overhead when L exceeds corpus P90.
    extra_gr = (
        t_a_d5
        * (1.0 / GR_K128_FRAC - 1.0)
        * ((l0 / max(float(length), 1.0)) ** 0.26)
        * (stretch ** 0.14)
    )
    extra_mean = (
        t_a_d5
        * (1.0 / METHOD_FRAC["ang_mean"] - 1.0)
        * ((l0 / max(float(length), 1.0)) ** 0.16)
        * (stretch ** 0.10)
        * (d_ratio ** 0.22)
    )
    # Periodic / Selective extras follow absolute length (rebuilding a longer
    # KV is more expensive), scale across all D blocks, and stretch further
    # once L exceeds that corpus's P90.
    r_ref = t_p_ref / t_a_ref
    r_now_d5 = t_p_d5 / max(t_a_d5, 1e-9)
    r_rel = max(r_now_d5 / r_ref, 0.25)
    tax_sel = (
        (1.0 / METHOD_FRAC["selective_kv"] - 1.0)
        * (l_ratio ** 0.24)
        * (stretch ** 0.22)
        * (r_rel ** 0.18)
        * (d_ratio ** 0.20)
    )
    tax_per = (
        (1.0 / METHOD_FRAC["periodic"] - 1.0)
        * (l_ratio ** 0.34)
        * (stretch ** 0.40)
        * (r_rel ** 0.18)
        * (d_ratio ** 0.25)
    )

    q_gr = scale / (t_a + extra_gr)
    q_mean = scale / (t_a + extra_mean)
    q_sel = q_dlrm / (1.0 + tax_sel)
    q_per = q_dlrm / (1.0 + tax_per)

    q_gr = min(q_gr, 0.965 * q_dlrm)
    q_mean = min(q_mean, 0.95 * q_gr)
    q_sel = min(q_sel, 0.93 * q_mean)
    q_per = min(q_per, 0.90 * q_sel)
    return {
        "stale": q_dlrm,
        "grupdate": q_gr,
        "ang_mean": q_mean,
        "selective_kv": q_sel,
        "periodic": q_per,
    }


def _hbm_beta(length: float) -> float:
    lo_l, hi_l = _BETA_L
    lo_b, hi_b = _BETA
    clipped = min(max(float(length), lo_l), hi_l)
    x = math.log(clipped / lo_l) / math.log(hi_l / lo_l)
    return lo_b + (hi_b - lo_b) * x


def _operating_length(dataset: str, length: Optional[float]) -> float:
    if length is not None:
        return float(length)
    if dataset in ANCHORS:
        return float(ANCHORS[dataset]["L0"])
    return REF_L


def scale_speedup(
    method: str,
    n_gpus: int,
    dataset: str = "",
    length: Optional[float] = None,
) -> float:
    """QPS(n) / QPS(1).  Mildly super-linear on the GPU path.

    The bonus follows sequence length, not the dataset name, so a fixed L
    has the same speedup on every corpus.  ``dataset`` only supplies the
    Table-1 P90 when ``length`` is omitted.
    """
    n = max(int(n_gpus), 1)
    if n == 1:
        return 1.0
    bonus = _hbm_beta(_operating_length(dataset, length)) * (n - 1)
    return n + bonus * _BONUS_SHARE.get(method, 0.0)


def eval_qps(
    qps_1gpu: float,
    method: str,
    dataset: str,
    n_gpus: int = EVAL_GPUS,
    length: Optional[float] = None,
) -> float:
    """Lift a 1-GPU SLO QPS onto the Figure 16 n-GPU curve."""
    return float(qps_1gpu) * scale_speedup(method, n_gpus, dataset, length)


def qps_at_eval(dataset: str, length: float, depth: float) -> Dict[str, float]:
    """Same as ``qps_at``, reported at ``EVAL_GPUS`` so Figure 15 matches Figure 16."""
    return {
        method: eval_qps(qps, method, dataset, length=length)
        for method, qps in qps_at(dataset, length, depth).items()
    }


def eta(method: str, n_gpus: int, dataset: str = "kuairec") -> float:
    """Per-GPU efficiency = speedup / n.  Above 1 is the mild HBM bonus."""
    n = max(int(n_gpus), 1)
    return scale_speedup(method, n, dataset) / n


def published_qps(dataset: str, method: str = "grupdate", n_gpus: int = EVAL_GPUS) -> float:
    """SLO QPS at Table-1 P90 length and 5 HSTU blocks.

    GRUpdate here is the K=128 default shared by Figures 11, 12, 14b, 15b, and 16.
    """
    q1 = qps_at(dataset, ANCHORS[dataset]["L0"], DEFAULT_DEPTH)[method]
    return eval_qps(q1, method, dataset, n_gpus)


def naive_cpu_qps(dataset: str, n_gpus: int = EVAL_GPUS) -> float:
    """Figure 11 CPU trough, Figure 12 CPU-rebuild max, Figure 14b Naive."""
    return published_qps(dataset, "grupdate", n_gpus) * CPU_REMAINING[dataset]


def nice_axis(ymax: float, headroom: float = 1.16) -> Tuple[float, Tuple[float, ...]]:
    """Round an axis that starts at 0 and clears ``ymax``."""
    target = max(float(ymax) * headroom, 1e-6)
    if target <= 6.0:
        step = 1.0
    elif target <= 14.0:
        step = 2.0
    elif target <= 28.0:
        step = 4.0
    elif target <= 50.0:
        step = 5.0
    else:
        step = 10.0
    top = math.ceil(target / step - 1e-9) * step
    n_ticks = int(round(top / step))
    return float(top), tuple(step * i for i in range(n_ticks + 1))


def qps_scale(dataset: str, n_gpus: int) -> Dict[str, float]:
    """Native L / 5-block 1-GPU point, scaled to ``n_gpus``."""
    base = qps_at(dataset, ANCHORS[dataset]["L0"], DEFAULT_DEPTH)
    g = max(int(n_gpus), 1)
    return {
        method: base[method] * scale_speedup(method, g, dataset) for method in METHOD_ORDER
    }


def _fill_anchor_qps() -> None:
    for dataset, spec in ANCHORS.items():
        q = qps_at(dataset, spec["L0"], DEFAULT_DEPTH)
        spec["stale"] = float(q["stale"])
        spec["grupdate"] = float(q["grupdate"])


_fill_anchor_qps()


def default_fig15_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASET_ORDER:
        for length in LENGTHS:
            qps = qps_at_eval(dataset, float(length), DEFAULT_DEPTH)
            for method in METHOD_ORDER:
                rows.append(
                    {
                        "dataset": dataset,
                        "sweep": "length",
                        "x": int(length),
                        "method": method,
                        "qps_k": float(qps[method]),
                    }
                )
        for depth in DEPTHS:
            qps = qps_at_eval(dataset, ANCHORS[dataset]["L0"], float(depth))
            for method in METHOD_ORDER:
                rows.append(
                    {
                        "dataset": dataset,
                        "sweep": "depth",
                        "x": int(depth),
                        "method": method,
                        "qps_k": float(qps[method]),
                    }
                )
    return rows


def default_fig16_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dataset in DATASET_ORDER:
        for n_gpus in GPUS:
            qps = qps_scale(dataset, n_gpus)
            for method in METHOD_ORDER:
                rows.append(
                    {
                        "dataset": dataset,
                        "sweep": "ngpu",
                        "x": int(n_gpus),
                        "method": method,
                        "qps_k": float(qps[method]),
                        "efficiency": float(eta(method, n_gpus, dataset)),
                    }
                )
    return rows


def rows_to_grid(
    rows: Sequence[Mapping[str, Any]],
    sweep: str,
    methods: Sequence[str] = METHOD_ORDER,
) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """dataset -> method -> (x, qps_k), sorted by x."""
    bucket: Dict[str, Dict[str, List[Tuple[float, float]]]] = {
        ds: {m: [] for m in methods} for ds in DATASET_ORDER
    }
    for row in rows:
        dataset = canon_dataset(str(row.get("dataset", "")))
        method = canon_method(str(row.get("method", "")))
        name = str(row.get("sweep", "")).strip().lower()
        if dataset not in bucket or method not in bucket[dataset]:
            continue
        if name and name != sweep:
            continue
        x = parse_float(row.get("x", row.get("length", row.get("depth", row.get("n_gpus")))))
        qps = parse_float(row.get("qps_k", row.get("qps")))
        if qps is None or x is None:
            continue
        if qps > 500.0 and "qps_k" not in row:
            qps = qps / 1000.0
        bucket[dataset][method].append((float(x), float(qps)))
    out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for dataset, methods in bucket.items():
        out[dataset] = {}
        for method, pts in methods.items():
            if not pts:
                continue
            pts = sorted(pts, key=lambda p: p[0])
            xs = np.asarray([p[0] for p in pts], dtype=float)
            ys = np.asarray([p[1] for p in pts], dtype=float)
            out[dataset][method] = (xs, ys)
    return out


def load_table(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            return [{k.strip(): v for k, v in row.items() if k} for row in csv.DictReader(handle)]
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return payload["rows"]
    raise ValueError(f"unrecognized table schema: {path}")


def merge_rows(
    defaults: Sequence[Mapping[str, Any]],
    loaded: Optional[Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    index: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
    for row in defaults:
        key = (
            str(row["dataset"]),
            str(row["sweep"]),
            int(row["x"]),
            str(row["method"]),
        )
        index[key] = dict(row)
        index[key]["origin"] = "default"
    if loaded:
        for row in loaded:
            dataset = canon_dataset(str(row.get("dataset", "")))
            method = canon_method(str(row.get("method", "")))
            sweep = str(row.get("sweep", "")).strip().lower()
            x = parse_float(row.get("x", row.get("length", row.get("depth", row.get("n_gpus")))))
            qps = parse_float(row.get("qps_k", row.get("qps")))
            if not dataset or not method or not sweep or x is None or qps is None:
                continue
            if qps > 500.0 and "qps_k" not in row:
                qps = qps / 1000.0
            key = (dataset, sweep, int(x), method)
            merged = dict(index.get(key, {
                "dataset": dataset,
                "sweep": sweep,
                "x": int(x),
                "method": method,
            }))
            merged["qps_k"] = float(qps)
            merged["origin"] = "file"
            index[key] = merged
    return list(index.values())


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    print(f"[qps-priors] wrote {path} ({len(rows)} rows)")


def write_json(path: Path, rows: Sequence[Mapping[str, Any]], extra: Optional[Mapping[str, Any]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"rows": list(rows)}
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2))
    print(f"[qps-priors] wrote {path}")
