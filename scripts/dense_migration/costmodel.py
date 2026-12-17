#!/usr/bin/env python3
"""Additive per-sub-batch cost model fitted from profile_cost.py measurements.

Iteration time is the sum of its sub-batches. Each kind is a non-negative
linear model over physically motivated features: per-sequence overhead,
tokens through the linear layers, KV bytes read, and attention work.
"""

from __future__ import annotations

import json
from typing import Dict, List, Mapping, Sequence

import numpy as np

FEATURES: Dict[str, List[str]] = {
    # one token per user; cost dominated by reading each user's cached KV
    "append": ["const", "n", "cached_tokens", "n_x_max_len"],
    # causal attention over the full history; max_len terms capture Triton tiling
    "prefill": ["const", "n", "tokens", "sum_len_sq", "n_x_max_len", "max_len", "max_len_sq"],
    # C new tokens attending to a cached prefix plus themselves
    "chunk": ["const", "n", "tokens", "cached_tokens", "chunk_x_cached", "n_x_max_len"],
}


def sub_features(sub: Sequence) -> Dict[str, float]:
    kind = sub[0]
    lengths = np.asarray(sub[2], dtype=np.float64)
    n = float(lengths.size)
    if n == 0:
        return {name: 0.0 for name in FEATURES[kind]}
    max_len = float(lengths.max())
    if kind == "append":
        return {
            "const": 1.0,
            "n": n,
            "cached_tokens": float(lengths.sum()),
            "n_x_max_len": n * max_len,
        }
    if kind == "prefill":
        return {
            "const": 1.0,
            "n": n,
            "tokens": float(lengths.sum()),
            "sum_len_sq": float((lengths**2).sum()),
            "n_x_max_len": n * max_len,
            "max_len": max_len,
            "max_len_sq": max_len * max_len,
        }
    if kind == "chunk":
        chunk = float(sub[3])
        return {
            "const": 1.0,
            "n": n,
            "tokens": n * chunk,
            "cached_tokens": float(lengths.sum()),
            "chunk_x_cached": chunk * float((lengths + chunk).sum()),
            "n_x_max_len": n * (max_len + chunk),
        }
    raise ValueError(kind)


def _matrix(kind: str, subs: Sequence[Sequence]) -> np.ndarray:
    names = FEATURES[kind]
    return np.asarray([[sub_features(s)[name] for name in names] for s in subs], dtype=np.float64)


def fit_kind(kind: str, subs: Sequence[Sequence], ms: Sequence[float]) -> Dict[str, object]:
    """Non-negative least squares on relative error."""
    from scipy.optimize import nnls

    x = _matrix(kind, subs)
    y = np.asarray(ms, dtype=np.float64)
    w = 1.0 / np.maximum(y, 1e-3)
    scale = np.maximum(np.abs(x).max(axis=0), 1e-12)
    coef_scaled, _ = nnls(x / scale * w[:, None], y * w)
    coef = coef_scaled / scale
    pred = x @ coef
    rel = pred / np.maximum(y, 1e-6) - 1.0
    return {
        "features": FEATURES[kind],
        "coef": [float(v) for v in coef],
        "fit_median_abs_rel_err": float(np.median(np.abs(rel))),
        "fit_p90_abs_rel_err": float(np.percentile(np.abs(rel), 90)),
        "n_points": int(y.size),
    }


def predict_sub(models: Mapping[str, Mapping[str, object]], sub: Sequence) -> float:
    kind = sub[0]
    if len(sub[2]) == 0:
        return 0.0
    model = models[kind]
    feats = sub_features(sub)
    return float(sum(c * feats[name] for name, c in zip(model["features"], model["coef"])))


def predict_iteration(models: Mapping[str, Mapping[str, object]], subs: Sequence[Sequence]) -> float:
    return float(sum(predict_sub(models, s) for s in subs))


class CostModel:
    def __init__(self, path: str) -> None:
        with open(path) as handle:
            payload = json.load(handle)
        self.payload = payload
        self.models = payload["models"]
        self.gpu = payload["gpu"]
        self.kv_bytes_per_token = int(payload["model"]["kv_bytes_per_token"])
        self.max_len = int(payload["model"]["max_len"])
        self.min_len = int(payload["model"]["min_len"])
        self._coef = {k: dict(zip(m["features"], m["coef"])) for k, m in self.models.items()}
        self.refit()

    def refit(self) -> None:
        """Refit NNLS on the stored measurements with the current feature set."""
        for kind in FEATURES:
            rows = list(self.payload.get("grid", {}).get(kind, []))
            rows += list(self.payload.get("held_out", {}).get(kind, []))
            if len(rows) < 8:
                continue
            fitted = fit_kind(kind, [row["subs"][0] for row in rows], [row["ms"] for row in rows])
            self.models[kind] = fitted
            self._coef[kind] = dict(zip(fitted["features"], fitted["coef"]))

    def clip(self, length: int) -> int:
        return int(min(self.max_len, max(self.min_len, int(length))))

    # Incremental helpers used by the scheduler when packing a batch.
    def append_ms(self, n: int, cached_tokens: float, max_len: float) -> float:
        if n == 0:
            return 0.0
        c = self._coef["append"]
        return c["const"] + c["n"] * n + c["cached_tokens"] * cached_tokens + c["n_x_max_len"] * n * max_len

    def prefill_ms(self, n: int, tokens: float, sum_len_sq: float, max_len: float) -> float:
        if n == 0:
            return 0.0
        c = self._coef["prefill"]
        return (
            c["const"]
            + c["n"] * n
            + c["tokens"] * tokens
            + c["sum_len_sq"] * sum_len_sq
            + c["n_x_max_len"] * n * max_len
            + c.get("max_len", 0.0) * max_len
            + c.get("max_len_sq", 0.0) * max_len * max_len
        )

    def chunk_ms(self, n: int, chunk: int, cached_tokens: float, max_len: float) -> float:
        if n == 0:
            return 0.0
        c = self._coef["chunk"]
        return (
            c["const"]
            + c["n"] * n
            + c["tokens"] * n * chunk
            + c["cached_tokens"] * cached_tokens
            + c["chunk_x_cached"] * chunk * (cached_tokens + n * chunk)
            + c["n_x_max_len"] * n * (max_len + chunk)
        )

    def iteration_ms(self, subs: Sequence[Sequence]) -> float:
        return predict_iteration(self.models, subs)
