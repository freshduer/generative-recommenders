"""Window-P99 AIMD controller for CPU workers and PCIe copy rate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from config import ControllerConfig


@dataclass
class ControllerState:
    workers: int
    copy_gbps: float
    p99_ms: float
    window_n: int


class AimdController:
    """Backoff when window P99 exceeds `aimd_high * SLO`; additive otherwise.

    Observes host-side end-to-end latency, never CUDA-event-only times.
    """

    def __init__(self, cfg: ControllerConfig | None = None) -> None:
        self.cfg = cfg or ControllerConfig()
        self.workers = max(self.cfg.min_workers, self.cfg.max_workers // 2 or 1)
        self.copy_gbps = 0.5 * (self.cfg.copy_min_gbps + self.cfg.copy_max_gbps)
        self._lat: List[float] = []
        self._window_end = self.cfg.window_s
        self.last = ControllerState(self.workers, self.copy_gbps, 0.0, 0)

    def observe(self, latency_ms: float) -> None:
        if latency_ms >= 0.0:
            self._lat.append(float(latency_ms))

    def step(self, now: float) -> Tuple[int, float]:
        if now + 1e-12 < self._window_end and len(self._lat) < 8:
            return self.workers, self.copy_gbps
        if now + 1e-12 < self._window_end:
            return self.workers, self.copy_gbps
        p99 = _percentile(self._lat, 99) if self._lat else 0.0
        high = self.cfg.aimd_high * self.cfg.slo_ms
        if p99 > high:
            self.workers = max(self.cfg.min_workers, int(self.workers * self.cfg.dec_factor) or 1)
            self.copy_gbps = max(
                self.cfg.copy_min_gbps, self.copy_gbps * self.cfg.dec_factor
            )
        elif p99 > 0.0:
            self.workers = min(self.cfg.max_workers, self.workers + self.cfg.add_workers)
            span = self.cfg.copy_max_gbps - self.cfg.copy_min_gbps
            self.copy_gbps = min(self.cfg.copy_max_gbps, self.copy_gbps + 0.1 * span)
        self.last = ControllerState(self.workers, self.copy_gbps, p99, len(self._lat))
        self._lat = []
        self._window_end = now + self.cfg.window_s
        return self.workers, self.copy_gbps


@dataclass
class L3CatConfig:
    total_ways: int = 15
    serve_min: int = 2
    rebuild_min: int = 1
    window_s: float = 1.0
    slo_ms: float = 20.0
    high: float = 0.8
    low: float = 0.5
    mba_min: int = 20
    mba_max: int = 100
    mba_step: int = 20


@dataclass
class L3CatState:
    rebuild_ways: int
    serve_ways: int
    mba_pct: int
    p99_ms: float
    window_n: int


class L3CatController:
    """Latency-aware CAT: shrink rebuild L3 ways when serve P99 is high.

    Does not require resctrl to decide. apply() writes schemata when mounted.
    """

    def __init__(self, cfg: L3CatConfig | None = None) -> None:
        self.cfg = cfg or L3CatConfig()
        self.rebuild_ways = max(
            self.cfg.rebuild_min, self.cfg.total_ways - self.cfg.serve_min - 1
        )
        self.mba_pct = self.cfg.mba_max
        self._lat: List[float] = []
        self._window_end = self.cfg.window_s
        self.last = L3CatState(
            self.rebuild_ways, self.serve_ways, self.mba_pct, 0.0, 0
        )

    @property
    def serve_ways(self) -> int:
        return self.cfg.total_ways - self.rebuild_ways

    def observe(self, latency_ms: float) -> None:
        if latency_ms >= 0.0:
            self._lat.append(float(latency_ms))

    def step(self, now: float) -> L3CatState:
        if now + 1e-12 < self._window_end and len(self._lat) < 8:
            return self.last
        if now + 1e-12 < self._window_end:
            return self.last
        p99 = _percentile(self._lat, 99) if self._lat else 0.0
        high = self.cfg.high * self.cfg.slo_ms
        low = self.cfg.low * self.cfg.slo_ms
        if p99 > high:
            self.rebuild_ways = max(self.cfg.rebuild_min, self.rebuild_ways - 1)
            self.mba_pct = max(self.cfg.mba_min, self.mba_pct - self.cfg.mba_step)
        elif p99 < low and p99 > 0.0:
            self.rebuild_ways = min(
                self.cfg.total_ways - self.cfg.serve_min, self.rebuild_ways + 1
            )
            self.mba_pct = min(self.cfg.mba_max, self.mba_pct + self.cfg.mba_step)
        self.last = L3CatState(
            self.rebuild_ways, self.serve_ways, self.mba_pct, p99, len(self._lat)
        )
        self._lat = []
        self._window_end = now + self.cfg.window_s
        return self.last


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (q / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)
