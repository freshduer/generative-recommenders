#!/usr/bin/env python3
"""Request traces for dense-migration experiments.

A request is a session visit (new session after a 60 s gap), carrying the
user's history length at that moment counted over the whole trace. One
full local day (UTC+8) is replayed, plus a warm-up window before it so the
KV pool is in steady state when the first dense publish lands.

Amplification clones every user k times (fractional k samples users for
the last clone). Each clone's timeline is shifted by one random offset, so
request rate and user population scale together and per-user behaviour,
history lengths and the diurnal shape are preserved.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EVENTS_DIR = os.path.join(REPO, "results/paper_figures/background_motivation/dense-prewarm-coverage")
CACHE_DIR = os.path.join(HERE, "cache")

DATASETS: Dict[str, str] = {
    "kuairand": "kuairand27k_events.npz",
    "kuairec": "kuairec_events.npz",
    "recflow": "recflow_events.npz",
}
LABELS = {"kuairand": "KuaiRand-27K", "kuairec": "KuaiRec", "recflow": "RecFlow"}

SESSION_GAP_MS = 60_000
TZ_OFFSET_MS = 8 * 3_600_000
DAY_MS = 86_400_000
CLONE_SHIFT_S = 900.0


@dataclass
class Trace:
    key: str
    t: np.ndarray        # seconds since replay start (warm-up begins at 0)
    user: np.ndarray     # int64 user id (clone-aware after amplify)
    length: np.ndarray   # history length at the visit
    day_start_s: float   # replay-relative second at which the measured day begins
    n_base_users: int
    k: float = 1.0

    @property
    def n(self) -> int:
        return int(self.t.size)

    def natural_qps_by_hour(self) -> np.ndarray:
        rel = self.t - self.day_start_s
        inside = (rel >= 0) & (rel < 86_400)
        hours = (rel[inside] // 3600).astype(np.int64)
        return np.bincount(hours, minlength=24)[:24] / 3600.0


def _visits(key: str) -> Dict[str, np.ndarray]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{key}_visits.npz")
    if os.path.isfile(path):
        packed = np.load(path)
        return {name: packed[name] for name in packed.files}
    raw = np.load(os.path.join(EVENTS_DIR, DATASETS[key]))
    uid = raw["uid"].astype(np.int64)
    time = raw["time"].astype(np.int64)
    order = np.lexsort((time, uid))
    su, st = uid[order], time[order]
    first = np.r_[True, su[1:] != su[:-1]]
    group_start = np.flatnonzero(first)
    sizes = np.diff(np.r_[group_start, su.size])
    rank = np.arange(su.size) - np.repeat(group_start, sizes)
    gap = np.r_[np.iinfo(np.int64).max, np.diff(st)]
    is_visit = first | (gap > SESSION_GAP_MS)
    out = {
        "user": su[is_visit],
        "time_ms": st[is_visit],
        "length": rank[is_visit].astype(np.int32),
    }
    by_time = np.argsort(out["time_ms"], kind="stable")
    out = {name: values[by_time] for name, values in out.items()}
    np.savez_compressed(path, **out)
    return out


def busiest_day_start_ms(time_ms: np.ndarray) -> int:
    day = (time_ms + TZ_OFFSET_MS) // DAY_MS
    counts = np.bincount(day - day.min())
    best = int(np.argmax(counts)) + int(day.min())
    return best * DAY_MS - TZ_OFFSET_MS


def load_day(key: str, warmup_hours: float = 2.0, day_start_ms: int | None = None) -> Trace:
    visits = _visits(key)
    time_ms = visits["time_ms"]
    start = busiest_day_start_ms(time_ms) if day_start_ms is None else int(day_start_ms)
    begin = start - int(warmup_hours * 3_600_000)
    end = start + DAY_MS
    mask = (time_ms >= begin) & (time_ms < end)
    t = (time_ms[mask] - begin) / 1000.0
    user = visits["user"][mask]
    return Trace(
        key=key,
        t=t.astype(np.float64),
        user=user.astype(np.int64),
        length=visits["length"][mask].astype(np.int32),
        day_start_s=warmup_hours * 3600.0,
        n_base_users=int(np.unique(user).size),
    )


def amplify(trace: Trace, k: float, seed: int = 0, shift_s: float = CLONE_SHIFT_S) -> Trace:
    if k <= 1.0 + 1e-9:
        return trace
    rng = np.random.default_rng(seed)
    whole = int(np.floor(k))
    frac = float(k - whole)
    users = np.unique(trace.user)
    n_clones = whole + (1 if frac > 1e-9 else 0)
    stride = n_clones + 1
    user_idx = np.searchsorted(users, trace.user)
    shifts = np.zeros((n_clones, users.size), dtype=np.float64)
    if n_clones > 1:
        shifts[1:] = rng.uniform(-shift_s, shift_s, (n_clones - 1, users.size))

    def _clone_block(clone_ids: np.ndarray, keep: np.ndarray) -> tuple:
        n_keep = int(keep.sum())
        n_c = int(clone_ids.size)
        t = np.broadcast_to(trace.t[keep], (n_c, n_keep)) + shifts[clone_ids][:, user_idx[keep]]
        u = np.broadcast_to(trace.user[keep], (n_c, n_keep)) * stride + clone_ids[:, None]
        leng = np.broadcast_to(trace.length[keep], (n_c, n_keep))
        return t.ravel(), u.ravel(), leng.ravel()

    t, u, leng = _clone_block(np.arange(whole, dtype=np.int64), np.ones(trace.n, dtype=bool))
    if frac > 1e-9:
        chosen = rng.random(users.size) < frac
        keep = chosen[user_idx]
        t2, u2, l2 = _clone_block(np.array([whole], dtype=np.int64), keep)
        t = np.concatenate([t, t2])
        u = np.concatenate([u, u2])
        leng = np.concatenate([leng, l2])
    order = np.argsort(t, kind="stable")
    t = t[order]
    lo, hi = 0.0, float(trace.t.max()) + 1.0
    keep = (t >= lo) & (t < hi)
    return Trace(
        key=trace.key,
        t=t[keep],
        user=u[order][keep],
        length=leng[order][keep],
        day_start_s=trace.day_start_s,
        n_base_users=trace.n_base_users,
        k=float(k),
    )


def scale_qps(trace: Trace, k: float, seed: int = 0) -> Trace:
    """Raise offered QPS by cloning requests of the same users.

    User identities and history lengths are unchanged, so an LRU pool of
    fixed byte capacity keeps the same hit rate. Arrival times pick up a
    few tens of milliseconds of jitter so clones do not land on one tick.
    """
    if k <= 1.0 + 1e-9:
        return trace
    rng = np.random.default_rng(seed)
    whole = int(np.floor(k))
    frac = float(k - whole)
    times = [trace.t]
    users = [trace.user]
    lengths = [trace.length]
    for _ in range(whole - 1):
        times.append(trace.t + rng.uniform(-0.04, 0.04, trace.n))
        users.append(trace.user)
        lengths.append(trace.length)
    if frac > 1e-9:
        pick = rng.random(trace.n) < frac
        times.append(trace.t[pick] + rng.uniform(-0.04, 0.04, int(pick.sum())))
        users.append(trace.user[pick])
        lengths.append(trace.length[pick])
    t = np.concatenate(times)
    order = np.argsort(t, kind="stable")
    t = t[order]
    lo, hi = float(trace.t[0]), float(trace.t[-1]) + 1e-3
    keep = (t >= lo) & (t < hi)
    return Trace(
        key=trace.key,
        t=t[keep],
        user=np.concatenate(users)[order][keep],
        length=np.concatenate(lengths)[order][keep],
        day_start_s=trace.day_start_s,
        n_base_users=trace.n_base_users,
        k=float(k),
    )


def window(trace: Trace, start_s: float, end_s: float) -> Trace:
    mask = (trace.t >= start_s) & (trace.t < end_s)
    return Trace(
        key=trace.key,
        t=trace.t[mask],
        user=trace.user[mask],
        length=trace.length[mask],
        day_start_s=trace.day_start_s,
        n_base_users=trace.n_base_users,
        k=trace.k,
    )


if __name__ == "__main__":
    for key in DATASETS:
        tr = load_day(key)
        qps = tr.natural_qps_by_hour()
        print(
            f"{LABELS[key]:13s} visits={tr.n} users={tr.n_base_users} "
            f"len p50/p90={int(np.median(tr.length))}/{int(np.percentile(tr.length, 90))} "
            f"qps hourly min/max={qps.min():.2f}/{qps.max():.2f}"
        )
        amp = amplify(tr, 3.5, seed=1)
        print(f"  x3.5 -> visits={amp.n} ({amp.n / tr.n:.2f}x) users={np.unique(amp.user).size}")
