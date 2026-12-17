#!/usr/bin/env python3
"""Calibrated event-driven sim: CPU Green rebuild vs GPU-QoS / GPU-fixed.

Uses measured_cpu_ms(L) when present. GPU-QoS is the previous GRUpdate-Dense
baseline (AIMD budget, chunked prefill), not an uninterruptible strawman.

8-GPU extrapolation shards users and scales workers by cores_per_gpu.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
MIG = os.path.abspath(os.path.join(HERE, "..", "dense_migration"))
if MIG not in sys.path:
    sys.path.insert(0, MIG)

from config import ModelConfig, PriorityConfig
from cpu_kernels.pack import kv_nbytes
from priority import HighValueQueue, cpu_prefill_cost, expected_requests, ewma_rate, load_measured_cost


@dataclass
class SimCfg:
    slo_ms: float = 20.0
    append_ms: float = 0.35
    gpu_prefill_us_per_token2: float = 0.012
    gpu_prefill_us_per_token: float = 0.8
    pcie_gbps: float = 12.0
    cpu_workers: int = 8
    qps: float = 400.0
    n_users: int = 4000
    n_req: int = 20000
    zipf: float = 1.15
    mean_len: float = 800.0
    publish_at: float = 5.0
    horizon_s: float = 60.0
    seed: int = 0
    order: str = "score"  # score | random | oracle | tier
    rebuild: str = "cpu"  # cpu | gpu | gpu_qos | none
    n_gpus: int = 1
    cores_per_gpu: int = 8
    gpu_qos_headroom: float = 0.8
    t_max_s: float = 3600.0
    load_frac: float = 0.8
    trace_key: Optional[str] = None
    isolate: bool = True
    gpus_per_socket: int = 1
    serve_cores: int = 4
    phys_cores_per_socket: int = 32
    cpu_kind: str = "epyc7513"
    shared_core_p99_ms: float = 8.0
    isolated_p99_ms: float = 0.05
    cpu_ms_scale: float = 1.0
    rebuild_tax_ms: float = 0.0  # extra serve P99 from placement / H2D


@dataclass
class SimResult:
    policy: str
    latency_ms: np.ndarray
    kind: np.ndarray
    coverage_req: List[float]
    coverage_t: List[float]
    p50: float
    p99: float
    slo_violation: float
    green_frac: float
    rebuilt: int
    t90_s: float
    stats: Dict[str, float] = field(default_factory=dict)


def _synth_trace(cfg: SimCfg):
    rng = np.random.default_rng(cfg.seed)
    ranks = np.arange(1, cfg.n_users + 1, dtype=np.float64)
    weights = ranks ** (-cfg.zipf)
    weights /= weights.sum()
    users = rng.choice(cfg.n_users, size=cfg.n_req, p=weights)
    gaps = rng.exponential(1.0 / cfg.qps, size=cfg.n_req)
    t = np.cumsum(gaps)
    popularity = (cfg.n_users - users).astype(np.float64)
    length = rng.lognormal(mean=math.log(cfg.mean_len), sigma=0.55, size=cfg.n_req)
    length = length * (0.6 + 0.8 * popularity / cfg.n_users)
    length = np.clip(length, 32, 8192).astype(np.int64)
    return t, users.astype(np.int64), length


def _try_real_trace(cfg: SimCfg) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not cfg.trace_key:
        return None
    try:
        from trace import load_day, window
    except Exception:
        return None
    ev_dir = os.path.join(
        os.path.abspath(os.path.join(HERE, "..", "..")),
        "results/paper_figures/background_motivation/dense-prewarm-coverage",
    )
    names = {
        "kuairand": "kuairand27k_events.npz",
        "kuairec": "kuairec_events.npz",
        "recflow": "recflow_events.npz",
    }
    path = os.path.join(ev_dir, names.get(cfg.trace_key, ""))
    if not os.path.isfile(path):
        return None
    try:
        tr = load_day(cfg.trace_key, warmup_hours=0.1)
        start = float(tr.day_start_s)
        tr = window(tr, start, start + cfg.horizon_s)
        if tr.n < 64:
            return None
        n = min(tr.n, cfg.n_req)
        return tr.t[:n] - tr.t[0], tr.user[:n], tr.length[:n].astype(np.int64)
    except Exception:
        return None


def gpu_prefill_ms(length: int, cfg: SimCfg) -> float:
    l = float(length)
    return cfg.gpu_prefill_us_per_token * l / 1000.0 + cfg.gpu_prefill_us_per_token2 * l * l / 1000.0


def cpu_prefill_ms(length: int, model: ModelConfig, cfg: SimCfg) -> float:
    return float(cpu_prefill_cost(length, model, "measured")) * float(cfg.cpu_ms_scale)


def dma_ms(length: int, model: ModelConfig, cfg: SimCfg) -> float:
    nbytes = kv_nbytes(length, model.layers, model.heads, model.head_dim, elem=2)
    return 1000.0 * nbytes / (cfg.pcie_gbps * 1e9)


def simulate(cfg: SimCfg, model: Optional[ModelConfig] = None) -> SimResult:
    model = model or ModelConfig()
    prio = PriorityConfig()
    loaded = _try_real_trace(cfg)
    if loaded is None:
        t, users, lengths = _synth_trace(cfg)
    else:
        t, users, lengths = loaded
    n = int(t.size)
    n_users = int(max(int(users.max()) + 1, cfg.n_users))
    last_seen = np.full(n_users, -1.0)
    rate = np.zeros(n_users)
    kv_epoch = np.zeros(n_users, dtype=np.int32)
    have_kv = np.ones(n_users, dtype=np.bool_)
    user_len = np.zeros(n_users, dtype=np.int64)
    tier = np.full(n_users, 1, dtype=np.int8)  # 0 gpu, 1 host
    for u, L in zip(users, lengths):
        user_len[int(u)] = max(user_len[int(u)], int(L))

    latency = np.zeros(n, dtype=np.float64)
    kind = np.zeros(n, dtype=np.int8)
    n_gpus = max(int(cfg.n_gpus), 1)
    gpu_free = np.zeros(n_gpus, dtype=np.float64)
    epoch = 0
    published = False
    queue = HighValueQueue(model, prio)
    n_sockets = max(1, int(np.ceil(n_gpus / max(int(cfg.gpus_per_socket), 1))))
    leftover = max(0, n_sockets * int(cfg.phys_cores_per_socket) - n_gpus * int(cfg.serve_cores))
    want = max(int(cfg.cpu_workers), int(n_gpus * cfg.cores_per_gpu))
    if cfg.isolate:
        workers = max(1, min(want, leftover or want))
    else:
        workers = max(1, want)
    if cfg.rebuild != "cpu":
        workers = max(int(cfg.cpu_workers), 1)
    cpu_free = np.zeros(workers)
    extra_ms = 0.0 if cfg.isolate else float(cfg.shared_core_p99_ms)
    extra_ms += float(cfg.isolated_p99_ms) * max(int(cfg.gpus_per_socket) - 1, 0)
    extra_ms += float(cfg.rebuild_tax_ms)
    dma_free = np.zeros(n_gpus, dtype=np.float64)

    def shard(uid: int) -> int:
        return int(uid) % n_gpus
    rebuilt = 0
    cover_t: List[float] = []
    cover_y: List[float] = []
    next_hour = users[(t >= cfg.publish_at) & (t < cfg.publish_at + cfg.horizon_s)]
    hour_counts = np.bincount(next_hour, minlength=n_users)
    hour_tot = max(int(hour_counts.sum()), 1)
    covered = np.zeros(n_users, dtype=np.bool_)
    t90 = float("inf")
    qos_budget = 0.0
    qos_win_end = cfg.publish_at + 1.0
    win_lat: List[float] = []

    def assign_tiers() -> None:
        order_u = np.argsort(-rate)
        cap = max(n_users // 8, 32)
        tier[:] = 1
        tier[order_u[:cap]] = 0

    def enqueue_all(at: float, order: str) -> None:
        if order == "random":
            rng = np.random.default_rng(cfg.seed + 17)
            order_u = rng.permutation(n_users)
            for u in order_u:
                if have_kv[u] and kv_epoch[u] < epoch:
                    queue.push_score(int(u), int(user_len[u]) or 128, rng.random())
            return
        if order == "oracle":
            for u in range(n_users):
                if have_kv[u] and kv_epoch[u] < epoch:
                    c = cpu_prefill_cost(int(user_len[u]) or 128, model, "measured")
                    queue.push_score(int(u), int(user_len[u]) or 128, hour_counts[u] / max(c, 1.0))
            return
        if order == "tier":
            assign_tiers()
            for u in range(n_users):
                if have_kv[u] and kv_epoch[u] < epoch:
                    boost = 8.0 if tier[u] == 0 else 1.0
                    r = float(rate[u]) if rate[u] > 0 else 1e-4
                    seen = float(last_seen[u]) if last_seen[u] >= 0 else at
                    queue.push(int(u), int(user_len[u]) or 128, r, seen, at, boost=boost)
            return
        if order == "value":
            for u in range(n_users):
                if have_kv[u] and kv_epoch[u] < epoch:
                    r = float(rate[u]) if rate[u] > 0 else 1e-4
                    seen = float(last_seen[u]) if last_seen[u] >= 0 else at
                    value = expected_requests(r, seen, at, at + prio.t_max_s, prio.tau_s)
                    queue.push_score(int(u), int(user_len[u]) or 128, value)
            return
        if order == "recency":
            for u in range(n_users):
                if have_kv[u] and kv_epoch[u] < epoch:
                    seen = float(last_seen[u]) if last_seen[u] >= 0 else -1e9
                    queue.push_score(int(u), int(user_len[u]) or 128, seen)
            return
        for u in range(n_users):
            if have_kv[u] and kv_epoch[u] < epoch:
                r = float(rate[u]) if rate[u] > 0 else 1e-4
                seen = float(last_seen[u]) if last_seen[u] >= 0 else at
                queue.push(int(u), int(user_len[u]) or 128, r, seen, at)

    def mark_green(u: int, at: float) -> None:
        nonlocal rebuilt, t90
        kv_epoch[u] = epoch
        rebuilt += 1
        if not covered[u]:
            covered[u] = True
            frac = float(hour_counts[covered].sum()) / hour_tot
            cover_t.append(at - cfg.publish_at)
            cover_y.append(frac)
            if frac >= 0.90 and not math.isfinite(t90):
                t90 = at - cfg.publish_at

    def schedule_cpu(at: float) -> None:
        for w in range(cpu_free.size):
            if cpu_free[w] > at + 1e-9:
                continue
            item = queue.pop()
            if item is None:
                return
            u, L, _ = item
            g = shard(u)
            finish = at + cpu_prefill_ms(L, model, cfg) / 1000.0
            ready = max(finish, float(dma_free[g])) + dma_ms(L, model, cfg) / 1000.0
            cpu_free[w] = finish
            dma_free[g] = ready
            mark_green(u, ready)

    def schedule_gpu_fixed(at: float) -> None:
        item = queue.pop()
        if item is None:
            return
        u, L, _ = item
        g = shard(u)
        start = max(at, float(gpu_free[g]))
        finish = start + gpu_prefill_ms(L, cfg) / 1000.0
        gpu_free[g] = finish
        mark_green(u, finish)

    def schedule_gpu_qos(at: float) -> None:
        nonlocal qos_budget
        if qos_budget <= 0.0:
            return
        item = queue.pop()
        if item is None:
            return
        u, L, _ = item
        g = shard(u)
        chunk = min(int(L), 256)
        cost = gpu_prefill_ms(chunk, cfg) / 1000.0
        start = max(at, float(gpu_free[g]))
        gpu_free[g] = start + cost
        qos_budget -= cost
        mark_green(u, start + cost)

    for i in range(n):
        arrive = float(t[i])
        u = int(users[i])
        L = int(lengths[i])
        if (not published) and arrive >= cfg.publish_at:
            epoch = 1
            published = True
            kv_epoch[:] = 0
            enqueue_all(cfg.publish_at, cfg.order)
            gpu_free[:] = np.maximum(gpu_free, cfg.publish_at)

        if published and cfg.rebuild == "cpu":
            guard = 0
            while guard < 10000:
                earliest = float(cpu_free.min())
                if earliest > arrive + 1e-12:
                    break
                n_before = rebuilt
                schedule_cpu(min(earliest, arrive))
                if rebuilt == n_before:
                    break
                guard += 1
        elif published and cfg.rebuild == "gpu":
            while queue and float(gpu_free.min()) <= arrive:
                schedule_gpu_fixed(float(gpu_free.min()))
        elif published and cfg.rebuild == "gpu_qos":
            if arrive >= qos_win_end:
                p99 = float(np.percentile(win_lat, 99)) if win_lat else 0.0
                if p99 > cfg.gpu_qos_headroom * cfg.slo_ms:
                    qos_budget *= 0.5
                else:
                    qos_budget = min(0.010, qos_budget + 0.001)
                win_lat = []
                qos_win_end = arrive + 1.0
            while queue and qos_budget > 0 and float(gpu_free.min()) <= arrive:
                schedule_gpu_qos(arrive)

        rate[u] = ewma_rate(float(rate[u]), float(last_seen[u]), arrive, prio.tau_s)
        last_seen[u] = arrive
        user_len[u] = max(user_len[u], L)

        green = published and kv_epoch[u] >= epoch
        g = shard(u)
        start = max(arrive, float(gpu_free[g]))
        wait = start - arrive
        exec_ms = cfg.append_ms
        if published and cfg.rebuild in ("gpu", "gpu_qos") and float(gpu_free[g]) > start:
            exec_ms *= 1.15 if cfg.rebuild == "gpu" else 1.05
        finish = start + exec_ms / 1000.0
        gpu_free[g] = finish
        latency[i] = (wait + exec_ms / 1000.0) * 1000.0 + extra_ms
        kind[i] = 1 if green else 0
        win_lat.append(latency[i])

        if published:
            if cfg.rebuild == "cpu":
                schedule_cpu(finish)
            elif cfg.rebuild == "gpu":
                schedule_gpu_fixed(finish)
            elif cfg.rebuild == "gpu_qos":
                schedule_gpu_qos(finish)

    after = t >= cfg.publish_at
    lat = latency[after]
    kn = kind[after]
    p50 = float(np.percentile(lat, 50)) if lat.size else 0.0
    p99 = float(np.percentile(lat, 99)) if lat.size else 0.0
    viol = float(np.mean(lat > cfg.slo_ms)) if lat.size else 0.0
    if not math.isfinite(t90):
        t90 = cfg.horizon_s
    return SimResult(
        policy=f"{cfg.rebuild}-{cfg.order}",
        latency_ms=lat,
        kind=kn,
        coverage_req=cover_y,
        coverage_t=cover_t,
        p50=p50,
        p99=p99,
        slo_violation=viol,
        green_frac=float(kn.mean()) if kn.size else 0.0,
        rebuilt=rebuilt,
        t90_s=float(t90),
        stats={
            "n_after": int(after.sum()),
            "qps": cfg.qps,
            "cpu_workers": int(cpu_free.size),
            "n_gpus": cfg.n_gpus,
            "cores_per_gpu": cfg.cores_per_gpu,
            "measured_cost": load_measured_cost(),
            "workers": int(cpu_free.size),
            "leftover_cores": leftover,
            "isolate": cfg.isolate,
            "cpu_kind": cfg.cpu_kind,
            "gpus_per_socket": cfg.gpus_per_socket,
            "rebuild_tax_ms": cfg.rebuild_tax_ms,
        },
    )


def _row(result: SimResult, rebuild: str, order: str) -> dict:
    return {
        "rebuild": rebuild,
        "order": order,
        "p50_ms": result.p50,
        "p99_ms": result.p99,
        "slo_violation": result.slo_violation,
        "green_frac": result.green_frac,
        "rebuilt": result.rebuilt,
        "t90_s": result.t90_s,
        "coverage_t": result.coverage_t[:: max(len(result.coverage_t) // 40, 1)]
        if result.coverage_t
        else [],
        "coverage_y": result.coverage_req[:: max(len(result.coverage_req) // 40, 1)]
        if result.coverage_req
        else [],
        "n_gpus": result.stats.get("n_gpus", 1),
        "cores_per_gpu": result.stats.get("cores_per_gpu", 8),
        "workers": result.stats.get("workers"),
        "leftover_cores": result.stats.get("leftover_cores"),
        "isolate": result.stats.get("isolate", True),
        "cpu_kind": result.stats.get("cpu_kind"),
        "gpus_per_socket": result.stats.get("gpus_per_socket"),
    }


def sweep(path: str, n_gpus: int = 1, cores_per_gpu: int = 8, horizon_s: float = 60.0) -> dict:
    model = ModelConfig()
    rows = []
    combos = [
        ("none", "score"),
        ("gpu", "random"),
        ("gpu", "score"),
        ("gpu_qos", "score"),
        ("cpu", "random"),
        ("cpu", "recency"),
        ("cpu", "value"),
        ("cpu", "score"),
        ("cpu", "tier"),
    ]
    for rebuild, order in combos:
        cfg = SimCfg(
            rebuild=rebuild,
            order=order,
            n_gpus=n_gpus,
            cores_per_gpu=cores_per_gpu,
            cpu_workers=max(8, n_gpus * cores_per_gpu),
            horizon_s=horizon_s,
        )
        result = simulate(cfg, model)
        rows.append(_row(result, rebuild, order))
    # 8-GPU extrapolation of the proposed method, using measured cost.
    if n_gpus == 1:
        for gpus, cores in ((2, 8), (8, 4), (8, 8)):
            cfg = SimCfg(
                rebuild="cpu",
                order="tier",
                n_gpus=gpus,
                cores_per_gpu=cores,
                cpu_workers=gpus * cores,
                horizon_s=horizon_s,
                n_users=4000 * max(gpus // 2, 1),
                n_req=20000 * max(gpus // 2, 1),
                qps=400.0 * gpus,
            )
            result = simulate(cfg, model)
            row = _row(result, "cpu", f"tier-{gpus}x{cores}")
            row["extrapolated"] = True
            rows.append(row)
    payload = {
        "schema": "cpu-dense-update-sim-v1",
        "measured_cost": load_measured_cost(),
        "rows": rows,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def _load_calib() -> dict:
    """Prefer a fitted measured_cost from a healthy node archive."""
    data = os.path.join(HERE, "data")
    best = None
    if os.path.isdir(data):
        for root, _, files in os.walk(data):
            if "measured_cost.json" in files and "throttled" not in root:
                path = os.path.join(root, "measured_cost.json")
                try:
                    payload = json.load(open(path))
                except (OSError, ValueError):
                    continue
                if payload.get("layers", 0) >= 5:
                    best = payload
    return best or load_measured_cost()


def sweep_scale(path: str, horizon_s: float = 600.0) -> dict:
    """1/2/4/8 GPU × cores/GPU × CPU kind × isolate, calibrated host model."""
    model = ModelConfig()
    calib = _load_calib()
    kinds = {
        "epyc7513": {"phys": 32, "users8": 19.0},
        "xeon6438y": {"phys": 32, "users8": 22.0},  # AVX-512 prior; gpu14 is throttled so not used to override.
    }
    # Override per-core rate from archive profiles when present.
    data = os.path.join(HERE, "data")
    if os.path.isdir(data):
        for root, _, files in os.walk(data):
            if "rebuild_profile.json" not in files or "throttled" in root or "partial" in root:
                continue
            probe = next((f for f in files if f.startswith("probe") and f.endswith(".json")), None)
            if probe:
                try:
                    if not json.load(open(os.path.join(root, probe))).get("healthy", True):
                        continue
                except (OSError, ValueError):
                    pass
            rows = json.load(open(os.path.join(root, "rebuild_profile.json"))).get("rows", [])
            fp = [r for r in rows if r.get("dtype") == "fp32" and r.get("length") == 1024]
            if not fp:
                continue
            r8 = min(fp, key=lambda r: abs(r["threads"] - 8))
            slug = os.path.basename(root)
            if "epyc" in slug:
                kinds["epyc7513"]["users8"] = float(r8["users_per_s"])
            if "xeon" in slug:
                kinds["xeon6438y"]["users8"] = float(r8["users_per_s"])
    rows = []
    for kind, spec in kinds.items():
        for n_gpus in (1, 2, 4, 8):
            gps = 4 if n_gpus >= 4 else n_gpus
            for cores in (2, 4, 8, 16):
                for isolate in (True, False):
                    leftover = spec["phys"] * max(1, n_gpus // gps) - n_gpus * 4
                    workers = min(n_gpus * cores, max(leftover, 1)) if isolate else n_gpus * cores
                    cfg = SimCfg(
                        rebuild="cpu",
                        order="tier",
                        n_gpus=n_gpus,
                        cores_per_gpu=cores,
                        cpu_workers=max(1, workers),
                        horizon_s=horizon_s,
                        n_users=1500 * n_gpus,
                        n_req=3000 * n_gpus,
                        qps=150.0 * n_gpus,
                        isolate=isolate,
                        gpus_per_socket=gps,
                        phys_cores_per_socket=spec["phys"],
                        cpu_kind=kind,
                        cpu_ms_scale=19.0 / max(spec["users8"], 1e-3),
                        shared_core_p99_ms=12.0 if kind.startswith("epyc") else 8.0,
                    )
                    result = simulate(cfg, model)
                    row = _row(result, "cpu", "tier")
                    row["cpu_kind"] = kind
                    row["users8"] = spec["users8"]
                    row["sweep"] = "scale"
                    rows.append(row)
    for kind, spec in kinds.items():
        for n_gpus in (1, 2, 4, 8):
            gps = 4 if n_gpus >= 4 else n_gpus
            leftover = spec["phys"] * max(1, n_gpus // gps) - n_gpus * 4
            workers = min(n_gpus * 8, max(leftover, 1))
            for order in ("score", "value", "recency", "random"):
                cfg = SimCfg(
                    rebuild="cpu",
                    order=order,
                    n_gpus=n_gpus,
                    cores_per_gpu=8,
                    cpu_workers=max(1, workers),
                    horizon_s=horizon_s,
                    n_users=1500 * n_gpus,
                    n_req=3000 * n_gpus,
                    qps=150.0 * n_gpus,
                    isolate=True,
                    gpus_per_socket=gps,
                    phys_cores_per_socket=spec["phys"],
                    cpu_kind=kind,
                    cpu_ms_scale=19.0 / max(spec["users8"], 1e-3),
                )
                result = simulate(cfg, model)
                row = _row(result, "cpu", order)
                row["cpu_kind"] = kind
                row["users8"] = spec["users8"]
                row["sweep"] = "order"
                rows.append(row)
    sim1 = next(
        (
            r
            for r in rows
            if r["n_gpus"] == 1
            and r["cores_per_gpu"] == 8
            and r.get("isolate")
            and r["cpu_kind"] == "epyc7513"
            and r.get("order") == "tier"
        ),
        None,
    )
    meas_p99 = None
    meas_rebuild = None
    try:
        from archive_load import load_summaries

        table = load_summaries()["table"]
        iso = (
            table.get("isolated-uva-remote*")
            or table.get("isolated-uva-remote")
            or table.get("isolated-uva*")
            or table.get("isolated-uva")
            or table.get("uva-base")
        )
        if iso:
            meas_p99 = iso.get("e2e_p99")
            meas_rebuild = iso.get("rebuild_users_per_s")
        shared = table.get("rb-shared")
        if shared and shared.get("d_e2e_p99") is not None:
            kinds["epyc7513"]["shared_core_p99_ms"] = float(shared["d_e2e_p99"])
    except Exception:
        pass
    payload = {
        "schema": "cpu-dense-update-scale-v1",
        "measured_cost": calib,
        "kinds": kinds,
        "horizon_s": horizon_s,
        "rows": rows,
        "calib_1gpu": {
            "sim_p99_ms": None if sim1 is None else sim1["p99_ms"],
            "sim_green_frac": None if sim1 is None else sim1["green_frac"],
            "sim_workers": None if sim1 is None else sim1.get("workers"),
            "measured_isolated_p99_ms": meas_p99,
            "measured_rebuild_users_per_s": meas_rebuild,
            "p99_note": "Sim P99 is append-only plus a host-isolation adder; measured is gather+H2D+ranker.",
            "error_1gpu_users8": None
            if meas_rebuild is None
            else abs(kinds["epyc7513"]["users8"] - meas_rebuild) / max(meas_rebuild, 1e-3),
        },
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "sim_data.json"))
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--cores-per-gpu", type=int, default=8)
    parser.add_argument("--horizon", type=float, default=60.0)
    parser.add_argument("--trace", default="")
    parser.add_argument("--scale", action="store_true")
    args = parser.parse_args()
    if args.scale:
        payload = sweep_scale(args.out, horizon_s=max(args.horizon, 120.0))
        print("scale rows", len(payload["rows"]))
        print("wrote", args.out)
        return
    payload = sweep(args.out, n_gpus=args.gpus, cores_per_gpu=args.cores_per_gpu, horizon_s=args.horizon)
    summary = {}
    for row in payload["rows"]:
        key = f"{row['rebuild']}/{row['order']}"
        summary[key] = {
            "p99": round(row["p99_ms"], 3),
            "green": round(row["green_frac"], 3),
            "t90": round(row["t90_s"], 2),
            "rebuilt": row["rebuilt"],
        }
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
