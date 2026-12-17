"""Target-node SKUs. Production plan is 2× EPYC 9684X + 8 GPUs, NPS4.

Interference adders are measured on EPYC 7513 (same Zen CCD/L3 split,
smaller L3). Applied conservatively: do not invent a Zen 4 / 3D V-Cache
speedup. One rebuild worker = one leftover CCD = 8 threads = one user.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Sku:
    name: str
    sockets: int
    ccds_per_socket: int
    cores_per_ccd: int
    l3_mb_per_ccd: float
    nps: int
    gpus: int
    serve_cores: int
    copy_cores: int
    users8: float
    d_p99_shared: float
    d_p99_same_ccd: float
    d_p99_other_ccd: float
    d_p99_bulk_2gbps: float
    d_p99_slotted: float
    d_p99_isolated: float
    kv_mib: float = 10.0

    @property
    def phys_per_socket(self) -> int:
        return self.ccds_per_socket * self.cores_per_ccd

    @property
    def ccds_per_numa(self) -> int:
        return self.ccds_per_socket // max(self.nps, 1)

    @property
    def gpus_per_socket(self) -> int:
        return self.gpus // max(self.sockets, 1)

    @property
    def rebuild_ccds(self) -> int:
        return self.sockets * self.ccds_per_socket - self.gpus

    @property
    def rebuild_ccds_per_gpu(self) -> int:
        return self.rebuild_ccds // max(self.gpus, 1)

    @property
    def workers_node(self) -> int:
        return self.rebuild_ccds

    def users_per_s_gpu(self) -> float:
        return self.users8 * self.rebuild_ccds_per_gpu

    def users_per_s_node(self) -> float:
        return self.users8 * self.workers_node

    def h2d_gbps_gpu(self) -> float:
        return self.users_per_s_gpu() * self.kv_mib * (1 << 20) / 1e9

    def h2d_tax_ms(self, slotted: bool) -> float:
        if slotted:
            return float(self.d_p99_slotted)
        return float(self.d_p99_bulk_2gbps) * (self.h2d_gbps_gpu() / 2.0)

    def to_dict(self) -> Dict:
        out = asdict(self)
        out.update(
            {
                "phys_per_socket": self.phys_per_socket,
                "ccds_per_numa": self.ccds_per_numa,
                "gpus_per_socket": self.gpus_per_socket,
                "rebuild_ccds": self.rebuild_ccds,
                "rebuild_ccds_per_gpu": self.rebuild_ccds_per_gpu,
                "workers_node": self.workers_node,
                "users_per_s_gpu": self.users_per_s_gpu(),
                "users_per_s_node": self.users_per_s_node(),
                "h2d_gbps_gpu": self.h2d_gbps_gpu(),
            }
        )
        return out


# 2× 9684X, 8 GPU, NPS4: 3 CCDs (24 cores) per GPU. Paper fig_8gpu_node.
EPYC_9684X = Sku(
    name="epyc9684x",
    sockets=2,
    ccds_per_socket=12,
    cores_per_ccd=8,
    l3_mb_per_ccd=96.0,
    nps=4,
    gpus=8,
    serve_cores=4,
    copy_cores=1,
    users8=15.49,
    d_p99_shared=0.815,
    d_p99_same_ccd=0.153,
    d_p99_other_ccd=0.028,
    d_p99_bulk_2gbps=0.126,
    d_p99_slotted=0.010,
    d_p99_isolated=0.048,
)

# Calibration host. Milan CCD here is 4 physical cores sharing L3.
EPYC_7513 = Sku(
    name="epyc7513",
    sockets=2,
    ccds_per_socket=8,
    cores_per_ccd=4,
    l3_mb_per_ccd=16.0,
    nps=2,
    gpus=2,
    serve_cores=4,
    copy_cores=1,
    users8=15.49,
    d_p99_shared=0.815,
    d_p99_same_ccd=0.153,
    d_p99_other_ccd=0.028,
    d_p99_bulk_2gbps=0.126,
    d_p99_slotted=0.010,
    d_p99_isolated=0.048,
)

SKUS = {EPYC_9684X.name: EPYC_9684X, EPYC_7513.name: EPYC_7513}


def get_sku(name: str) -> Sku:
    key = (name or "epyc9684x").lower().replace("-", "").replace("_", "")
    if key in SKUS:
        return SKUS[key]
    if "9684" in key:
        return EPYC_9684X
    if "7513" in key:
        return EPYC_7513
    raise KeyError(name)


def numa_local_bind(sku: Sku, worker_threads: int) -> Dict:
    """What pin_workers_local() does on one GPU NPS4 node (3 CCDs).

    Physical cores 0..24 of that NUMA: CCD0=0-7 (serve), CCD1=8-15, CCD2=16-23.
    reserve_serve=4 keeps 0-3. Workers take the next N cores, so they walk
    onto CCD0 leftover + CCD1 + CCD2.
    """
    cores = list(range(sku.ccds_per_numa * sku.cores_per_ccd))
    serve = cores[: sku.serve_cores]
    pool = cores[sku.serve_cores :]
    workers = pool[: max(int(worker_threads), 1)]
    serve_ccd = set(cores[: sku.cores_per_ccd])
    stolen = [c for c in workers if c in serve_ccd]
    rebuild_ccds = []
    for ccd in range(sku.ccds_per_numa):
        members = cores[ccd * sku.cores_per_ccd : (ccd + 1) * sku.cores_per_ccd]
        if any(c in workers for c in members):
            rebuild_ccds.append(ccd)
    return {
        "numa_cores": cores,
        "serve": serve,
        "workers": workers,
        "serve_ccd_cores_stolen": stolen,
        "rebuild_ccds_touched": rebuild_ccds,
        "shares_serve_l3": bool(stolen),
    }


def virtual_node_map(sku: Sku) -> List[Dict]:
    """GPU i owns NUMA quadrant i: 1 serve CCD + leftover rebuild CCDs."""
    rows = []
    for gpu in range(sku.gpus):
        sock = gpu // sku.gpus_per_socket
        quad = gpu % sku.gpus_per_socket
        base_ccd = sock * sku.ccds_per_socket + quad * sku.ccds_per_numa
        serve_ccd = base_ccd
        rebuild = [base_ccd + k for k in range(1, sku.ccds_per_numa)]
        rows.append(
            {
                "gpu": gpu,
                "socket": sock,
                "numa": sock * sku.nps + quad,
                "serve_ccd": serve_ccd,
                "rebuild_ccds": rebuild,
                "serve_cores": list(range(serve_ccd * sku.cores_per_ccd, serve_ccd * sku.cores_per_ccd + sku.serve_cores)),
                "copy_core": serve_ccd * sku.cores_per_ccd + sku.serve_cores,
            }
        )
    return rows
