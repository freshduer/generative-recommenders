"""GPU-local NUMA pinning, reserved serve cores, optional Intel RDT."""

from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple


def numa_cpus(node: int) -> List[int]:
    path = f"/sys/devices/system/node/node{node}/cpulist"
    if not os.path.isfile(path):
        return []
    cpus: List[int] = []
    text = open(path).read().strip()
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            cpus.extend(range(int(lo), int(hi) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def gpu_numa(device_index: int) -> Optional[int]:
    """Best-effort GPU → NUMA mapping via nvidia-smi or sysfs."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        out = ""
    if out:
        for line in out.splitlines():
            if not line.startswith(f"GPU{device_index}") and not line.startswith(
                f"GPU{device_index}\t"
            ):
                # nvidia-smi prints "GPU0\t X \tSYS ..."
                if not line.startswith(f"GPU{device_index}"):
                    continue
            parts = line.split()
            # Look for a lone integer NUMA node among the trailing fields.
            for token in reversed(parts):
                if token.isdigit():
                    return int(token)
            break
    # Fall back: even GPUs on node 0, odd on node 1 when two nodes exist.
    node0 = numa_cpus(0)
    node1 = numa_cpus(1)
    if node0 and node1:
        return int(device_index) % 2
    if node0:
        return 0
    return None


def compact_cpus(cpus: Sequence[int]) -> str:
    ordered = sorted(int(c) for c in cpus)
    if not ordered:
        return ""
    ranges: List[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = cpu
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def allowed_cpus() -> List[int]:
    """Cpuset visible to this process (Slurm cgroup, if any)."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("Cpus_allowed_list:"):
                    text = line.split(":", 1)[1].strip()
                    out: List[int] = []
                    for part in text.split(","):
                        if "-" in part:
                            lo, hi = part.split("-")
                            out.extend(range(int(lo), int(hi) + 1))
                        elif part:
                            out.append(int(part))
                    return out
    except OSError:
        pass
    try:
        return sorted(os.sched_getaffinity(0))
    except (OSError, AttributeError):
        return []


def physical_gpu_index(logical: int = 0) -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        return int(logical)
    parts = [p.strip() for p in vis.split(",") if p.strip()]
    if not parts:
        return int(logical)
    idx = min(max(int(logical), 0), len(parts) - 1)
    token = parts[idx]
    return int(token) if token.isdigit() else idx


def physical_first(cpus: Sequence[int]) -> List[int]:
    """Prefer the low half of a node's CPU list (physical cores on this box)."""
    if not cpus:
        return []
    lo = min(cpus)
    physical = [c for c in cpus if c < lo + 64]
    return physical or list(cpus)


def pin_current(cpus: Sequence[int]) -> bool:
    if not cpus:
        return False
    try:
        os.sched_setaffinity(0, set(int(c) for c in cpus))
        return True
    except (OSError, AttributeError):
        return False


def split_socket_cpus(
    node: int,
    n_workers: int,
    reserve_serve: int,
) -> Tuple[List[int], List[int]]:
    """Return (worker_cpus, reserved_serve_cpus) on `node`."""
    physical = physical_first(numa_cpus(int(node)))
    if not physical:
        return [], []
    reserve = max(int(reserve_serve), 0)
    reserve = min(reserve, max(len(physical) - 1, 0))
    serve = physical[:reserve]
    pool = physical[reserve:]
    workers = pool[: max(int(n_workers), 1)]
    return workers, serve


def pin_workers_local(
    device_index: int,
    n_threads: int,
    reserve_serve: int = 4,
    numa_override: Optional[int] = None,
) -> List[int]:
    """Pin this thread to GPU-local physical cores, leaving serve cores free."""
    node = numa_override
    if node is None:
        node = gpu_numa(int(device_index))
    if node is None:
        return []
    workers, _ = split_socket_cpus(int(node), int(n_threads), int(reserve_serve))
    pin_current(workers)
    return workers


def set_sched_idle() -> bool:
    """Drop rebuild threads to SCHED_IDLE so serve threads win the CPU."""
    try:
        # 5 == SCHED_IDLE on Linux.
        os.sched_setscheduler(0, 5, os.sched_param(0))
        return True
    except (OSError, AttributeError, ValueError):
        return False


def _hex_mask(ways: int, total: int) -> str:
    ways = max(1, min(int(ways), int(total)))
    return format((1 << ways) - 1, "x")


def apply_rdt(
    name: str = "cpu_dense_rebuild",
    l3_ways: Optional[int] = None,
    mba_pct: Optional[int] = None,
    cpus: Optional[Sequence[int]] = None,
) -> bool:
    """Best-effort Intel RDT isolation. No-ops without resctrl permission."""
    root = "/sys/fs/resctrl"
    if not os.path.isdir(root):
        return False
    try:
        path = os.path.join(root, name)
        os.makedirs(path, exist_ok=True)
        if cpus:
            cpus_list = os.path.join(path, "cpus_list")
            if os.path.isfile(cpus_list):
                with open(cpus_list, "w") as handle:
                    handle.write(",".join(str(int(c)) for c in cpus))
        schemata_parts = []
        info_l3 = os.path.join(root, "info", "L3", "cbm_mask")
        if l3_ways and os.path.isfile(info_l3):
            raw = open(info_l3).read().strip()
            total = bin(int(raw, 16)).count("1") or 16
            mask = _hex_mask(int(l3_ways), total)
            # Two sockets is the common case on this box.
            nodes = []
            for node in range(8):
                if os.path.isdir(f"/sys/devices/system/node/node{node}"):
                    nodes.append(node)
            if not nodes:
                nodes = [0]
            schemata_parts.append("L3:" + ";".join(f"{n}={mask}" for n in nodes))
        if mba_pct is not None and os.path.isdir(os.path.join(root, "info", "MB")):
            pct = max(10, min(int(mba_pct), 100))
            nodes = []
            for node in range(8):
                if os.path.isdir(f"/sys/devices/system/node/node{node}"):
                    nodes.append(node)
            if not nodes:
                nodes = [0]
            schemata_parts.append("MB:" + ";".join(f"{n}={pct:02d}" for n in nodes))
        if schemata_parts:
            with open(os.path.join(path, "schemata"), "w") as handle:
                handle.write("\n".join(schemata_parts) + "\n")
        return True
    except OSError:
        return False


def l3_way_masks(rebuild_ways: int, total_ways: int = 15) -> Tuple[int, int]:
    """Non-overlapping contiguous CBM: rebuild gets low ways, serve the rest."""
    total = max(int(total_ways), 3)
    rebuild = max(1, min(int(rebuild_ways), total - 2))
    serve = total - rebuild
    rebuild_mask = (1 << rebuild) - 1
    serve_mask = ((1 << serve) - 1) << rebuild
    return serve_mask, rebuild_mask


def apply_l3_split(
    serve_cpus: Optional[Sequence[int]] = None,
    rebuild_cpus: Optional[Sequence[int]] = None,
    rebuild_ways: int = 4,
    mba_pct: Optional[int] = 60,
    total_ways: int = 15,
) -> bool:
    """Write complementary CAT masks. No-ops if resctrl is missing or unmounted."""
    root = "/sys/fs/resctrl"
    if not os.path.isdir(root) or not os.path.isfile(os.path.join(root, "schemata")):
        return False
    serve_mask, rebuild_mask = l3_way_masks(rebuild_ways, total_ways)
    nodes = [n for n in range(8) if os.path.isdir(f"/sys/devices/system/node/node{n}")]
    if not nodes:
        nodes = [0]
    l3_serve = "L3:" + ";".join(f"{n}={serve_mask:x}" for n in nodes)
    l3_rebuild = "L3:" + ";".join(f"{n}={rebuild_mask:x}" for n in nodes)
    mb = None
    if mba_pct is not None and os.path.isdir(os.path.join(root, "info", "MB")):
        pct = max(10, min(int(mba_pct), 100))
        mb = "MB:" + ";".join(f"{n}={pct:02d}" for n in nodes)
    try:
        for name, cpus, l3, extra in (
            ("serve", serve_cpus, l3_serve, None),
            ("rebuild", rebuild_cpus, l3_rebuild, mb),
        ):
            path = os.path.join(root, name)
            os.makedirs(path, exist_ok=True)
            if cpus and os.path.isfile(os.path.join(path, "cpus_list")):
                with open(os.path.join(path, "cpus_list"), "w") as handle:
                    handle.write(",".join(str(int(c)) for c in cpus))
            body = l3 if extra is None else f"{l3}\n{extra}"
            with open(os.path.join(path, "schemata"), "w") as handle:
                handle.write(body + "\n")
        return True
    except OSError:
        return False


# Back-compat shim used by older callers.
def pin_to_numa(node: Optional[int], n_threads: int) -> List[int]:
    if node is None:
        return []
    workers, _ = split_socket_cpus(int(node), int(n_threads), reserve_serve=0)
    pin_current(workers)
    return workers


def parse_cpu_list(text: str) -> List[int]:
    cpus: List[int] = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def cpu_slug(model: Optional[str] = None) -> str:
    text = (model or cpu_model()).lower()
    if "epyc" in text:
        for token in text.replace("-", " ").split():
            if token.isdigit():
                return f"epyc{token}"
        return "epyc"
    if "xeon" in text:
        for token in text.replace("(", " ").replace(")", " ").replace("-", " ").split():
            if any(ch.isdigit() for ch in token) and any(ch.isalpha() for ch in token):
                return "xeon" + token.lower()
        return "xeon"
    compact = "".join(ch if ch.isalnum() else "" for ch in text)[:24]
    return compact or "cpu"


def smt_sibling(cpu: int) -> Optional[int]:
    path = f"/sys/devices/system/cpu/cpu{int(cpu)}/topology/thread_siblings_list"
    try:
        sibs = parse_cpu_list(open(path).read().strip())
    except OSError:
        return None
    others = [c for c in sibs if c != int(cpu)]
    return others[0] if others else None


def llc_groups(cpus: Optional[Sequence[int]] = None) -> List[List[int]]:
    """CPUs that share an L3 (CCD on EPYC, tile/socket on Xeon)."""
    allowed = set(int(c) for c in (cpus if cpus is not None else allowed_cpus()))
    seen = set()
    groups: List[List[int]] = []
    for cpu in sorted(allowed):
        if cpu in seen:
            continue
        path = f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
        try:
            members = parse_cpu_list(open(path).read().strip())
        except OSError:
            members = [cpu]
        members = [c for c in members if c in allowed]
        if not members:
            members = [cpu]
        seen.update(members)
        groups.append(sorted(members))
    return groups


def _physical_in(cpus: Sequence[int]) -> List[int]:
    return physical_first(cpus)


def rebuild_layout(physical_gpu: int, n_serve: int = 4) -> Dict:
    """Serve stays inside one L3 group; rebuild never enters that group or its SMT."""
    allowed = allowed_cpus()
    allowed_set = set(allowed)
    node = gpu_numa(int(physical_gpu))
    if node is None:
        node = 0
    forced = os.environ.get("CDU_SERVE_NUMA", "").strip()
    if forced == "auto":
        owned = {n: len(_physical_in([c for c in numa_cpus(n) if c in allowed_set])) for n in range(8) if numa_cpus(n)}
        node = max(owned, key=owned.get) if owned else node
    elif forced.isdigit():
        node = int(forced)
    local = [c for c in numa_cpus(node) if c in allowed_set]
    if not local:
        # Slurm cpuset may be the other socket than the GPU. Use what we have.
        local = list(allowed)
        for other in range(8):
            cand = [c for c in numa_cpus(other) if c in allowed_set]
            if cand:
                node = other
                local = cand
                break
    local_phys = _physical_in(local) or list(allowed)
    groups = llc_groups(allowed)
    local_set = set(local)
    local_groups = [g for g in groups if any(c in local_set for c in g)]
    remote_groups = [g for g in groups if g not in local_groups]

    def phys_of(group: Sequence[int]) -> List[int]:
        return [c for c in _physical_in(group) if c in allowed_set]

    serve_group = next((g for g in local_groups if len(phys_of(g)) >= 2), local_groups[0] if local_groups else local)
    serve_phys = phys_of(serve_group) or local_phys[: max(int(n_serve), 1)]
    n_serve = min(max(int(n_serve), 1), max(len(serve_phys) - 0, 1), 4)
    # Keep one physical core in the serve LLC for copy if the group is large.
    if len(serve_phys) > n_serve + 1:
        serve = serve_phys[:n_serve]
        copy_core = serve_phys[n_serve]
        same_ccd = serve_phys[n_serve + 1 :]
    elif len(serve_phys) > n_serve:
        serve = serve_phys[:n_serve]
        copy_core = serve_phys[n_serve]
        same_ccd = []
    else:
        serve = serve_phys[: max(len(serve_phys), 1)] or local_phys[:1]
        leftover_local = [c for c in local_phys if c not in serve]
        copy_core = leftover_local[0] if leftover_local else (serve[-1] if serve else (local_phys[0] if local_phys else 0))
        same_ccd = leftover_local[1:]
    serve_smt = []
    for cpu in serve:
        sib = smt_sibling(cpu)
        if sib is not None and sib in allowed_set:
            serve_smt.append(sib)
    forbidden = set(serve) | set(serve_smt) | {copy_core}
    other_ccd = []
    for group in local_groups:
        if group == serve_group:
            continue
        for cpu in phys_of(group):
            if cpu not in forbidden:
                other_ccd.append(cpu)
    remote = []
    for group in remote_groups:
        for cpu in phys_of(group):
            if cpu not in forbidden:
                remote.append(cpu)
    if not other_ccd:
        other_ccd = [c for c in local_phys if c not in forbidden]
    disjoint = other_ccd[:24] or same_ccd[:24]
    disjoint8 = disjoint[:8]
    shared = (serve + [c for c in (same_ccd + other_ccd) if c not in serve])[:24]
    return {
        "physical_gpu": int(physical_gpu),
        "numa": int(node),
        "cpu_model": cpu_model(),
        "cpu_slug": cpu_slug(),
        "allowed": compact_cpus(sorted(allowed_set)),
        "serve": compact_cpus(serve),
        "serve_list": serve,
        "copy_core": int(copy_core),
        "serve_smt": compact_cpus(serve_smt),
        "same_ccd": compact_cpus(same_ccd),
        "other_ccd": compact_cpus(other_ccd),
        "disjoint": {"cpus": compact_cpus(disjoint), "threads": max(len(disjoint), 1)},
        "disjoint8": {"cpus": compact_cpus(disjoint8), "threads": max(len(disjoint8), 1)},
        "same_ccd_spec": {"cpus": compact_cpus(same_ccd), "threads": max(len(same_ccd), 1)} if same_ccd else {"cpus": "", "threads": 0},
        "other_ccd_spec": {"cpus": compact_cpus(other_ccd[:24]), "threads": max(min(len(other_ccd), 24), 1)} if other_ccd else {"cpus": "", "threads": 0},
        "shared": {"cpus": compact_cpus(shared), "threads": max(len(shared), 1)},
        "smt": {"cpus": compact_cpus(serve_smt), "threads": max(len(serve_smt), 1)} if serve_smt else {"cpus": "", "threads": 0},
        "remote": {"cpus": compact_cpus(remote[:24]), "threads": max(min(len(remote), 24), 1)} if len(remote) >= 4 else {"cpus": "", "threads": 0},
        "llc_groups": [compact_cpus(g) for g in groups],
    }
