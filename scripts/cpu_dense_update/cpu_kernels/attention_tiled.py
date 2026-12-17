"""Tiled causal HSTU attention: C++ kernel with a vectorized Python fallback.

The official `hstu_mha_cpu` is a dummy. The PyTorch reference pads every
sequence to max_len and materializes B×H×L×L scores. At L=8192 that is a
gigabyte-scale temporary per batch item.

Both backends here keep extra memory at O(H · Br · L):
  score = silu(alpha * Q_tile @ K_prefix^T) / max_seq_len
  out   = score @ V_prefix   (causal mask inside the tile)
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

HERE = os.path.abspath(os.path.dirname(__file__))
CPP_SRC = os.path.join(HERE, "cpp", "hstu_attn_cpu.cpp")

_EXT = None
_EXT_ERROR = ""


def _so_path() -> str:
    host = os.uname().nodename.split(".")[0]
    directory = os.path.join("/tmp", f"cdu_kernels_{host}")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, "hstu_attn_cpu.so")


def _compile_manual() -> str:
    """g++ a standalone .so. Reuses it when newer than the source."""
    so = _so_path()
    if os.path.isfile(so) and os.path.getmtime(so) >= os.path.getmtime(CPP_SRC):
        return so
    import subprocess

    import sys

    conda_lib = os.path.join(sys.prefix, "lib")
    cmd = [
        "g++",
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-fopenmp",
        "-march=native",
        CPP_SRC,
        "-o",
        so,
        "-fopenmp",
        f"-L{conda_lib}",
        "-Wl,-rpath," + conda_lib,
        "-Wl,--no-as-needed",
        "-lmkl_intel_lp64",
        "-lmkl_sequential",
        "-lmkl_core",
        "-lpthread",
        "-lm",
        "-ldl",
    ]
    for name in ("libmkl_sequential.so", "libmkl_core.so", "libmkl_intel_lp64.so"):
        if not os.path.isfile(os.path.join(conda_lib, name)):
            raise FileNotFoundError(os.path.join(conda_lib, name))
    subprocess.check_call(cmd)
    return so


class _CApi:
    def __init__(self, so_path: str) -> None:
        import ctypes

        self._lib = ctypes.CDLL(so_path)
        self._fn = self._lib.hstu_tiled_attn_f32
        self._fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        self._fn.restype = ctypes.c_int
        self._isa = self._lib.hstu_tiled_attn_isa
        self._isa.restype = ctypes.c_char_p
        self._reset = self._lib.hstu_attn_stats_reset
        self._reset.argtypes = [ctypes.c_int64]
        self._reset.restype = None
        self._read = self._lib.hstu_attn_stats_read
        self._read.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        self._read.restype = None
        self._score = self._lib.hstu_score_op_f32
        self._score.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
        self._score.restype = ctypes.c_int

    def isa(self) -> str:
        raw = self._isa()
        return raw.decode() if raw else "unknown"

    def reset_stats(self, profile: bool = True) -> None:
        self._reset(1 if profile else 0)

    def read_stats(self) -> dict:
        import ctypes

        buf = (ctypes.c_int64 * 8)()
        self._read(buf)
        return {
            "keep": int(buf[0]),
            "window_zeroed": int(buf[1]),
            "skip_window": int(buf[2]),
            "skip_future": int(buf[3]),
            "ns_pack": int(buf[4]),
            "ns_qk": int(buf[5]),
            "ns_silu": int(buf[6]),
            "ns_av": int(buf[7]),
        }

    def score_op(self, x: torch.Tensor, inv: float, op: int, repeats: int = 1) -> None:
        if x.dim() != 2:
            raise ValueError("score_op wants [rows, cols]")
        x = x.contiguous()
        rc = self._score(
            x.data_ptr(),
            int(x.size(0)),
            int(x.size(1)),
            int(x.size(1)),
            float(inv),
            int(op),
            int(repeats),
        )
        if rc != 0:
            raise RuntimeError(f"hstu_score_op_f32 returned {rc}")

    def tiled_hstu_attn_packed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offsets: torch.Tensor,
        alpha: float,
        max_seq_len: int,
        max_attn_len: int = 0,
        contextual_seq_len: int = 0,
        num_targets: Optional[torch.Tensor] = None,
        schedule: int = 0,
    ) -> torch.Tensor:
        out = torch.empty_like(v)
        tgt_ptr = 0
        if num_targets is not None:
            num_targets = num_targets.to(dtype=torch.int64, device="cpu").contiguous()
            tgt_ptr = int(num_targets.data_ptr())
        rc = self._fn(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            offsets.data_ptr(),
            int(offsets.numel()) - 1,
            int(q.size(1)),
            int(q.size(2)),
            int(v.size(2)),
            float(alpha),
            int(max_seq_len),
            int(max_attn_len),
            int(contextual_seq_len),
            tgt_ptr,
            int(schedule),
        )
        if rc != 0:
            raise RuntimeError(f"hstu_tiled_attn_f32 returned {rc}")
        return out


def _try_load_ext():
    global _EXT, _EXT_ERROR
    if _EXT is not None or _EXT_ERROR:
        return _EXT
    try:
        _EXT = _CApi(_compile_manual())
    except Exception as exc:  # pragma: no cover - compile environment
        _EXT = None
        _EXT_ERROR = f"{type(exc).__name__}: {exc}"
    return _EXT


def cpp_backend():
    return _try_load_ext()


def backend_name() -> str:
    ext = _try_load_ext()
    if ext is not None:
        isa = ext.isa() if hasattr(ext, "isa") else "cpp"
        return f"cpp-tiled-{isa}"
    return "python-tiled"


def _remap_ids(pos: torch.Tensor, length: int, contextual: int, n_tgt: int) -> torch.Tensor:
    ids = pos
    if contextual > 0:
        ids = torch.clamp(ids - contextual + 1, min=0)
    if n_tgt > 0 or contextual > 0:
        max_id = length - (contextual if contextual else 0) + (1 if contextual else 0) - n_tgt
        ids = torch.clamp(ids, max=max_id)
    return ids


def tiled_hstu_attn_python(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    alpha: float,
    max_seq_len: int,
    br: int = 64,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    num_targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Packed [T, H, D] Python fallback. No L×L allocation."""
    if q.dim() != 3:
        raise ValueError("q/k/v must be packed [T, H, D]")
    out = torch.empty_like(v)
    inv = 1.0 / float(max_seq_len)
    batch = int(offsets.numel()) - 1
    for b in range(batch):
        start = int(offsets[b])
        end = int(offsets[b + 1])
        length = end - start
        if length <= 0:
            continue
        n_tgt = 0 if num_targets is None else int(num_targets[b])
        qb = q[start:end].transpose(0, 1).contiguous()  # [H, L, D]
        kb = k[start:end].transpose(0, 1).contiguous()
        vb = v[start:end].transpose(0, 1).contiguous()
        pieces = []
        for i0 in range(0, length, br):
            i1 = min(i0 + br, length)
            qt = qb[:, i0:i1, :]
            kt = kb[:, :i1, :]
            vt = vb[:, :i1, :]
            scores = torch.matmul(qt, kt.transpose(-1, -2)) * alpha
            scores = F.silu(scores) * inv
            rows = torch.arange(i0, i1, device=q.device)
            cols = torch.arange(i1, device=q.device)
            ri = _remap_ids(rows, length, contextual_seq_len, n_tgt).view(1, -1, 1)
            ci = _remap_ids(cols, length, contextual_seq_len, n_tgt).view(1, 1, -1)
            dist = ri - ci
            keep = (dist > 0) | (ri == ci)
            if max_attn_len > 0:
                keep = keep & (dist <= max_attn_len)
            if contextual_seq_len > 0:
                max_id = length - contextual_seq_len + 1 - n_tgt
                keep = keep | ((ri == 0) & (ci < max_id))
            scores = scores.masked_fill(~keep, 0)
            pieces.append(torch.matmul(scores, vt))
        out[start:end] = torch.cat(pieces, dim=1).transpose(0, 1)
    return out


FLAG_NOPACK = 1 << 8
FLAG_SCALAR_SILU = 1 << 9
FLAG_ALWAYS_MASK = 1 << 10
FLAG_PACKONCE = 1 << 11


_TILE_CODE = {"64": 0, "128": 1, "256": 2, "512": 3}


def _schedule_code(schedule: str) -> int:
    key = (schedule or "skip").lower()
    tile_bits = 0
    if key.startswith("tile"):
        tile_bits = _TILE_CODE[key[4:]] << 16
        key = "skip"
    if key in ("skip", "hstu", "ours"):
        return 0 | tile_bits
    if key in ("dense", "llm"):
        return 1 | tile_bits
    if key in ("nopack", "no_pack", "strided"):
        return 0 | FLAG_NOPACK | tile_bits
    if key in ("scalar", "scalar_silu"):
        return 0 | FLAG_SCALAR_SILU | tile_bits
    if key in ("maskall", "always_mask"):
        return 0 | FLAG_ALWAYS_MASK | tile_bits
    if key in ("l2", "packonce"):
        return 0 | (_TILE_CODE["256"] << 16) | FLAG_PACKONCE
    raise ValueError(f"unknown attention schedule {schedule}")


def score_op(x: torch.Tensor, inv: float, op: str, repeats: int = 1) -> None:
    ext = _try_load_ext()
    if ext is None:
        raise RuntimeError(_EXT_ERROR or "cpp kernel missing")
    code = {"silu": 0, "silu_scalar": 1, "softmax": 2}[op]
    ext.score_op(x, inv, code, repeats)


def tiled_hstu_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    alpha: float,
    max_seq_len: int,
    prefer: str = "auto",
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    num_targets: Optional[torch.Tensor] = None,
    schedule: str = "skip",
) -> torch.Tensor:
    q = q.contiguous().float()
    k = k.contiguous().float()
    v = v.contiguous().float()
    offsets = offsets.to(dtype=torch.int64, device="cpu").contiguous()
    tgt = None
    if num_targets is not None:
        tgt = num_targets.to(dtype=torch.int64, device="cpu").contiguous()
    if prefer != "python":
        ext = _try_load_ext()
        if ext is not None:
            return ext.tiled_hstu_attn_packed(
                q,
                k,
                v,
                offsets,
                float(alpha),
                int(max_seq_len),
                int(max_attn_len),
                int(contextual_seq_len),
                tgt,
                _schedule_code(schedule),
            )
    return tiled_hstu_attn_python(
        q,
        k,
        v,
        offsets,
        float(alpha),
        int(max_seq_len),
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        num_targets=tgt,
    )


def tiled_hstu_attn_dense(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: torch.Tensor,
    alpha: float,
    max_seq_len: Optional[int] = None,
    prefer: str = "auto",
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    num_targets: Optional[torch.Tensor] = None,
    schedule: str = "skip",
) -> torch.Tensor:
    """q/k/v: [B, H, L, D]. Packs, calls the jagged kernel, then unpacks."""
    batch, heads, length, dim = q.shape
    dim_v = v.shape[-1]
    lengths = lengths.to(dtype=torch.int64, device="cpu")
    if max_seq_len is None:
        max_seq_len = int(length)
    if torch.all(lengths == length):
        packed_q = q.permute(0, 2, 1, 3).reshape(batch * length, heads, dim).contiguous()
        packed_k = k.permute(0, 2, 1, 3).reshape(batch * length, heads, dim).contiguous()
        packed_v = v.permute(0, 2, 1, 3).reshape(batch * length, heads, dim_v).contiguous()
        offsets = torch.arange(0, (batch + 1) * length, length, dtype=torch.int64)
        packed = tiled_hstu_attn(
            packed_q,
            packed_k,
            packed_v,
            offsets,
            alpha,
            max_seq_len,
            prefer,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            num_targets=num_targets,
            schedule=schedule,
        )
        return packed.view(batch, length, heads, dim_v).permute(0, 2, 1, 3).contiguous()

    pieces_q, pieces_k, pieces_v = [], [], []
    offs = [0]
    for b in range(batch):
        lb = int(lengths[b])
        pieces_q.append(q[b, :, :lb].transpose(0, 1))
        pieces_k.append(k[b, :, :lb].transpose(0, 1))
        pieces_v.append(v[b, :, :lb].transpose(0, 1))
        offs.append(offs[-1] + lb)
    packed = tiled_hstu_attn(
        torch.cat(pieces_q, dim=0),
        torch.cat(pieces_k, dim=0),
        torch.cat(pieces_v, dim=0),
        torch.tensor(offs, dtype=torch.int64),
        alpha,
        max_seq_len,
        prefer,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        num_targets=num_targets,
        schedule=schedule,
    )
    out = q.new_zeros(batch, heads, length, dim_v)
    cursor = 0
    for b in range(batch):
        lb = int(lengths[b])
        out[b, :, :lb] = packed[cursor : cursor + lb].transpose(0, 1)
        cursor += lb
    return out


def reference_hstu_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lengths: torch.Tensor,
    alpha: float,
    max_seq_len: int,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    num_targets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Small-L oracle. Materializes scores; tests only."""
    scores = torch.einsum("bhld,bhmd->bhlm", q, k) * alpha
    scores = F.silu(scores) / float(max_seq_len)
    batch, _, length, _ = q.shape
    rows = torch.arange(length, device=q.device).view(1, 1, length, 1)
    cols = torch.arange(length, device=q.device).view(1, 1, 1, length)
    keep = torch.zeros(batch, 1, length, length, dtype=torch.bool, device=q.device)
    for b in range(batch):
        lb = int(lengths[b])
        n_tgt = 0 if num_targets is None else int(num_targets[b])
        rr = _remap_ids(torch.arange(length, device=q.device), lb, contextual_seq_len, n_tgt)
        cc = _remap_ids(torch.arange(length, device=q.device), lb, contextual_seq_len, n_tgt)
        dist = rr.view(-1, 1) - cc.view(1, -1)
        valid = (dist > 0) | (rr.view(-1, 1) == cc.view(1, -1))
        if max_attn_len > 0:
            valid = valid & (dist <= max_attn_len)
        if contextual_seq_len > 0:
            max_id = lb - contextual_seq_len + 1 - n_tgt
            valid = valid | ((rr.view(-1, 1) == 0) & (cc.view(1, -1) < max_id))
        valid = valid & (cols.view(length) < lb)
        keep[b, 0] = valid
    scores = scores.masked_fill(~keep, 0)
    return torch.einsum("bhlm,bhmd->bhld", scores, v)
