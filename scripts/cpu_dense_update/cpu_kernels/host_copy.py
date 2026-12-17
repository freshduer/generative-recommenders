"""ctypes wrapper for cpp/host_copy.cpp (row gather / bulk copy, optional NT stores)."""

from __future__ import annotations

import ctypes
import os
import subprocess

import torch

HERE = os.path.abspath(os.path.dirname(__file__))
SRC = os.path.join(HERE, "cpp", "host_copy.cpp")


def _so_path() -> str:
    host = os.uname().nodename.split(".")[0]
    directory = os.path.join("/tmp", f"cdu_kernels_{host}")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, "host_copy.so")

_LIB = None


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so = _so_path()
    if not (os.path.isfile(so) and os.path.getmtime(so) >= os.path.getmtime(SRC)):
        subprocess.check_call(
            [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-fopenmp",
                "-march=native",
                SRC,
                "-o",
                so,
            ]
        )
    lib = ctypes.CDLL(so)
    lib.host_gather_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.host_gather_rows.restype = ctypes.c_int
    lib.host_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int]
    lib.host_copy.restype = ctypes.c_int
    lib.host_flush.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.host_flush.restype = None
    _LIB = lib
    return lib


def gather_rows(table: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, nt: bool, threads: int) -> None:
    assert table.is_contiguous() and out.is_contiguous() and ids.dtype == torch.int64
    row_bytes = table.shape[1] * table.element_size()
    rc = _lib().host_gather_rows(
        table.data_ptr(), ids.data_ptr(), ids.numel(), row_bytes, out.data_ptr(), int(nt), int(threads)
    )
    if rc != 0 and nt:
        rc = _lib().host_gather_rows(
            table.data_ptr(), ids.data_ptr(), ids.numel(), row_bytes, out.data_ptr(), 0, int(threads)
        )
    if rc != 0:
        raise RuntimeError(f"host_gather_rows rc={rc}")


def copy(dst: torch.Tensor, src: torch.Tensor, nt: bool, threads: int) -> None:
    assert dst.is_contiguous() and src.is_contiguous()
    nbytes = src.numel() * src.element_size()
    rc = _lib().host_copy(dst.data_ptr(), src.data_ptr(), nbytes, int(nt), int(threads))
    if rc != 0:
        raise RuntimeError(f"host_copy rc={rc}")


def flush(t: torch.Tensor) -> None:
    _lib().host_flush(t.data_ptr(), t.numel() * t.element_size())
