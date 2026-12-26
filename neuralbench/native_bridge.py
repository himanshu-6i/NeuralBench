"""ctypes bindings for NeuralBench native C++ (CPU) and CUDA (GPU) shared libraries."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from neuralbench.config import BUILD_DIR


class NBCPUInfo(ctypes.Structure):
    _fields_ = [
        ("logical_cores", ctypes.c_int32),
        ("openmp_threads", ctypes.c_int32),
        ("has_avx2", ctypes.c_int32),
        ("has_fma", ctypes.c_int32),
        ("has_avx512f", ctypes.c_int32),
        ("simd_lanes_fp32", ctypes.c_int32),
        ("compiler", ctypes.c_char * 64),
    ]


class NBCUDADeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_count", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("name", ctypes.c_char * 128),
        ("cc_major", ctypes.c_int32),
        ("cc_minor", ctypes.c_int32),
        ("sm_count", ctypes.c_int32),
        ("max_threads_per_sm", ctypes.c_int32),
        ("shared_mem_per_block", ctypes.c_int32),
        ("warp_size", ctypes.c_int32),
        ("memory_bus_width_bits", ctypes.c_int32),
        ("memory_clock_ghz", ctypes.c_double),
        ("core_clock_ghz", ctypes.c_double),
        ("total_vram_gb", ctypes.c_double),
        ("theoretical_bw_gbps", ctypes.c_double),
    ]


class NBCUDATimingResult(ctypes.Structure):
    _fields_ = [
        ("kernel_ms", ctypes.c_double),
        ("h2d_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("gflops", ctypes.c_double),
        ("bw_gbps", ctypes.c_double),
        ("status", ctypes.c_int32),
    ]


_FPTR = ctypes.POINTER(ctypes.c_float)
_DPTR = ctypes.POINTER(ctypes.c_double)

_dll_dirs_registered = False


def _register_windows_dll_dirs() -> None:
    global _dll_dirs_registered
    if _dll_dirs_registered or platform.system() != "Windows":
        return
    for d in (
        str(BUILD_DIR),
        r"C:\msys64\ucrt64\bin",
        r"C:\msys64\mingw64\bin",
    ):
        if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
    _dll_dirs_registered = True


def _lib_filename(base: str) -> str:
    sysname = platform.system()
    if sysname == "Windows":
        return f"{base}.dll"
    if sysname == "Darwin":
        return f"lib{base}.dylib"
    return f"lib{base}.so"


def _as_c_float_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(_FPTR)


class NativeCPUEngine:
    """Wrapper around compiled neuralbench_cpu shared library."""

    def __init__(self, path: Optional[Path] = None) -> None:
        _register_windows_dll_dirs()
        self.path = path or (BUILD_DIR / _lib_filename("neuralbench_cpu"))
        self.lib: Optional[ctypes.CDLL] = None
        self.load_error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.load_error = f"Library not built at {self.path}. Run scripts/build_cpp.py."
            return
        try:
            lib = ctypes.CDLL(str(self.path))
        except OSError as exc:
            self.load_error = str(exc)
            return

        lib.nb_cpu_get_info.argtypes = [ctypes.POINTER(NBCPUInfo)]
        lib.nb_cpu_get_info.restype = None

        lib.nb_cpu_set_threads.argtypes = [ctypes.c_int32]
        lib.nb_cpu_set_threads.restype = ctypes.c_int32

        for fn_name in ("nb_sgemm_naive", "nb_sgemm_reordered", "nb_sgemm_avx2_blocked"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR, _FPTR]
            fn.restype = ctypes.c_double

        lib.nb_sgemm_tiled.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR, _FPTR, ctypes.c_int32
        ]
        lib.nb_sgemm_tiled.restype = ctypes.c_double

        for fn_name in ("nb_unfused_linear_activation", "nb_fused_linear_activation"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                _FPTR, _FPTR, _FPTR, _FPTR, ctypes.c_int32
            ]
            fn.restype = ctypes.c_double

        lib.nb_int8_gemm_dynamic.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _FPTR, _FPTR, _FPTR, _FPTR, _FPTR
        ]
        lib.nb_int8_gemm_dynamic.restype = ctypes.c_double

        for fn_name in ("nb_softmax_naive", "nb_softmax_online", "nb_transpose_naive"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR]
            fn.restype = ctypes.c_double

        lib.nb_transpose_blocked.argtypes = [
            ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR, ctypes.c_int32
        ]
        lib.nb_transpose_blocked.restype = ctypes.c_double

        lib.nb_layernorm_fused.argtypes = [
            ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR, _FPTR, _FPTR, ctypes.c_float
        ]
        lib.nb_layernorm_fused.restype = ctypes.c_double

        lib.nb_stream_triad.argtypes = [ctypes.c_int64, ctypes.c_int32, _DPTR]
        lib.nb_stream_triad.restype = ctypes.c_double

        lib.nb_peak_fma_gflops.argtypes = [ctypes.c_int32]
        lib.nb_peak_fma_gflops.restype = ctypes.c_double

        self.lib = lib

    @property
    def available(self) -> bool:
        return self.lib is not None

    def get_info(self) -> Dict[str, object]:
        if not self.lib:
            return {"available": False, "error": self.load_error, "path": str(self.path)}
        info = NBCPUInfo()
        self.lib.nb_cpu_get_info(ctypes.byref(info))
        return {
            "available": True,
            "path": str(self.path),
            "logical_cores": info.logical_cores,
            "openmp_threads": info.openmp_threads,
            "has_avx2": bool(info.has_avx2),
            "has_fma": bool(info.has_fma),
            "has_avx512f": bool(info.has_avx512f),
            "simd_lanes_fp32": info.simd_lanes_fp32,
            "compiler": info.compiler.decode("utf-8", errors="ignore"),
        }

    def _require(self) -> ctypes.CDLL:
        if not self.lib:
            raise RuntimeError(self.load_error or "Native CPU engine unavailable")
        return self.lib

    def sgemm_naive(self, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        K2, N = B.shape
        assert K == K2
        C = np.empty((M, N), dtype=np.float32)
        ms = lib.nb_sgemm_naive(M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C))
        return C, float(ms)

    def sgemm_reordered(self, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        ms = lib.nb_sgemm_reordered(M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C))
        return C, float(ms)

    def sgemm_tiled(self, A: np.ndarray, B: np.ndarray, block_size: int = 64) -> Tuple[np.ndarray, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        ms = lib.nb_sgemm_tiled(
            M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C), block_size
        )
        return C, float(ms)

    def sgemm_avx2_blocked(self, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        ms = lib.nb_sgemm_avx2_blocked(
            M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C)
        )
        return C, float(ms)

    def linear_activation(
        self, A: np.ndarray, B: np.ndarray, bias: np.ndarray, activation: int = 1, fused: bool = True
    ) -> Tuple[np.ndarray, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        fn = lib.nb_fused_linear_activation if fused else lib.nb_unfused_linear_activation
        ms = fn(
            M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(bias), _as_c_float_ptr(C), activation
        )
        return C, float(ms)

    def int8_gemm_dynamic(self, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        lib = self._require()
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        sa = ctypes.c_float(0.0)
        sb = ctypes.c_float(0.0)
        ms = lib.nb_int8_gemm_dynamic(
            M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C),
            ctypes.byref(sa), ctypes.byref(sb)
        )
        return C, float(ms), float(sa.value), float(sb.value)

    def softmax(self, X: np.ndarray, online: bool = True) -> Tuple[np.ndarray, float]:
        lib = self._require()
        X = np.ascontiguousarray(X, dtype=np.float32)
        rows, cols = X.shape
        Y = np.empty_like(X)
        fn = lib.nb_softmax_online if online else lib.nb_softmax_naive
        ms = fn(rows, cols, _as_c_float_ptr(X), _as_c_float_ptr(Y))
        return Y, float(ms)

    def layernorm(
        self, X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
    ) -> Tuple[np.ndarray, float]:
        lib = self._require()
        X = np.ascontiguousarray(X, dtype=np.float32)
        gamma = np.ascontiguousarray(gamma, dtype=np.float32)
        beta = np.ascontiguousarray(beta, dtype=np.float32)
        rows, cols = X.shape
        Y = np.empty_like(X)
        ms = lib.nb_layernorm_fused(
            rows, cols, _as_c_float_ptr(X), _as_c_float_ptr(gamma), _as_c_float_ptr(beta),
            _as_c_float_ptr(Y), float(eps)
        )
        return Y, float(ms)

    def transpose(self, X: np.ndarray, blocked: bool = True, tile: int = 32) -> Tuple[np.ndarray, float]:
        lib = self._require()
        X = np.ascontiguousarray(X, dtype=np.float32)
        rows, cols = X.shape
        Y = np.empty((cols, rows), dtype=np.float32)
        if blocked:
            ms = lib.nb_transpose_blocked(rows, cols, _as_c_float_ptr(X), _as_c_float_ptr(Y), tile)
        else:
            ms = lib.nb_transpose_naive(rows, cols, _as_c_float_ptr(X), _as_c_float_ptr(Y))
        return Y, float(ms)

    def stream_triad(self, n: int = 16_777_216, repeats: int = 5) -> Dict[str, float]:
        lib = self._require()
        bw = ctypes.c_double(0.0)
        best_ms = lib.nb_stream_triad(n, repeats, ctypes.byref(bw))
        return {
            "n": n,
            "working_set_mb": round(3.0 * n * 4.0 / (1024.0 * 1024.0), 1),
            "best_ms": float(best_ms),
            "bandwidth_gbps": float(bw.value),
        }

    def peak_fma_gflops(self, iterations: int = 15_000_000) -> float:
        lib = self._require()
        return float(lib.nb_peak_fma_gflops(iterations))


class NativeCUDAEngine:
    """Wrapper around compiled neuralbench_cuda shared library (loaded on NVIDIA hosts)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        _register_windows_dll_dirs()
        self.path = path or (BUILD_DIR / _lib_filename("neuralbench_cuda"))
        if not self.path.exists() and platform.system() == "Windows":
            alt = BUILD_DIR / "neuralbench_cuda.dll"
            if alt.exists():
                self.path = alt
        self.lib: Optional[ctypes.CDLL] = None
        self.load_error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.load_error = (
                f"CUDA library not built ({self.path.name}). "
                "Compile on an NVIDIA GPU host with scripts/build_cuda.sh or CMake."
            )
            return
        try:
            lib = ctypes.CDLL(str(self.path))
        except OSError as exc:
            self.load_error = str(exc)
            return

        lib.nb_cuda_get_device_info.argtypes = [ctypes.c_int32, ctypes.POINTER(NBCUDADeviceInfo)]
        lib.nb_cuda_get_device_info.restype = ctypes.c_int32

        lib.nb_cuda_sgemm.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _FPTR, _FPTR, _FPTR, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
        ]
        lib.nb_cuda_sgemm.restype = NBCUDATimingResult

        for fn_name in ("nb_cuda_fused_linear_activation", "nb_cuda_unfused_linear_activation"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                _FPTR, _FPTR, _FPTR, _FPTR, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
            ]
            fn.restype = NBCUDATimingResult

        lib.nb_cuda_transpose.argtypes = [
            ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
        ]
        lib.nb_cuda_transpose.restype = NBCUDATimingResult

        lib.nb_cuda_softmax_online.argtypes = [
            ctypes.c_int32, ctypes.c_int32, _FPTR, _FPTR, ctypes.c_int32, ctypes.c_int32
        ]
        lib.nb_cuda_softmax_online.restype = NBCUDATimingResult

        lib.nb_cuda_pcie_bandwidth.argtypes = [ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        lib.nb_cuda_pcie_bandwidth.restype = NBCUDATimingResult

        self.lib = lib

    @property
    def available(self) -> bool:
        return self.lib is not None

    def get_device_info(self, device_id: int = 0) -> Dict[str, object]:
        if not self.lib:
            return {"available": False, "reason": self.load_error}
        info = NBCUDADeviceInfo()
        status = self.lib.nb_cuda_get_device_info(device_id, ctypes.byref(info))
        if status != 0:
            return {"available": False, "reason": f"CUDA error status {status}"}
        return {
            "available": True,
            "device_count": info.device_count,
            "name": info.name.decode("utf-8", errors="ignore"),
            "cc_major": info.cc_major,
            "cc_minor": info.cc_minor,
            "sm_count": info.sm_count,
            "max_threads_per_sm": info.max_threads_per_sm,
            "shared_mem_per_block": info.shared_mem_per_block,
            "warp_size": info.warp_size,
            "memory_bus_width_bits": info.memory_bus_width_bits,
            "memory_clock_ghz": info.memory_clock_ghz,
            "core_clock_ghz": info.core_clock_ghz,
            "total_vram_gb": info.total_vram_gb,
            "theoretical_bw_gbps": info.theoretical_bw_gbps,
        }

    def sgemm(
        self, A: np.ndarray, B: np.ndarray, variant: int, warmup: int = 3, repeats: int = 10
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        if not self.lib:
            raise RuntimeError(self.load_error or "CUDA engine unavailable")
        A = np.ascontiguousarray(A, dtype=np.float32)
        B = np.ascontiguousarray(B, dtype=np.float32)
        M, K = A.shape
        _, N = B.shape
        C = np.empty((M, N), dtype=np.float32)
        res = self.lib.nb_cuda_sgemm(
            M, N, K, _as_c_float_ptr(A), _as_c_float_ptr(B), _as_c_float_ptr(C),
            variant, warmup, repeats
        )
        return C, {
            "kernel_ms": res.kernel_ms,
            "h2d_ms": res.h2d_ms,
            "d2h_ms": res.d2h_ms,
            "total_ms": res.total_ms,
            "gflops": res.gflops,
            "bw_gbps": res.bw_gbps,
            "status": res.status,
        }


_cpu_engine: Optional[NativeCPUEngine] = None
_cuda_engine: Optional[NativeCUDAEngine] = None


def get_cpu_engine() -> NativeCPUEngine:
    global _cpu_engine
    if _cpu_engine is None:
        _cpu_engine = NativeCPUEngine()
    return _cpu_engine


def get_cuda_engine() -> NativeCUDAEngine:
    global _cuda_engine
    if _cuda_engine is None:
        _cuda_engine = NativeCUDAEngine()
    return _cuda_engine
