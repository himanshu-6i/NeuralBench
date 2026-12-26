"""Real hardware detection, PyTorch/CUDA capability probing, and host calibration."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any, Dict, Optional

import numpy as np
import psutil

from neuralbench.native_bridge import get_cpu_engine, get_cuda_engine

_cached_calibration: Optional[Dict[str, Any]] = None


def _safe_torch_info() -> Dict[str, Any]:
    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        info: Dict[str, Any] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_compiled": torch.version.cuda,
            "cuda_available": cuda_avail,
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "num_threads": torch.get_num_threads(),
            "active_device": "cuda" if cuda_avail else "cpu",
            "gpu_name": None,
            "gpu_vram_gb": None,
            "gpu_sm_count": None,
            "compute_capability": None,
        }
        if cuda_avail:
            props = torch.cuda.get_device_properties(0)
            info.update(
                {
                    "gpu_name": props.name,
                    "gpu_vram_gb": round(props.total_memory / (1024**3), 2),
                    "gpu_sm_count": props.multi_processor_count,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
        return info
    except Exception as exc:
        return {"installed": False, "error": str(exc), "cuda_available": False, "active_device": "cpu"}


def _probe_nvidia_smi() -> Optional[str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _detect_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            return str(name).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def get_hardware_profile(force_calibrate: bool = False) -> Dict[str, Any]:
    global _cached_calibration
    cpu_engine = get_cpu_engine()
    cuda_engine = get_cuda_engine()
    torch_info = _safe_torch_info()
    cpu_native = cpu_engine.get_info()
    cuda_native = cuda_engine.get_device_info() if cuda_engine.available else {"available": False, "reason": cuda_engine.load_error}

    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()

    profile: Dict[str, Any] = {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cpu": {
            "model": _detect_cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False) or os.cpu_count() or 1,
            "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
            "base_freq_mhz": round(freq.max, 0) if freq and freq.max else None,
            "current_freq_mhz": round(freq.current, 0) if freq and freq.current else None,
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
        },
        "toolchain": {
            "nvcc_found": shutil.which("nvcc") is not None,
            "nvidia_smi": _probe_nvidia_smi(),
            "gxx_found": shutil.which("g++") is not None or os.path.exists(r"C:\msys64\ucrt64\bin\g++.exe"),
            "native_cpp": cpu_native,
            "native_cuda": cuda_native,
        },
        "torch": torch_info,
        "execution_mode": "cuda_gpu" if torch_info.get("cuda_available") else "cpu_only_native",
    }

    if _cached_calibration is None or force_calibrate:
        if cpu_engine.available:
            t0 = time.perf_counter()
            stream = cpu_engine.stream_triad(n=8_388_608, repeats=4)  # 96 MiB working set
            peak_gflops = cpu_engine.peak_fma_gflops(iterations=8_000_000)
            cal_ms = (time.perf_counter() - t0) * 1000.0
            _cached_calibration = {
                "is_measured": True,
                "source": "native_cpp_microbenchmark",
                "peak_fp32_gflops": round(peak_gflops, 2),
                "sustained_dram_bw_gbps": round(stream["bandwidth_gbps"], 2),
                "ridge_point_flops_per_byte": round(
                    peak_gflops / max(stream["bandwidth_gbps"], 1e-6), 2
                ),
                "calibration_ms": round(cal_ms, 1),
            }
        else:
            _cached_calibration = {
                "is_measured": False,
                "source": "unavailable",
                "peak_fp32_gflops": 100.0,
                "sustained_dram_bw_gbps": 25.0,
                "ridge_point_flops_per_byte": 4.0,
                "calibration_ms": 0.0,
            }

    profile["cpu_calibration"] = _cached_calibration
    return profile


def get_live_telemetry() -> Dict[str, Any]:
    """Lightweight real-time system telemetry snapshot for dashboard polling."""
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    per_core = psutil.cpu_percent(interval=None, percpu=True)
    snap: Dict[str, Any] = {
        "timestamp": time.time(),
        "cpu_percent": cpu_pct,
        "cpu_per_core": per_core,
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_percent": vm.percent,
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            snap["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "mem_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 1),
                "mem_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024**2), 1),
            }
    except Exception:
        pass
    return snap
