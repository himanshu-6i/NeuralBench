"""Exact Roofline model math and hardware scaling projections (clearly tagged)."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from neuralbench.config import GPUProfile, REFERENCE_GPUS


def compute_roofline_metrics(
    flops: float,
    bytes_moved: float,
    elapsed_ms: float,
    peak_gflops: float,
    peak_bw_gbps: float,
) -> Dict[str, Any]:
    """
    Calculate operational intensity, Roofline ceiling, bound regime, and utilization.

    AI = FLOPs / Bytes
    Ridge Point = Peak_FLOPs / Peak_BW
    Attainable = min(Peak_FLOPs, AI * Peak_BW)
    """
    elapsed_s = max(elapsed_ms / 1000.0, 1e-12)
    ai = flops / max(bytes_moved, 1.0)
    achieved_gflops = (flops / 1e9) / elapsed_s
    achieved_bw_gbps = (bytes_moved / 1e9) / elapsed_s
    ridge_point = peak_gflops / max(peak_bw_gbps, 1e-9)
    attainable_gflops = min(peak_gflops, ai * peak_bw_gbps)
    utilization_pct = (achieved_gflops / max(attainable_gflops, 1e-9)) * 100.0

    return {
        "arithmetic_intensity": round(ai, 3),
        "achieved_gflops": round(achieved_gflops, 3),
        "achieved_bw_gbps": round(achieved_bw_gbps, 3),
        "ridge_point": round(ridge_point, 3),
        "attainable_gflops": round(attainable_gflops, 3),
        "roofline_utilization_pct": round(min(utilization_pct, 999.0), 2),
        "bottleneck": "memory_bound" if ai < ridge_point else "compute_bound",
    }


def build_roofline_curve(
    peak_gflops: float,
    peak_bw_gbps: float,
    ai_min: float = 0.0625,
    ai_max: float = 1024.0,
    steps: int = 48,
) -> List[Dict[str, float]]:
    """Log-spaced (AI, attainable_gflops) points for plotting the Roofline envelope."""
    log_min = math.log10(ai_min)
    log_max = math.log10(ai_max)
    pts: List[Dict[str, float]] = []
    for i in range(steps):
        ai = 10.0 ** (log_min + (log_max - log_min) * (i / (steps - 1)))
        ceiling = min(peak_gflops, ai * peak_bw_gbps)
        pts.append({"ai": round(ai, 4), "gflops": round(ceiling, 3)})
    return pts


def _profile_to_dict(p: GPUProfile) -> Dict[str, Any]:
    fp32_gflops = p.peak_fp32_tflops * 1000.0
    fp16_gflops = p.peak_fp16_tensor_tflops * 1000.0
    return {
        "id": p.id,
        "name": p.name,
        "architecture": p.architecture,
        "compute_capability": p.compute_capability,
        "sm_count": p.sm_count,
        "vram_gb": p.vram_gb,
        "tdp_watts": p.tdp_watts,
        "peak_fp32_gflops": fp32_gflops,
        "peak_fp16_tensor_gflops": fp16_gflops,
        "peak_bw_gbps": p.peak_bw_gbps,
        "ridge_point_fp32": round(fp32_gflops / p.peak_bw_gbps, 2),
        "ridge_point_fp16_tensor": round(fp16_gflops / p.peak_bw_gbps, 2),
        "is_measured": False,
        "source": p.source,
        "curve_fp32": build_roofline_curve(fp32_gflops, p.peak_bw_gbps),
    }


def get_roofline_catalog(cpu_calibration: Dict[str, Any]) -> Dict[str, Any]:
    """Return measured host CPU Roofline + clearly labeled theoretical GPU reference ceilings."""
    peak_cpu = float(cpu_calibration.get("peak_fp32_gflops", 100.0))
    bw_cpu = float(cpu_calibration.get("sustained_dram_bw_gbps", 25.0))
    return {
        "host_cpu": {
            "id": "host_cpu",
            "name": "Host CPU (Calibrated)",
            "peak_fp32_gflops": peak_cpu,
            "peak_bw_gbps": bw_cpu,
            "ridge_point_fp32": round(peak_cpu / max(bw_cpu, 1e-6), 2),
            "is_measured": bool(cpu_calibration.get("is_measured", False)),
            "source": cpu_calibration.get("source", "native_cpp_microbenchmark"),
            "curve_fp32": build_roofline_curve(peak_cpu, bw_cpu),
        },
        "reference_gpus": [_profile_to_dict(g) for g in REFERENCE_GPUS.values()],
    }


def project_workload_across_gpus(
    flops: float,
    bytes_moved: float,
    measured_cpu_ms: float,
    efficiency: float = 0.55,
) -> List[Dict[str, Any]]:
    """
    Theoretical Roofline projection across NVIDIA GPUs.
    ALWAYS clearly tagged is_projected=True so users never confuse estimates with live runs.
    """
    ai = flops / max(bytes_moved, 1.0)
    rows: List[Dict[str, Any]] = []
    for p in REFERENCE_GPUS.values():
        fp32_gflops = p.peak_fp32_tflops * 1000.0
        attainable = min(fp32_gflops, ai * p.peak_bw_gbps)
        est_gflops = attainable * efficiency
        est_ms = (flops / 1e9) / max(est_gflops, 1e-9) * 1000.0
        speedup = measured_cpu_ms / max(est_ms, 1e-9)
        rows.append(
            {
                "gpu_id": p.id,
                "gpu_name": p.name,
                "architecture": p.architecture,
                "arithmetic_intensity": round(ai, 2),
                "bottleneck": "memory_bound" if ai < (fp32_gflops / p.peak_bw_gbps) else "compute_bound",
                "projected_gflops": round(est_gflops, 1),
                "projected_ms": round(est_ms, 4),
                "projected_speedup_vs_cpu": round(speedup, 2),
                "assumed_efficiency_pct": round(efficiency * 100.0, 0),
                "is_projected": True,
                "label": "THEORETICAL ROOFLINE ESTIMATE",
            }
        )
    return rows
