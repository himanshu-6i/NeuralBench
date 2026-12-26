"""Matrix multiplication, fusion, reduction, and transpose optimization ladder benchmarks."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from neuralbench.hardware import get_hardware_profile
from neuralbench.native_bridge import get_cpu_engine, get_cuda_engine
from neuralbench.roofline import compute_roofline_metrics, project_workload_across_gpus
from neuralbench.storage import get_store


def _error_metrics(ref: np.ndarray, out: np.ndarray) -> Dict[str, float]:
    diff = np.abs(ref.astype(np.float64) - out.astype(np.float64))
    max_abs = float(np.max(diff))
    mae = float(np.mean(diff))
    denom = float(np.linalg.norm(ref.astype(np.float64)) + 1e-12)
    rel_l2 = float(np.linalg.norm(diff) / denom)
    return {"max_abs_err": round(max_abs, 7), "mae": round(mae, 7), "rel_l2_err": round(rel_l2, 7)}


def run_matmul_benchmark(
    m: int = 512,
    n: int = 512,
    k: int = 512,
    include_naive: bool = True,
    repeats: int = 5,
    activation: str = "gelu",
    save: bool = True,
) -> Dict[str, Any]:
    """Run complete SGEMM & fused operator ladder across available engines."""
    hw = get_hardware_profile()
    cpu_cal = hw["cpu_calibration"]
    peak_cpu = float(cpu_cal["peak_fp32_gflops"])
    bw_cpu = float(cpu_cal["sustained_dram_bw_gbps"])

    rng = np.random.default_rng(42)
    A = rng.standard_normal((m, k), dtype=np.float32)
    B = rng.standard_normal((k, n), dtype=np.float32)
    bias = rng.standard_normal((n,), dtype=np.float32)

    flops = 2.0 * m * n * k
    bytes_gemm = 4.0 * (m * k + k * n + m * n)
    act_code = {"none": 0, "relu": 1, "gelu": 2}.get(activation, 2)
    act_flops = (10.0 if act_code == 2 else 2.0) * m * n

    # Reference FP32 BLAS output via NumPy
    ref = A @ B
    results: List[Dict[str, Any]] = []

    def record(
        kernel_id: str,
        label: str,
        backend: str,
        device: str,
        stage: str,
        ms: float,
        op_flops: float,
        op_bytes: float,
        err: Dict[str, float],
        note: str = "",
        extra: Dict[str, Any] | None = None,
    ) -> None:
        roof = compute_roofline_metrics(op_flops, op_bytes, ms, peak_cpu, bw_cpu)
        row: Dict[str, Any] = {
            "id": kernel_id,
            "label": label,
            "backend": backend,
            "device": device,
            "stage": stage,
            "elapsed_ms": round(ms, 4),
            **roof,
            "error": err,
            "note": note,
        }
        if extra:
            row.update(extra)
        results.append(row)

    cpu_eng = get_cpu_engine()

    # 1. C++ Optimization Ladder (real compiled native shared library!)
    if cpu_eng.available:
        # Cap naive triple-loop size to keep dashboard snappy
        if include_naive and m * n * k <= 512**3:
            c_naive, ms_naive = cpu_eng.sgemm_naive(A, B)
            record(
                "cpp_naive", "C++ Naive (i-j-k)", "C++17", "cpu", "L0 Baseline",
                ms_naive, flops, bytes_gemm, _error_metrics(ref, c_naive),
                "Poor cache locality (strided B column access)"
            )
        if include_naive and m * n * k <= 768**3:
            c_re, ms_re = cpu_eng.sgemm_reordered(A, B)
            record(
                "cpp_reordered", "C++ Reordered (i-k-j)", "C++17", "cpu", "L1 Locality",
                ms_re, flops, bytes_gemm, _error_metrics(ref, c_re),
                "Row-major spatial locality + auto-vectorization"
            )

        # Warmup + best/median over repeats
        cpu_eng.sgemm_tiled(A, B, block_size=64)
        times_tiled = []
        for _ in range(repeats):
            c_tiled, ms_t = cpu_eng.sgemm_tiled(A, B, block_size=64)
            times_tiled.append(ms_t)
        record(
            "cpp_tiled_omp", "C++ Tiled + OpenMP (64³)", "C++17/OpenMP", "cpu", "L2 Cache Tile",
            float(np.median(times_tiled)), flops, bytes_gemm, _error_metrics(ref, c_tiled),
            f"L1/L2 blocked + {cpu_eng.get_info().get('openmp_threads', 1)} OpenMP threads"
        )

        cpu_eng.sgemm_avx2_blocked(A, B)
        times_avx = []
        for _ in range(repeats):
            c_avx, ms_a = cpu_eng.sgemm_avx2_blocked(A, B)
            times_avx.append(ms_a)
        record(
            "cpp_avx2_4x16", "C++ AVX2+FMA 4×16 Microkernel", "C++17/AVX2", "cpu", "L3 SIMD+Reg",
            float(np.median(times_avx)), flops, bytes_gemm, _error_metrics(ref, c_avx),
            "8 YMM accumulators, explicit _mm256_fmadd_ps, OpenMP"
        )

        # INT8 Dynamic Quantized GEMM
        c_i8, ms_i8, sa, sb = cpu_eng.int8_gemm_dynamic(A, B)
        record(
            "cpp_int8_dyn", "C++ Dynamic INT8 GEMM", "C++17/INT8", "cpu", "L4 Quantized",
            ms_i8, flops, 1.0 * (m * k + k * n) + 4.0 * m * n, _error_metrics(ref, c_i8),
            f"Per-tensor sym INT8 (scales: {sa:.4f}, {sb:.4f}) -> INT32 acc",
            extra={"scale_a": round(sa, 5), "scale_b": round(sb, 5)},
        )

    # 2. NumPy BLAS (OpenBLAS/MKL)
    _ = A @ B
    np_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        c_np = A @ B
        np_times.append((time.perf_counter() - t0) * 1000.0)
    record(
        "numpy_blas", f"NumPy {np.__version__} BLAS", "NumPy/BLAS", "cpu", "Ref Library",
        float(np.median(np_times)), flops, bytes_gemm, _error_metrics(ref, c_np),
        "Vendor-tuned BLAS SGEMM (OpenBLAS/MKL)"
    )

    # 3. PyTorch CPU (+ CUDA if available!)
    try:
        import torch

        tA = torch.from_numpy(A)
        tB = torch.from_numpy(B)
        _ = torch.matmul(tA, tB)
        pt_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            tC = torch.matmul(tA, tB)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
        record(
            "torch_cpu", "PyTorch CPU matmul (FP32)", "PyTorch", "cpu", "Framework",
            float(np.median(pt_times)), flops, bytes_gemm, _error_metrics(ref, tC.numpy()),
            f"oneDNN/MKL backend ({torch.get_num_threads()} threads)"
        )

        if torch.cuda.is_available():
            gA = tA.cuda()
            gB = tB.cuda()
            _ = torch.matmul(gA, gB)
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            g_times = []
            for _ in range(max(repeats, 10)):
                s_ev.record()
                gC = torch.matmul(gA, gB)
                e_ev.record()
                torch.cuda.synchronize()
                g_times.append(s_ev.elapsed_time(e_ev))
            record(
                "torch_cuda_fp32", "PyTorch CUDA cuBLAS (FP32)", "PyTorch/CUDA", "cuda", "GPU cuBLAS",
                float(np.median(g_times)), flops, bytes_gemm, _error_metrics(ref, gC.cpu().numpy()),
                torch.cuda.get_device_name(0)
            )
    except Exception:
        pass

    # 4. Native Custom CUDA Kernels (automatically runs when libneuralbench_cuda is compiled on GPU host)
    cuda_eng = get_cuda_engine()
    if cuda_eng.available:
        for vid, vlabel, vstage in [
            (0, "CUDA Naive SGEMM", "GPU L0"),
            (1, "CUDA Shared-Mem Tiled (32×32+1)", "GPU L1"),
            (2, "CUDA 2D Register-Blocked (128×128)", "GPU L2"),
            (3, "CUDA cuBLAS SGEMM Ref", "GPU cuBLAS"),
        ]:
            c_cu, stats = cuda_eng.sgemm(A, B, variant=vid, warmup=3, repeats=max(repeats, 10))
            if stats["status"] == 0:
                record(
                    f"cuda_v{vid}", vlabel, "CUDA C++", "cuda", vstage,
                    stats["kernel_ms"], flops, bytes_gemm, _error_metrics(ref, c_cu),
                    f"H2D={stats['h2d_ms']:.2f}ms, D2H={stats['d2h_ms']:.2f}ms",
                    extra={"h2d_ms": stats["h2d_ms"], "d2h_ms": stats["d2h_ms"]},
                )

    # Normalize speedup against slowest baseline measured (prefer cpp_naive if present)
    base_ms = results[0]["elapsed_ms"] if results else 1.0
    for r in results:
        r["speedup_vs_baseline"] = round(base_ms / max(r["elapsed_ms"], 1e-6), 2)

    # 5. Companion Micro-benchmarks: Fusion, Online Softmax, LayerNorm, Blocked Transpose
    extras: List[Dict[str, Any]] = []
    if cpu_eng.available:
        # Reference activation
        lin_ref = ref + bias
        if act_code == 1:
            lin_ref = np.maximum(0.0, lin_ref)
        elif act_code == 2:
            k = np.sqrt(2.0 / np.pi)
            lin_ref = 0.5 * lin_ref * (1.0 + np.tanh(k * (lin_ref + 0.044715 * (lin_ref**3))))

        c_unfused, ms_unfused = cpu_eng.linear_activation(A, B, bias, act_code, fused=False)
        c_fused, ms_fused = cpu_eng.linear_activation(A, B, bias, act_code, fused=True)
        extras.append(
            {
                "op": f"Linear + Bias + {activation.upper()} Fusion",
                "baseline_label": "Unfused (3 RAM passes)",
                "baseline_ms": round(ms_unfused, 4),
                "optimized_label": "Fused Tile Epilogue (1 pass)",
                "optimized_ms": round(ms_fused, 4),
                "speedup": round(ms_unfused / max(ms_fused, 1e-6), 2),
                "max_abs_err": _error_metrics(lin_ref, c_fused)["max_abs_err"],
            }
        )

        sm_x = rng.standard_normal((1024, 1024), dtype=np.float32) * 5.0
        y_sm_naive, ms_sm_naive = cpu_eng.softmax(sm_x, online=False)
        y_sm_online, ms_sm_online = cpu_eng.softmax(sm_x, online=True)
        extras.append(
            {
                "op": "Row Softmax (1024×1024)",
                "baseline_label": "3-pass Standard Softmax",
                "baseline_ms": round(ms_sm_naive, 4),
                "optimized_label": "2-pass Online Softmax",
                "optimized_ms": round(ms_sm_online, 4),
                "speedup": round(ms_sm_naive / max(ms_sm_online, 1e-6), 2),
                "max_abs_err": _error_metrics(y_sm_naive, y_sm_online)["max_abs_err"],
            }
        )

        ln_gamma = np.ones((1024,), dtype=np.float32)
        ln_beta = np.zeros((1024,), dtype=np.float32)
        y_ln, ms_ln = cpu_eng.layernorm(sm_x, ln_gamma, ln_beta)
        ln_ref = (sm_x - sm_x.mean(axis=1, keepdims=True)) / np.sqrt(
            sm_x.var(axis=1, keepdims=True) + 1e-5
        )
        ln_bw = (2.0 * sm_x.nbytes / 1e9) / max(ms_ln / 1e3, 1e-9)
        extras.append(
            {
                "op": "Fused Welford LayerNorm (1024×1024)",
                "baseline_label": "Effective Bandwidth",
                "baseline_ms": round(ms_ln, 4),
                "optimized_label": f"{ln_bw:.1f} GB/s",
                "optimized_ms": round(ms_ln, 4),
                "speedup": 1.0,
                "max_abs_err": _error_metrics(ln_ref, y_ln)["max_abs_err"],
            }
        )

        tx = rng.standard_normal((1024, 1024), dtype=np.float32)
        _, ms_tr_naive = cpu_eng.transpose(tx, blocked=False)
        yt_blk, ms_tr_blk = cpu_eng.transpose(tx, blocked=True, tile=32)
        extras.append(
            {
                "op": "Matrix Transpose (1024×1024)",
                "baseline_label": "Naive Strided Write",
                "baseline_ms": round(ms_tr_naive, 4),
                "optimized_label": "32×32 Cache-Blocked + OpenMP",
                "optimized_ms": round(ms_tr_blk, 4),
                "speedup": round(ms_tr_naive / max(ms_tr_blk, 1e-6), 2),
                "max_abs_err": _error_metrics(tx.T, yt_blk)["max_abs_err"],
            }
        )

    # Best measured CPU time (prefer BLAS or fastest CPU kernel)
    cpu_rows = [r for r in results if r["device"] == "cpu"]
    best_cpu_ms = min((r["elapsed_ms"] for r in cpu_rows), default=1.0)
    best_gflops = max((r["achieved_gflops"] for r in results), default=0.0)
    gpu_projections = project_workload_across_gpus(flops, bytes_gemm, best_cpu_ms)

    payload = {
        "matrix_shape": {"M": m, "N": n, "K": k},
        "total_gflops_work": round(flops / 1e9, 4),
        "bytes_moved_mb": round(bytes_gemm / (1024**2), 3),
        "arithmetic_intensity": round(flops / bytes_gemm, 3),
        "activation": activation,
        "cpu_calibration": cpu_cal,
        "results": results,
        "operator_microbenchmarks": extras,
        "theoretical_gpu_projections": gpu_projections,
    }
    summary = {
        "shape": f"{m}x{k}x{n}",
        "best_gflops": round(best_gflops, 2),
        "best_ms": round(min((r["elapsed_ms"] for r in results), default=0.0), 3),
        "top_speedup": max((r["speedup_vs_baseline"] for r in results), default=1.0),
        "num_kernels": len(results),
        "has_cuda_measured": any(r["device"] == "cuda" for r in results),
    }

    if save:
        saved = get_store().save_run(
            category="matmul",
            name=f"GEMM {m}×{k}×{n} ({activation.upper()})",
            device="cuda+cpu" if summary["has_cuda_measured"] else "cpu",
            summary=summary,
            payload=payload,
        )
        payload["run_id"] = saved["id"]
        payload["created_at"] = saved["created_at"]
    return payload
