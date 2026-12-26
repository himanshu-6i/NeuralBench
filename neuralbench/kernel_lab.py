"""Real CUDA & C++ kernel source catalog + theoretical SM occupancy calculator."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from neuralbench.config import CPP_DIR, CUDA_DIR, REFERENCE_GPUS

KERNEL_CATALOG = [
    {
        "id": "sgemm_naive",
        "title": "CUDA SGEMM — Naive Global Memory",
        "file": CUDA_DIR / "src" / "sgemm_kernels.cu",
        "marker": "__global__ void sgemm_naive_kernel",
        "optimization_level": "L0 Baseline",
        "target_bottleneck": "Global memory latency & bandwidth (0.25 FLOP/B)",
        "key_techniques": [
            "1 thread per output element C[row, col]",
            "2*K uncached global loads per output element",
            "FMA accumulation via fmaf()",
        ],
    },
    {
        "id": "sgemm_tiled",
        "title": "CUDA SGEMM — Shared-Memory Tiled (Bank-Conflict-Free)",
        "file": CUDA_DIR / "src" / "sgemm_kernels.cu",
        "marker": "__global__ void sgemm_tiled_smem_kernel",
        "optimization_level": "L1 Shared Memory",
        "target_bottleneck": "Global traffic reduced by ~32x (TILE=32)",
        "key_techniques": [
            "32x32 cooperative tile loading into on-chip SRAM",
            "+1 padding [TILE][TILE+1] eliminates 32-way bank conflicts",
            "Coalesced global reads + #pragma unroll inner K loop",
        ],
    },
    {
        "id": "sgemm_reg_blocked",
        "title": "CUDA SGEMM — 2D Register-Blocked Double-Buffered",
        "file": CUDA_DIR / "src" / "sgemm_kernels.cu",
        "marker": "__global__ void sgemm_reg_blocked_kernel",
        "optimization_level": "L2 Register + Pipeline",
        "target_bottleneck": "Shared-memory bandwidth & FMA pipeline latency",
        "key_techniques": [
            "BM=128, BN=128, BK=8 block tile; TM=8, TN=8 thread tile",
            "64 FP32 accumulator registers per thread (8x reuse)",
            "Transposed As[k][m] + 2-stage double-buffered SMEM pipeline",
        ],
    },
    {
        "id": "fused_epilogue",
        "title": "CUDA Fused Linear + Bias + ReLU/GELU Epilogue",
        "file": CUDA_DIR / "src" / "fused_ops.cu",
        "marker": "__global__ void sgemm_fused_epilogue_kernel",
        "optimization_level": "L3 Kernel Fusion",
        "target_bottleneck": "Eliminates intermediate HBM read/write round-trips",
        "key_techniques": [
            "Applies bias + activation while accumulator stays in registers",
            "Saves 1 full M*N read + 1 full M*N write in global VRAM",
            "Supports ReLU and Hendrycks-Gimpel tanh GELU",
        ],
    },
    {
        "id": "online_softmax",
        "title": "CUDA Warp-Shuffle Online Softmax (FlashAttention Primitive)",
        "file": CUDA_DIR / "src" / "fused_ops.cu",
        "marker": "__global__ void online_softmax_kernel",
        "optimization_level": "L3 Warp Primitives",
        "target_bottleneck": "Multi-pass HBM reads & block-sync overhead",
        "key_techniques": [
            "Milakov & Gimelshein associative (max, sumexp) online monoid",
            "Register-to-register __shfl_down_sync warp reductions",
            "Numerically stable (never overflows expf on large logits)",
        ],
    },
    {
        "id": "layernorm_fused",
        "title": "CUDA Fused LayerNorm with Warp Reduction",
        "file": CUDA_DIR / "src" / "fused_ops.cu",
        "marker": "__global__ void layernorm_fused_kernel",
        "optimization_level": "L3 Warp Primitives",
        "target_bottleneck": "Reduction syncs & multi-kernel launch overhead",
        "key_techniques": [
            "Single-block-per-row mean & variance via warp shuffle",
            "Fast reciprocal sqrt (rsqrtf) + fused gamma/beta affine",
        ],
    },
    {
        "id": "transpose_padded",
        "title": "CUDA Bank-Conflict-Free Shared-Memory Transpose",
        "file": CUDA_DIR / "src" / "transpose_and_bw.cu",
        "marker": "__global__ void transpose_smem_padded_kernel",
        "optimization_level": "L1 Memory Coalescing",
        "target_bottleneck": "Uncoalesced strided global writes + bank conflicts",
        "key_techniques": [
            "Coalesced read -> padded tile[32][33] -> coalesced write",
            "Eliminates 32-way shared-memory bank conflicts on column read",
        ],
    },
    {
        "id": "cpu_avx2_microkernel",
        "title": "C++ CPU AVX2+FMA 4×16 Register-Blocked Microkernel",
        "file": CPP_DIR / "src" / "neuralbench_cpu.cpp",
        "marker": "inline void microkernel_4x16_avx2",
        "optimization_level": "CPU Live Engine",
        "target_bottleneck": "L1/L2 cache misses & scalar execution throughput",
        "key_techniques": [
            "8 YMM registers (256-bit) holding 4x16 FP32 tile accumulators",
            "Explicit _mm256_fmadd_ps FMA intrinsics + OpenMP outer tiling",
            "Compiled locally with g++ -O3 -march=native -fopenmp",
        ],
    },
]


def _extract_snippet(path, marker: str, max_lines: int = 85) -> str:
    if not path.exists():
        return f"// Source file missing: {path}"
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if marker in line:
            # Include preceding comment block if present
            s = idx
            while s > 0 and (
                lines[s - 1].strip().startswith(("*", "/*", "//"))
                or lines[s - 1].strip() == "struct MaxSumPair {"
            ):
                s -= 1
            start = s
            break
    end = min(len(lines), start + max_lines)
    # Trim cleanly at closing brace of the function when reached
    depth = 0
    seen_brace = False
    for idx in range(start, end):
        depth += lines[idx].count("{") - lines[idx].count("}")
        if "{" in lines[idx]:
            seen_brace = True
        if seen_brace and depth == 0 and lines[idx].strip() == "}":
            end = idx + 1
            break
    return "\n".join(lines[start:end])


def list_kernels() -> List[Dict[str, Any]]:
    out = []
    for k in KERNEL_CATALOG:
        out.append(
            {
                "id": k["id"],
                "title": k["title"],
                "file": str(k["file"].name),
                "language": "cpp" if k["file"].suffix == ".cpp" else "cuda",
                "optimization_level": k["optimization_level"],
                "target_bottleneck": k["target_bottleneck"],
                "key_techniques": k["key_techniques"],
                "source": _extract_snippet(k["file"], k["marker"]),
            }
        )
    return out


def calculate_cuda_occupancy(
    gpu_id: str,
    threads_per_block: int,
    regs_per_thread: int,
    shared_mem_per_block_bytes: int,
    smem_stride_floats: int = 33,
) -> Dict[str, Any]:
    """Compute theoretical CUDA SM occupancy and shared-memory bank conflict factor."""
    gpu = REFERENCE_GPUS.get(gpu_id, REFERENCE_GPUS["a100_sxm"])
    threads_per_block = max(32, min(1024, (threads_per_block // 32) * 32))
    regs_per_thread = max(16, min(255, regs_per_thread))
    shared_mem_per_block_bytes = max(0, shared_mem_per_block_bytes)

    warps_per_block = math.ceil(threads_per_block / 32)
    # Register allocation granularity (rounded up to 256 regs per warp in modern NVIDIA archs)
    regs_per_warp = math.ceil((32 * regs_per_thread) / 256.0) * 256
    regs_per_block = regs_per_warp * warps_per_block

    blocks_by_threads = gpu.max_threads_per_sm // threads_per_block
    blocks_by_regs = gpu.max_regs_per_sm // max(regs_per_block, 1)
    if shared_mem_per_block_bytes > gpu.max_shared_mem_per_block_bytes:
        blocks_by_smem = 0
    elif shared_mem_per_block_bytes == 0:
        blocks_by_smem = gpu.max_blocks_per_sm
    else:
        smem_alloc = math.ceil(shared_mem_per_block_bytes / 128.0) * 128
        blocks_by_smem = gpu.max_shared_mem_per_sm_bytes // smem_alloc

    active_blocks = min(
        gpu.max_blocks_per_sm,
        blocks_by_threads,
        blocks_by_regs,
        blocks_by_smem,
    )
    active_warps = active_blocks * warps_per_block
    max_warps = gpu.max_threads_per_sm // 32
    occupancy_pct = (active_warps / max_warps) * 100.0

    # Determine primary limiter
    limits = {
        "max_blocks_per_sm": gpu.max_blocks_per_sm,
        "threads_per_sm": blocks_by_threads,
        "register_file": blocks_by_regs,
        "shared_memory": blocks_by_smem,
    }
    limiter = min(limits, key=limits.get)

    # Shared memory bank conflict factor (32 banks, 4-byte bank width) for column access
    # Conflict count = gcd(stride, 32)
    stride = max(1, smem_stride_floats)
    ways = math.gcd(stride, 32)
    bank_indices = [(lane * stride) % 32 for lane in range(32)]

    return {
        "gpu_name": gpu.name,
        "architecture": gpu.architecture,
        "compute_capability": gpu.compute_capability,
        "threads_per_block": threads_per_block,
        "warps_per_block": warps_per_block,
        "regs_per_block": regs_per_block,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "max_warps_per_sm": max_warps,
        "occupancy_pct": round(occupancy_pct, 1),
        "primary_limiter": limiter,
        "limits": limits,
        "bank_conflict_analysis": {
            "stride_floats": stride,
            "conflict_ways": ways,
            "status": "conflict_free" if ways == 1 else f"{ways}-way_conflict",
            "effective_smem_bw_pct": round(100.0 / ways, 1),
            "sample_banks": bank_indices[:16],
        },
        "note": "Theoretical SM occupancy based on NVIDIA architecture limits.",
    }
