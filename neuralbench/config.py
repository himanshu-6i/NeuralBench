"""Central configuration and reference GPU hardware specs for Roofline modeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT_DIR / "build"
DATA_DIR = ROOT_DIR / "data"
DB_PATH = DATA_DIR / "neuralbench_runs.db"
DASHBOARD_DIR = ROOT_DIR / "dashboard"
CUDA_DIR = ROOT_DIR / "cuda"
CPP_DIR = ROOT_DIR / "cpp"


@dataclass(frozen=True)
class GPUProfile:
    """Published datasheet specifications used strictly for Roofline projections."""

    id: str
    name: str
    architecture: str
    compute_capability: str
    sm_count: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    max_regs_per_sm: int
    max_shared_mem_per_sm_bytes: int
    max_shared_mem_per_block_bytes: int
    peak_fp32_tflops: float
    peak_fp16_tensor_tflops: float
    peak_bw_gbps: float
    vram_gb: float
    tdp_watts: int
    source: str = "nvidia_datasheet_theoretical"


# Official datasheet peak specs (FP32 non-tensor CUDA core, FP16 dense tensor, DRAM/HBM BW)
REFERENCE_GPUS: Dict[str, GPUProfile] = {
    "t4": GPUProfile(
        id="t4",
        name="NVIDIA T4",
        architecture="Turing",
        compute_capability="7.5",
        sm_count=40,
        max_threads_per_sm=1024,
        max_blocks_per_sm=16,
        max_regs_per_sm=65536,
        max_shared_mem_per_sm_bytes=65536,
        max_shared_mem_per_block_bytes=49152,
        peak_fp32_tflops=8.1,
        peak_fp16_tensor_tflops=65.0,
        peak_bw_gbps=320.0,
        vram_gb=16.0,
        tdp_watts=70,
    ),
    "l4": GPUProfile(
        id="l4",
        name="NVIDIA L4",
        architecture="Ada Lovelace",
        compute_capability="8.9",
        sm_count=58,
        max_threads_per_sm=1536,
        max_blocks_per_sm=24,
        max_regs_per_sm=65536,
        max_shared_mem_per_sm_bytes=102400,
        max_shared_mem_per_block_bytes=49152,
        peak_fp32_tflops=30.3,
        peak_fp16_tensor_tflops=121.0,
        peak_bw_gbps=300.0,
        vram_gb=24.0,
        tdp_watts=72,
    ),
    "rtx4090": GPUProfile(
        id="rtx4090",
        name="NVIDIA RTX 4090",
        architecture="Ada Lovelace",
        compute_capability="8.9",
        sm_count=128,
        max_threads_per_sm=1536,
        max_blocks_per_sm=24,
        max_regs_per_sm=65536,
        max_shared_mem_per_sm_bytes=102400,
        max_shared_mem_per_block_bytes=49152,
        peak_fp32_tflops=82.6,
        peak_fp16_tensor_tflops=165.2,
        peak_bw_gbps=1008.0,
        vram_gb=24.0,
        tdp_watts=450,
    ),
    "a100_sxm": GPUProfile(
        id="a100_sxm",
        name="NVIDIA A100 SXM (80GB)",
        architecture="Ampere",
        compute_capability="8.0",
        sm_count=108,
        max_threads_per_sm=2048,
        max_blocks_per_sm=32,
        max_regs_per_sm=65536,
        max_shared_mem_per_sm_bytes=167936,
        max_shared_mem_per_block_bytes=49152,
        peak_fp32_tflops=19.5,
        peak_fp16_tensor_tflops=312.0,
        peak_bw_gbps=2039.0,
        vram_gb=80.0,
        tdp_watts=400,
    ),
    "h100_sxm": GPUProfile(
        id="h100_sxm",
        name="NVIDIA H100 SXM (80GB)",
        architecture="Hopper",
        compute_capability="9.0",
        sm_count=132,
        max_threads_per_sm=2048,
        max_blocks_per_sm=32,
        max_regs_per_sm=65536,
        max_shared_mem_per_sm_bytes=233472,
        max_shared_mem_per_block_bytes=49152,
        peak_fp32_tflops=66.9,
        peak_fp16_tensor_tflops=989.0,
        peak_bw_gbps=3350.0,
        vram_gb=80.0,
        tdp_watts=700,
    ),
}
