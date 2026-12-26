"""Strict Pydantic v2 request schemas for NeuralBench REST & WebSocket APIs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class MatMulRequest(BaseModel):
    m: int = Field(default=512, ge=32, le=2048)
    n: int = Field(default=512, ge=32, le=2048)
    k: int = Field(default=512, ge=32, le=2048)
    include_naive: bool = True
    repeats: int = Field(default=5, ge=1, le=30)
    activation: Literal["none", "relu", "gelu"] = "gelu"


class TrainRequest(BaseModel):
    dataset: Literal["spiral", "moons", "high_dim", "vision_grid"] = "spiral"
    arch: Literal["mlp", "resnet_mlp", "cnn", "transformer"] = "mlp"
    epochs: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=64, ge=8, le=512)
    learning_rate: float = Field(default=1e-3, gt=1e-6, le=0.5)
    hidden_dim: int = Field(default=256, ge=32, le=1024)
    n_samples: int = Field(default=3200, ge=256, le=20000)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    use_amp: bool = False
    include_numpy_baseline: bool = True


class InferenceRequest(BaseModel):
    arch: Literal["mlp", "resnet_mlp", "cnn", "transformer"] = "mlp"
    dataset: Literal["spiral", "moons", "high_dim", "vision_grid"] = "high_dim"
    hidden_dim: int = Field(default=256, ge=32, le=1024)
    batch_size: int = Field(default=64, ge=1, le=512)
    warmup: int = Field(default=10, ge=1, le=50)
    iterations: int = Field(default=50, ge=10, le=500)


class BatchSweepRequest(BaseModel):
    arch: Literal["mlp", "resnet_mlp", "cnn", "transformer"] = "mlp"
    dataset: Literal["spiral", "moons", "high_dim", "vision_grid"] = "high_dim"
    hidden_dim: int = Field(default=256, ge=32, le=1024)
    batch_sizes: Optional[List[int]] = None
    warmup: int = Field(default=4, ge=1, le=30)
    iterations: int = Field(default=20, ge=5, le=200)
    sla_p99_ms: float = Field(default=10.0, gt=0.1, le=5000.0)


class OccupancyRequest(BaseModel):
    gpu_id: str = "a100_sxm"
    threads_per_block: int = Field(default=256, ge=32, le=1024)
    regs_per_thread: int = Field(default=32, ge=16, le=255)
    shared_mem_per_block_bytes: int = Field(default=16384, ge=0, le=233472)
    smem_stride_floats: int = Field(default=33, ge=1, le=256)


class ImportRunRequest(BaseModel):
    name: str = Field(default="Imported CUDA GPU Run", min_length=1, max_length=120)
    device: str = Field(default="cuda", min_length=1, max_length=64)
    summary: Dict[str, Any]
    payload: Dict[str, Any]
