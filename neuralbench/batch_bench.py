"""Batch-size sweep profiler for throughput saturation & SLA latency optimization."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import psutil
import torch

from neuralbench.datasets import load_dataset
from neuralbench.inference_bench import compute_latency_stats
from neuralbench.models import build_model, count_parameters, estimate_forward_flops_per_sample
from neuralbench.storage import get_store


def run_batch_sweep(
    arch: str = "mlp",
    dataset_name: str = "high_dim",
    hidden_dim: int = 256,
    batch_sizes: Optional[List[int]] = None,
    warmup: int = 5,
    iterations: int = 25,
    sla_p99_ms: float = 10.0,
    save: bool = True,
) -> Dict[str, Any]:
    """Sweep batch sizes measuring latency percentiles, throughput, GFLOP/s & RSS."""
    if not batch_sizes:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]

    bundle = load_dataset(dataset_name, n_samples=128, seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch, bundle.input_shape, bundle.num_classes, hidden_dim=hidden_dim).to(device).eval()
    params = count_parameters(model)
    fwd_flops_sample = estimate_forward_flops_per_sample(model, bundle.input_shape)
    proc = psutil.Process(os.getpid())

    rows: List[Dict[str, Any]] = []
    for bs in batch_sizes:
        x = torch.randn((bs, *bundle.input_shape), dtype=torch.float32, device=device)
        rss_before = proc.memory_info().rss / (1024**2)

        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                times = []
                for _ in range(iterations):
                    ev_s.record()
                    _ = model(x)
                    ev_e.record()
                    torch.cuda.synchronize()
                    times.append(float(ev_s.elapsed_time(ev_e)))
            else:
                times = []
                for _ in range(iterations):
                    t0 = time.perf_counter_ns()
                    _ = model(x)
                    t1 = time.perf_counter_ns()
                    times.append((t1 - t0) / 1e6)

        rss_after = proc.memory_info().rss / (1024**2)
        stats = compute_latency_stats(times, bs)
        achieved_gflops = (fwd_flops_sample * bs / 1e9) / max(stats["mean_ms"] / 1000.0, 1e-9)
        rows.append(
            {
                "batch_size": bs,
                "achieved_gflops": round(achieved_gflops, 2),
                "rss_mb": round(rss_after, 1),
                "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
                "meets_sla": stats["p99_ms"] <= sla_p99_ms,
                **stats,
            }
        )

    peak_tp_row = max(rows, key=lambda r: r["throughput_samples_per_sec"])
    sla_rows = [r for r in rows if r["meets_sla"]]
    sla_opt = max(sla_rows, key=lambda r: r["throughput_samples_per_sec"]) if sla_rows else None

    payload = {
        "config": {
            "arch": arch,
            "dataset": dataset_name,
            "hidden_dim": hidden_dim,
            "device": str(device),
            "sla_p99_ms": sla_p99_ms,
            "warmup": warmup,
            "iterations": iterations,
        },
        "model_stats": {
            "parameters": params,
            "forward_flops_per_sample": round(fwd_flops_sample, 0),
        },
        "sweep": rows,
        "peak_throughput_batch": peak_tp_row["batch_size"],
        "peak_throughput_sps": peak_tp_row["throughput_samples_per_sec"],
        "sla_optimal_batch": sla_opt["batch_size"] if sla_opt else None,
        "sla_optimal_sps": sla_opt["throughput_samples_per_sec"] if sla_opt else None,
    }
    summary = {
        "arch": arch,
        "device": str(device),
        "peak_batch": peak_tp_row["batch_size"],
        "peak_sps": peak_tp_row["throughput_samples_per_sec"],
        "sla_p99_ms": sla_p99_ms,
        "sla_optimal_batch": sla_opt["batch_size"] if sla_opt else None,
    }
    if save:
        saved = get_store().save_run(
            category="batch",
            name=f"Batch Sweep {arch.upper()} ({str(device).upper()})",
            device=str(device),
            summary=summary,
            payload=payload,
        )
        payload["run_id"] = saved["id"]
        payload["created_at"] = saved["created_at"]
    return payload
