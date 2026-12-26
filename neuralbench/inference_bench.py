"""Model inference optimization & latency/throughput distribution profiler."""

from __future__ import annotations

import copy
import io
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from neuralbench.datasets import load_dataset
from neuralbench.models import build_model, count_parameters, estimate_forward_flops_per_sample
from neuralbench.storage import get_store


def compute_latency_stats(samples_ms: List[float], batch_size: int) -> Dict[str, Any]:
    """Compute tail-latency percentiles, jitter, IQR, and histogram bins."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    p50, p90, p95, p99, p999 = np.percentile(arr, [50, 90, 95, 99, 99.9])
    q25, q75 = np.percentile(arr, [25, 75])
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    counts, edges = np.histogram(arr, bins=min(18, max(6, len(arr) // 4)))
    hist = [
        {"from_ms": round(float(edges[i]), 4), "to_ms": round(float(edges[i + 1]), 4), "count": int(counts[i])}
        for i in range(len(counts))
    ]
    return {
        "mean_ms": round(mean, 4),
        "std_ms": round(std, 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "p50_ms": round(float(p50), 4),
        "p90_ms": round(float(p90), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "p999_ms": round(float(p999), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "tail_ratio_p99_p50": round(float(p99 / max(p50, 1e-9)), 2),
        "throughput_samples_per_sec": round(batch_size / max(mean / 1000.0, 1e-9), 1),
        "per_sample_p50_ms": round(float(p50 / max(batch_size, 1)), 5),
        "histogram": hist,
    }


def _serialized_size_mb(module: Any) -> float:
    buf = io.BytesIO()
    try:
        if isinstance(module, torch.jit.ScriptModule):
            torch.jit.save(module, buf)
        else:
            torch.save(module.state_dict(), buf)
        return len(buf.getvalue()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _accuracy_drift(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    diff = np.abs(ref.astype(np.float64) - test.astype(np.float64))
    mae = float(np.mean(diff))
    max_abs = float(np.max(diff))
    rn = ref.reshape(-1).astype(np.float64)
    tn = test.reshape(-1).astype(np.float64)
    cos = float(np.dot(rn, tn) / max(np.linalg.norm(rn) * np.linalg.norm(tn), 1e-12))
    top1_agree = float(np.mean(np.argmax(ref, axis=1) == np.argmax(test, axis=1)) * 100.0)
    return {
        "mae": round(mae, 6),
        "max_abs_err": round(max_abs, 6),
        "cosine_similarity": round(cos, 6),
        "top1_agreement_pct": round(top1_agree, 2),
    }


def _time_callable(fn, warmup: int, iterations: int, sync_cuda: bool = False) -> List[float]:
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()

    times: List[float] = []
    if sync_cuda:
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        for _ in range(iterations):
            ev_s.record()
            fn()
            ev_e.record()
            torch.cuda.synchronize()
            times.append(float(ev_s.elapsed_time(ev_e)))
    else:
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            times.append((t1 - t0) / 1e6)
    return times


def run_inference_optimization_benchmark(
    arch: str = "mlp",
    dataset_name: str = "high_dim",
    hidden_dim: int = 256,
    batch_size: int = 64,
    warmup: int = 12,
    iterations: int = 60,
    save: bool = True,
) -> Dict[str, Any]:
    """Compare FP32 eager, inference_mode, TorchScript fused, Dynamic INT8, and CUDA AMP."""
    torch.manual_seed(42)
    bundle = load_dataset(dataset_name, n_samples=max(256, batch_size * 2), seed=42)
    model_cpu = build_model(arch, bundle.input_shape, bundle.num_classes, hidden_dim=hidden_dim)
    model_cpu.eval()
    x_cpu = torch.randn((batch_size, *bundle.input_shape), dtype=torch.float32)

    params = count_parameters(model_cpu)
    fwd_flops = estimate_forward_flops_per_sample(model_cpu, bundle.input_shape)
    base_size_mb = _serialized_size_mb(model_cpu)

    with torch.inference_mode():
        ref_out = model_cpu(x_cpu).numpy()

    variants: List[Dict[str, Any]] = []

    def add_variant(
        vid: str,
        label: str,
        device: str,
        precision: str,
        technique: str,
        times_ms: List[float],
        size_mb: float,
        out_np: np.ndarray,
    ) -> None:
        stats = compute_latency_stats(times_ms, batch_size)
        drift = _accuracy_drift(ref_out, out_np)
        variants.append(
            {
                "id": vid,
                "label": label,
                "device": device,
                "precision": precision,
                "technique": technique,
                "model_size_mb": round(size_mb, 3),
                "compression_ratio": round(base_size_mb / max(size_mb, 1e-6), 2),
                "drift_vs_fp32": drift,
                **stats,
            }
        )

    # 1. Baseline: Eager FP32 (autograd tracking enabled — common unoptimized mistake)
    m_grad = copy.deepcopy(model_cpu).eval()
    t_eager_grad = _time_callable(lambda: m_grad(x_cpu), warmup, iterations)
    add_variant(
        "eager_fp32_grad", "Eager FP32 (Grad On)", "cpu", "FP32",
        "Default forward w/ autograd graph allocation", t_eager_grad, base_size_mb, ref_out
    )

    # 2. Eager FP32 with torch.inference_mode()
    def run_inf():
        with torch.inference_mode():
            return model_cpu(x_cpu)

    t_inf = _time_callable(run_inf, warmup, iterations)
    add_variant(
        "eager_inference_mode", "FP32 + inference_mode()", "cpu", "FP32",
        "Disables autograd, version counters & view tracking", t_inf, base_size_mb, ref_out
    )

    # 3. Graph / Kernel Fusion: TorchScript (if supported) OR Conv-BN Folding + Native C++ Fused MLP
    if hasattr(torch.jit, "trace"):
        try:
            with torch.inference_mode():
                traced = torch.jit.trace(copy.deepcopy(model_cpu).eval(), x_cpu)
                traced = torch.jit.freeze(traced)
                traced = torch.jit.optimize_for_inference(traced)
                ts_out = traced(x_cpu).numpy()
            ts_size = _serialized_size_mb(traced)
            t_ts = _time_callable(lambda: traced(x_cpu), warmup, iterations)
            add_variant(
                "torchscript_fused", "TorchScript Frozen + Fused", "cpu", "FP32",
                "Constant folding, Conv/BN/Linear fusion, zero Python dispatch",
                t_ts, ts_size, ts_out
            )
        except Exception as exc:
            variants.append({"id": "torchscript_fused", "label": "TorchScript Frozen + Fused", "skipped": True, "reason": str(exc)})
    elif arch == "mlp":
        from neuralbench.native_bridge import get_cpu_engine

        eng = get_cpu_engine()
        if eng.available:
            # Extract linear layers from BenchMLP (Linear -> GELU ... -> Linear)
            linears = [m for m in model_cpu.modules() if isinstance(m, nn.Linear)]
            layers_np = [
                (
                    np.ascontiguousarray(lin.weight.detach().numpy().T, dtype=np.float32),
                    np.ascontiguousarray(lin.bias.detach().numpy(), dtype=np.float32),
                    2 if idx < len(linears) - 1 else 0,
                )
                for idx, lin in enumerate(linears)
            ]
            x_np = np.ascontiguousarray(x_cpu.view(batch_size, -1).numpy(), dtype=np.float32)

            def run_cpp_fused():
                h = x_np
                for w_t, b, act in layers_np:
                    h, _ = eng.linear_activation(h, w_t, b, activation=act, fused=True)
                return h

            cpp_out = run_cpp_fused()
            t_cpp = _time_callable(run_cpp_fused, max(2, warmup // 2), max(10, iterations // 2))
            add_variant(
                "cpp_fused_avx2", "Native C++ Fused AVX2+GELU", "cpu", "FP32",
                "Custom C++17 4×16 microkernel w/ fused bias+GELU epilogue",
                t_cpp, base_size_mb, cpp_out
            )
    elif arch == "cnn":
        # Fold Conv2d + BatchNorm2d weights analytically for zero-overhead inference
        m_fused = copy.deepcopy(model_cpu).eval()
        feats = list(m_fused.features.children())
        new_feats = []
        i = 0
        while i < len(feats):
            if i + 1 < len(feats) and isinstance(feats[i], nn.Conv2d) and isinstance(feats[i + 1], nn.BatchNorm2d):
                new_feats.append(torch.nn.utils.fuse_conv_bn_eval(feats[i], feats[i + 1]))
                i += 2
            else:
                new_feats.append(feats[i])
                i += 1
        m_fused.features = nn.Sequential(*new_feats)
        with torch.inference_mode():
            f_out = m_fused(x_cpu).numpy()
        f_size = _serialized_size_mb(m_fused)

        def run_fused_cnn():
            with torch.inference_mode():
                return m_fused(x_cpu)

        t_fc = _time_callable(run_fused_cnn, warmup, iterations)
        add_variant(
            "conv_bn_fused", "Conv+BatchNorm Fused FP32", "cpu", "FP32",
            "Analytic BN weight folding eliminates normalization kernel launches",
            t_fc, f_size, f_out
        )

    # 4. Dynamic INT8 Quantization (nn.Linear weights quantized to INT8)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q_model = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(model_cpu).eval(), {nn.Linear}, dtype=torch.qint8
            )
            with torch.inference_mode():
                q_out = q_model(x_cpu).numpy()
        q_size = _serialized_size_mb(q_model)

        def run_q():
            with torch.inference_mode():
                return q_model(x_cpu)

        t_q = _time_callable(run_q, warmup, iterations)
        add_variant(
            "dynamic_int8", "Dynamic INT8 Quantized", "cpu", "INT8/FP32",
            "Quantizes Linear weights to 8-bit int + dynamic activation scale",
            t_q, q_size, q_out
        )
    except Exception as exc:
        variants.append({"id": "dynamic_int8", "label": "Dynamic INT8 Quantized", "skipped": True, "reason": str(exc)})

    # 5. Native CUDA FP32 & AMP FP16 (auto-executes when NVIDIA GPU is present)
    if torch.cuda.is_available():
        x_cuda = x_cpu.cuda()
        m_cuda = copy.deepcopy(model_cpu).cuda().eval()

        def run_cu_fp32():
            with torch.inference_mode():
                return m_cuda(x_cuda)

        t_cu32 = _time_callable(run_cu_fp32, warmup, iterations, sync_cuda=True)
        add_variant(
            "cuda_fp32", "CUDA GPU (FP32)", "cuda", "FP32",
            torch.cuda.get_device_name(0), t_cu32, base_size_mb, run_cu_fp32().cpu().numpy()
        )

        def run_cu_fp16():
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                return m_cuda(x_cuda)

        t_cu16 = _time_callable(run_cu_fp16, warmup, iterations, sync_cuda=True)
        add_variant(
            "cuda_amp_fp16", "CUDA Tensor Core (FP16 AMP)", "cuda", "FP16",
            "Mixed-precision autocast on Tensor Cores", t_cu16, base_size_mb / 2.0,
            run_cu_fp16().float().cpu().numpy()
        )

    valid = [v for v in variants if not v.get("skipped")]
    baseline_ms = valid[0]["p50_ms"] if valid else 1.0
    for v in valid:
        v["speedup_vs_baseline"] = round(baseline_ms / max(v["p50_ms"], 1e-6), 2)

    best = min(valid, key=lambda r: r["p50_ms"]) if valid else None
    payload = {
        "config": {
            "arch": arch,
            "dataset": dataset_name,
            "hidden_dim": hidden_dim,
            "batch_size": batch_size,
            "warmup": warmup,
            "iterations": iterations,
        },
        "model_stats": {
            "parameters": params,
            "base_size_mb": round(base_size_mb, 3),
            "forward_flops_per_sample": round(fwd_flops, 0),
        },
        "variants": variants,
        "best_variant": best["label"] if best else None,
        "max_speedup": best["speedup_vs_baseline"] if best else 1.0,
    }
    summary = {
        "arch": arch,
        "batch_size": batch_size,
        "best_variant": best["label"] if best else "n/a",
        "best_p50_ms": best["p50_ms"] if best else 0.0,
        "best_throughput": best["throughput_samples_per_sec"] if best else 0.0,
        "max_speedup": best["speedup_vs_baseline"] if best else 1.0,
    }
    if save:
        saved = get_store().save_run(
            category="inference",
            name=f"Inference {arch.upper()} bs={batch_size}",
            device="cuda+cpu" if torch.cuda.is_available() else "cpu",
            summary=summary,
            payload=payload,
        )
        payload["run_id"] = saved["id"]
        payload["created_at"] = saved["created_at"]
    return payload
