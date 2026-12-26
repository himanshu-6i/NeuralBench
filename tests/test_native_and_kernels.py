"""Numerical accuracy and parity tests for the compiled native C++ engine and CUDA catalog."""

from __future__ import annotations

import numpy as np
import pytest

from neuralbench.kernel_lab import calculate_cuda_occupancy, list_kernels
from neuralbench.native_bridge import get_cpu_engine


@pytest.fixture(scope="module")
def cpu_eng():
    eng = get_cpu_engine()
    if not eng.available:
        pytest.skip(f"Native C++ engine not built: {eng.load_error}")
    return eng


def test_cpu_info_valid(cpu_eng):
    info = cpu_eng.get_info()
    assert info["available"] is True
    assert info["logical_cores"] >= 1
    assert info["simd_lanes_fp32"] in (4, 8, 16)


def test_sgemm_ladder_numerical_parity(cpu_eng):
    rng = np.random.default_rng(7)
    # Include non-multiple-of-16 dimensions to exercise scalar tail handling!
    for (m, k, n) in [(64, 64, 64), (73, 55, 89)]:
        A = rng.standard_normal((m, k), dtype=np.float32)
        B = rng.standard_normal((k, n), dtype=np.float32)
        ref = A @ B

        c_naive, t0 = cpu_eng.sgemm_naive(A, B)
        c_re, t1 = cpu_eng.sgemm_reordered(A, B)
        c_tiled, t2 = cpu_eng.sgemm_tiled(A, B, block_size=32)
        c_avx, t3 = cpu_eng.sgemm_avx2_blocked(A, B)

        assert all(t >= 0.0 for t in (t0, t1, t2, t3))
        np.testing.assert_allclose(c_naive, ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c_re, ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c_tiled, ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c_avx, ref, rtol=1e-4, atol=1e-4)


def test_fused_vs_unfused_linear_activation(cpu_eng):
    rng = np.random.default_rng(11)
    A = rng.standard_normal((96, 80), dtype=np.float32)
    B = rng.standard_normal((80, 64), dtype=np.float32)
    bias = rng.standard_normal((64,), dtype=np.float32)
    lin = A @ B + bias

    # ReLU
    ref_relu = np.maximum(0.0, lin)
    c_u, _ = cpu_eng.linear_activation(A, B, bias, activation=1, fused=False)
    c_f, _ = cpu_eng.linear_activation(A, B, bias, activation=1, fused=True)
    np.testing.assert_allclose(c_u, ref_relu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(c_f, ref_relu, rtol=1e-4, atol=1e-4)

    # GELU tanh approximation
    k = np.sqrt(2.0 / np.pi)
    ref_gelu = 0.5 * lin * (1.0 + np.tanh(k * (lin + 0.044715 * lin**3)))
    c_gf, _ = cpu_eng.linear_activation(A, B, bias, activation=2, fused=True)
    np.testing.assert_allclose(c_gf, ref_gelu, rtol=1e-4, atol=1e-4)


def test_int8_dynamic_gemm_accuracy_bounds(cpu_eng):
    rng = np.random.default_rng(19)
    A = rng.standard_normal((64, 64), dtype=np.float32)
    B = rng.standard_normal((64, 64), dtype=np.float32)
    ref = A @ B
    out, ms, sa, sb = cpu_eng.int8_gemm_dynamic(A, B)
    assert ms >= 0.0 and sa > 0.0 and sb > 0.0
    rel_l2 = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    assert rel_l2 < 0.05  # symmetric 8-bit dynamic quantization preserves >95% L2 fidelity


def test_online_softmax_stability_and_parity(cpu_eng):
    rng = np.random.default_rng(23)
    # Large logit offset proves numerical stability (no exp overflow)
    X = rng.standard_normal((32, 128), dtype=np.float32) * 10.0 + 1000.0
    y_naive, _ = cpu_eng.softmax(X, online=False)
    y_online, _ = cpu_eng.softmax(X, online=True)
    assert np.all(np.isfinite(y_online))
    np.testing.assert_allclose(y_online.sum(axis=1), np.ones(32), atol=1e-5)
    np.testing.assert_allclose(y_online, y_naive, atol=1e-5)


def test_layernorm_and_transpose(cpu_eng):
    rng = np.random.default_rng(29)
    X = rng.standard_normal((40, 128), dtype=np.float32)
    gamma = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
    beta = rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)
    ref_ln = ((X - X.mean(axis=1, keepdims=True)) / np.sqrt(X.var(axis=1, keepdims=True) + 1e-5)) * gamma + beta
    y_ln, _ = cpu_eng.layernorm(X, gamma, beta, eps=1e-5)
    np.testing.assert_allclose(y_ln, ref_ln, rtol=1e-4, atol=1e-4)

    xt_n, _ = cpu_eng.transpose(X, blocked=False)
    xt_b, _ = cpu_eng.transpose(X, blocked=True, tile=16)
    np.testing.assert_array_equal(xt_n, X.T)
    np.testing.assert_array_equal(xt_b, X.T)


def test_stream_triad_and_peak_fma(cpu_eng):
    res = cpu_eng.stream_triad(n=2_097_152, repeats=2)
    assert res["bandwidth_gbps"] > 0.5
    assert cpu_eng.peak_fma_gflops(iterations=200_000) > 1.0


def test_kernel_catalog_and_occupancy_calculator():
    kernels = list_kernels()
    assert len(kernels) >= 7
    assert any(k["language"] == "cuda" and "__global__" in k["source"] for k in kernels)

    padded = calculate_cuda_occupancy("a100_sxm", 256, 32, 16384, smem_stride_floats=33)
    unpadded = calculate_cuda_occupancy("a100_sxm", 256, 32, 16384, smem_stride_floats=32)
    assert padded["occupancy_pct"] > 0
    assert padded["bank_conflict_analysis"]["conflict_ways"] == 1
    assert unpadded["bank_conflict_analysis"]["conflict_ways"] == 32
