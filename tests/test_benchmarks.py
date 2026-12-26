"""Unit and integration tests for benchmarking modules, Roofline math, and SQLite storage."""

from __future__ import annotations

from pathlib import Path

from neuralbench.batch_bench import run_batch_sweep
from neuralbench.inference_bench import run_inference_optimization_benchmark
from neuralbench.matmul_bench import run_matmul_benchmark
from neuralbench.roofline import compute_roofline_metrics, project_workload_across_gpus
from neuralbench.storage import RunStore
from neuralbench.trainer import run_training_benchmark


def test_roofline_math_regimes():
    mem_bound = compute_roofline_metrics(flops=1e9, bytes_moved=1e9, elapsed_ms=10.0, peak_gflops=1000.0, peak_bw_gbps=100.0)
    assert mem_bound["arithmetic_intensity"] == 1.0
    assert mem_bound["ridge_point"] == 10.0
    assert mem_bound["bottleneck"] == "memory_bound"
    assert mem_bound["attainable_gflops"] == 100.0
    assert mem_bound["achieved_gflops"] == 100.0
    assert mem_bound["roofline_utilization_pct"] == 100.0

    cmp_bound = compute_roofline_metrics(flops=100e9, bytes_moved=1e9, elapsed_ms=200.0, peak_gflops=1000.0, peak_bw_gbps=100.0)
    assert cmp_bound["bottleneck"] == "compute_bound"
    assert cmp_bound["attainable_gflops"] == 1000.0
    assert cmp_bound["roofline_utilization_pct"] == 50.0


def test_gpu_projections_explicitly_marked_theoretical():
    rows = project_workload_across_gpus(flops=2 * 512**3, bytes_moved=12 * 512**2, measured_cpu_ms=5.0)
    assert len(rows) >= 4
    assert all(r["is_projected"] is True for r in rows)


def test_matmul_benchmark_end_to_end():
    res = run_matmul_benchmark(m=128, n=128, k=128, include_naive=True, repeats=2, save=False)
    assert len(res["results"]) >= 4
    assert len(res["operator_microbenchmarks"]) >= 3
    assert all(r["achieved_gflops"] > 0 for r in res["results"])


def test_training_benchmark_with_numpy_baseline():
    res = run_training_benchmark(
        dataset_name="spiral", arch="mlp", epochs=2, batch_size=64, hidden_dim=64,
        n_samples=512, include_numpy_baseline=True, save=False
    )
    assert len(res["history"]) == 2
    assert res["avg_samples_per_sec"] > 0
    assert res["numpy_baseline"] is not None


def test_inference_and_batch_sweep():
    inf = run_inference_optimization_benchmark(
        arch="mlp", dataset_name="spiral", hidden_dim=64, batch_size=16, warmup=2, iterations=12, save=False
    )
    valid = [v for v in inf["variants"] if not v.get("skipped")]
    assert len(valid) >= 2
    assert all(v["drift_vs_fp32"]["cosine_similarity"] > 0.99 for v in valid)

    bs = run_batch_sweep(
        arch="mlp", dataset_name="spiral", hidden_dim=64, batch_sizes=[1, 8, 32],
        warmup=2, iterations=6, sla_p99_ms=50.0, save=False
    )
    assert len(bs["sweep"]) == 3
    assert bs["peak_throughput_sps"] > 0


def test_run_store_crud(tmp_path: Path):
    store = RunStore(db_path=tmp_path / "test.db")
    saved = store.save_run("matmul", "Test", "cpu", {"best_gflops": 42.0}, {"results": []})
    listed = store.list_runs(category="matmul")
    assert len(listed) == 1
    assert listed[0]["id"] == saved["id"]
    fetched = store.get_run(saved["id"])
    assert fetched is not None and fetched["summary"]["best_gflops"] == 42.0
    assert store.delete_run(saved["id"]) is True
    assert store.get_run(saved["id"]) is None
