"""CLI runner to execute all NeuralBench suites and export JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuralbench.batch_bench import run_batch_sweep
from neuralbench.hardware import get_hardware_profile
from neuralbench.inference_bench import run_inference_optimization_benchmark
from neuralbench.matmul_bench import run_matmul_benchmark
from neuralbench.trainer import run_training_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuralBench CLI Benchmark Runner")
    parser.add_argument("--size", type=int, default=512, help="Square GEMM dimension M=N=K")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument("--out", type=str, default="data/cli_report.json", help="Output JSON report path")
    args = parser.parse_args()

    print("=== NeuralBench Hardware Calibration ===")
    hw = get_hardware_profile(force_calibrate=True)
    cal = hw["cpu_calibration"]
    print(f"CPU      : {hw['cpu']['model']} ({hw['cpu']['logical_cores']} threads)")
    print(f"Mode     : {hw['execution_mode']}")
    print(f"Peak FMA : {cal['peak_fp32_gflops']} GFLOP/s | DRAM BW: {cal['sustained_dram_bw_gbps']} GB/s | Ridge: {cal['ridge_point_flops_per_byte']} FLOP/B")

    print(f"\n=== 1/4 MatMul & Fusion Ladder ({args.size}x{args.size}x{args.size}) ===")
    mm = run_matmul_benchmark(m=args.size, n=args.size, k=args.size, repeats=5, save=True)
    for r in mm["results"]:
        print(f"  {r['label']:<32} | {r['elapsed_ms']:>8.3f} ms | {r['achieved_gflops']:>7.2f} GF/s | {r['speedup_vs_baseline']:>6.1f}x | err={r['error']['max_abs_err']:.2e}")

    print("\n=== 2/4 Inference Optimization Suite ===")
    inf = run_inference_optimization_benchmark(arch="mlp", dataset_name="high_dim", batch_size=64, iterations=40, save=True)
    for v in inf["variants"]:
        if v.get("skipped"):
            print(f"  {v['label']:<32} | SKIPPED ({v['reason']})")
        else:
            print(f"  {v['label']:<32} | p50={v['p50_ms']:>6.3f} ms | p99={v['p99_ms']:>6.3f} ms | {v['speedup_vs_baseline']:>4.2f}x | cos={v['drift_vs_fp32']['cosine_similarity']:.5f}")

    print("\n=== 3/4 Batch Sweep ===")
    bs = run_batch_sweep(arch="mlp", dataset_name="high_dim", sla_p99_ms=10.0, save=True)
    print(f"  Peak throughput: bs={bs['peak_throughput_batch']} ({bs['peak_throughput_sps']} samples/s)")
    print(f"  SLA-optimal    : bs={bs['sla_optimal_batch']} ({bs['sla_optimal_sps']} samples/s)")

    print(f"\n=== 4/4 ML Training ({args.epochs} epochs) ===")
    tr = run_training_benchmark(dataset_name="spiral", arch="mlp", epochs=args.epochs, include_numpy_baseline=True, save=True)
    print(f"  Final Val Acc: {tr['final_val_acc']}% | Throughput: {tr['avg_samples_per_sec']} samples/s")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "name": f"CLI Report ({hw['execution_mode']})",
        "device": hw["torch"]["active_device"],
        "hardware": hw,
        "summary": {
            "best_gflops": max(r["achieved_gflops"] for r in mm["results"]),
            "best_ms": min(r["elapsed_ms"] for r in mm["results"]),
        },
        "payload": {"matmul": mm, "inference": inf, "batch": bs, "training": tr},
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    main()
