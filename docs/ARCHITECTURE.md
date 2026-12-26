# NeuralBench Architecture & Systems Design

## 1. Design Philosophy: Zero Fake Benchmarks

Performance engineering loses all credibility the moment a tool fabricates GPU numbers on CPU-only hardware. **NeuralBench** enforces strict provenance separation:

- **Live Measured (Host CPU)**: Compiled C++17 shared library (`build/neuralbench_cpu.dll` / `.so`) using `-O3 -march=native -fopenmp` with explicit AVX2+FMA intrinsics, NumPy BLAS, and PyTorch CPU. Peak FP32 FLOP/s and DRAM bandwidth are *experimentally calibrated* via register-resident FMA loops and a 96 MiB STREAM Triad benchmark.
- **Live Measured (NVIDIA GPU)**: Automatically enabled when running on an NVIDIA host with `nvcc` and `torch.cuda.is_available()`. Compiles `cuda/src/*.cu` via CMake into `libneuralbench_cuda.{so,dll}` with `cudaEvent` timing (separating H2D, pure kernel, and D2H latency) and cuBLAS parity verification.
- **Theoretical Projections**: Reference NVIDIA GPUs (`T4`, `L4`, `RTX 4090`, `A100 SXM`, `H100 SXM`) appear on the Roofline chart and scaling table strictly labeled **THEORETICAL ESTIMATE** using official datasheet peak compute and memory bandwidth specs.
- **Colab / Remote GPU Import**: `scripts/run_colab_gpu.ipynb` executes the real `.cu` kernels on a free Colab T4/L4/A100 and exports a JSON report importable straight into the dashboard for true measured CPU vs GPU comparison.

## 2. Roofline Model Math

For a kernel executing $F$ floating-point operations while transferring $B$ bytes across DRAM/HBM:

$$\text{Arithmetic Intensity (AI)} = \frac{F}{B}\ \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

$$\text{Ridge Point (AI}^* ) = \frac{P_{\text{peak}}}{\beta_{\text{peak}}}$$

$$\text{Attainable Performance}(AI) = \min\!\left(P_{\text{peak}},\ \beta_{\text{peak}} \cdot AI\right)$$

- If $AI < AI^*$, the kernel is **memory-bound** — optimizing DRAM/HBM traffic (tiling, fusion, quantization, coalescing) yields the largest speedup.
- If $AI \ge AI^*$, the kernel is **compute-bound** — optimizing instruction-level parallelism, SIMD/Tensor Cores, register blocking, and FMA occupancy yields the largest speedup.

For FP32 square SGEMM ($M = N = K$):

$$F = 2N^3,\quad B = 12N^2\ \text{bytes} \implies AI = \frac{N}{6}$$

- At $N = 512$: $AI \approx 85.3\ \text{FLOP/B}$ (compute-bound on most CPUs and T4/A100 FP32 CUDA cores, still memory-bound relative to Hopper FP16 Tensor Cores!).

## 3. CUDA Optimization Ladder (`cuda/src/`)

| Level | Kernel | Core Optimization | Bottleneck Solved |
| --- | --- | --- | --- |
| L0 | `sgemm_naive_kernel` | 1 thread per output, global reads | Baseline (`~0.25 FLOP/B` raw loads) |
| L1 | `sgemm_tiled_smem_kernel` | 32×32 Shared Mem + `+1` padding | Global traffic ↓ 32×, bank conflicts eliminated |
| L2 | `sgemm_reg_blocked_kernel` | `BM=BN=128, BK=8, TM=TN=8` + double buffer | 64 regs/thread, 8× SMEM reuse, load/compute overlap |
| L3 | `sgemm_fused_epilogue_kernel` | Bias + ReLU/GELU before global store | Eliminates 1 full `M×N` HBM read + write |
| L3 | `online_softmax_kernel` | Associative `(m, d)` warp shuffle (`__shfl_down_sync`) | Numerically stable single-pass reduction (FlashAttention core) |
| L3 | `layernorm_fused_kernel` | Warp-shuffle mean/var + `rsqrtf` + affine | Single-block-per-row fused normalization |
| L1 | `transpose_smem_padded_kernel` | `tile[32][33]` coalesced read & write | Eliminates strided writes + 32-way bank conflicts |
| Ref | `cublasSgemm` | Vendor library (row-major via $C^T = B^T A^T$) | Gold-standard accuracy & throughput ceiling |

## 4. CPU Optimization Ladder (`cpp/src/neuralbench_cpu.cpp`)

Mirrors the GPU memory-hierarchy progression locally:
1. `nb_sgemm_naive` (`i-j-k`): strided access on matrix $B$ thrashes L1 cache lines.
2. `nb_sgemm_reordered` (`i-k-j`): sequential row-major access enables spatial locality & auto-vectorization.
3. `nb_sgemm_tiled` (64³ + OpenMP): L1/L2 cache blocking across all logical threads.
4. `nb_sgemm_avx2_blocked` (4×16 microkernel): 8 explicit 256-bit YMM accumulator registers using `_mm256_fmadd_ps`.
5. `nb_int8_gemm_dynamic`: per-tensor symmetric INT8 quantization + INT32 accumulation with real L2 error verification.
6. `nb_fused_linear_activation` vs `nb_unfused_linear_activation`: demonstrates epilogue fusion while output tile stays hot in L1/L2 cache.
7. `nb_softmax_online` (Milakov-Gimelshein) vs 3-pass softmax; `nb_layernorm_fused` (Welford); `nb_transpose_blocked`.

## 5. Inference & Serving Engineering

- **Autograd elimination**: Measures real delta between default eager FP32 forward and `torch.inference_mode()`.
- **Graph fusion**: `torch.jit.trace` → `freeze` → `optimize_for_inference` folds BatchNorm/constants and eliminates Python dispatch.
- **Post-training quantization**: Dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`) reporting model compression ratio, cosine similarity, and top-1 agreement.
- **Tail-latency SLA engineering**: Computes `p50`, `p90`, `p95`, `p99`, `p99.9`, jitter (`p99/p50`), histogram distribution, and finds the **optimal batch size** maximizing throughput under a configurable `p99` latency SLA.
