# NeuralBench — GPU-Accelerated ML Benchmarking System

**Systems-grade ML & GPU performance engineering platform** combining **CUDA C++**, **AVX2/OpenMP C++17**, **PyTorch**, **NumPy**, **FastAPI**, and an interactive **Roofline & Telemetry Dashboard**.

> **Engineering Integrity First:** NeuralBench detects real hardware at runtime. On machines without a discrete NVIDIA GPU, it runs honest benchmarks using a locally compiled native C++17 compute engine (`-O3 -march=native -fopenmp`), NumPy BLAS, and PyTorch CPU — while keeping theoretical NVIDIA GPU Roofline curves (`T4`, `L4`, `RTX 4090`, `A100`, `H100`) strictly labeled as estimates. Compile `cuda/` on any NVIDIA GPU (or run `scripts/run_colab_gpu.ipynb`) to execute real CUDA kernels and import measured GPU results into the dashboard.

## Highlights

- **Real CUDA C++ Kernel Suite (`cuda/`)**: Naive SGEMM, Bank-Conflict-Free 32×32+1 Shared-Memory Tiled SGEMM, 2D Register-Blocked Double-Buffered SGEMM (`128×128×8`, 64 regs/thread), Fused Bias+ReLU/GELU Epilogue, Warp-Shuffle Online Softmax (FlashAttention primitive), Fused LayerNorm, Padded Transpose, `cudaEvent` H2D/kernel/D2H profiling, and cuBLAS parity tests.
- **Compiled Native C++17 CPU Engine (`cpp/`)**: Mirrors the optimization ladder live on CPU — Naive `i-j-k` → Reordered `i-k-j` → Cache-Tiled OpenMP → Explicit AVX2+FMA 4×16 Register Microkernel → Dynamic INT8 GEMM → Fused vs Unfused Linear+Activation → Online Softmax → Welford LayerNorm → Blocked Transpose → Calibrated STREAM Triad & Peak FMA probes.
- **ML Training Lab**: Live WebSocket epoch streaming (`MLP`, `ResidualMLP`, `ConvNet`, `MiniTransformer`) on synthetic Spiral, Moons, High-Dim, and Vision Grid datasets with AMP FP16 support on CUDA and optional pure-NumPy baseline comparison.
- **Model Inference Optimization**: Side-by-side latency (`p50/p95/p99/p99.9`), throughput, compression, cosine similarity, and top-1 agreement across Eager FP32 (grad on), `inference_mode()`, TorchScript Frozen + Fused, Dynamic INT8 Quantization, and CUDA AMP FP16.
- **Batch Processing & SLA Profiler**: Batch-size sweep with interactive `p99` SLA slider identifying the throughput-maximizing SLA-compliant batch size.
- **Interactive Roofline & Telemetry Dashboard**: Zero-CDN-dependency dark telemetry UI served directly by FastAPI with HiDPI Canvas charts, real `.cu`/`.cpp` kernel source viewer, interactive CUDA SM occupancy & 32-bank conflict calculator, SQLite run persistence, and JSON/CSV export.

## Quick Start

### 1. Environment & Dependencies

```bash
git clone https://github.com/himanshu-6i/NeuralBench.git
cd NeuralBench
python -m venv --system-site-packages .venv
# Windows: .\.venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Compile Native C++ CPU Engine

```bash
python scripts/build_cpp.py
```

### 3. (Optional, NVIDIA GPU hosts) Compile CUDA Suite & Verify vs cuBLAS

```bash
NB_CUDA_ARCH=80 bash scripts/build_cuda.sh   # 75=T4, 80=A100, 86=RTX30xx, 89=L4/4090, 90=H100
```

### 4. Launch Dashboard & API Server

```bash
uvicorn neuralbench.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 5. Run CLI Suite & Automated Tests

```bash
python scripts/run_benchmarks.py --size 512 --epochs 6
pytest -v
```

## Sample Measured Results (Intel Core Ultra 5 225H, 14 threads, CPU-only)

- **Roofline Calibration**: `631.49 GFLOP/s` peak FP32 FMA · `30.61 GB/s` sustained DRAM BW (STREAM Triad 96 MiB) · Ridge point `20.63 FLOP/B`
- **SGEMM `512×512×512` Optimization Ladder**:

| Kernel | Time (ms) | GFLOP/s | Speedup vs Naive | Max Abs Err |
| --- | ---: | ---: | ---: | ---: |
| C++ Naive (`i-j-k`) | 114.078 | 2.35 | 1.0× | `6.10e-05` |
| C++ Reordered (`i-k-j`) | 6.257 | 42.90 | 18.2× | `1.03e-04` |
| C++ Tiled + OpenMP (`64³`) | 3.291 | 81.57 | 34.7× | `1.03e-04` |
| C++ AVX2+FMA 4×16 Microkernel | 1.126 | 238.35 | 101.3× | `1.03e-04` |
| C++ Dynamic INT8 GEMM | 2.882 | 93.15 | 39.6× | `1.66e+00` |
| NumPy 2.5.5 BLAS | 1.290 | 208.12 | 88.5× | `0.00e+00` |
| PyTorch CPU FP32 | 0.850 | 315.92 | 134.3× | `6.10e-05` |

- **Inference (`MLP`, `bs=64`)**: Eager FP32 `0.279 ms` p50 → `inference_mode()` `0.243 ms` (`1.15×`), Dynamic INT8 `0.423 ms` (`cos=0.99988`).
- **Training (6 epochs, Spiral MLP)**: `94.02%` val accuracy at `25,390 samples/s`.
- **Batch Sweep**: Peak & SLA-optimal `bs=512` at `653,294.5 samples/s`.

## System Architecture

```mermaid
flowchart TD
    UI["Dashboard UI (HTML / CSS / Canvas)"]
    CLI["CLI Runner (scripts/run_benchmarks.py)"]
    COLAB["Colab GPU Notebook (CUDA JSON Export)"]

    API["FastAPI Backend (REST + WebSocket /ws/train)"]

    subgraph Core["Python Benchmarking & Analysis Layer (neuralbench/)"]
        HW["hardware.py (CPU / GPU Detection & Calibration)"]
        ROOF["roofline.py (AI, Ridge Point & GPU Estimates)"]
        MM["matmul_bench.py (GEMM & Fusion Ladder)"]
        TR["trainer.py (PyTorch + NumPy Training)"]
        INF["inference_bench.py (FP32 / Fused / INT8)"]
        BAT["batch_bench.py (Batch Sweep & p99 SLA)"]
        KLAB["kernel_lab.py (Source Viewer & SM Occupancy)"]
        DB["storage.py (SQLite Run History)"]
    end

    BRIDGE["native_bridge.py (ctypes FFI)"]

    subgraph Native["Compiled Compute Engines"]
        CPP["C++17 CPU Engine (OpenMP + AVX2+FMA DLL)"]
        CUDA["CUDA C++ Suite (SMEM Tiled, Reg-Blocked, Warp Softmax, cuBLAS)"]
    end

    HOST["Host Hardware (CPU / NVIDIA GPU)"]

    UI -->|"HTTP + WebSocket"| API
    COLAB -->|"Import CUDA JSON"| API
    API --> Core
    CLI --> Core
    Core --> DB
    MM --> BRIDGE
    HW --> BRIDGE
    INF --> BRIDGE
    TR --> HOST
    INF --> HOST
    BAT --> HOST
    BRIDGE --> CPP
    BRIDGE --> CUDA
    CPP --> HOST
    CUDA --> HOST
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for Roofline equations, memory-hierarchy derivations, and CUDA/CPU kernel details.

## Repository Structure

```text
NeuralBench/
├── cuda/                 # Production CUDA C++ kernels, CMakeLists.txt, cuBLAS tests
├── cpp/                  # Native C++17 AVX2+FMA / OpenMP compute engine
├── neuralbench/          # Python bridge, Roofline math, ML models, benchmarks, SQLite, FastAPI
├── dashboard/            # Dark precision HTML/CSS/Canvas telemetry UI
├── scripts/              # build_cpp.py, build_cuda.sh, run_benchmarks.py, run_colab_gpu.ipynb
├── docs/ARCHITECTURE.md  # Deep mathematical & systems architecture write-up
└── tests/                # Numerical parity, benchmark, REST & WebSocket pytest suites
```
