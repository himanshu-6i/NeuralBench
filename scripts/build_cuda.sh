#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_DIR="${ROOT_DIR}/cuda"
BUILD_DIR="${ROOT_DIR}/build"

mkdir -p "${BUILD_DIR}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Install the NVIDIA CUDA Toolkit and rerun." >&2
  exit 1
fi

ARCH="${NB_CUDA_ARCH:-75}"
echo "Building NeuralBench CUDA kernels (arch=sm_${ARCH})..."

if command -v cmake >/dev/null 2>&1; then
  cmake -S "${CUDA_DIR}" -B "${BUILD_DIR}/cuda_cmake" -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}/cuda_cmake" -j"$(nproc)"
  echo "Running CUDA verification test..."
  "${BUILD_DIR}/cuda_cmake/test_cuda_kernels"
else
  nvcc -O3 --use_fast_math -shared -Xcompiler -fPIC \
    -arch="sm_${ARCH}" \
    -I"${CUDA_DIR}/include" \
    "${CUDA_DIR}/src/sgemm_kernels.cu" \
    "${CUDA_DIR}/src/fused_ops.cu" \
    "${CUDA_DIR}/src/transpose_and_bw.cu" \
    "${CUDA_DIR}/src/neuralbench_cuda_api.cu" \
    -lcublas \
    -o "${BUILD_DIR}/libneuralbench_cuda.so"
  echo "Built ${BUILD_DIR}/libneuralbench_cuda.so"
  nvcc -O3 -arch="sm_${ARCH}" -I"${CUDA_DIR}/include" \
    "${CUDA_DIR}/tests/test_cuda_kernels.cu" \
    -L"${BUILD_DIR}" -lneuralbench_cuda -Wl,-rpath,"${BUILD_DIR}" \
    -o "${BUILD_DIR}/test_cuda_kernels"
  "${BUILD_DIR}/test_cuda_kernels"
fi
