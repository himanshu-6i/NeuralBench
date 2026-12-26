#define NEURALBENCH_CUDA_BUILD
#include "neuralbench_cuda.cuh"
#include "cuda_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline double peak_bw_gbps(const cudaDeviceProp& prop) {
    /* memoryClockRate is in kHz, DDR multiplies by 2 */
    double mem_hz = static_cast<double>(prop.memoryClockRate) * 1e3;
    double bus_bytes = static_cast<double>(prop.memoryBusWidth) / 8.0;
    return (mem_hz * 2.0 * bus_bytes) / 1e9;
}

inline int cores_per_sm(int major, int minor) {
    if (major == 7 && minor == 5) return 64;  /* Turing (T4, RTX 20xx) */
    if (major == 7 && minor == 0) return 64;  /* Volta (V100) */
    if (major == 8 && minor == 0) return 64;  /* Ampere (A100) */
    if (major == 8 && minor >= 6) return 128; /* Ampere GA10x (RTX 30xx, A10, L40?) */
    if (major == 8 && minor == 9) return 128; /* Ada (L4, RTX 4090) */
    if (major == 9 && minor == 0) return 128; /* Hopper (H100) */
    return 64;
}

inline void launch_sgemm_variant(
    int32_t M, int32_t N, int32_t K,
    const float* dA, const float* dB, float* dC,
    int32_t variant, cublasHandle_t cublas_handle
) {
    if (variant == 0) {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        sgemm_naive_kernel<<<grid, block>>>(M, N, K, dA, dB, dC);
    } else if (variant == 1) {
        dim3 block(NB_TILE, NB_TILE);
        dim3 grid((N + NB_TILE - 1) / NB_TILE, (M + NB_TILE - 1) / NB_TILE);
        sgemm_tiled_smem_kernel<<<grid, block>>>(M, N, K, dA, dB, dC);
    } else if (variant == 2) {
        dim3 block((NB_BM / NB_TM) * (NB_BN / NB_TN)); /* 256 threads */
        dim3 grid((N + NB_BN - 1) / NB_BN, (M + NB_BM - 1) / NB_BM);
        sgemm_reg_blocked_kernel<<<grid, block>>>(M, N, K, dA, dB, dC);
    } else {
        /*
         * cuBLAS expects column-major matrices.
         * For row-major C = A * B, compute C^T = B^T * A^T with swapped operands.
         */
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasSgemm(
            cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &alpha, dB, N, dA, K, &beta, dC, N
        );
    }
}

struct ScopedEvents {
    cudaEvent_t a{}, b{};
    ScopedEvents() {
        cudaEventCreate(&a);
        cudaEventCreate(&b);
    }
    ~ScopedEvents() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
};

} /* namespace */

extern "C" {

NB_CUDA_API int32_t nb_cuda_get_device_info(int32_t device_id, NBCUDADeviceInfo* out_info) {
    if (!out_info) return -1;
    std::memset(out_info, 0, sizeof(NBCUDADeviceInfo));

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        return static_cast<int32_t>(err == cudaSuccess ? cudaErrorNoDevice : err);
    }
    if (device_id < 0 || device_id >= count) device_id = 0;

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    out_info->device_count = count;
    out_info->device_id = device_id;
    std::snprintf(out_info->name, sizeof(out_info->name), "%s", prop.name);
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    out_info->shared_mem_per_block = static_cast<int32_t>(prop.sharedMemPerBlock);
    out_info->warp_size = prop.warpSize;
    out_info->memory_bus_width_bits = prop.memoryBusWidth;
    out_info->memory_clock_ghz = static_cast<double>(prop.memoryClockRate) / 1e6;
    out_info->core_clock_ghz = static_cast<double>(prop.clockRate) / 1e6;
    out_info->total_vram_gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    out_info->theoretical_bw_gbps = peak_bw_gbps(prop);
    (void)cores_per_sm(prop.major, prop.minor);
    return 0;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_sgemm(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, float* C_host,
    int32_t variant, int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (warmup < 0) warmup = 2;
    if (repeats <= 0) repeats = 10;

    size_t bytes_a = static_cast<size_t>(M) * K * sizeof(float);
    size_t bytes_b = static_cast<size_t>(K) * N * sizeof(float);
    size_t bytes_c = static_cast<size_t>(M) * N * sizeof(float);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    cudaError_t err;
    if ((err = cudaMalloc(&dA, bytes_a)) != cudaSuccess ||
        (err = cudaMalloc(&dB, bytes_b)) != cudaSuccess ||
        (err = cudaMalloc(&dC, bytes_c)) != cudaSuccess) {
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        res.status = static_cast<int32_t>(err);
        return res;
    }

    cublasHandle_t handle = nullptr;
    if (variant == 3) {
        cublasCreate(&handle);
    }

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;

    cudaEventRecord(ev.a);
    cudaMemcpy(dA, A_host, bytes_a, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B_host, bytes_b, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    for (int32_t w = 0; w < warmup; ++w) {
        launch_sgemm_variant(M, N, K, dA, dB, dC, variant, handle);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        launch_sgemm_variant(M, N, K, dA, dB, dC, variant, handle);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(C_host, dC, bytes_c, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    err = cudaGetLastError();
    res.status = static_cast<int32_t>(err);
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;

    double flops = 2.0 * static_cast<double>(M) * N * K;
    double bytes = static_cast<double>(bytes_a + bytes_b + bytes_c);
    if (kernel_ms > 0.0) {
        res.gflops = (flops / 1e9) / (kernel_ms / 1e3);
        res.bw_gbps = (bytes / 1e9) / (kernel_ms / 1e3);
    }

    if (handle) cublasDestroy(handle);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_fused_linear_activation(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, const float* bias_host, float* C_host,
    int32_t activation, int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (repeats <= 0) repeats = 10;
    size_t ba = static_cast<size_t>(M) * K * sizeof(float);
    size_t bb = static_cast<size_t>(K) * N * sizeof(float);
    size_t bbias = static_cast<size_t>(N) * sizeof(float);
    size_t bc = static_cast<size_t>(M) * N * sizeof(float);

    float *dA = nullptr, *dB = nullptr, *dBias = nullptr, *dC = nullptr;
    cudaMalloc(&dA, ba);
    cudaMalloc(&dB, bb);
    if (bias_host) cudaMalloc(&dBias, bbias);
    cudaMalloc(&dC, bc);

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;

    cudaEventRecord(ev.a);
    cudaMemcpy(dA, A_host, ba, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B_host, bb, cudaMemcpyHostToDevice);
    if (bias_host) cudaMemcpy(dBias, bias_host, bbias, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    dim3 block(NB_TILE, NB_TILE);
    dim3 grid((N + NB_TILE - 1) / NB_TILE, (M + NB_TILE - 1) / NB_TILE);

    for (int32_t w = 0; w < warmup; ++w) {
        sgemm_fused_epilogue_kernel<<<grid, block>>>(M, N, K, dA, dB, dBias, dC, activation);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        sgemm_fused_epilogue_kernel<<<grid, block>>>(M, N, K, dA, dB, dBias, dC, activation);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(C_host, dC, bc, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;
    double flops = 2.0 * M * N * K + (activation == 2 ? 10.0 : 2.0) * M * N;
    double bytes = static_cast<double>(ba + bb + (bias_host ? bbias : 0) + bc);
    if (kernel_ms > 0.0) {
        res.gflops = (flops / 1e9) / (kernel_ms / 1e3);
        res.bw_gbps = (bytes / 1e9) / (kernel_ms / 1e3);
    }

    cudaFree(dA);
    cudaFree(dB);
    if (dBias) cudaFree(dBias);
    cudaFree(dC);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_unfused_linear_activation(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, const float* bias_host, float* C_host,
    int32_t activation, int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (repeats <= 0) repeats = 10;
    size_t ba = static_cast<size_t>(M) * K * sizeof(float);
    size_t bb = static_cast<size_t>(K) * N * sizeof(float);
    size_t bbias = static_cast<size_t>(N) * sizeof(float);
    size_t bc = static_cast<size_t>(M) * N * sizeof(float);

    float *dA = nullptr, *dB = nullptr, *dBias = nullptr, *dC = nullptr;
    cudaMalloc(&dA, ba);
    cudaMalloc(&dB, bb);
    if (bias_host) cudaMalloc(&dBias, bbias);
    cudaMalloc(&dC, bc);

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    cudaEventRecord(ev.a);
    cudaMemcpy(dA, A_host, ba, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B_host, bb, cudaMemcpyHostToDevice);
    if (bias_host) cudaMemcpy(dBias, bias_host, bbias, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    dim3 block(NB_TILE, NB_TILE);
    dim3 grid((N + NB_TILE - 1) / NB_TILE, (M + NB_TILE - 1) / NB_TILE);

    for (int32_t w = 0; w < warmup; ++w) {
        sgemm_tiled_smem_kernel<<<grid, block>>>(M, N, K, dA, dB, dC);
        bias_activation_kernel<<<grid, block>>>(M, N, dBias, dC, activation);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        sgemm_tiled_smem_kernel<<<grid, block>>>(M, N, K, dA, dB, dC);
        bias_activation_kernel<<<grid, block>>>(M, N, dBias, dC, activation);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(C_host, dC, bc, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;
    double flops = 2.0 * M * N * K + (activation == 2 ? 10.0 : 2.0) * M * N;
    double bytes = static_cast<double>(ba + bb + (bias_host ? bbias : 0) + 3 * bc);
    if (kernel_ms > 0.0) {
        res.gflops = (flops / 1e9) / (kernel_ms / 1e3);
        res.bw_gbps = (bytes / 1e9) / (kernel_ms / 1e3);
    }

    cudaFree(dA);
    cudaFree(dB);
    if (dBias) cudaFree(dBias);
    cudaFree(dC);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_softmax_online(
    int32_t rows, int32_t cols,
    const float* X_host, float* Y_host,
    int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (repeats <= 0) repeats = 10;
    size_t bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    float *dX = nullptr, *dY = nullptr;
    cudaMalloc(&dX, bytes);
    cudaMalloc(&dY, bytes);

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    cudaEventRecord(ev.a);
    cudaMemcpy(dX, X_host, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    int threads = std::min(256, std::max(32, ((cols + 31) / 32) * 32));
    for (int32_t w = 0; w < warmup; ++w) {
        online_softmax_kernel<<<rows, threads>>>(rows, cols, dX, dY);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        online_softmax_kernel<<<rows, threads>>>(rows, cols, dX, dY);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(Y_host, dY, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;
    if (kernel_ms > 0.0) {
        res.bw_gbps = (2.0 * bytes / 1e9) / (kernel_ms / 1e3);
    }
    cudaFree(dX);
    cudaFree(dY);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_layernorm(
    int32_t rows, int32_t cols,
    const float* X_host, const float* gamma_host, const float* beta_host,
    float* Y_host, float eps, int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (repeats <= 0) repeats = 10;
    size_t bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    size_t pbytes = static_cast<size_t>(cols) * sizeof(float);
    float *dX = nullptr, *dG = nullptr, *dB = nullptr, *dY = nullptr;
    cudaMalloc(&dX, bytes);
    cudaMalloc(&dY, bytes);
    if (gamma_host) cudaMalloc(&dG, pbytes);
    if (beta_host) cudaMalloc(&dB, pbytes);

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    cudaEventRecord(ev.a);
    cudaMemcpy(dX, X_host, bytes, cudaMemcpyHostToDevice);
    if (gamma_host) cudaMemcpy(dG, gamma_host, pbytes, cudaMemcpyHostToDevice);
    if (beta_host) cudaMemcpy(dB, beta_host, pbytes, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    int threads = std::min(256, std::max(32, ((cols + 31) / 32) * 32));
    for (int32_t w = 0; w < warmup; ++w) {
        layernorm_fused_kernel<<<rows, threads>>>(rows, cols, dX, dG, dB, dY, eps);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        layernorm_fused_kernel<<<rows, threads>>>(rows, cols, dX, dG, dB, dY, eps);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(Y_host, dY, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;
    if (kernel_ms > 0.0) {
        res.bw_gbps = (2.0 * bytes / 1e9) / (kernel_ms / 1e3);
    }
    cudaFree(dX);
    cudaFree(dY);
    if (dG) cudaFree(dG);
    if (dB) cudaFree(dB);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_transpose(
    int32_t rows, int32_t cols,
    const float* X_host, float* Y_host,
    int32_t variant, int32_t warmup, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (repeats <= 0) repeats = 10;
    size_t bytes = static_cast<size_t>(rows) * cols * sizeof(float);
    float *dX = nullptr, *dY = nullptr;
    cudaMalloc(&dX, bytes);
    cudaMalloc(&dY, bytes);

    ScopedEvents ev;
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    cudaEventRecord(ev.a);
    cudaMemcpy(dX, X_host, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);

    dim3 block(NB_TILE, NB_TILE);
    dim3 grid((cols + NB_TILE - 1) / NB_TILE, (rows + NB_TILE - 1) / NB_TILE);
    auto run_once = [&]() {
        if (variant == 0) transpose_naive_kernel<<<grid, block>>>(rows, cols, dX, dY);
        else transpose_smem_padded_kernel<<<grid, block>>>(rows, cols, dX, dY);
    };
    for (int32_t w = 0; w < warmup; ++w) run_once();
    cudaDeviceSynchronize();

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) run_once();
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&kernel_ms, ev.a, ev.b);
    kernel_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    cudaMemcpy(Y_host, dY, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.kernel_ms = kernel_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + kernel_ms + d2h_ms;
    if (kernel_ms > 0.0) {
        res.bw_gbps = (2.0 * bytes / 1e9) / (kernel_ms / 1e3);
    }
    cudaFree(dX);
    cudaFree(dY);
    return res;
}

NB_CUDA_API NBCUDATimingResult nb_cuda_pcie_bandwidth(
    int64_t num_bytes, int32_t use_pinned, int32_t repeats
) {
    NBCUDATimingResult res{};
    if (num_bytes <= 0) num_bytes = 64LL * 1024 * 1024;
    if (repeats <= 0) repeats = 10;

    void* h_buf = nullptr;
    void* d_buf = nullptr;
    if (use_pinned) {
        cudaHostAlloc(&h_buf, num_bytes, cudaHostAllocDefault);
    } else {
        h_buf = std::malloc(static_cast<size_t>(num_bytes));
    }
    std::memset(h_buf, 0x3f, static_cast<size_t>(num_bytes));
    cudaMalloc(&d_buf, static_cast<size_t>(num_bytes));

    ScopedEvents ev;
    float h2d_ms = 0.0f, d2h_ms = 0.0f;
    cudaMemcpy(d_buf, h_buf, static_cast<size_t>(num_bytes), cudaMemcpyHostToDevice);
    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        cudaMemcpy(d_buf, h_buf, static_cast<size_t>(num_bytes), cudaMemcpyHostToDevice);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&h2d_ms, ev.a, ev.b);
    h2d_ms /= static_cast<float>(repeats);

    cudaEventRecord(ev.a);
    for (int32_t r = 0; r < repeats; ++r) {
        cudaMemcpy(h_buf, d_buf, static_cast<size_t>(num_bytes), cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(ev.b);
    cudaEventSynchronize(ev.b);
    cudaEventElapsedTime(&d2h_ms, ev.a, ev.b);
    d2h_ms /= static_cast<float>(repeats);

    res.status = static_cast<int32_t>(cudaGetLastError());
    res.h2d_ms = h2d_ms;
    res.d2h_ms = d2h_ms;
    res.total_ms = h2d_ms + d2h_ms;
    if (res.total_ms > 0.0) {
        res.bw_gbps = (2.0 * static_cast<double>(num_bytes) / 1e9) / (res.total_ms / 1e3);
    }
    if (use_pinned) cudaFreeHost(h_buf);
    else std::free(h_buf);
    cudaFree(d_buf);
    return res;
}

} /* extern "C" */
