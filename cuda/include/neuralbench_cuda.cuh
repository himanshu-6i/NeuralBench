#ifndef NEURALBENCH_CUDA_CUH
#define NEURALBENCH_CUDA_CUH

#include <stdint.h>

#ifdef _WIN32
  #ifdef NEURALBENCH_CUDA_BUILD
    #define NB_CUDA_API __declspec(dllexport)
  #else
    #define NB_CUDA_API __declspec(dllimport)
  #endif
#else
  #define NB_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t device_count;
    int32_t device_id;
    char name[128];
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;
    int32_t max_threads_per_sm;
    int32_t shared_mem_per_block;
    int32_t warp_size;
    int32_t memory_bus_width_bits;
    double memory_clock_ghz;
    double core_clock_ghz;
    double total_vram_gb;
    double theoretical_bw_gbps;
} NBCUDADeviceInfo;

typedef struct {
    double kernel_ms;   /* Pure GPU kernel time via cudaEvent */
    double h2d_ms;      /* Host-to-Device transfer time */
    double d2h_ms;      /* Device-to-Host transfer time */
    double total_ms;    /* End-to-end (H2D + kernel + D2H) */
    double gflops;      /* Effective kernel GFLOP/s */
    double bw_gbps;     /* Effective memory bandwidth GB/s */
    int32_t status;     /* 0 = OK, non-zero = CUDA error code */
} NBCUDATimingResult;

NB_CUDA_API int32_t nb_cuda_get_device_info(int32_t device_id, NBCUDADeviceInfo* out_info);

/*
 * SGEMM Optimization Ladder on GPU (row-major FP32: C[M, N] = A[M, K] * B[K, N])
 *   variant:
 *     0 = naive global-memory kernel (uncoalesced B reads)
 *     1 = shared-memory tiled 32x32 with +1 padding (bank-conflict-free)
 *     2 = 2D register-blocked 128x128x8 thread-tiled (BM=128, BN=128, BK=8, TM=8, TN=8)
 *     3 = cuBLAS SGEMM reference (row-major via swapped operands)
 */
NB_CUDA_API NBCUDATimingResult nb_cuda_sgemm(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, float* C_host,
    int32_t variant, int32_t warmup, int32_t repeats
);

/* Fused Bias + Activation Epilogue: C = act(A * B + bias), act: 0=none, 1=ReLU, 2=GELU */
NB_CUDA_API NBCUDATimingResult nb_cuda_fused_linear_activation(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, const float* bias_host, float* C_host,
    int32_t activation, int32_t warmup, int32_t repeats
);

/* Unfused baseline (separate SGEMM kernel + separate Bias/Act kernel) */
NB_CUDA_API NBCUDATimingResult nb_cuda_unfused_linear_activation(
    int32_t M, int32_t N, int32_t K,
    const float* A_host, const float* B_host, const float* bias_host, float* C_host,
    int32_t activation, int32_t warmup, int32_t repeats
);

/* Warp-shuffle online softmax (one warp/block per row, numerically stable) */
NB_CUDA_API NBCUDATimingResult nb_cuda_softmax_online(
    int32_t rows, int32_t cols,
    const float* X_host, float* Y_host,
    int32_t warmup, int32_t repeats
);

/* Fused LayerNorm using warp-shuffle Welford / two-phase parallel reduction */
NB_CUDA_API NBCUDATimingResult nb_cuda_layernorm(
    int32_t rows, int32_t cols,
    const float* X_host, const float* gamma_host, const float* beta_host,
    float* Y_host, float eps, int32_t warmup, int32_t repeats
);

/* Matrix Transpose: variant 0=naive global, 1=shared-mem bank-conflict-free [32][33] */
NB_CUDA_API NBCUDATimingResult nb_cuda_transpose(
    int32_t rows, int32_t cols,
    const float* X_host, float* Y_host,
    int32_t variant, int32_t warmup, int32_t repeats
);

/* PCIe Host<->Device pinned-memory vs pageable bandwidth measurement */
NB_CUDA_API NBCUDATimingResult nb_cuda_pcie_bandwidth(
    int64_t num_bytes, int32_t use_pinned, int32_t repeats
);

#ifdef __cplusplus
}
#endif

#endif /* NEURALBENCH_CUDA_CUH */
