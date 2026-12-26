#ifndef NEURALBENCH_CUDA_KERNELS_CUH
#define NEURALBENCH_CUDA_KERNELS_CUH

#include <cuda_runtime.h>
#include <stdint.h>

#define NB_CHECK_CUDA(expr)                                                    \
    do {                                                                       \
        cudaError_t err__ = (expr);                                            \
        if (err__ != cudaSuccess) {                                            \
            return static_cast<int32_t>(err__);                                \
        }                                                                      \
    } while (0)

/* SGEMM tile constants */
constexpr int NB_TILE = 32;
constexpr int NB_BM = 128;
constexpr int NB_BN = 128;
constexpr int NB_BK = 8;
constexpr int NB_TM = 8;
constexpr int NB_TN = 8;

/* SGEMM kernels */
__global__ void sgemm_naive_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
);

__global__ void sgemm_tiled_smem_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
);

__global__ void sgemm_reg_blocked_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
);

/* Fused & elementwise kernels */
__global__ void sgemm_fused_epilogue_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int activation
);

__global__ void bias_activation_kernel(
    int M, int N,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int activation
);

__global__ void online_softmax_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
);

__global__ void layernorm_fused_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    float eps
);

/* Transpose kernels */
__global__ void transpose_naive_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
);

__global__ void transpose_smem_padded_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
);

#endif /* NEURALBENCH_CUDA_KERNELS_CUH */
