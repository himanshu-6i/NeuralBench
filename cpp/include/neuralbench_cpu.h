#ifndef NEURALBENCH_CPU_H
#define NEURALBENCH_CPU_H

#include <stdint.h>

#ifdef _WIN32
  #ifdef NEURALBENCH_BUILD_DLL
    #define NB_API __declspec(dllexport)
  #else
    #define NB_API __declspec(dllimport)
  #endif
#else
  #define NB_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t logical_cores;
    int32_t openmp_threads;
    int32_t has_avx2;
    int32_t has_fma;
    int32_t has_avx512f;
    int32_t simd_lanes_fp32;
    char compiler[64];
} NBCPUInfo;

/* Returns hardware and compiler capabilities detected at runtime. */
NB_API void nb_cpu_get_info(NBCPUInfo* info);

/* Sets OpenMP thread count (if compiled with OpenMP). Returns active threads. */
NB_API int32_t nb_cpu_set_threads(int32_t num_threads);

/*
 * Matrix multiplication optimization ladder: C[M, N] = A[M, K] * B[K, N]
 * All functions return pure kernel elapsed time in milliseconds (excluding setup).
 */
NB_API double nb_sgemm_naive(int32_t M, int32_t N, int32_t K,
                             const float* A, const float* B, float* C);

NB_API double nb_sgemm_reordered(int32_t M, int32_t N, int32_t K,
                                 const float* A, const float* B, float* C);

NB_API double nb_sgemm_tiled(int32_t M, int32_t N, int32_t K,
                             const float* A, const float* B, float* C,
                             int32_t block_size);

NB_API double nb_sgemm_avx2_blocked(int32_t M, int32_t N, int32_t K,
                                    const float* A, const float* B, float* C);

/*
 * Operator fusion benchmark:
 *   activation: 0 = identity, 1 = ReLU, 2 = GELU (tanh approximation)
 *   C[m, n] = activation((A * B)[m, n] + bias[n])
 */
NB_API double nb_unfused_linear_activation(int32_t M, int32_t N, int32_t K,
                                           const float* A, const float* B,
                                           const float* bias, float* C,
                                           int32_t activation);

NB_API double nb_fused_linear_activation(int32_t M, int32_t N, int32_t K,
                                         const float* A, const float* B,
                                         const float* bias, float* C,
                                         int32_t activation);

/*
 * Dynamic symmetric INT8 quantized GEMM with INT32 accumulation.
 * Returns pure compute+quantization elapsed time in milliseconds.
 */
NB_API double nb_int8_gemm_dynamic(int32_t M, int32_t N, int32_t K,
                                   const float* A, const float* B, float* C,
                                   float* out_scale_a, float* out_scale_b);

/* Row-wise softmax: standard 3-pass vs online 2-pass (Milakov-Gimelshein). */
NB_API double nb_softmax_naive(int32_t rows, int32_t cols,
                               const float* X, float* Y);

NB_API double nb_softmax_online(int32_t rows, int32_t cols,
                                const float* X, float* Y);

/* Fused single-pass Welford LayerNorm with affine scale/shift. */
NB_API double nb_layernorm_fused(int32_t rows, int32_t cols,
                                 const float* X, const float* gamma,
                                 const float* beta, float* Y, float eps);

/* Matrix transpose: naive strided write vs cache-blocked tiled transpose. */
NB_API double nb_transpose_naive(int32_t rows, int32_t cols,
                                 const float* X, float* Y);

NB_API double nb_transpose_blocked(int32_t rows, int32_t cols,
                                   const float* X, float* Y, int32_t tile);

/*
 * STREAM Triad memory bandwidth microbenchmark: a[i] = b[i] + scalar * c[i].
 * Measures sustained DRAM read+write bandwidth in GB/s (3 * n * sizeof(float) bytes).
 */
NB_API double nb_stream_triad(int64_t n, int32_t repeats,
                              double* out_bandwidth_gbps);

/*
 * Calibrated peak FP32 FLOP/s microbenchmark using independent FMA chains
 * (register-resident to stay strictly compute-bound).
 */
NB_API double nb_peak_fma_gflops(int32_t iterations);

#ifdef __cplusplus
}
#endif

#endif /* NEURALBENCH_CPU_H */
