#define NEURALBENCH_BUILD_DLL
#include "neuralbench_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#ifdef _OPENMP
  #include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline float apply_activation(float x, int32_t activation) {
    if (activation == 1) {
        return x > 0.0f ? x : 0.0f;
    }
    if (activation == 2) {
        /* Hendrycks & Gimpel tanh GELU approximation */
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        float x3 = x * x * x;
        return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x3)));
    }
    return x;
}

inline int32_t runtime_avx2() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

inline int32_t runtime_fma() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("fma") ? 1 : 0;
#else
    return 0;
#endif
}

inline int32_t runtime_avx512f() {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
#else
    return 0;
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
/* Horizontal sum of 8 floats inside a __m256 register. */
inline float hsum256_ps(__m256 v) {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    low = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(low);
    __m128 sums = _mm_add_ps(low, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/*
 * 4x16 register-blocked AVX2+FMA microkernel over a packed panel slice.
 * Accumulates C[mr:mr+4, nr:nr+16] in 8 YMM registers (2 YMM vectors per row).
 */
inline void microkernel_4x16_avx2(
    int32_t kc,
    const float* A, int32_t lda,
    const float* B, int32_t ldb,
    float* C, int32_t ldc,
    bool accumulate
) {
    __m256 c00 = accumulate ? _mm256_loadu_ps(C + 0 * ldc + 0) : _mm256_setzero_ps();
    __m256 c01 = accumulate ? _mm256_loadu_ps(C + 0 * ldc + 8) : _mm256_setzero_ps();
    __m256 c10 = accumulate ? _mm256_loadu_ps(C + 1 * ldc + 0) : _mm256_setzero_ps();
    __m256 c11 = accumulate ? _mm256_loadu_ps(C + 1 * ldc + 8) : _mm256_setzero_ps();
    __m256 c20 = accumulate ? _mm256_loadu_ps(C + 2 * ldc + 0) : _mm256_setzero_ps();
    __m256 c21 = accumulate ? _mm256_loadu_ps(C + 2 * ldc + 8) : _mm256_setzero_ps();
    __m256 c30 = accumulate ? _mm256_loadu_ps(C + 3 * ldc + 0) : _mm256_setzero_ps();
    __m256 c31 = accumulate ? _mm256_loadu_ps(C + 3 * ldc + 8) : _mm256_setzero_ps();

    for (int32_t k = 0; k < kc; ++k) {
        const float* bp = B + static_cast<size_t>(k) * ldb;
        __m256 b0 = _mm256_loadu_ps(bp + 0);
        __m256 b1 = _mm256_loadu_ps(bp + 8);

        __m256 a0 = _mm256_set1_ps(A[0 * lda + k]);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        __m256 a1 = _mm256_set1_ps(A[1 * lda + k]);
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        __m256 a2 = _mm256_set1_ps(A[2 * lda + k]);
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        __m256 a3 = _mm256_set1_ps(A[3 * lda + k]);
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);
    }

    _mm256_storeu_ps(C + 0 * ldc + 0, c00);
    _mm256_storeu_ps(C + 0 * ldc + 8, c01);
    _mm256_storeu_ps(C + 1 * ldc + 0, c10);
    _mm256_storeu_ps(C + 1 * ldc + 8, c11);
    _mm256_storeu_ps(C + 2 * ldc + 0, c20);
    _mm256_storeu_ps(C + 2 * ldc + 8, c21);
    _mm256_storeu_ps(C + 3 * ldc + 0, c30);
    _mm256_storeu_ps(C + 3 * ldc + 8, c31);
}
#endif

} /* namespace */

extern "C" {

NB_API void nb_cpu_get_info(NBCPUInfo* info) {
    if (!info) return;
    std::memset(info, 0, sizeof(NBCPUInfo));
    info->logical_cores = static_cast<int32_t>(std::thread::hardware_concurrency());
#ifdef _OPENMP
    info->openmp_threads = omp_get_max_threads();
#else
    info->openmp_threads = 1;
#endif
    info->has_avx2 = runtime_avx2();
    info->has_fma = runtime_fma();
    info->has_avx512f = runtime_avx512f();
    if (info->has_avx512f) {
        info->simd_lanes_fp32 = 16;
    } else if (info->has_avx2) {
        info->simd_lanes_fp32 = 8;
    } else {
        info->simd_lanes_fp32 = 4;
    }
#if defined(__clang__)
    std::snprintf(info->compiler, sizeof(info->compiler), "Clang %d.%d.%d",
                  __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
    std::snprintf(info->compiler, sizeof(info->compiler), "GCC %d.%d.%d",
                  __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
    std::snprintf(info->compiler, sizeof(info->compiler), "MSVC %d", _MSC_VER);
#else
    std::snprintf(info->compiler, sizeof(info->compiler), "Unknown C++");
#endif
}

NB_API int32_t nb_cpu_set_threads(int32_t num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) {
        omp_set_num_threads(num_threads);
    }
    return omp_get_max_threads();
#else
    (void)num_threads;
    return 1;
#endif
}

NB_API double nb_sgemm_naive(int32_t M, int32_t N, int32_t K,
                             const float* A, const float* B, float* C) {
    auto t0 = Clock::now();
    for (int32_t i = 0; i < M; ++i) {
        for (int32_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                acc += A[static_cast<size_t>(i) * K + k] *
                       B[static_cast<size_t>(k) * N + j];
            }
            C[static_cast<size_t>(i) * N + j] = acc;
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_sgemm_reordered(int32_t M, int32_t N, int32_t K,
                                 const float* A, const float* B, float* C) {
    auto t0 = Clock::now();
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
    for (int32_t i = 0; i < M; ++i) {
        float* c_row = C + static_cast<size_t>(i) * N;
        const float* a_row = A + static_cast<size_t>(i) * K;
        for (int32_t k = 0; k < K; ++k) {
            const float aik = a_row[k];
            const float* b_row = B + static_cast<size_t>(k) * N;
            for (int32_t j = 0; j < N; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_sgemm_tiled(int32_t M, int32_t N, int32_t K,
                             const float* A, const float* B, float* C,
                             int32_t block_size) {
    if (block_size <= 0) block_size = 64;
    const int32_t bs = block_size;
    auto t0 = Clock::now();
    std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int32_t ii = 0; ii < M; ii += bs) {
        int32_t i_end = std::min(ii + bs, M);
        for (int32_t kk = 0; kk < K; kk += bs) {
            int32_t k_end = std::min(kk + bs, K);
            for (int32_t jj = 0; jj < N; jj += bs) {
                int32_t j_end = std::min(jj + bs, N);
                for (int32_t i = ii; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * N;
                    const float* a_row = A + static_cast<size_t>(i) * K;
                    for (int32_t k = kk; k < k_end; ++k) {
                        const float aik = a_row[k];
                        const float* b_row = B + static_cast<size_t>(k) * N;
                        #pragma omp simd
                        for (int32_t j = jj; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_sgemm_avx2_blocked(int32_t M, int32_t N, int32_t K,
                                    const float* A, const float* B, float* C) {
#if defined(__AVX2__) && defined(__FMA__)
    constexpr int32_t MC = 64;
    constexpr int32_t KC = 128;
    constexpr int32_t NC = 256;
    auto t0 = Clock::now();

    #pragma omp parallel for schedule(static)
    for (int32_t ii = 0; ii < M; ii += MC) {
        const int32_t i_end = std::min(ii + MC, M);
        for (int32_t jj = 0; jj < N; jj += NC) {
            const int32_t j_end = std::min(jj + NC, N);
            for (int32_t kk = 0; kk < K; kk += KC) {
                const int32_t kc = std::min(KC, K - kk);
                const bool accum = (kk > 0);
                int32_t i = ii;
                for (; i + 4 <= i_end; i += 4) {
                    int32_t j = jj;
                    for (; j + 16 <= j_end; j += 16) {
                        microkernel_4x16_avx2(
                            kc,
                            A + static_cast<size_t>(i) * K + kk, K,
                            B + static_cast<size_t>(kk) * N + j, N,
                            C + static_cast<size_t>(i) * N + j, N,
                            accum
                        );
                    }
                    /* Scalar tail for remaining columns */
                    for (; j < j_end; ++j) {
                        for (int32_t ir = 0; ir < 4; ++ir) {
                            float sum = accum ? C[static_cast<size_t>(i + ir) * N + j] : 0.0f;
                            for (int32_t k = 0; k < kc; ++k) {
                                sum += A[static_cast<size_t>(i + ir) * K + kk + k] *
                                       B[static_cast<size_t>(kk + k) * N + j];
                            }
                            C[static_cast<size_t>(i + ir) * N + j] = sum;
                        }
                    }
                }
                /* Scalar tail for remaining rows */
                for (; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * N;
                    if (!accum) {
                        std::fill(c_row + jj, c_row + j_end, 0.0f);
                    }
                    for (int32_t k = 0; k < kc; ++k) {
                        const float aik = A[static_cast<size_t>(i) * K + kk + k];
                        const float* b_row = B + static_cast<size_t>(kk + k) * N;
                        #pragma omp simd
                        for (int32_t j = jj; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            }
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
#else
    return nb_sgemm_tiled(M, N, K, A, B, C, 64);
#endif
}

NB_API double nb_unfused_linear_activation(int32_t M, int32_t N, int32_t K,
                                           const float* A, const float* B,
                                           const float* bias, float* C,
                                           int32_t activation) {
    auto t0 = Clock::now();
    /* Pass 1: Matrix multiplication writes entire C to memory */
    (void)nb_sgemm_avx2_blocked(M, N, K, A, B, C);

    /* Pass 2: Read C back from memory, add bias, write C */
    if (bias) {
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < M; ++i) {
            float* c_row = C + static_cast<size_t>(i) * N;
            #pragma omp simd
            for (int32_t j = 0; j < N; ++j) {
                c_row[j] += bias[j];
            }
        }
    }

    /* Pass 3: Read C again, apply activation, write C */
    if (activation != 0) {
        const size_t total = static_cast<size_t>(M) * N;
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < static_cast<int64_t>(total); ++idx) {
            C[idx] = apply_activation(C[idx], activation);
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_fused_linear_activation(int32_t M, int32_t N, int32_t K,
                                         const float* A, const float* B,
                                         const float* bias, float* C,
                                         int32_t activation) {
    constexpr int32_t MC = 64;
    constexpr int32_t KC = 128;
    constexpr int32_t NC = 256;
    auto t0 = Clock::now();

    #pragma omp parallel for schedule(static)
    for (int32_t ii = 0; ii < M; ii += MC) {
        const int32_t i_end = std::min(ii + MC, M);
        for (int32_t jj = 0; jj < N; jj += NC) {
            const int32_t j_end = std::min(jj + NC, N);
            for (int32_t kk = 0; kk < K; kk += KC) {
                const int32_t kc = std::min(KC, K - kk);
                const bool accum = (kk > 0);
#if defined(__AVX2__) && defined(__FMA__)
                int32_t i = ii;
                for (; i + 4 <= i_end; i += 4) {
                    int32_t j = jj;
                    for (; j + 16 <= j_end; j += 16) {
                        microkernel_4x16_avx2(
                            kc,
                            A + static_cast<size_t>(i) * K + kk, K,
                            B + static_cast<size_t>(kk) * N + j, N,
                            C + static_cast<size_t>(i) * N + j, N,
                            accum
                        );
                    }
                    for (; j < j_end; ++j) {
                        for (int32_t ir = 0; ir < 4; ++ir) {
                            float sum = accum ? C[static_cast<size_t>(i + ir) * N + j] : 0.0f;
                            for (int32_t k = 0; k < kc; ++k) {
                                sum += A[static_cast<size_t>(i + ir) * K + kk + k] *
                                       B[static_cast<size_t>(kk + k) * N + j];
                            }
                            C[static_cast<size_t>(i + ir) * N + j] = sum;
                        }
                    }
                }
                for (; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * N;
                    if (!accum) {
                        std::fill(c_row + jj, c_row + j_end, 0.0f);
                    }
                    for (int32_t k = 0; k < kc; ++k) {
                        const float aik = A[static_cast<size_t>(i) * K + kk + k];
                        const float* b_row = B + static_cast<size_t>(kk + k) * N;
                        #pragma omp simd
                        for (int32_t j = jj; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
#else
                for (int32_t i = ii; i < i_end; ++i) {
                    float* c_row = C + static_cast<size_t>(i) * N;
                    if (!accum) {
                        std::fill(c_row + jj, c_row + j_end, 0.0f);
                    }
                    for (int32_t k = 0; k < kc; ++k) {
                        const float aik = A[static_cast<size_t>(i) * K + kk + k];
                        const float* b_row = B + static_cast<size_t>(kk + k) * N;
                        #pragma omp simd
                        for (int32_t j = jj; j < j_end; ++j) {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
#endif
            }
            /* Fused epilogue executes while C tile [ii:i_end, jj:j_end] is hot in L1/L2 cache! */
            for (int32_t i = ii; i < i_end; ++i) {
                float* c_row = C + static_cast<size_t>(i) * N;
                for (int32_t j = jj; j < j_end; ++j) {
                    float v = c_row[j] + (bias ? bias[j] : 0.0f);
                    c_row[j] = apply_activation(v, activation);
                }
            }
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_int8_gemm_dynamic(int32_t M, int32_t N, int32_t K,
                                   const float* A, const float* B, float* C,
                                   float* out_scale_a, float* out_scale_b) {
    const size_t size_a = static_cast<size_t>(M) * K;
    const size_t size_b = static_cast<size_t>(K) * N;
    std::vector<int8_t> qa(size_a);
    std::vector<int8_t> qb(size_b);
    /* Transpose quantized B for sequential dot product access */
    std::vector<int8_t> qb_t(static_cast<size_t>(N) * K);

    auto t0 = Clock::now();
    float max_a = 0.0f;
    #pragma omp parallel for reduction(max:max_a) schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(size_a); ++idx) {
        float v = std::fabs(A[idx]);
        if (v > max_a) max_a = v;
    }
    float max_b = 0.0f;
    #pragma omp parallel for reduction(max:max_b) schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(size_b); ++idx) {
        float v = std::fabs(B[idx]);
        if (v > max_b) max_b = v;
    }

    const float scale_a = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
    const float scale_b = (max_b > 1e-12f) ? (max_b / 127.0f) : 1.0f;
    const float inv_a = 1.0f / scale_a;
    const float inv_b = 1.0f / scale_b;
    const float combined_scale = scale_a * scale_b;

    #pragma omp parallel for schedule(static)
    for (int64_t idx = 0; idx < static_cast<int64_t>(size_a); ++idx) {
        int32_t q = static_cast<int32_t>(std::lrintf(A[idx] * inv_a));
        qa[idx] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }

    #pragma omp parallel for schedule(static)
    for (int32_t k = 0; k < K; ++k) {
        const float* b_row = B + static_cast<size_t>(k) * N;
        for (int32_t j = 0; j < N; ++j) {
            int32_t q = static_cast<int32_t>(std::lrintf(b_row[j] * inv_b));
            qb_t[static_cast<size_t>(j) * K + k] =
                static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }

    /* Cache-blocked INT8 dot products with INT32 accumulator */
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < M; ++i) {
        const int8_t* a_row = qa.data() + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        for (int32_t j = 0; j < N; ++j) {
            const int8_t* b_col = qb_t.data() + static_cast<size_t>(j) * K;
            int32_t acc = 0;
            #pragma omp simd reduction(+:acc)
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(a_row[k]) * static_cast<int32_t>(b_col[k]);
            }
            c_row[j] = static_cast<float>(acc) * combined_scale;
        }
    }
    auto t1 = Clock::now();
    if (out_scale_a) *out_scale_a = scale_a;
    if (out_scale_b) *out_scale_b = scale_b;
    return elapsed_ms(t0, t1);
}

NB_API double nb_softmax_naive(int32_t rows, int32_t cols,
                               const float* X, float* Y) {
    auto t0 = Clock::now();
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < rows; ++r) {
        const float* x_row = X + static_cast<size_t>(r) * cols;
        float* y_row = Y + static_cast<size_t>(r) * cols;
        /* Pass 1: find row max */
        float row_max = -std::numeric_limits<float>::infinity();
        for (int32_t c = 0; c < cols; ++c) {
            if (x_row[c] > row_max) row_max = x_row[c];
        }
        /* Pass 2: compute exp and accumulate denom */
        float sum = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            float e = std::exp(x_row[c] - row_max);
            y_row[c] = e;
            sum += e;
        }
        /* Pass 3: normalize */
        float inv_sum = 1.0f / sum;
        for (int32_t c = 0; c < cols; ++c) {
            y_row[c] *= inv_sum;
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_softmax_online(int32_t rows, int32_t cols,
                                const float* X, float* Y) {
    auto t0 = Clock::now();
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < rows; ++r) {
        const float* x_row = X + static_cast<size_t>(r) * cols;
        float* y_row = Y + static_cast<size_t>(r) * cols;
        /* Single pass online normalizer (Milakov & Gimelshein) */
        float m = -std::numeric_limits<float>::infinity();
        float d = 0.0f;
        for (int32_t c = 0; c < cols; ++c) {
            float x = x_row[c];
            if (x > m) {
                d = d * std::exp(m - x) + 1.0f;
                m = x;
            } else {
                d += std::exp(x - m);
            }
        }
        const float inv_d = 1.0f / d;
        #pragma omp simd
        for (int32_t c = 0; c < cols; ++c) {
            y_row[c] = std::exp(x_row[c] - m) * inv_d;
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_layernorm_fused(int32_t rows, int32_t cols,
                                 const float* X, const float* gamma,
                                 const float* beta, float* Y, float eps) {
    auto t0 = Clock::now();
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < rows; ++r) {
        const float* x_row = X + static_cast<size_t>(r) * cols;
        float* y_row = Y + static_cast<size_t>(r) * cols;
        /* Welford's numerically stable single-pass mean & variance */
        double mean = 0.0;
        double m2 = 0.0;
        for (int32_t c = 0; c < cols; ++c) {
            double x = static_cast<double>(x_row[c]);
            double delta = x - mean;
            mean += delta / static_cast<double>(c + 1);
            double delta2 = x - mean;
            m2 += delta * delta2;
        }
        const float mu = static_cast<float>(mean);
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(m2 / cols) + eps);
        #pragma omp simd
        for (int32_t c = 0; c < cols; ++c) {
            float g = gamma ? gamma[c] : 1.0f;
            float b = beta ? beta[c] : 0.0f;
            y_row[c] = (x_row[c] - mu) * inv_std * g + b;
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_transpose_naive(int32_t rows, int32_t cols,
                                 const float* X, float* Y) {
    auto t0 = Clock::now();
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            Y[static_cast<size_t>(c) * rows + r] = X[static_cast<size_t>(r) * cols + c];
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_transpose_blocked(int32_t rows, int32_t cols,
                                   const float* X, float* Y, int32_t tile) {
    if (tile <= 0) tile = 32;
    auto t0 = Clock::now();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int32_t rr = 0; rr < rows; rr += tile) {
        for (int32_t cc = 0; cc < cols; cc += tile) {
            int32_t r_end = std::min(rr + tile, rows);
            int32_t c_end = std::min(cc + tile, cols);
            for (int32_t r = rr; r < r_end; ++r) {
                for (int32_t c = cc; c < c_end; ++c) {
                    Y[static_cast<size_t>(c) * rows + r] =
                        X[static_cast<size_t>(r) * cols + c];
                }
            }
        }
    }
    auto t1 = Clock::now();
    return elapsed_ms(t0, t1);
}

NB_API double nb_stream_triad(int64_t n, int32_t repeats,
                              double* out_bandwidth_gbps) {
    if (n <= 0) n = 16777216; /* 64 MiB per array -> 192 MiB exceeds LLC */
    if (repeats <= 0) repeats = 5;
    std::vector<float> a(static_cast<size_t>(n), 0.0f);
    std::vector<float> b(static_cast<size_t>(n), 1.5f);
    std::vector<float> c(static_cast<size_t>(n), 2.5f);
    constexpr float scalar = 3.0f;

    /* Warmup */
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        a[i] = b[i] + scalar * c[i];
    }

    double best_ms = std::numeric_limits<double>::max();
    for (int32_t rep = 0; rep < repeats; ++rep) {
        auto t0 = Clock::now();
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            a[i] = b[i] + scalar * c[i];
        }
        auto t1 = Clock::now();
        double ms = elapsed_ms(t0, t1);
        if (ms < best_ms) best_ms = ms;
    }

    /* Prevent dead-code elimination */
    volatile float sink = a[n / 2];
    (void)sink;

    double total_bytes = 3.0 * static_cast<double>(n) * static_cast<double>(sizeof(float));
    double gbps = (total_bytes / 1e9) / (best_ms / 1e3);
    if (out_bandwidth_gbps) *out_bandwidth_gbps = gbps;
    return best_ms;
}

NB_API double nb_peak_fma_gflops(int32_t iterations) {
    if (iterations <= 0) iterations = 20000000;
    int32_t num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif
    double total_flops = 0.0;
    auto t0 = Clock::now();

    #pragma omp parallel reduction(+:total_flops)
    {
        float x0 = 1.0001f, x1 = 1.0002f, x2 = 1.0003f, x3 = 1.0004f;
        float x4 = 1.0005f, x5 = 1.0006f, x6 = 1.0007f, x7 = 1.0008f;
        float a = 0.99999f, b = 0.00001f;
        volatile float sink = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 v0 = _mm256_set1_ps(x0), v1 = _mm256_set1_ps(x1);
        __m256 v2 = _mm256_set1_ps(x2), v3 = _mm256_set1_ps(x3);
        __m256 v4 = _mm256_set1_ps(x4), v5 = _mm256_set1_ps(x5);
        __m256 v6 = _mm256_set1_ps(x6), v7 = _mm256_set1_ps(x7);
        __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(b);
        for (int32_t i = 0; i < iterations; ++i) {
            v0 = _mm256_fmadd_ps(v0, va, vb);
            v1 = _mm256_fmadd_ps(v1, va, vb);
            v2 = _mm256_fmadd_ps(v2, va, vb);
            v3 = _mm256_fmadd_ps(v3, va, vb);
            v4 = _mm256_fmadd_ps(v4, va, vb);
            v5 = _mm256_fmadd_ps(v5, va, vb);
            v6 = _mm256_fmadd_ps(v6, va, vb);
            v7 = _mm256_fmadd_ps(v7, va, vb);
#if defined(__GNUC__) || defined(__clang__)
            __asm__ __volatile__("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3),
                                       "+x"(v4), "+x"(v5), "+x"(v6), "+x"(v7));
#endif
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7)));
        sink = hsum256_ps(sum);
        /* 8 registers * 8 lanes * 2 FLOPs (mul+add) */
        total_flops = static_cast<double>(iterations) * 8.0 * 8.0 * 2.0;
#else
        for (int32_t i = 0; i < iterations; ++i) {
            x0 = x0 * a + b; x1 = x1 * a + b;
            x2 = x2 * a + b; x3 = x3 * a + b;
            x4 = x4 * a + b; x5 = x5 * a + b;
            x6 = x6 * a + b; x7 = x7 * a + b;
        }
        sink = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        total_flops = static_cast<double>(iterations) * 8.0 * 2.0;
#endif
        (void)sink;
    }

    auto t1 = Clock::now();
    double sec = elapsed_ms(t0, t1) / 1e3;
    (void)num_threads;
    return sec > 0.0 ? (total_flops / 1e9) / sec : 0.0;
}

} /* extern "C" */
