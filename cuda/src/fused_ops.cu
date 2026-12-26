#include "cuda_kernels.cuh"
#include <math.h>
#include <float.h>

__device__ __forceinline__ float nb_device_act(float x, int activation) {
    if (activation == 1) {
        return x > 0.0f ? x : 0.0f;
    }
    if (activation == 2) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        float x3 = x * x * x;
        return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x3)));
    }
    return x;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

/*
 * Fused SGEMM + Bias + Activation Epilogue.
 * Keeps accumulators in registers and applies bias + ReLU/GELU BEFORE writing C
 * to global memory, saving 1 full HBM read + 1 full HBM write of M*N floats!
 */
__global__ void sgemm_fused_epilogue_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int activation
) {
    __shared__ float As[NB_TILE][NB_TILE + 1];
    __shared__ float Bs[NB_TILE][NB_TILE + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * NB_TILE + ty;
    int col = blockIdx.x * NB_TILE + tx;

    float acc = 0.0f;
    int num_tiles = (K + NB_TILE - 1) / NB_TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * NB_TILE + tx;
        int b_row = t * NB_TILE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < NB_TILE; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        float val = bias ? (acc + bias[col]) : acc;
        C[row * N + col] = nb_device_act(val, activation);
    }
}

__global__ void bias_activation_kernel(
    int M, int N,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int activation
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    int idx = row * N + col;
    float val = bias ? (C[idx] + bias[col]) : C[idx];
    C[idx] = nb_device_act(val, activation);
}

/*
 * Numerically Stable Online Softmax using Warp Shuffle Reductions.
 * One block processes one row; combines (max, sumexp) pairs associatively
 * (Milakov & Gimelshein algorithm — foundation of FlashAttention).
 */
struct MaxSumPair {
    float m;
    float d;
};

__device__ __forceinline__ MaxSumPair combine_online(MaxSumPair a, MaxSumPair b) {
    if (a.m == -FLT_MAX) return b;
    if (b.m == -FLT_MAX) return a;
    if (a.m >= b.m) {
        return {a.m, a.d + b.d * expf(b.m - a.m)};
    }
    return {b.m, b.d + a.d * expf(a.m - b.m)};
}

__global__ void online_softmax_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* x_row = X + row * cols;
    float* y_row = Y + row * cols;

    /* Thread-local online accumulation */
    MaxSumPair local = {-FLT_MAX, 0.0f};
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float x = x_row[c];
        MaxSumPair cur = {x, 1.0f};
        local = combine_online(local, cur);
    }

    /* Warp-level associative reduction via __shfl_down_sync */
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        MaxSumPair other;
        other.m = __shfl_down_sync(0xffffffff, local.m, offset);
        other.d = __shfl_down_sync(0xffffffff, local.d, offset);
        local = combine_online(local, other);
    }

    __shared__ float s_max[32];
    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    if (lane == 0) {
        s_max[warp_id] = local.m;
        s_sum[warp_id] = local.d;
    }
    __syncthreads();

    if (warp_id == 0) {
        MaxSumPair agg = (lane < num_warps) ? MaxSumPair{s_max[lane], s_sum[lane]}
                                            : MaxSumPair{-FLT_MAX, 0.0f};
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            MaxSumPair other;
            other.m = __shfl_down_sync(0xffffffff, agg.m, offset);
            other.d = __shfl_down_sync(0xffffffff, agg.d, offset);
            agg = combine_online(agg, other);
        }
        if (lane == 0) {
            s_max[0] = agg.m;
            s_sum[0] = agg.d;
        }
    }
    __syncthreads();

    float row_max = s_max[0];
    float inv_denom = 1.0f / s_sum[0];

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        y_row[c] = expf(x_row[c] - row_max) * inv_denom;
    }
}

/*
 * Fused LayerNorm using Warp-Shuffle Reductions (1 block per row).
 */
__global__ void layernorm_fused_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* x_row = X + row * cols;
    float* y_row = Y + row * cols;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x_row[c];
        sum += v;
        sq_sum = fmaf(v, v, sq_sum);
    }

    sum = warp_reduce_sum(sum);
    sq_sum = warp_reduce_sum(sq_sum);

    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    if (lane == 0) {
        s_sum[warp_id] = sum;
        s_sq[warp_id] = sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ws = (lane < num_warps) ? s_sum[lane] : 0.0f;
        float wq = (lane < num_warps) ? s_sq[lane] : 0.0f;
        ws = warp_reduce_sum(ws);
        wq = warp_reduce_sum(wq);
        if (lane == 0) {
            float mean = ws / static_cast<float>(cols);
            float var = fmaxf(wq / static_cast<float>(cols) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    float mean = s_sum[0];
    float inv_std = s_sq[0];

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float g = gamma ? gamma[c] : 1.0f;
        float b = beta ? beta[c] : 0.0f;
        y_row[c] = (x_row[c] - mean) * inv_std * g + b;
    }
}
