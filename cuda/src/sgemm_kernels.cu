#include "cuda_kernels.cuh"

/*
 * Variant 0: Naive Global-Memory SGEMM
 *   Every thread computes 1 output element C[row, col].
 *   Bottleneck: 2*K uncoalesced/non-reused global memory reads per output element.
 *   Arithmetic intensity: ~0.25 FLOP/Byte (severely memory-bound).
 */
__global__ void sgemm_naive_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(A[row * K + k], B[k * N + col], acc);
    }
    C[row * N + col] = acc;
}

/*
 * Variant 1: Shared-Memory Tiled SGEMM (32x32) with +1 Padding
 *   Reuses each global-memory load across NB_TILE=32 threads in shared memory.
 *   +1 column padding on As eliminates 32-way shared-memory bank conflicts when
 *   accessing transposed slices or column lanes.
 *   Reduces global memory traffic by factor of ~32x.
 */
__global__ void sgemm_tiled_smem_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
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
        C[row * N + col] = acc;
    }
}

/*
 * Variant 2: 2D Register-Blocked SGEMM (BM=128, BN=128, BK=8, TM=8, TN=8)
 *   Block size: (128/8) * (128/8) = 16 * 16 = 256 threads.
 *   Each thread computes an 8x8 tile (64 FP32 accumulators in registers!),
 *   amplifying shared-memory-to-register reuse by 8x and hiding FMA latency.
 *   Transposes As during load (As[k][m]) for coalesced vectorized register loads.
 *   Uses double-buffered shared memory (2 stages) to overlap load with compute.
 */
__global__ void sgemm_reg_blocked_kernel(
    int M, int N, int K,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
) {
    /* Double-buffered tiles: stage 0 and 1 */
    __shared__ float As[2][NB_BK][NB_BM + 4];
    __shared__ float Bs[2][NB_BK][NB_BN + 4];

    const int tid = threadIdx.x; /* 0..255 */
    const int threads_per_block = (NB_BM / NB_TM) * (NB_BN / NB_TN); /* 256 */

    const int thread_row = tid / (NB_BN / NB_TN); /* 0..15 */
    const int thread_col = tid % (NB_BN / NB_TN); /* 0..15 */

    const int block_row = blockIdx.y * NB_BM;
    const int block_col = blockIdx.x * NB_BN;

    /* Accumulator registers: 64 FP32 registers per thread */
    float accum[NB_TM][NB_TN];
    #pragma unroll
    for (int i = 0; i < NB_TM; ++i) {
        #pragma unroll
        for (int j = 0; j < NB_TN; ++j) {
            accum[i][j] = 0.0f;
        }
    }

    float reg_a[NB_TM];
    float reg_b[NB_TN];

    const int num_tiles = (K + NB_BK - 1) / NB_BK;
    const int elems_a = NB_BM * NB_BK; /* 1024 -> 4 floats per thread */
    const int elems_b = NB_BK * NB_BN; /* 1024 -> 4 floats per thread */

    auto load_stage = [&](int tile_idx, int stage) {
        int k_base = tile_idx * NB_BK;
        #pragma unroll
        for (int idx = tid; idx < elems_a; idx += threads_per_block) {
            int m_local = idx / NB_BK;
            int k_local = idx % NB_BK;
            int gm = block_row + m_local;
            int gk = k_base + k_local;
            /* Store transposed for conflict-free broadcast along M */
            As[stage][k_local][m_local] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        #pragma unroll
        for (int idx = tid; idx < elems_b; idx += threads_per_block) {
            int k_local = idx / NB_BN;
            int n_local = idx % NB_BN;
            int gk = k_base + k_local;
            int gn = block_col + n_local;
            Bs[stage][k_local][n_local] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
    };

    if (num_tiles > 0) {
        load_stage(0, 0);
        __syncthreads();
    }

    for (int t = 0; t < num_tiles; ++t) {
        int cur = t & 1;
        int next = cur ^ 1;

        if (t + 1 < num_tiles) {
            load_stage(t + 1, next);
        }

        #pragma unroll
        for (int k = 0; k < NB_BK; ++k) {
            #pragma unroll
            for (int i = 0; i < NB_TM; ++i) {
                reg_a[i] = As[cur][k][thread_row * NB_TM + i];
            }
            #pragma unroll
            for (int j = 0; j < NB_TN; ++j) {
                reg_b[j] = Bs[cur][k][thread_col * NB_TN + j];
            }
            #pragma unroll
            for (int i = 0; i < NB_TM; ++i) {
                #pragma unroll
                for (int j = 0; j < NB_TN; ++j) {
                    accum[i][j] = fmaf(reg_a[i], reg_b[j], accum[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < NB_TM; ++i) {
        int gm = block_row + thread_row * NB_TM + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < NB_TN; ++j) {
                int gn = block_col + thread_col * NB_TN + j;
                if (gn < N) {
                    C[gm * N + gn] = accum[i][j];
                }
            }
        }
    }
}
