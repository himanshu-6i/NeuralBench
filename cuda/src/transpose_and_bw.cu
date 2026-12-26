#include "cuda_kernels.cuh"

/*
 * Naive Matrix Transpose: reads coalesced, writes strided by `rows` -> uncoalesced
 * global-memory transactions (wasted cache-line bandwidth).
 */
__global__ void transpose_naive_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        Y[c * rows + r] = X[r * cols + c];
    }
}

/*
 * Bank-Conflict-Free Shared-Memory Transpose:
 *   Reads tile coalesced from global X -> writes to tile[ty][tx] in shared mem.
 *   +1 padding eliminates 32-way bank conflicts during column reads tile[tx][ty].
 *   Writes coalesced to global Y!
 */
__global__ void transpose_smem_padded_kernel(
    int rows, int cols,
    const float* __restrict__ X,
    float* __restrict__ Y
) {
    __shared__ float tile[NB_TILE][NB_TILE + 1];

    int c = blockIdx.x * NB_TILE + threadIdx.x;
    int r = blockIdx.y * NB_TILE + threadIdx.y;

    if (r < rows && c < cols) {
        tile[threadIdx.y][threadIdx.x] = X[r * cols + c];
    }
    __syncthreads();

    int tc = blockIdx.y * NB_TILE + threadIdx.x;
    int tr = blockIdx.x * NB_TILE + threadIdx.y;

    if (tr < cols && tc < rows) {
        Y[tr * rows + tc] = tile[threadIdx.x][threadIdx.y];
    }
}
