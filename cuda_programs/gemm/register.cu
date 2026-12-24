#include <cuda_runtime.h>

#define TILE_DIM 16
#define TM 2
#define TN 2

#define BM (TILE_DIM * TM)  // 32
#define BN (TILE_DIM * TN)  // 32
#define BK TILE_DIM        // 16

__global__ void matmul_register_tiled(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = blockIdx.y * BM + ty * TM;
    int col = blockIdx.x * BN + tx * TN;

    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // Four register accumulators per thread
    float acc[TM][TN] = {};

    int num_tiles = (N + BK - 1) / BK;

    for (int tile = 0; tile < num_tiles; tile++) {

        // Each thread loads two A elements
        for (int i = 0; i < TM; i++) {
            int a_row = row + i;
            int a_col = tile * BK + tx;

            As[ty * TM + i][tx] =
                (a_row < M && a_col < N)
                ? A[a_row * N + a_col]
                : 0.0f;
        }

        // Each thread loads two B elements
        for (int j = 0; j < TN; j++) {
            int b_row = tile * BK + ty;
            int b_col = col + j;

            Bs[ty][tx * TN + j] =
                (b_row < N && b_col < K)
                ? B[b_row * K + b_col]
                : 0.0f;
        }

        __syncthreads();

        // Compute partial dot products
        for (int k = 0; k < BK; k++) {

            // Load shared-memory values into registers
            float a0 = As[ty * TM][k];
            float a1 = As[ty * TM + 1][k];

            float b0 = Bs[k][tx * TN];
            float b1 = Bs[k][tx * TN + 1];

            // Reuse register values
            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }

        __syncthreads();
    }

    // Write four output elements
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            if (row + i < M && col + j < K) {
                C[(row + i) * K + col + j] = acc[i][j];
            }
        }
    }
}

extern "C" void solve(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    dim3 block(TILE_DIM, TILE_DIM);

    dim3 grid(
        (K + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    matmul_register_tiled<<<grid, block>>>(
        A, B, C, M, N, K
    );

    cudaDeviceSynchronize();
}