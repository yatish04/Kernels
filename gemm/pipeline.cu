#include <cuda_runtime.h>
#define BM 32
#define BN 32
// common dimension of the input matrices A and B
#define BK 16
#define TM 2
#define TN 2

/**
 * The main idea of using producer and consumer warps is to overlap
 * loading of data from global memory into shared memory and
 * computation of the output tile of C.
 * Workings:
 * As is 32X16 and Bs is 16X32. Each thread computes a 2X2 tile of the output matrix C.
 */

// helper function to load a tile of A and B into shared memory
// called by the producer warps. The producer warps are warp 8 and warp 9
// rest are consumer warps that compute the output tile of C
__device__ __forceinline__ void loadTile(float *A, float *B, float *As, float *Bs, int tile, int N, int K)
{
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    if (warp_id == 8)
    {
        // load As
        for (int v = lane_id; v < 128; v += 32)
        {
            // cordinates in the tile
            int ar = v / (BK / 4);
            int ac = (v % (BK / 4)) * 4;
            // coordinates in global memory
            int global_row = blockIdx.y * BM + ar;
            int global_col = tile * BK + ac;

            __pipeline_memcpy_async(&As[ar * BK + ac], &A[global_row * N + global_col], sizeof(float4));
        }
    }
    else if (warp_id == 9)
    {
        // load Bs
        for (int v = lane_id; v < 128; v += 32)
        {
            // cordinates in the tile
            int br = v / (BN / 4);
            int bc = (v % (BN / 4)) * 4;
            // coordinates in global memory
            int global_row = tile * BK + br;
            int global_col = blockIdx.x * BN + bc;

            __pipeline_memcpy_async(&Bs[br * BN + bc], &B[global_row * K + global_col], sizeof(float4));
        }
    }
    // commit the pipeline and
    // wait for the previous pipeline to finish
    __pipeline_commit();
    __pipeline_wait_prior(0);
}

/**
 * A is of dimension M X K
 * B is of dimension K X N
 * C is of dimension M X N
 *
 */

__global__ void matmul_warp_specialised(const float *A, const float *B, float *C, int M, int N, int K)
{
    int tid = threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    bool producer = warp_id >= 8;

    int tx = tid % 16;
    int ty = tid / 16;

    // compute the output row and column indices for the block
    int output_row = blockIdx.y * BM + ty * TM;
    int output_col = blockIdx.x * BN + tx * TN;

    __shared__ __align__(16) float As[2][BM][BK];
    __shared__ __align__(16) float Bs[2][BK][BN];

    float acc[TM][TN] = {};

    int num_tiles = (K + BK - 1) / BK;

    // load the first tile of A and B into shared memory
    if (producer)
    {
        loadTile((float *)A, (float *)B, (float *)As[0], (float *)Bs[0], 0, N, K);
    }

    __syncthreads();

    // begin pipeline of loading and computing the output tile of C
    for (int tile = 0; tile < num_tiles; tile++)
    {
        int current_tile = tile % 2;
        int next_tile = (tile + 1) % 2;

        if (producer)
        {
            if (tile + 1 < num_tiles)
            {
                loadTile((float *)A, (float *)B, (float *)As[next_tile], (float *)Bs[next_tile], tile + 1, N, K);
            }
        }
        else
        {
            // compute the output tile of C using the current tile of A and B
            for (int k = 0; k < BK; k++)
            {
                float a0 = As[current_tile][ty * TM + 0][k];
                float a1 = As[current_tile][ty * TM + 1][k];
                float b0 = Bs[current_tile][k][tx * TN + 0];
                float b1 = Bs[current_tile][k][tx * TN + 1];

                acc[0][0] += a0 * b0;
                acc[0][1] += a0 * b1;
                acc[1][0] += a1 * b0;
                acc[1][1] += a1 * b1;
            }
        }
        __syncthreads();
    }
    // write the computed output tile of C to global memory
    if (!producer)
    {
        for (int i = 0; i < TM; i++)
        {
            for (int j = 0; j < TN; j++)
            {

                C[(output_row + i) * N + output_col + j] = acc[i][j];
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
    // 320 beaause then we will have 10 warps per block. 8 consumer warps 
    // and 2 producer warps -- one for A and one for B. Each producer warp will load 128 elements of A and B into shared memory
    dim3 block(320);

    dim3 grid(
        (N + BN - 1) / BN,
        (M + BM - 1) / BM
    );

    matmul_warp_specialized<<<grid, block>>>(
        A, B, C, M, N, K
    );

    cudaDeviceSynchronize();
}