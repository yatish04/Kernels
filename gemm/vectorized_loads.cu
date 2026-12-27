#include <cuda_runtime.h>

#define TILE_DIM 16

#define TM 2
#define TN 2

#define BM 32
#define BN 32
#define BK 16

/// In this example, we';; do matmul by loading A and B using 2 warps and vectorizing the loads
// we'll combine register tiling 
__global__ void matmulvectorized(const float* A, const float *B, float *C, int M, int N, int K){
    // get the thread ids within the block
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // we want to reduce it  into a 1D array format so that we can
    // do vectorized loads. tid is basically unique thread id within that block

    int tid = ty * blockDim.x + tx;

    // we need to move the blocks across the common dimensions
    int num_tiles = N/BK;
    // each thread computes 2X2 outputs
    float acc[TM][TN] = {}

    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    // iterate and load A and B into shared memory
    for(int tile = 0; tile < num_tiles; tile++){
        // first 128 threads will load A and the next 128 threads will load B
        if(tid<128){
            int ar = tid/(BK/4);
            int ac = (tid%(BK/4))*4;
            int global_row = blockIdx.y*BM + ar;
            int global_column = tile*BK + ac;

            // load 4 elements
            float4 v = **reinterpret_cast<const float4*>(
                    &A[global_row * N + global_column]);

            As[ar][ac]     = v.x;
            As[ar][ac + 1] = v.y;
            As[ar][ac + 2] = v.z;
            As[ar][ac + 3] = v.w;
            
        } else{
            // shift the tid to 0-127 range
            int t = tid - 128;
            int br = t / (BN / 4);
            int bc = (t % (BN / 4)) * 4;
            int global_row = tile*BK + br;
            int global_column = blockIdx.x*BN + bc;

            float4 v = **reinterpret_cast<const float4*>(
                    &B[global_row * K + global_column]);

            Bs[br][bc]     = v.x;
            Bs[br][bc + 1] = v.y;
            Bs[br][bc + 2] = v.z;
            Bs[br][bc + 3] = v.w;
        }
        __syncthreads();

        // register tiling and compute the output for 
        // each thread. It has to compute 2X2 outputs
        for(int k = 0; k < BK; k++){
            float a0 = As[ty*TM][k];
            float a1 = As[ty*TM + 1][k];
            float b0 = Bs[k][tx*TN];
            float b1 = Bs[k][tx*TN + 1];
            acc[0][0] += a0*b0;
            acc[0][1] += a0*b1;
            acc[1][0] += a1*b0;
            acc[1][1] += a1*b1; 
        }
        __syncthreads();

    }
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            C[(row + i) * K + col + j] =
                acc[i][j];
        }
    }

}
extern "C" void solve(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K
) {
    dim3 block(16, 16);
    dim3 grid(K / BN, M / BM);

    matmul_vectorized<<<grid, block>>>(
        A, B, C, M, N, K
    );

    cudaDeviceSynchronize();
}
