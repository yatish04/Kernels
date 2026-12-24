#include<cuda_runtime.h>
#define TILE_DIM 16
#define REGISTER_TILE_DIM_M 2
#define REGISTER_TILE_DIM_N 2
// dimensions of the block output tile
#define BLOCK_OUTPUT_TILE_DIM_M (TILE_DIM * REGISTER_TILE_DIM_M)  // 32
#define BLOCK_OUTPUT_TILE_DIM_N (TILE_DIM * REGISTER_TILE_DIM_N)  // 32
// note that output dimension is low because each thread computes 
//a 2x2 tile of the output matrix C
#define BLOCK_OUTPUT_TILE_DIM_K TILE_DIM        // 16
/**
 * The main idea here is that every thread will compute
 * possible combinations of the input tile of A and input tile of B 
 * and store the result in registers thereby reducing the number 
 * of global memory accesses and shared memory accesses.
 * For instance, the first column of A and the first row of B will be multiplied 
 * and stored in registers
 * For instance,
 * A = [1 2 3
 *      4 5 6
 * 
 *      7 8 9
 *     10 11 12]
 * 
 * B = [7 8    13 14
 *     9 10    15 16
 *     11 12   17 18]
 * 
 * for tile = 0 and block 0, we compute 
 * acc = [1 4].T @ [7 8]
 * for tile = 1 and block 0, we compute
 * acc = [2 5].T @ [9 10] and so on and so forth until 
 * we have computed the entire output tile of C
 * 
 * And at the end number of acc*2 == output dims
 */
__global__ void register_tiling_matmul(const float *A, const float *B, float *C, int M, int N, int K){
    // thread indices within the block
    int thread_x = threadIdx.x;
    int thread_y = threadIdx.y;
    // compute output row and column indices for the block
    int output_row = blockIdx.y * BLOCK_OUTPUT_TILE_DIM_M + thread_y * REGISTER_TILE_DIM_M;
    int output_col = blockIdx.x * BLOCK_OUTPUT_TILE_DIM_N + thread_x * REGISTER_TILE_DIM_N;

    // shared memory for input tiles of A and B
    __shared__ float As[BLOCK_OUTPUT_TILE_DIM_M][BLOCK_OUTPUT_TILE_DIM_K];
    __shared__ float Bs[BLOCK_OUTPUT_TILE_DIM_K][BLOCK_OUTPUT_TILE_DIM_N];
    float acc[REGISTER_TILE_DIM_M][REGISTER_TILE_DIM_N] = {};

    int num_tiles = (N + BLOCK_OUTPUT_TILE_DIM_K - 1) / BLOCK_OUTPUT_TILE_DIM_K;
    for(int tile = 0; tile <num_tiles; tile++){
        // Each thread loads a 2x2 tile of A and B into shared memory
        for(int i = 0; i < REGISTER_TILE_DIM_M; i++){
            int a_row = output_row + i;
            int a_col = tile * BLOCK_OUTPUT_TILE_DIM_K + thread_x;
            As[thread_y * REGISTER_TILE_DIM_M + i][thread_x] = 
                (a_row < M && a_col < N) ? A[a_row * N + a_col] : 0.0f;
        }
        for(int j = 0; j < REGISTER_TILE_DIM_N; j++){
            int b_row = tile * BLOCK_OUTPUT_TILE_DIM_K + thread_y;
            int b_col = output_col + j;
            Bs[thread_y][thread_x * REGISTER_TILE_DIM_N + j] =
                (b_row < N && b_col < K) ? B[b_row * K + b_col] : 0.0f;
        }
        // block synchronization to ensure all threads have loaded their data into shared memory
        __syncthreads();
        // compute partial dot products for the 2x2 output tile
        for(int k=0;k<REGISTER_TILE_DIM_M;k++){
            float a0 = As[thread_y * REGISTER_TILE_DIM_M + 0][k];
            float a1 = As[thread_y * REGISTER_TILE_DIM_M + 1][k];
            float b0 = Bs[k][thread_x * REGISTER_TILE_DIM_N + 0];
            float b1 = Bs[k][thread_x * REGISTER_TILE_DIM_N + 1];
            // update the accumulators for the 2x2 output tile
            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
        }
        __syncthreads();
    }
    // write the computed 2x2 output tile from registers to global memory
    for(int i = 0; i < REGISTER_TILE_DIM_M; i++){
        for(int j = 0; j < REGISTER_TILE_DIM_N; j++){
            int c_row = output_row + i;
            int c_col = output_col + j;
            if(c_row < M && c_col < K){
                C[c_row * K + c_col] = acc[i][j]; 
            }
        }
    }
    

}
// Host launch configuration
extern "C" void solve_register_tiling(const float *A, const float *B, float *C, int M, int N, int K){
    dim3 threadsPerBlock(TILE_DIM, TILE_DIM);
    dim3 blocksPerGrid(
        (K + BLOCK_OUTPUT_TILE_DIM_N - 1) / BLOCK_OUTPUT_TILE_DIM_N ,
        (M + BLOCK_OUTPUT_TILE_DIM_M - 1) / BLOCK_OUTPUT_TILE_DIM_M
    );
    register_tiling_matmul<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}   