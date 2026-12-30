#include<cuda_runtime.h>
#define BLOCK_SIZE 64

/**
 * In our optimised version, we will use one block per row of the input matrix. 
 * Each thread in the block will compute one element of the output row. 
 * We will use shared memory to store the intermediate results of the exponentials and their sum.
 * 
 * Pros:
 * - High parallelism for large matrices, as the number of threads is limited by the number of columns.
 * - Reduced global memory accesses, as we use shared memory to store intermediate results.
 * - Better memory coalescing, as threads in a block access contiguous memory locations.
 */

 __global__ void softmax_optimised(float *input, float *output, int rows, int cols){

    // Find the row index for this block
    int row = blockIdx.x;
    // Find the column index for this thread
    int col = threadIdx.x;

    __shared__ float shared[BLOCK_SIZE];
    int index = row * cols + col;

    float val = col < cols ? input[index] : -INFINITY;
    shared[col] = val;
    // wait for threads to finish loading data into shared memory
    __syncthreads();


    // Step 1: Find the maximum value in the row for numerical stability
    // use the reduction technique to find the maximum value in the row
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1)
    {
        if (col < stride)
        {
            shared[col] = fmaxf(shared[col], shared[col + stride]);
        }
        __syncthreads();
    }
    float row_max = shared[0];
    __syncthreads();


    // Step 2: Compute the exponentials in the row with numerical stability
    float exp_val = col < cols ? expf(input[index] - row_max) : 0.0f;
    shared[col] = exp_val;
    __syncthreads();
    // Step 3: Compute the exponentials and sum them up
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1)
    {
        if (col < stride)
        {
            shared[col] += shared[col + stride];
        }
        __syncthreads();
    }
    float row_sum = shared[0];
    __syncthreads();
    // Step 4: Normalize the output
    if (col < cols) {
        output[index] = exp_val / row_sum;
    }
 }

 extern "C" void solve(float *input, float *output, int rows, int cols)
 {
     int threads = BLOCK_SIZE;
     int blocks = rows;

     softmax_optimised<<<blocks, threads>>>(input, output, rows, cols);

     cudaDeviceSynchronize();
 }