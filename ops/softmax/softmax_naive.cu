#include<cuda_runtime.h>
#include<math.h>
/**
 * Assign one thread per row of the input matrix. 
 * Each thread computes the softmax for its assigned row.
 * 
 * Pros:
 * - Simple and easy to implement.
 * 
 * Cons:
 * - Low parallelism for large matrices, as the number of threads is limited by the number of rows.
 * - Multiple global memory accesses for each row, which can be inefficient.
 * - Poor memory coalescing, as threads may access non-contiguous memory locations.
 * 
 */
__global__ void softmax(float *input, float *output, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        // Step 1: Find the maximum value in the row for numerical stability
        float max_val = -FLT_MAX;
        for (int c = 0; c < cols; c++)
        {
            max_val = fmaxf(max_val, input[row * cols + c]);
        }

        // Step 2: Compute the exponentials and sum them up
        float sum_exp = 0.0f;
        for (int c = 0; c < cols; c++)
        {
            float exp_val = expf(input[row * cols + c] - max_val);
            output[row * cols + c] = exp_val; // Store the exponential temporarily
            sum_exp += exp_val;
        }

        // Step 3: Normalize the output
        for (int c = 0; c < cols; c++)
        {
            output[row * cols + c] /= sum_exp;
        }
    }
    

}

extern "C" void solve(float *input, float *output, int rows, int cols)
{
    int threads = 256;
    int blocks = (rows + threads - 1) / threads;

    softmax<<<blocks, threads>>>(input, output, rows, cols);

    cudaDeviceSynchronize();
}