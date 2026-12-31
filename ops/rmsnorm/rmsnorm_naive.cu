#include<cuda_runtime.h>
#include<math.h>
/**
 * Pros:
 * - Simple and easy to implement.
 * - Each thread computes the RMSNorm for its assigned row, which can be efficient for small
 * Cons:
 * - Low parallelism for large matrices, as the number of threads is limited by the number of rows.
 * - Multiple global memory accesses for each row, which can be inefficient.
 * - Poor memory coalescing, as threads may access non-contiguous memory locations.
 * 
 * Since we are considering  64X64 matrix, we can use 64 threads per block and 64 blocks for the kernel launch.
 *  Each thread will compute the RMSNorm for one row of the input matrix.
 * 
 * Ideally in realworld, 64X64 will be autotuned by compiler
 */
__global__ void rmsnorm_kernel(const float *input, float *output, const float *gamma, int M, int N, float epsilon)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M)
    {
        // Step 1: Compute the RMS value for the current row
        float sum_squares = 0.0f;
        for (int j = 0; j < N; ++j)
        {
            float val = input[tid * N + j];
            sum_squares += val * val;
        }
        float rms = sqrtf(sum_squares / N + epsilon);

        // Step 2: Normalize and scale
        for (int j = 0; j < N; ++j)
        {
            output[tid * N + j] = (input[tid * N + j] / rms) * gamma[j];
        }
    }
}
