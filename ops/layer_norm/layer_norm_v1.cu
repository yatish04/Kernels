#include<cuda_runtime.h>
#define BLOCK_SIZE 64
/**
 * we have 64 threads per block, each thread computes one feature of the input.
 * - Pros:
 * - Optimized for performance, better memory access patterns 
 * and thread utilization since we load input into shared memory 
 * and compute mean and variance in parallel.
 * - Cons:
 * Neighboring threads in a block are computing features of the same sample, which may lead to bank conflicts in shared memory access.
 * 
 */
__global__ void layer_norm_optimised(const float *input, float *output, const float *gamma, const float *beta, int M, int N, float epsilon)
{
    int row = blockIdx.x;
    int col = threadIdx.x;
    __shared__ float input_shared[BLOCK_SIZE];
    float x = 0.0f;
    int idx = row * N + col;
    x = idx < M * N ? input[idx] : 0.0f;
    input_shared[col] = x;
    __syncthreads();
    // Step 1: Compute mean
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (col < stride) {
            input_shared[col] += input_shared[col + stride];
        }
        __syncthreads();
    }
    float mean = input_shared[0] / N;
    // Step 2: Compute variance
    __syncthreads();
    float variance = 0.0f;
    float diff = x - mean;
    input_shared[col] = diff * diff;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (col < stride) {
            input_shared[col] += input_shared[col + stride];
        }
        __syncthreads();
    }
    float variance = input_shared[0] / N;
    float inv_stddev = rsqrtf(variance + epsilon);
    // Step 3: Normalize and apply gamma and beta
    float normalized = (x - mean) * inv_stddev * gamma[col] + beta[col];
    if (idx < M * N) {
        output[idx] = normalized;
    }

}
// launch the kernel
extern "C" void layer_norm(const float *input, float *output, const float *
gamma, const float *beta, int M, int N, float epsilon)
{
    int numBlocks = M;
    layer_norm_optimised<<<numBlocks, BLOCK_SIZE>>>(input, output, gamma, beta, M, N, epsilon);
}