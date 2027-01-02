#include<cuda_runtime.h>
/**
 * 
 * Layer norm is defined as follows:
 * ln(x) = (x - mean(x)) / sqrt(var(x) + epsilon) * gamma + beta
 * M is the batch size, N is the number of features
 * 
 * Pros:
 * - Simple and easy to understand
 * - Can be implemented in a single kernel
 * Cons:
 * - Not optimized for performance, poor memory access patterns and thread utilization
 */
__global__ void layer_norm_kernel(const float *input, float *output, const float *gamma, const float *beta, int M, int N, float epsilon)
{
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row < M){
        // Step 1: Compute mean
        float mean = 0.0f;
        for (int col = 0; col < N; ++col) {
            mean += input[row * N + col];
        }
        mean /= N;

        // Step 2: Compute variance
        float variance = 0.0f;
        for (int col = 0; col < N; ++col) {
            float diff = input[row * N + col] - mean;
            variance += diff * diff;
        }
        variance /= N;

        float inv_stddev = rsqrtf(variance + epsilon);

        // Step 3: Normalize and apply gamma and beta
        for (int col = 0; col < N; ++col) {
            float normalized = (input[row * N + col] - mean) * inv_stddev
                            * gamma[col] + beta[col];
            output[row * N + col] = normalized;
        }

    }
}
// launch the kernel
extern "C" void layer_norm(const float *input, float *output, const float *gamma, const float *beta, int M, int N, float epsilon)
{
    int blockSize = 256;
    int numBlocks = (M + blockSize - 1) / blockSize;
    layer_norm_kernel<<<numBlocks, blockSize>>>(input, output, gamma, beta, M, N, epsilon);
}
