#include<cuda_runtime.h>
#include<math.h>

/**
 * We use one block per row of the input matrix. 
 * Each thread in the block will compute one element of the output row. 
 * We will use shared memory to store the intermediate results of the sum of squares.
 * 
 * Bottlenecks:
 * - we only have 2 warps in this block, so we are not fully utilizing the GPU resources.
 * there are multiple blockwide synchronizations, which can be expensive.
 * 
 * we can just use registers and exchange values within same warp using warp shuffle instructions, 
 * which is faster than shared memory.
 */
__global__ void rmsnorm_optimised_kernel(const float *input, float *output, const float *gamma, int M, int N, float epsilon)
{
    // we got 64 threads per block
    // 1. load the input row into shared memory
    __shared__ float shared[64];
    int index = blockIdx.x * N + threadIdx.x;
    float x = index < M * N ? input[index] : 0.0f;
    shared[threadIdx.x] = x * x;
    __syncthreads();
    // 2. compute the sum of squares using parallel reduction
    for (int stride = 32; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    // 3. compute the RMS value
    float rms = sqrtf(shared[0] / N + epsilon);
    // 4. normalize and scale the input row
    if (index < M * N)
    {
        output[index] = (input[index] / rms) * gamma[threadIdx.x];
    }
}
/**
 * Optimized RMSNorm kernel
 */
extern "C" void rmsnorm_optimised(const float *input, float *output, const float *gamma, int M, int N, float epsilon)
{
    int threads = 64;
    int blocks = M;
    rmsnorm_optimised_kernel<<<blocks, threads>>>(input, output, gamma, M, N, epsilon);
    cudaDeviceSynchronize();
}