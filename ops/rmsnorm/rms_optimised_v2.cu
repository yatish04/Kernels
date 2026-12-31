#include<cuda_runtime.h>
#include<math.h>
#define WARP_SIZE 32
#define BLOCK_SIZE 64
#define NUM_WARPS (BLOCK_SIZE / WARP_SIZE)

__device__ __forceinline__ float warp_reduce_sum(float val)
{
    #pragma unroll // unroll the loop into registers for better performance
    for (int offset = 16; offset > 0; offset /= 2)
    {
        // use warp shuffle to exchange values between threads in the same warp
        // use the offset thread's value to add to the current thread's value
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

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
 * 
 * but there's a problem since we have 2 warps
 * how do we communicate between warps?
 *  we can use shared memory for that
 */
__global__ void rmsnorm_warp_optimised_kernel(const float *input, float *output, const float *gamma, int M, int N, float epsilon)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int index = row * N + tid;
    float x = index < M * N ? input[index] : 0.0f;
    float x_squared = x * x;

    int lane_id = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    __shared__ float warp_sums[NUM_WARPS];
    // Step 1: Compute the sum of squares within each warp
    float warp_sum = warp_reduce_sum(x_squared);
    // first thread of each warp writes the warp sum to shared memory
    if (lane_id == 0)
    {
        warp_sums[warp_id] = warp_sum;
    } 
    __syncthreads();
    float total_sum = 0.0f;
    // Step 2: Compute the total sum of squares across all warps
    total_sum = warp_sums[0]+warp_sums[1];
    float inv_rms = rsqrtf(total_sum / N + epsilon);
    // Step 3: Normalize and scale the input row
    if (index < M * N)
    {
        output[index] = (x * inv_rms) * gamma[tid];
    }

   
}

/**
 * Why is RMSNorm memory bound?
 * Computatoin
 * sum_sq+=x*x // 2 flops
 * y = x * inv_rms // 2 flops
 * Total flops = 4  per element
 * Memory access
 * load x // 1 read - 4 bytes
 * load gamma // 1 read - 4 bytes
 * store y // 1 write - 4 bytes
 * 
 * Arithmetic intensity = flops / bytes = 4 / 12 = 1/3 < 1
 * This is very low arithmetic intensity, 
 * which means that the kernel is memory bound.
 */

extern "C" void rmsnorm_warp_optimised(const float *input, float *output, const float *gamma, int M, int N, float epsilon)
{
    int threads = BLOCK_SIZE;
    int blocks = M;
    rmsnorm_warp_optimised_kernel<<<blocks, threads>>>(input, output, gamma, M, N, epsilon);
    cudaDeviceSynchronize();
}
