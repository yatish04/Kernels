#include <cuda_runtime.h>
#define BLOCK_SIZE 64

__global__ void reduce_shared(const float *A, float *output, int N)
{

    // load data from memory into shared array
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float As[BLOCK_SIZE];
    As[threadIdx.x] = tid < N ? A[tid] : 0.0f;

    __syncthreads();

    // parallel reduction (log(n) times)
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            As[tid] = As[tid] + As[tid + stride];
        }
        __syncthreads();
    }
    // only thread id 0 writes to output[0] which is the final result
    if (tid == 0)
    {
        output[blockIdx.x] = sdata[0];
    }
}
extern "C" void solve(
    const float *A,
    float *output,
    int N)
{
    int threads = BLOCK_SIZE;
    int blocks = (N + threads - 1) / threads;

    reduce_shared<<<blocks, threads>>>(
        A, output, N);

    cudaDeviceSynchronize();
}