#include <cuda_runtime.h>

// reduce atomic combines the elements of input 1D array A of size N
// into a single output value using atomic addition.
// Each thread computes the sum of its assigned elements and adds it to the output using atomicAdd. The kernel is launched with a specified number of threads and blocks, and the output is initialized to zero before the kernel execution.
__global__ void reduce_atomic(const float *A, float *output, int N)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N)
    {
        atomicAdd(&output[0], A[tid]);
    }
}
extern "C" void solve(
    const float *A,
    float *output,
    int N)
{
    int threads = 64;
    int blocks = (N + threads - 1) / threads;

    cudaMemset(output, 0, sizeof(float));

    reduce_atomic<<<blocks, threads>>>(
        A, output, N);

    cudaDeviceSynchronize();
}