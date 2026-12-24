# GPU Kernel Programming & ML Systems Practice

## Objective

## 1. GPU Architecture and CUDA Fundamentals

- [ ] CPU vs GPU execution model
- [ ] Streaming Multiprocessors (SMs)
- [ ] CUDA cores and Tensor Cores
- [ ] Grid, blocks, threads, warps, and lanes
- [ ] Thread indexing and multidimensional grids
- [ ] SIMT execution model
- [ ] Warp scheduling and latency hiding
- [ ] Warp divergence
- [ ] Occupancy and resource constraints
- [ ] Memory hierarchy: HBM, L2, L1, shared memory, registers
- [ ] Global-memory coalescing
- [ ] Shared-memory banks and bank conflicts
- [ ] Register pressure and register spilling
- [ ] Arithmetic intensity
- [ ] Memory-bound vs compute-bound kernels

### CUDA Programming Primitives

- [ ] Kernel launch configuration
- [ ] `__global__`, `__device__`, `__host__`
- [ ] `__shared__`
- [ ] `__syncthreads()`
- [ ] `__syncwarp()`
- [ ] `__shfl_sync()`
- [ ] `__shfl_down_sync()`
- [ ] `__shfl_xor_sync()`
- [ ] `__ballot_sync()` and active masks
- [ ] Atomic operations
- [ ] Vectorized memory access (`float2`, `float4`)
- [ ] Asynchronous memory copies
- [ ] CUDA streams and events

## 2. Core Kernel Implementations

### 2.1 Matrix Multiplication (GEMM)

Primary kernel for understanding GPU optimization.

- [x] Naive GEMM
- [x] Shared-memory tiled GEMM
- [x] Register tiling: 1D and 2D concepts
- [x] 2×2 register-tiled GEMM implementation walkthrough
- [ ] Implement register-tiled GEMM independently
- [ ] Configurable block and register tile dimensions
- [ ] Optimizing global-memory coalescing
- [ ] Shared-memory bank conflict analysis
- [ ] Vectorized global-memory loads
- [ ] Loop unrolling
- [ ] Double buffering
- [ ] Asynchronous copies (`cp.async`)
- [ ] Software pipelining
- [ ] Warp-level tiling
- [ ] Warp specialization: producer/consumer model
- [ ] Tensor Core GEMM: WMMA and MMA
- [ ] Hopper architecture: TMA and WGMMA concepts
- [ ] Split-K GEMM and cross-block reduction
- [ ] Batched GEMM
- [ ] GEMM epilogue fusion
- [ ] Benchmark against cuBLAS

Key questions:

- Why does shared-memory tiling reduce global-memory traffic?
- Why does register tiling reduce shared-memory traffic?
- How do block dimensions affect performance?
- Why not maximize register tile size?
- How can memory movement overlap computation?
- How do Tensor Cores differ from CUDA cores?

### 2.2 Softmax

Primary kernel for understanding parallel reductions and numerical stability.

- [ ] Naive softmax
- [ ] Numerically stable softmax
- [ ] Shared-memory max reduction
- [ ] Shared-memory sum reduction
- [ ] Tree reduction
- [ ] Warp-level reduction using shuffle instructions
- [ ] Block-level reduction across multiple warps
- [ ] Online softmax
- [ ] Vectorized loads and stores
- [ ] Fused softmax
- [ ] Handling arbitrary row lengths
- [ ] Long-row and short-row optimization strategies

Key questions:

- Why subtract the maximum before exponentiation?
- How do warp shuffles eliminate shared-memory accesses?
- How do we reduce