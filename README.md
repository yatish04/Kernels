# GPU Kernel Programming — Interview Preparation

## P0 — GPU Fundamentals

- [x] CPU vs GPU execution
- [x] SMs, CUDA cores, Tensor Cores
- [x] Grids, blocks, threads, warps, lanes
- [x] Thread indexing and SIMT
- [ ] Memory hierarchy and data movement
- [ ] Memory coalescing and alignment
- [ ] Shared-memory bank conflicts
- [ ] Warp scheduling, divergence, latency hiding
- [ ] Occupancy, register pressure, spilling
- [ ] Synchronization and race conditions
- [ ] Warp shuffles and atomics
- [ ] Arithmetic intensity and roofline model

## P0 — Kernel Coding

### 1. GEMM

- [x] Naive GEMM
- [x] Shared-memory tiling
- [x] Register tiling walkthrough
- [ ] Independent register-tiled implementation
- [ ] Vectorized loads and stores
- [ ] Boundary handling
- [ ] Coalescing and bank conflict optimization
- [ ] GEMM performance analysis

### 2. Parallel Reduction

- [ ] Naive reduction
- [ ] Shared-memory tree reduction
- [ ] Warp shuffle reduction
- [ ] Block-level reduction
- [ ] Cross-block reduction

### 3. Softmax

- [ ] Numerically stable softmax
- [ ] Parallel max and sum reductions
- [ ] Warp-level softmax
- [ ] Fused softmax
- [ ] Online softmax

### 4. RMSNorm / LayerNorm

- [ ] Naive implementations
- [ ] Parallel reductions
- [ ] Vectorized memory access
- [ ] Residual and normalization fusion
- [ ] FP32 accumulation

### 5. Matrix Transpose

- [ ] Naive transpose
- [x] Shared-memory tiled transpose walkthrough
- [x] Padding and bank conflict concepts
- [ ] Independent implementation
- [ ] Coalesced reads and writes

### 6. FlashAttention

- [ ] Naive attention
- [ ] Tiled attention
- [ ] Online softmax
- [ ] Running maximum and accumulator rescaling
- [ ] Memory complexity and IO analysis
- [ ] Prefill vs decode attention

## P0 — Performance Engineering

- [ ] Compute-bound vs memory-bound
- [ ] FLOPs, TFLOPS, effective bandwidth
- [ ] Roofline calculations
- [ ] Occupancy and resource constraints
- [ ] Nsight Compute and Nsight Systems
- [ ] Correctness testing and benchmarking
- [ ] Identifying bottlenecks from profiling metrics

## P1 — Advanced CUDA

Understand the motivation, execution model, and trade-offs. Implement basic examples where useful.

- [ ] Double buffering
- [ ] Asynchronous memory copies
- [ ] Software pipelining
- [ ] Warp specialization
- [ ] Tensor Core programming
- [ ] Split-K GEMM
- [ ] Mixed precision and quantization
- [ ] Persistent kernels
- [ ] CUDA Graphs
- [ ] CUTLASS and Triton

## P1 — LLM Inference Systems

- [ ] Transformer computation and memory requirements
- [ ] GEMM vs GEMV
- [ ] Prefill vs decode
- [ ] KV cache and PagedAttention
- [ ] MHA, GQA, MQA
- [ ] Continuous batching and chunked prefill
- [ ] Prefix caching
- [ ] Speculative decoding
- [ ] Sparse attention and MoE
- [ ] Tensor, pipeline, and expert parallelism
- [ ] NCCL, NVLink, PCIe, RDMA
- [ ] Distributed KV cache and P/D disaggregation
- [ ] TTFT, TPOT, throughput, latency

## P2 — Specialized Topics

Study after mastering P0 and P1.

- [ ] TMA and WGMMA
- [ ] Thread-block clusters
- [ ] Advanced asynchronous barriers
- [ ] Multi-stage pipelines
- [ ] Shared-memory swizzling
- [ ] Prefix sum, histogram, Top-K
- [ ] RoPE and embedding kernels
- [ ] Sparse GEMM and MoE dispatch

## Supplementary Modular GPU Puzzles

[Modular GPU Puzzles](https://puzzles.modular.com/)

| Puzzles | Topic | Priority |
|---|---|---|
| 7, 8 | Indexing and shared memory | P0 |
| 12, 15 | Parallel reductions | P0 |
| 16 | Matrix multiplication | P0 |
| 18, 19 | Softmax and attention | P0 |
| 22 | Kernel fusion | P0 |
| 24–27 | Warp and block operations | P0 |
| 30–32 | Profiling, occupancy, bank conflicts | P0 |
| 35 | Memory alignment | P0 |
| 28, 29 | Async memory and barriers | P1 |
| 33 | Tensor Cores | P1 |
| 14, 34 | Prefix sum and clusters | P2 |

## Project Deep Dives

- [ ] Distributed KV cache and RDMA
- [ ] LLM inference runtime
- [ ] IVF-based sparse attention
- [ ] CUDA DSL and K-means scoring kernels

## Learning Methodology

For each topic:

1. Introduce the concept and motivation.
2. Explain using color-coded diagrams and small examples.
3. Provide relevant interview questions and answers.
4. Implement the kernel in CUDA.
5. Analyze correctness, memory movement, and performance.
6. Practice independent implementation.

Avoid excessive intermediate questions. Prioritize interview-relevant implementations over production-level complexity.

## Resources

- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Modular GPU Puzzles](https://puzzles.modular.com/)
- [CUTLASS](https://github.com/NVIDIA/cutlass)
- [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/)

## Current Topic

GEMM — Vectorized memory loads.