# Handbook 03: GPU Architecture and CUDA Fundamentals

> **From-Scratch Systems Textbook for High-Performance Deep Learning & LLM Inference Kernels**  
> **Hardware Baseline:** NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace `sm_89`, `24 SMs`, `256 GB/s` GDDR6, `32 MiB` L2) alongside Datacenter A100 (`sm_80`), H100 (`sm_90`), and B200 (`sm_100`)

---

## 1. Purpose and Scope

Modern large language model (LLM) inference—especially autoregressive decoding over long contexts—is governed not by abstract algorithmic complexity ($O(N)$ vs. $O(N^2)$), but by **silicon physics**: how warps are scheduled on Streaming Multiprocessors (SMs), how 128-byte cache lines and 32-byte sectors traverse GDDR6/HBM memory controllers, how 256 KiB register files and 32-bank shared memory bound occupancy, and how host-to-device dispatch latency bottlenecks small-batch kernels.

This handbook teaches **GPU Architecture and CUDA C++ from absolute scratch**—assuming only basic C/C++ and computer organization—and builds all the way up to production profiling and kernel optimization. Every concept is derived from first principles, worked out with exact quantitative hardware math, illustrated with compilable CUDA C++ and Python snippets, and anchored directly to the real production GPU engine in [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py) and StoikovKV's verified RTX 4060 Laptop benchmarks.

---

## 2. Chapter Map

| Chapter | File | Core Topics (From Scratch $\to$ Production) | Key StoikovKV Anchors |
| :--- | :--- | :--- | :--- |
| **Ch. 1** | [GPU Architecture & Memory Hierarchy](./gpu-architecture-and-memory-hierarchy.md) | CPU (latency) vs. GPU (throughput) silicon design, Streaming Multiprocessors (SMs) & 4 Warp Schedulers, Register File (`256 KiB/SM`), Shared Memory (SRAM) & 32-bank conflict math + XOR swizzling, L1/L2 caches, GDDR6/HBM DRAM bursts & 128B cache lines / 32B sectors, L2 eviction policies (`evict_first` vs. `evict_last`), Tensor Cores (FP16/BF16/FP8 MMA, WMMA $\to$ WGMMA $\to$ `tcgen05`), worked bandwidth & occupancy math | [`GPUHardwareProfile`](../../../src/stoikov_kv/triton_kernels.py#L61-L82), [`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208), [`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284) |
| **Ch. 2** | [CUDA Programming & Execution Model](./cuda-programming-and-execution-model.md) | CUDA C++ from scratch (`__global__`, `<<<gridDim, blockDim>>>`, `threadIdx`/`blockIdx`, `nvcc`), your first Vector-Add kernel, 2D Tiled Shared-Memory GEMM (`__shared__`, `__syncthreads()`), warp-level primitives (`__shfl_down_sync`), memory coalescing vs. strided access (SoA vs. AoS), occupancy & register spilling (`--ptxas-options=-v`), CUDA Streams (`cudaStream_t`) & async `cudaMemcpyAsync` with pinned memory, **CUDA Graphs** (`cudaStreamBeginCapture` & PyTorch `CUDAGraph`) | [`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108), [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412) 3D grid dispatch |
| **Ch. 3** | [CUDA Optimization & Profiling Playbook](./cuda-optimization-and-profiling.md) | Roofline model ($I = W/Q$ vs. ridge point $I^*$), kernel fusion from first principles (eliminating $2(N-1)$ HBM round-trips), latency hiding via ILP & occupancy (Little's Law, `float4` 128-bit loads, register blocking, `cp.async` software pipelining), `compute-sanitizer`, `cudaEventRecord` + L2 flush, Nsight Systems (`nsys`) & Nsight Compute (`ncu`) workflows, decoding warp stall reasons (`Long Scoreboard`, `Wait`, `Barrier`), verified RTX 4060 case studies | [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337), [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476), [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L665), [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L704) |

---

## 3. Hardware Baseline: Consumer Ada vs. Datacenter Flagships

StoikovKV is developed and benchmarked locally on an **NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, `sm_89`)** while targeting seamless portability across datacenter GPUs (**A100 `sm_80`**, **H100 `sm_90`**, **B200 `sm_100`**) and non-NVIDIA backends (AMD ROCm `gfx942`, Intel XPU `xpu_xe`, Apple MPS, and SIMD CPUs).

The table below summarizes the architectural parameters that directly dictate kernel tile sizes, pipeline depths, and arithmetic intensity thresholds. Values in the `StoikovKV Preset` row match [`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208).

| Specification | RTX 4060 Laptop (`sm_89`) | A100 SXM4 80GB (`sm_80`) | H100 SXM5 80GB (`sm_90`) | B200 SXM6 192GB (`sm_100`) |
| :--- | :---: | :---: | :---: | :---: |
| **Architecture** | Ada Lovelace (Consumer) | Ampere (Datacenter) | Hopper (Datacenter) | Blackwell (Datacenter) |
| **StoikovKV Preset** | `rtx4060_ada` | `a100_ampere` | `h100_hopper` | `b200_blackwell` |
| **Streaming Multiprocessors (SMs)** | 24 | 108 | 132 | 148 (per die / preset) |
| **Warp Size (threads/warp)** | 32 | 32 | 32 | 32 |
| **Max Resident Warps / SM** | 48 (1,536 threads) | 64 (2,048 threads) | 64 (2,048 threads) | 64 (2,048 threads) |
| **Max Resident CTAs (Blocks) / SM** | 24 | 32 | 32 | 32 |
| **32-bit Registers / SM** | 65,536 (256 KiB) | 65,536 (256 KiB) | 65,536 (256 KiB) | 65,536 (256 KiB) + 256 KiB TMEM |
| **Max Shared Memory / SM** | 100 KiB (101,376 B) | 164 KiB (167,936 B) | 228 KiB (232,448 B) | 228 KiB (232,448 B) |
| **L2 Cache Capacity** | 32 MiB | 40 MiB | 50 MiB | 128 MiB |
| **Global Memory Type & Capacity** | 8 GB GDDR6 (128-bit) | 80 GB HBM2e | 80 GB HBM3 | 192 GB HBM3e |
| **Peak Memory Bandwidth ($B_{\text{mem}}$)** | $\approx 256\text{ GB/s}$ | $2,039\text{ GB/s}$ | $3,350\text{ GB/s}$ | $8,000\text{ GB/s}$ |
| **Peak FP16 Tensor TFLOP/s (dense)** | $\approx 60\text{–}90$ (power-limited) | $312$ | $989$ | $2,250$ |
| **Ridge Point (FP16 FLOP/Byte)** | $\approx 230\text{–}350$ | $153$ | $295$ | $281$ |
| **L2 Eviction Hints (`evict_first`/`last`)** | Yes (`sm_80+`) | Yes (`sm_80+`) | Yes (`sm_80+`) | Yes (`sm_80+`) |
| **Hardware TMA (`cp.async.bulk`)** | No | No | **Yes** (`sm_90+`) | **Yes** (`sm_90+`) |
| **Tensor Memory (TMEM / `tcgen05`)** | No | No | No | **Yes** (`sm_100`) |

> **Key Architectural Insight:** Notice that the RTX 4060 Laptop GPU has **32 MiB of L2 cache**—disproportionately large relative to its 24 SMs ($1.33\text{ MiB/SM}$, versus $0.37\text{ MiB/SM}$ on A100 and $0.38\text{ MiB/SM}$ on H100). This makes L2 cache residency management (via `evict_last` for shared dictionary atoms and `evict_first` for streaming KV indices) extraordinarily impactful on consumer Ada GPUs, directly motivating StoikovKV's cache-aware kernel design.

---

## 4. Verified RTX 4060 Impact Preview

Every principle taught in this handbook directly explains a verified empirical result measured on the RTX 4060 Laptop GPU (`sm_89`, `256 GB/s` GDDR6):

| StoikovKV Optimization | Core GPU / CUDA Principle | Verified RTX 4060 Result |
| :--- | :--- | :--- |
| **Split-K + GQA-Group FlashDecoding (`triton_fused_lexico_sdpa` v2)** | Zero-HBM-materialization fusion + GQA-group SRAM reuse + Split-K SM occupancy + FP16 Tensor Core MMA | `4.616 ms` $\to$ **`0.609 ms`** at `T=16384` (**`7.58×` speedup**, **`94.0×`** less temp VRAM) |
| **48× `F.rms_norm` vs. eager 5-op `_InklingRMSNorm`** | Kernel fusion eliminating $2(N-1) = 8$ intermediate HBM round-trips + host launch gaps | `2.024 ms` $\to$ **`0.295 ms`** (**`6.86×` speedup**, `−1.73 ms/token`) |
| **48× Fused `W_QKVG` (`2304` $\to$ `8192`) vs. 4 separate GEMVs** | Input activation reuse + wave quantization reduction (`192` $\to$ `48` GEMVs/token) | `7.750 ms` $\to$ **`6.388 ms`** (**`1.21×` speedup**, `−1.36 ms/token`, zero extra VRAM) |
| **`CUDAGraphDecodeRunner` (48L `2304×2304` FP16 static decode)** | Roofline verification: `509.6 MB / 256 GB/s` $\approx 1.99\text{ ms}$ speed-of-light GDDR6 floor | `2.248 ms` $\to$ **`2.204 ms`** (`1.02×`, confirming ~90% GDDR6 bandwidth saturation) |

---

## 5. Learning Path and Cross-Handbook Links

```mermaid
flowchart LR
    H3["03: GPU Architecture & CUDA\n(Hardware, SIMT, Streams, Graphs)"] --> H4["04: Triton Kernel Engineering\n(Block-Level DSL, Autotuning, MLIR)"]
    H3 --> H6["06: StoikovKV Engineering\n(Lexico Reconstruction, FlashDecoding)"]
    H4 --> H6
```

- **Next Handbook — Triton Kernel Engineering:** See [`../04-triton/`](../04-triton/README.md) to learn how Triton compiles block-level Python programs down to PTX/SASS, automatically managing shared memory banking, `cp.async` pipelining, and warp-level tensor core lowering on top of the CUDA hardware primitives covered here.
- **Project-Specific Systems Engineering:** See [`../06-project-specific-engineering/`](../06-project-specific-engineering/README.md) for end-to-end architectural deep dives into StoikovKV's memory layout, sparse dictionary compression, and benchmark methodology.
- **Primary Source Code:** [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py) implements the 13-preset `GPUHardwareProfile` registry, `select_kernel_config`, five fused Triton kernels (including Split-K FlashDecoding + Stage-2 reduction), and `CUDAGraphDecodeRunner`.

---

## 6. How to Read This Handbook

Every technical chapter follows an **8-step first-principles structure**:
1. **Intuition** — Why the hardware mechanism exists and what physical bottleneck it solves.
2. **Mental Model** — Visual and structural abstractions (with Mermaid architecture diagrams).
3. **Mathematical Formulation** — Exact analytical equations with every variable, unit, and worked hardware calculation explicitly shown.
4. **Computational Mechanics** — Cycle-level and hardware-unit behavior (warp schedulers, register files, memory controllers, cache lines, instruction pipelines).
5. **Minimal Working CUDA C++ / Python Code** — Self-contained, compilable snippets illustrating each principle from scratch.
6. **Performance Consequences** — Quantitative failure modes, latency/bandwidth cliffs, and trade-offs.
7. **Connection to StoikovKV** — Direct line-level mapping to [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py) and empirical RTX 4060 benchmarks.
8. **Concise Revision Summary** — High-density takeaways for rapid review.
