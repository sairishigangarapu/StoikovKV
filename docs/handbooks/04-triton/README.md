# Handbook 04: Triton GPU Kernel Programming and Optimization

> **From Absolute Scratch to Production LLM Inference Kernels**  
> **Target Stack:** `Triton 3.7.0` on `PyTorch 2.12.0+cu130` · Primary Dev Target: NVIDIA RTX 4060 Laptop GPU (Ada Lovelace `sm_89`) · Portable across Ampere (`sm_80`), Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), AMD ROCm (`gfx942`), and Intel XPU (`xpu_xe`)

---

## 1. Purpose and Scope

Hand-writing CUDA C++ kernels for modern GPUs requires manually orchestrating thread-level warp shuffles, shared-memory bank-conflict swizzling, asynchronous copy pipelines (`cp.async` / TMA), and Tensor Core matrix fragments—all while re-tuning whenever the target SM generation changes. **OpenAI Triton** raises the abstraction boundary from individual scalar threads (SIMT) to **contiguous 1D/2D tiles (block-level SPMD)**. You write code from the perspective of a single Cooperative Thread Array (CTA) operating on power-of-two tiles, while the Triton MLIR compiler synthesizes coalesced 128-bit memory transactions, bank-conflict-free shared-memory layouts, software-pipelined async loads, and native PTX/CUBIN binaries.

This handbook is a **self-contained textbook** that teaches Triton GPU kernel programming from absolute zero—starting with `@triton.jit`, `tl.program_id`, `tl.arange`, strided pointer arithmetic, Vector Add, Fused Softmax, and Tiled Matmul—and builds all the way to complete **line-by-line annotated walkthroughs of all four production StoikovKV Triton kernels** in [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py). Every line number, kernel signature, mathematical proof, and benchmark metric is verified directly against the codebase.

---

## 2. Chapter Map

| Chapter | File | Core Topics | Key StoikovKV Anchors |
| :--- | :--- | :--- | :--- |
| **Ch. 1** | [Programming Model & Layouts](./programming-model-and-layouts.md) | Block-level SPMD vs. scalar CUDA SIMT, `@triton.jit`, `tl.program_id`, `tl.arange`, `tl.constexpr`, 1D & 2D strided pointer arithmetic, `mask=` & `other=` boundary guards, `tl.multiple_of` & `tl.max_contiguous` alignment hints, TTGIR layouts (`blocked`, `shared`, `dot_op`), L2 eviction policies (`evict_first` vs. `evict_last`), and **3 complete runnable kernels** (Vector Add, Fused Softmax, Tiled Matmul) | [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337), [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412), [`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284) |
| **Ch. 2** | [Kernel Design & Optimization](./kernel-design-and-optimization.md) | `tl.dot` Tensor Core constraints (`M, N, K >= 16`, FP16 inputs + FP32 accumulator), software pipelining (`num_stages`), warp allocation (`num_warps`), register pressure vs. tile size, 13-preset hardware-adaptive tuning (`GPUHardwareProfile` & `select_kernel_config`), **Milakov–Gimelshein online softmax proof**, **Split-K FlashDecoding log-sum-exp partition associativity proof**, GQA-group query tiling, and **line-by-line walkthroughs of all 4 production StoikovKV kernels** (including Split-K + GQA + Tensor Core `_fused_lexico_sdpa_kernel` + `_fused_lexico_sdpa_reduce_kernel`) | [`GPUHardwareProfile`](../../../src/stoikov_kv/triton_kernels.py#L60-L76), [`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208), [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337), [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412), [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476), [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L663), [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L703) |
| **Ch. 3** | [Debugging, Profiling & CUDA Comparison](./debugging-profiling-and-cuda-comparison.md) | MLIR compilation pipeline (`Python AST → TTIR → TTGIR → LLVM IR → PTX/CUBIN`), Triton 3.7.0 debugging (`TRITON_INTERPRET=1`, `tl.device_print`, `tl.static_print`, inspecting PTX/TTGIR), numerical parity testing against PyTorch FP32 references, common compiler pitfalls (non-power-of-2 `tl.arange`, 3D broadcasting register spills vs. `tl.dot`, dynamic shapes breaking JIT cache), hardened `0o700` Triton cache isolation, CUDA Event / `triton.testing.do_bench` profiling, side-by-side Triton vs. CUDA C++ code, and engineering decision matrix | [`ensure_secure_triton_cache_dir`](../../../src/stoikov_kv/_security.py#L91-L93), [`_cached_live_config`](../../../src/stoikov_kv/triton_kernels.py#L287-L294), [`_pytorch_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L711-L734), [`_pytorch_write_probe`](../../../src/stoikov_kv/triton_kernels.py#L862-L877), [`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108) |

---

## 3. Target Runtime & Hardware Baseline

StoikovKV's Triton kernel suite is verified against the following software and hardware baseline:

| Dimension | Production Baseline | Portability Envelope |
| :--- | :--- | :--- |
| **Triton Compiler** | `Triton 3.7.0` | Requires `sm_70+` (NVIDIA), ROCm/HIP (`gfx9xx`), or Intel XPU (`xpu_xe`) |
| **PyTorch Runtime** | `PyTorch 2.12.0+cu130` | Clean PyTorch fallback on Apple MPS and x86/ARM64 CPUs |
| **Primary Dev GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace) | 24 SMs · 101,376 B max SMEM/SM · 32 MiB L2 · 256 GB/s GDDR6 |
| **Datacenter Targets** | A100 (`sm_80`), H100 (`sm_90`, TMA), B200 (`sm_100`, TMEM/`tcgen05`) | AMD Instinct MI300X (`gfx942`, wavefront=64), Intel Max 1550 (`xpu_xe`) |
| **Cache Security** | Per-UID `0o700` `TRITON_CACHE_DIR` | Enforced at import time via [`ensure_secure_triton_cache_dir`](../../../src/stoikov_kv/_security.py#L91-L93) |

---

## 4. Production Kernel Performance Snapshot (RTX 4060 `sm_89`)

The table below summarizes the verified StoikovKV Triton kernel results analyzed line by line in [Chapter 2](./kernel-design-and-optimization.md):

| Kernel | Role | Measured Speedup / Latency | Transient VRAM Impact | Numerical Parity |
| :--- | :--- | :--- | :--- | :--- |
| [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337) | Sparse dictionary reconstruction + optional scale & half-split RoPE | **`26.20×`** faster at 16K decode | **`33.5×`** less temp VRAM | FP32 accumulation |
| [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412) | Single-launch K+V reconstruction + RoPE + local FP16 window copy | **`16.09×`** (`3.230 → 0.201 ms`) | Eliminates multi-kernel intermediates | `max_err = 0.0` |
| [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476) | Write-time directional subspace projection + V-norm + sink bonus | **`254.04×`** on 64-tok deferred probe (`15.327 → 0.060 ms`) | Zero intermediate `[B, H, T, R]` tensor | IEEE FP32 `tl.dot` |
| [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L663) + [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L703) | Split-K + GQA-group-shared + Tensor Core FlashDecoding over Lexico atoms + local FP16 | **`4.616 → 0.609 ms`** (**`7.58×`** faster than single-CTA v1; **`4.20×`** faster than `mat+SDPA` `2.555 ms` at `T=16K`) | **`94×`** less temp VRAM (`~2.4 MB` Split-K partials vs. `224.92 MB` materialized KV) | `max_err = 0.000061` |

---

## 5. Cross-Handbook Navigation

```mermaid
flowchart LR
    H3["03: GPU Architecture & CUDA\n(SMs, Warps, L2, CUDA Graphs)"] --> H4["04: Triton Programming & Optimization\n(Block SPMD, Layouts, 4 Fused Kernels)"]
    H4 --> H6["06: Project-Specific Engineering\n(StoikovKV Architecture & Benchmarks)"]
    H3 --> H6
```

- **Prerequisite — GPU Hardware & CUDA Execution Model:** Read [`../03-gpu-architecture-and-cuda/README.md`](../03-gpu-architecture-and-cuda/README.md) for SM warp scheduling, memory coalescing, shared-memory bank conflicts, L2 cache physics, and CUDA Graph capture/replay.
- **Downstream — StoikovKV End-to-End Systems Engineering:** See [`../06-project-specific-engineering/`](../06-project-specific-engineering/README.md) for how these four Triton kernels integrate with Lexico sparse coding, write-time eviction probing, and multi-tier KV cache management.
- **Primary Source Files:**
  - [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py) — Hardware profiler, 13-preset config selector, 4 fused Triton kernels (5 `@triton.jit` functions including the Stage-2 Split-K reducer), PyTorch reference fallbacks, and `CUDAGraphDecodeRunner`.
  - [`src/stoikov_kv/_security.py`](../../../src/stoikov_kv/_security.py) — Per-UID `0o700` `TRITON_CACHE_DIR` hardening.

---

## 6. Chapter Structure

Every technical chapter in this handbook follows a uniform **8-step first-principles structure**:
1. **Intuition** — The physical bottleneck and why the abstraction exists.
2. **Mental Model** — Structural and visual representations (with Mermaid diagrams).
3. **Mathematical Formulation** — Exact indexing, layout, and resource-bound equations.
4. **Computational Mechanics** — How the Triton compiler and GPU hardware execute the abstraction.
5. **Minimal Working Code** — Self-contained, runnable Triton / PyTorch / CUDA examples.
6. **Performance Consequences** — Quantitative failure modes, cliffs, and optimization levers.
7. **Connection to StoikovKV** — Line-accurate mapping into [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py).
8. **Revision Summary** — High-density reference takeaways.
