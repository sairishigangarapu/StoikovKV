# Chapter 3: CUDA Optimization and Profiling Playbook

> **Prerequisites:** [Chapter 1](./gpu-architecture-and-memory-hierarchy.md) and [Chapter 2](./cuda-programming-and-execution-model.md).  
> **Hardware Focus:** Kernel fusion from first principles, Roofline analysis, latency hiding via ILP & occupancy, `nsys`/`ncu` profiling & warp stall decoding, and StoikovKV's verified RTX 4060 (`sm_89`) optimizations.

---

## 1. Intuition: Never Optimize Blind

Every GPU kernel sits in one of **three physical performance regimes**:

1. **Memory-Bandwidth-Bound:** SMs spend most cycles waiting for bytes to traverse GDDR6/HBM. Faster math instructions do *nothing*—only **moving fewer bytes** (kernel fusion, quantization, sparse KV compression) or **using the bus more efficiently** (`float4` vectorization, coalescing, L2 residency) speeds it up.
2. **Compute-Bound:** Tensor Cores or FP32 pipelines are saturated. Speedup requires **2D SMEM tiling + register blocking**, **multi-stage software pipelining** (`cp.async` / TMA), and lower-precision Tensor Core MMA (FP16/BF16/FP8).
3. **Latency / Host-Launch-Bound:** The kernel is so small (e.g., $B=1$ LLM decode or tiny elementwise ops) that CPU dispatch overhead ($\sim 20\,\mu\text{s}$) or DRAM round-trip latency dominates. Speedup requires **CUDA Graphs** and **multi-op kernel fusion**.

This chapter derives **kernel fusion from first principles**, formalizes the **Roofline model**, covers **ILP & software pipelining**, walks through the exact **Nsight Systems (`nsys`)** and **Nsight Compute (`ncu`)** profiling workflows (including reading hardware warp stall reasons), and maps every principle directly to StoikovKV's verified RTX 4060 Laptop benchmarks.

---

## 2. Mental Model

### 2.1 Kernel Fusion: Eliminating $2(N-1)$ HBM Round-Trips

When you execute $N$ unfused operations sequentially in eager PyTorch (for example, a 5-op RMSNorm: `pow` $\to$ `mean` $\to$ `add` $\to$ `rsqrt` $\to$ `mul`, or 4-op attention: `gather` $\to$ `scale` $\to$ `rope` $\to$ `sdpa`), **every intermediate tensor is written out to off-chip GDDR6/HBM and read right back** by the next kernel:

```mermaid
flowchart LR
    subgraph Unfused["Unfused PyTorch Eager (N Kernels = 2N HBM Trips)"]
        direction LR
        U1["Kernel 1: Gather Atoms\nRead D, idx -> Write X_raw"] --> HBM1[("HBM / GDDR6\nWrite + Read [B,H,T,D]")]
        HBM1 --> U2["Kernel 2: Scale\nRead X_raw -> Write X_sc"] --> HBM2[("HBM / GDDR6\nWrite + Read [B,H,T,D]")]
        HBM2 --> U3["Kernel 3: Half-Split RoPE\nRead X_sc -> Write K_rope"] --> HBM3[("HBM / GDDR6\nWrite + Read [B,H,T,D]")]
        HBM3 --> U4["Kernel 4: SDPA\nRead Q, K_rope, V -> Out"]
    end

    subgraph Fused["Fused StoikovKV Kernel (Zero Intermediate HBM Traffic)"]
        direction LR
        F1["Single Kernel (SRAM + Registers):\nGather -> Scale -> RoPE -> Online Softmax\n(Only final Out written to HBM)"]
    end
```

### 2.2 Multi-Stage Software Pipelining (`cp.async`)

Without pipelining, each loop iteration stalls waiting for global loads before computing. With $S$-stage **software pipelining**, asynchronous hardware copies (`cp.async`) fetch tile $k+1$ into a ring-buffered Shared Memory slot *while* Tensor Cores compute on tile $k$:

```mermaid
flowchart LR
    subgraph Sync["Synchronous Loop (Exposed Memory Latency)"]
        direction LR
        S1["Load Tile 0\n(Stall)"] --> S2["Compute Tile 0"] --> S3["Load Tile 1\n(Stall)"] --> S4["Compute Tile 1"]
    end

    subgraph Pipe["2-Stage Pipelined Loop (cp.async Double Buffering)"]
        direction LR
        P0["Prologue:\ncp.async Tile 0 -> Buf A"] --> P1["Iter 0:\ncp.async Tile 1 -> Buf B\n+ Compute Buf A"] --> P2["Iter 1:\ncp.async Tile 2 -> Buf A\n+ Compute Buf B"] --> P3["Epilogue:\nCompute Last Buf"]
    end
```

---

## 3. Mathematical Formulation

### 3.1 Kernel Fusion from First Principles: Eliminating $2(N-1)$ HBM Round-Trips

Consider a chain of $N$ memory-bound operations transforming a tensor of size $M$ ($\text{Bytes}$).
- **Unfused ($N$ separate kernels):** Each kernel reads its input ($M$ Bytes) from HBM and writes its output ($M$ Bytes) back to HBM. Total HBM traffic is:
  $$
  Q_{\text{unfused}} = \underbrace{M}_{\text{initial read}} + \underbrace{2(N - 1)M}_{\text{intermediate write + read}} + \underbrace{M}_{\text{final write}} = 2 N M
  $$
- **Fused (1 kernel keeping intermediates in registers/SRAM):** The tensor is read once from HBM, transformed through all $N$ stages inside on-chip registers, and written once to HBM:
  $$
  Q_{\text{fused}} = 2 M
  $$
- **Eliminated HBM Round-Trips & Bandwidth Speedup:** Fusing $N$ memory-bound kernels eliminates exactly **$2(N - 1)$ HBM memory passes** (plus $N - 1$ host kernel launches!), yielding an ideal bandwidth-bound speedup of:
  $$
  \Delta Q = 2(N - 1)M, \qquad \text{Speedup}_{\text{fusion}} = \frac{Q_{\text{unfused}}}{Q_{\text{fused}}} = N
  $$

**Worked Example — 5-Op RMSNorm (`_InklingRMSNorm` vs. `F.rms_norm`):**
For $N = 5$ unfused ops (`x.pow(2)` $\to$ `mean` $\to$ `add(eps)` $\to$ `rsqrt` $\to$ `x * rsqrt * w`), eager execution performs $2(5 - 1) = 8$ unnecessary HBM passes and $5$ kernel launches per norm. Fusing into a single `F.rms_norm` kernel collapses this to 1 read + 1 write + 1 launch—which on RTX 4060 (48 layers) delivered a verified **`6.86×` speedup** (`2.024 ms` $\to$ `0.295 ms`, exceeding $5\times$ because it also eliminated $4 \times 48 = 192$ host launch gaps!).

In StoikovKV's `_fused_lexico_sdpa_kernel`, fusion goes one step further: **zero-materialization fusion** reconstructs compressed $K, V$ tiles directly inside SRAM registers and consumes them in online softmax, so the dense $[B, H_{\text{kv}}, T, D]$ FP16 KV tensor ($33.85\text{ MB}$ at $T = 16{,}384$) is **never written to HBM at all** (`94.0×` less temp VRAM).

### 3.2 The Roofline Model & LLM Inference Classification

Define **Arithmetic Intensity** $I$ ($\text{FLOP/Byte}$) as total floating-point work $W$ ($\text{FLOP}$) divided by total off-chip traffic $Q$ ($\text{Bytes}$):

$$
I = \frac{W}{Q}, \qquad P_{\text{att}}(I) = \min\!\left(P_{\text{peak}},\; I \cdot B_{\text{mem}}\right), \qquad I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}
$$

| Hardware | Peak FP16 Tensor $P_{\text{peak}}$ | Peak BW $B_{\text{mem}}$ | Ridge Point $I^*$ |
| :--- | :---: | :---: | :---: |
| **RTX 4060 Laptop (`sm_89`)** | $\approx 60\text{–}90\text{ TFLOP/s}$ | $256\text{ GB/s}$ | $\approx 230\text{–}350\text{ FLOP/B}$ |
| **A100 SXM4 (`sm_80`)** | $312\text{ TFLOP/s}$ | $2{,}039\text{ GB/s}$ | $153\text{ FLOP/B}$ |
| **H100 SXM5 (`sm_90`)** | $989\text{ TFLOP/s}$ | $3{,}350\text{ GB/s}$ | $295\text{ FLOP/B}$ |

| LLM Inference Operation | Typical $I$ (FLOP/B) | Regime ($I$ vs. $I^*$) | Primary Optimization Lever |
| :--- | :---: | :--- | :--- |
| **Prefill GEMM** ($T = 1024$, FP16) | $\sim 500\text{–}1{,}000$ | **Compute-Bound** | Tensor Cores, 2D tiling, `cp.async`/TMA |
| **Decode GEMV** ($B=1, T=1$, FP16) | $\sim 1.0$ | **Memory-BW-Bound** | Weight quantization (INT4/FP8), QKVG fusion |
| **Decode Attention** ($B=1, T=16\text{K}$) | $\sim 1\text{–}2$ | **Memory-BW-Bound** | Sparse KV compression + Split-K GQA FlashDecoding |
| **RMSNorm / RoPE / SiLU** | $\sim 0.5\text{–}2.0$ | **Memory-BW & Launch-Bound** | Operator fusion (`F.rms_norm`) + CUDA Graphs |

### 3.3 Tiled GEMM Data Reuse & Multi-Stage SMEM Budget

For 2D SMEM-tiled GEMM with tile $B_M \times B_N \times B_K$ and element size $b$ Bytes:

$$
I_{\text{tiled}} = \frac{2 B_M B_N B_K}{b \cdot (B_M B_K + B_K B_N)} = \frac{2}{b} \cdot \frac{B_M B_N}{B_M + B_N}
$$

For an $S$-stage software pipeline buffering FP16/BF16 tiles $(\text{BLOCK\_N}, D_{\text{eff}})$ plus fixed SRAM $S_{\text{fixed}}$:

$$
S_{\text{req}} = S_{\text{fixed}} + S \cdot \text{BLOCK\_N} \cdot D_{\text{eff}} \cdot 2 \le \alpha \cdot S_{\text{SM}} \qquad (\alpha = 0.80 \text{ in StoikovKV})
$$

---

## 4. Computational Mechanics

### 4.1 Latency Hiding via ILP, Vectorization (`float4`), and Register Blocking

Remember Little's Law from Chapter 2: an SM needs $\text{Bytes}_{\text{in-flight}} \ge B_{\text{SM}} \cdot L_{\text{mem}}$ ($\sim 3.2\text{ KB/SM}$ on RTX 4060; $\sim 10\text{ KB/SM}$ on H100). You can hide latency along **two orthogonal axes**:
1. **TLP (Occupancy):** Keep more active warps resident on each SM.
2. **ILP (Instruction-Level Parallelism):** Have each thread issue multiple independent memory loads and compute a register micro-tile ($R_M \times R_N$, e.g., $4 \times 4$ or $8 \times 8$) before any dependent instruction consumes the result:
   - **128-Bit Vectorized Loads (`float4` / `LDG.E.128`):** Loads 4 `float`s or 8 `half`s in **1 instruction** (requires 16-byte pointer alignment `ptr % 16 == 0`), cutting instruction issue overhead by $4\times\text{–}8\times$.
   - **Register Blocking:** Computing an $8 \times 8$ outer product in registers performs $128$ FLOPs from $8 + 8 = 16$ SMEM reads—an **$8\times$ reduction in SMEM bandwidth demand**.
   - **Asynchronous Copy (`cp.async`, `sm_80+`):** Copies Global $\to$ SMEM directly, bypassing the Register File, managed via `cp.async.commit_group` and `cp.async.wait_group N`.

### 4.2 Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling Workflows

Follow this 5-step diagnostic ladder—never guess at bottlenecks:

| Step | Tool | Purpose | Production CLI / API |
| :---: | :--- | :--- | :--- |
| **1** | **`compute-sanitizer`** | Catch OOB reads, SMEM races, `__syncthreads()` deadlocks | `compute-sanitizer --tool memcheck ./app` (also `racecheck`, `synccheck`) |
| **2** | **`cudaEventRecord`** | Cold-L2 microbenchmarking (excluding Python overhead) | `l2_flush.zero_(); start.record(); fn(); end.record(); torch.cuda.synchronize()` |
| **3** | **`torch.profiler`** | Operator breakdown & Python-to-CUDA dispatch gaps | `with torch.profiler.profile(activities=[CPU, CUDA]) as p:` |
| **4** | **Nsight Systems (`nsys`)** | System timeline: host launch bubbles, stream overlap, PCIe stalls | `nsys profile -o trace --trace=cuda,nvtx,osrt --cuda-graph-trace=node python bench.py` |
| **5** | **Nsight Compute (`ncu`)** | Single-kernel deep dive: Roofline, SOL %, coalescing, warp stalls | `ncu --set full --kernel-name regex:lexico -o report python bench.py` |

**Workflow A — Diagnosing System Bottlenecks with `nsys`:**
1. Wrap decode regions with NVTX markers (`torch.cuda.nvtx.range_push("decode_step")` / `range_pop()`).
2. Open `trace.nsys-rep` in Nsight Systems UI (or run `nsys stats trace.nsys-rep`).
3. Look at the **GPU Kernel Row**:
   - **Large empty white gaps between tiny blue kernel bars** $\implies$ **Host-Launch-Bound**! Fix with **CUDA Graphs** (`CUDAGraphDecodeRunner`) or **kernel fusion**.
   - **H2D/D2H bars not overlapping compute bars** $\implies$ missing pinned memory (`pin_memory()`) or everything running on Default Stream 0.

**Workflow B — Diagnosing Single Kernels with `ncu`:**
1. Inspect **GPU Speed Of Light (SOL)** first:
   - `Memory Throughput > 75%` and `Compute (SM) < 50%` $\implies$ **Memory-BW-Bound** (fuse, compress, vectorize).
   - `Compute (SM) > 75%` $\implies$ **Compute-Bound** (Tensor Cores, register tiling).
   - **Both `< 50%`** $\implies$ **Latency / Occupancy / Stall-Bound**! Immediately open the **Warp State Statistics** section.

### 4.3 Reading `ncu` Warp Stall Reasons (Hardware Diagnosis Table)

`ncu` samples every SM's warp schedulers and reports *why* warps were not eligible to issue an instruction:

| `ncu` Warp Stall Reason | Hardware Meaning | Root Cause & Exact Fix |
| :--- | :--- | :--- |
| **`Long Scoreboard`** | Warp is waiting on an in-flight **Global Memory (GDDR6/HBM) or L2 load** (`LDG`) | Improve coalescing (`float4`), pin reusable tables in L2 (`evict_last`), add `cp.async` pipeline stages, increase ILP/occupancy, or fuse kernels to cut HBM trips. |
| **`Short Scoreboard`** | Warp is waiting on **Shared Memory (`LDS`)** or **SFU** (`exp`, `rsqrt`) latency | Eliminate 32-way SMEM bank conflicts (`+1` padding / XOR swizzling), or interleave independent ALU instructions between `LDS` and use. |
| **`Wait`** | Fixed-latency **execution dependency** between consecutive ALU/register instructions (e.g., `FMA` $\to$ dependent `FMA`, 4-cycle pipe latency) | Increase **ILP** (unroll loops, compute multiple independent accumulators per thread) or raise warp occupancy so another warp fills the 4-cycle gap. |
| **`Barrier`** | Warp is parked at **`__syncthreads()`** waiting for slower warps in the same CTA | Balance work evenly across warps, remove intra-CTA warp divergence, or reduce unnecessary `__syncthreads()` calls. |
| **`Math Pipe Throttle`** | ALU or Tensor Core pipeline queue is full | **Good news!** You are compute-saturated; optimize algorithmic FLOPs or move to lower precision (FP16/FP8). |
| **`MIO Throttle` / `LG Throttle`** | Shared-memory (`MIO`) or Local/Global (`LG`) instruction queue is full | Vectorize scalar loads into `float4` (`LDG.E.128` / `LDS.128`) to cut instruction count by $4\times$, or eliminate register spills. |
| **`Not Selected`** | Warp *was* eligible, but the scheduler picked another eligible warp | **Healthy!** Indicates abundant latency-hiding occupancy. |

---

## 5. Minimal Working CUDA C++ & Python Code

### 5.1 Vectorized 128-Bit (`float4` / `LDG.E.128`) Coalesced Reduction (CUDA C++)

```cpp
// Compile: nvcc -O3 -arch=sm_89 --ptxas-options=-v vec_reduce.cu -o vec_reduce
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void vectorized_reduce_f32(const float* __restrict__ x,
                                      float* __restrict__ out, int N) {
    __shared__ float smem[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float sum = 0.0f;
    int vec_n = N / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);  // Requires 16B-aligned x
    for (int i = gid; i < vec_n; i += stride) {
        float4 v = x4[i];  // Single 128-bit coalesced load (LDG.E.128) -> 4x fewer instrs
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = vec_n * 4 + gid; i < N; i += stride) sum += x[i];  // Tail elements

    sum = warp_sum(sum);
    if ((tid & 31) == 0) smem[tid >> 5] = sum;
    __syncthreads();

    if (tid < 32) {
        int n_warps = (blockDim.x + 31) >> 5;
        sum = (tid < n_warps) ? smem[tid] : 0.0f;
        sum = warp_sum(sum);
        if (tid == 0) atomicAdd(out, sum);
    }
}
```

### 5.2 Fused Scale + Half-Split RoPE Kernel (CUDA C++)

Eliminates $2(2-1) = 2$ intermediate HBM passes compared to unfused scale + RoPE, matching StoikovKV's half-split RoPE convention:

```cpp
// Layout: x, out: [N_vecs, D]; scale: [N_vecs]; cos_tbl, sin_tbl: [seq_len, D/2]
__global__ void fused_scale_rope_f32(const float* __restrict__ x,
                                     const float* __restrict__ scale,
                                     const float* __restrict__ cos_tbl,
                                     const float* __restrict__ sin_tbl,
                                     float* __restrict__ out,
                                     int n_vecs, int seq_len, int half_dim) {
    int vec_id = blockIdx.x;
    int h = threadIdx.x;  // Launch with blockDim.x >= half_dim (e.g., 64 for head_dim=128)
    if (vec_id >= n_vecs || h >= half_dim) return;

    int D = 2 * half_dim;
    int pos = vec_id % seq_len;

    float sc   = scale[vec_id];
    float x_lo = x[vec_id * D + h] * sc;
    float x_hi = x[vec_id * D + h + half_dim] * sc;
    float c    = cos_tbl[pos * half_dim + h];
    float s    = sin_tbl[pos * half_dim + h];

    out[vec_id * D + h]            = fmaf(x_lo, c, -x_hi * s);
    out[vec_id * D + h + half_dim] = fmaf(x_hi, c,  x_lo * s);
}
```

### 5.3 Accurate Cold-L2 Benchmarking with `cudaEventRecord` (Python)

```python
import torch

def benchmark_cuda_ms(fn, warmup: int = 10, iters: int = 100, flush_l2_mb: int = 64) -> float:
    # Scratch buffer > L2 capacity (64 MiB > 32 MiB L2 on RTX 4060 Laptop)
    l2_flush = torch.empty(flush_l2_mb * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()  # Cold-L2 flush prevents inflated L2-bandwidth mirage
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2]  # Median GPU latency in ms
```

---

## 6. Performance Consequences

1. **Warm-L2 Benchmarking Mirage:** Benchmarking a $4\text{ MiB}$ tensor in a tight loop on an RTX 4060 ($32\text{ MiB}$ L2) measures **L2 cache bandwidth ($\sim 1.5\text{ TB/s}$)** instead of GDDR6 bandwidth ($256\text{ GB/s}$)—making kernels appear $6\times$ faster than they behave under real long-context inference. Always flush L2 between timed iterations!
2. **`float4` Vectorization ($1.3\times\text{–}2.0\times$ on bandwidth-bound kernels):** Switching `LDG.E.32` to `LDG.E.128` eliminates `LG Throttle` / instruction-issue bottlenecks and sustains $>85\%$ of peak DRAM bandwidth.
3. **SM Under-Occupancy on Small Grids:** Launching only $H_{\text{kv}} = 4$ CTAs on a 24-SM RTX 4060 leaves **83% of the GPU completely idle** (`20` idle SMs!). Split-K parallelism over the sequence dimension `T` restores full 24-SM occupancy.
4. **Over-Pipelining Regression:** Raising `num_stages` from $2 \to 4$ on Ada `sm_89` ($100\text{ KiB}$ SMEM) can halve CTA occupancy from 2 blocks/SM to 1 block/SM, hurting `Long Scoreboard` latency hiding more than the extra stage helps.

---

## 7. Connection to StoikovKV: Verified RTX 4060 (`sm_89`) Case Studies

Every optimization in this chapter maps directly to live, verified benchmarks on StoikovKV's **NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, `24 SMs`, `256 GB/s` GDDR6, `32 MiB` L2)** (see [`docs/handbooks/06-project-specific-engineering/benchmarks-decisions-and-limitations.md`](../06-project-specific-engineering/benchmarks-decisions-and-limitations.md)):

| StoikovKV Kernel / Optimization | Code Anchor | Hardware Bottleneck Solved | Verified RTX 4060 Result |
| :--- | :--- | :--- | :--- |
| **Split-K + GQA-Group FlashDecoding (`triton_fused_lexico_sdpa` v2)** | [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L665), [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L704) | Eliminated $7\times$ redundant KV reconstruction (`H_q=28, H_kv=4`), eliminated SM under-occupancy via Split-K `(B * H_kv, num_splits)` grid, upgraded inner dot to FP16 Tensor Core `tl.dot`, zero dense KV HBM write | **`T = 16384`: `4.616 ms` $\to$ `0.609 ms` (`7.58×` speedup)**; `0.36 MB` scratch vs. `33.85 MB` materialized KV (**`94.0×`** less temp VRAM, `max_err = 0.000061`). (`T = 4096`: `1.339` $\to$ `0.207 ms`, **`6.47×`**) |
| **48× `F.rms_norm` vs. eager 5-op `_InklingRMSNorm`** | `Inkling2LoopForCausalLM` (`src/stoikov_kv/inkling_engine.py`) | Textbook $2(N-1) = 8$ intermediate HBM round-trip elimination + 192 host launch gaps removed across 48 decode passes (`B=1, T=1, D=2304`) | **`2.024 ms` $\to$ `0.295 ms` (`6.86×` speedup**, `−1.73 ms/token`) |
| **48× Fused `W_QKVG` (`2304` $\to$ `8192`) vs. 4 separate GEMVs** | `Inkling2LoopForCausalLM` (`src/stoikov_kv/inkling_engine.py`) | Collapsed `192` separate Q/K/V/Gate GEMVs into `48` fused GEMVs per token—reusing the input activation vector $4\times$ and improving cuBLAS 24-SM wave efficiency with zero extra VRAM (strided views) | **`7.750 ms` $\to$ `6.388 ms` (`1.21×` speedup**, `−1.36 ms/token`) |
| **`CUDAGraphDecodeRunner` (T-01, 48L `2304×2304` FP16 static decode)** | [`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108) | **Roofline Speed-of-Light Verification:** 48 layers $\times$ `2304×2304` $\times$ 2 B $= 509.6\text{ MB}$ weight read. At RTX 4060's $256\text{ GB/s}$ ceiling, physical lower bound is $509.6 / 256 = \mathbf{1.99\text{ ms}}$! | **`2.248 ms` $\to$ `2.204 ms` (`1.02×`)** — proves GEMV already saturates $\sim 90\%$ of GDDR6 bandwidth and explains why CUDA Graphs pay off most on *host-bound* tiny kernels (like 6L draft loops) |
| **128-Bit Vectorized Gather + Dual-Path Prefill/Decode** | [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337), [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476) | `tl.max_contiguous(tl.multiple_of(...))` forces `LDG.E.128`; `DECODE_PATH` avoids padded Tensor Core waste when `t_len < 16` | `_lexico_reconstruct_kernel`: **`26.20×`**, `_fused_write_probe_kernel`: **`254.04×`**, `_fused_kv_materialize_kernel`: **`16.09×`** |

---

## 8. Concise Revision Summary

- **Kernel Fusion ($2(N-1)$ Rule):** Fusing $N$ memory-bound kernels eliminates $2(N-1)$ intermediate HBM passes and $N-1$ host launches—delivering `6.86×` on `F.rms_norm` and `7.58×` (plus `94.0×` VRAM savings) on Split-K GQA FlashDecoding.
- **Roofline First:** Compare $I = W/Q$ against the hardware ridge point $I^* = P_{\text{peak}} / B_{\text{mem}}$ ($\sim 230\text{–}350\text{ FLOP/B}$ on RTX 4060 / H100). Always compute the physical speed-of-light floor ($Q / B_{\text{mem}}$) before chasing diminishing returns (e.g., `1.99 ms` on T-01).
- **Hide Latency via ILP + Occupancy:** Combine 16B-aligned `float4` (`LDG.E.128`) loads, register blocking, and `cp.async` ($2\text{–}4$ stages under $0.80 \cdot S_{\text{SM}}$).
- **Profile Systematically:** `compute-sanitizer` (correctness) $\to$ cold-L2 `cudaEventRecord` (timing) $\to$ `nsys` (host launch gaps & stream overlap) $\to$ `ncu` (SOL % and warp stall reasons: `Long Scoreboard`, `Short Scoreboard`, `Wait`, `Barrier`).
