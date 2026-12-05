# Chapter 3: Debugging, Profiling, Common Compiler Pitfalls, and CUDA C++ Comparison

> **Inside the Triton 3.7.0 MLIR Pipeline (`AST → TTIR → TTGIR → LLVM IR → PTX/CUBIN`), `TRITON_INTERPRET=1`, `tl.device_print`, Inspecting PTX/TTGIR, Numerical Parity Testing, Common Compiler Pitfalls, `0o700` Cache Hardening, Rigorous GPU Profiling, and Triton vs. CUDA C++ Engineering Decision Matrix**

---

## 1. Intuition

When a Triton kernel silently returns `max_err = 0.05`, triggers an `Illegal Memory Access`, spills 200 bytes/thread to local memory, or triggers a 5-second JIT recompilation storm on every decode step, treating `@triton.jit` as a black box leaves you blind. Because Triton 3.7.0 is a **five-stage MLIR compiler** lowering Python ASTs to native SASS/AMDGCN, every bug and performance cliff lives at a specific stage:

- **Indexing, masking, and NaN bugs** are caught deterministically on CPU with `TRITON_INTERPRET=1`, live GPU `tl.device_print`, and parity tests against a pure-PyTorch FP32 reference.
- **Silent vectorization failures and register spills** are diagnosed directly by inspecting the compiled **TTGIR** and **PTX** (`compiled.asm["ttgir"]`, `compiled.asm["ptx"]`).
- **JIT cache thrashing** happens when dynamic shapes or unbucketed integers leak into `tl.constexpr` arguments—solved by power-of-two bucketing (`_cached_live_config`).
- **Cache-poisoning security risks** arise because Triton loads compiled `.so` launchers from disk—mitigated by per-UID `0o700` `TRITON_CACHE_DIR` isolation (`ensure_secure_triton_cache_dir`).
- **Architectural ceilings** clarify exactly when Triton is the optimal choice (`90%+` of memory-bound and custom attention kernels) versus when to drop to **CUDA C++ / CUTLASS / Marlin**.

---

## 2. Mental Model

### 2.1 The Triton 3.7.0 MLIR Compilation Pipeline

On the first call for a given `(arg_dtypes, constexprs, num_warps, num_stages)` signature, Triton executes five lowering stages and caches the native binary on disk:

```mermaid
flowchart LR
    PY["Python Function\n(@triton.jit AST)"] --> TTIR["TTIR\n(Triton IR: Hardware-Agnostic Tiles)"]
    TTIR --> TTGIR["TTGIR\n(TritonGPU IR: Blocked/Shared/MMA Layouts,\nnum_warps, num_stages, cp.async)"]
    TTGIR --> LLVM["LLVM IR\n(Scalarized Threads, Predicates,\nVector LDG.128, Intrinsics)"]
    LLVM --> PTX["PTX / AMDGCN\n(Virtual ISA + Eviction Modifiers)"]
    PTX --> CUBIN["CUBIN / HSACO\n(Native SASS via ptxas)\nCached in TRITON_CACHE_DIR (0o700)"]
```

- **TTIR (Triton IR):** Hardware-agnostic SSA form over abstract tiles (`tensor<64x64xf32>`). Dead-code elimination for `tl.constexpr` branches (`if APPLY_ROPE:`, `if SPLIT_K:`) and constant folding happen here.
- **TTGIR (TritonGPU IR):** Assigns `#triton_gpu.blocked`, `#triton_gpu.shared`, and `#triton_gpu.nvidia_mma` layouts, inserts bank-conflict-free shared-memory XOR swizzles, and rewrites loops into `num_stages` software-pipelined `cp.async` / TMA schedules.
- **LLVM IR → PTX → CUBIN:** Lowers tile ops into per-thread scalar/vector LLVM instructions, emits PTX (including `ld.global.L2::evict_last` / `evict_first` on `sm_80+`), and invokes `ptxas` to assemble native SASS into `TRITON_CACHE_DIR`.

---

## 3. Mathematical Formulation

### 3.1 Numerical Parity & Floating-Point Error Budgets (`max_err`)

GPUs execute fused multiply-add (`FMA`, single rounding) whereas eager PyTorch ops may round between multiply and add, and parallel reductions sum terms in different orders. For kernel output $\hat{Y}$ against a pure-PyTorch FP32 reference $Y_{\text{ref}}$:

$$
\text{max\_err} = \max_{i} \left| \hat{Y}_i - Y_{\text{ref}, i} \right|, \qquad
\text{rel\_err} = \frac{\|\hat{Y} - Y_{\text{ref}}\|_2}{\|Y_{\text{ref}}\|_2 + \epsilon}
$$

Verified parity tolerances for FP32-accumulated Triton kernels outputting FP16/BF16:

| Output Dtype | ULP at $x = 1.0$ | Expected `max_err` (Linear / Gather) | Expected `max_err` (Online Softmax / Split-K SDPA) |
| :--- | :---: | :---: | :---: |
| `float32` | $2^{-23} \approx 1.19 \times 10^{-7}$ | $\le 10^{-5}$ | $\le 10^{-4}$ |
| `float16` | $2^{-10} \approx 9.77 \times 10^{-4}$ | `0.0` to $10^{-3}$ | $\le 10^{-3}$ (StoikovKV measured `0.000061`) |
| `bfloat16` | $2^{-7} \approx 7.81 \times 10^{-3}$ | $\le 10^{-2}$ | $\le 10^{-2}$ |

### 3.2 Accurate GPU Timing & Effective Bandwidth

CUDA kernel launches are asynchronous on the host CPU; calling `time.perf_counter()` without device synchronization measures only the `~15 µs` Python/driver enqueue cost. True execution time $\Delta t$ uses hardware **CUDA Events** recorded on the active stream:

$$
\Delta t = t_{\text{end\_event}} - t_{\text{start\_event}} \quad (\text{after } \texttt{torch.cuda.synchronize()}), \qquad
B_{\text{eff}} = \frac{V_{\text{read}} + V_{\text{write}}}{\Delta t} \quad [\text{GB/s}]
$$

Comparing $B_{\text{eff}}$ against peak hardware bandwidth (`256 GB/s` on RTX 4060 Laptop `sm_89`) immediately tells you whether a memory-bound kernel is bandwidth-saturated (`> 70%` peak) or bottlenecked by occupancy, uncoalesced scalar loads, or register spills.

---

## 4. Computational Mechanics

### 4.1 Triton 3.7.0 Debugging Toolkit

1. **CPU Interpreter Mode (`TRITON_INTERPRET=1`):**
   Run your test with `TRITON_INTERPRET=1 pytest ...` (set *before* `import triton`). Triton executes `@triton.jit` kernels directly in Python/NumPy on the CPU! You can drop standard `breakpoint()` / `pdb` inside kernels, inspect exact out-of-bounds pointer indices without crashing the CUDA context, and pinpoint the first NaN lane.
2. **Device-Side & Compile-Time Printing (`tl.device_print`, `tl.static_print`):**
   - `tl.static_print("BLOCK_N=", BLOCK_N, "dtype=", acc.dtype)` prints compile-time shapes and dtypes during JIT compilation (zero runtime cost).
   - `tl.device_print("qk=", qk)` prints live GPU register values from active threads (always restrict to tiny inputs like `T=16` and single CTA `if tl.program_id(0) == 0:` to avoid flooding stdout).
3. **Inspecting Compiled TTIR / TTGIR / PTX (`compiled.asm` & `TRITON_DUMP_IR=1`):**
   After launching a kernel once, inspect its compiled artifacts programmatically:
   ```python
   # Triton 3.7.0: inspect compiled kernel IR, PTX, register usage, and spills
   compiled = _lexico_reconstruct_kernel.cache[torch.cuda.current_device()]
   entry = next(iter(compiled.values()))
   ptx_src = entry.asm["ptx"]      # Check ld.global.v4.b32 (128-bit) & L2::evict_last
   ttgir_src = entry.asm["ttgir"]  # Check #triton_gpu.blocked / #triton_gpu.shared swizzles
   print("Registers/thread:", entry.n_regs, "| Spill bytes:", entry.n_spills)
   ```
   Or set `TRITON_DUMP_IR=1` in the shell to dump every IR pass during compilation. **Golden checklist when reading PTX:**
   - Look for `ld.global.v4.b32` / `ld.global.v4.u32` (confirms 128-bit vectorization).
   - Look for `L2::evict_last` / `L2::evict_first` (confirms L2 residency hints).
   - Look for `st.local` / `ld.local` or `entry.n_spills > 0` (flags catastrophic register spilling!).
4. **Pure-PyTorch FP32 Reference Parity Testing:**
   Always maintain an eager FP32 reference (like StoikovKV's [`_pytorch_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L711-L734) and [`_pytorch_write_probe`](../../../src/stoikov_kv/triton_kernels.py#L862-L877)) and sweep edge cases: non-power-of-two `T` (`1, 17, 63, 4099`), sentinel `-1` indices, `HAS_SCALE=True/False`, `APPLY_ROPE=True/False`, `HAS_LOCAL=True/False`, `SPLIT_K=True/False`, and non-contiguous strides.

### 4.2 Five Common Triton Compiler Pitfalls (and How to Fix Them)

| # | Pitfall | Broken Pattern | Why It Fails / Degrades | Production Fix |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Non-power-of-2 `tl.arange`** | `tl.arange(0, 7)` (for `gqa_group = 7`) or `tl.arange(0, head_dim)` when `head_dim = 96` | Compile-time `AssertionError`: Triton requires `end - start` to be a power of 2 for bitfield thread mapping. | Round up via `_next_pow2(dim)` (e.g., `GQA_PAD = max(16, _next_pow2(7)) = 16`) and predicate with `mask = offs < dim`. |
| **2** | **3D broadcasting register spills vs. 2D `tl.dot`** | `qk = tl.sum(q[:, None, :] * k[None, :, :], axis=2)` for `[16, 32, 64]` | Materializes a `16 × 32 × 64 = 32,768`-element FP32 tensor in registers (`1,024` regs/thread at 4 warps!), causing massive `st.local`/`ld.local` spills and `>10×` slowdown. | Express as 2D Tensor Core matrix multiply: `qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)` (`[16, 64] @ [64, 32] -> [16, 32]`), using `0` spill bytes. |
| **3** | **Dynamic shapes breaking JIT cache** | Passing runtime `T` or `n_vecs` as `T: tl.constexpr` | Triggers a full MLIR + `ptxas` compilation (`~300–800 ms`) on *every* new decode step (`T = 1025, 1026, 1027, ...`), causing severe latency spikes and disk bloat. | Keep runtime lengths (`t_hist`, `t_local`, `n_vecs`) as **runtime ints**, and bucket tile-selection config keys to powers of two (`_cached_live_config`, lines [287–294](../../../src/stoikov_kv/triton_kernels.py#L287-L294)). |
| **4** | **`tl.dot` dimension `< 16`** | Calling `tl.dot(q_1x64, k_64x32)` when `M = 1` or `t_len < 16` | MLIR lowering error (`mma` requires `M, N, K >= 16`). | Pad to `>= 16` with zero-masked rows (`GQA_PAD = max(16, ...)`) or branch on `if DECODE_PATH:` to vector `tl.sum` (lines [429–442](../../../src/stoikov_kv/triton_kernels.py#L429-L442)). |
| **5** | **Eviction hints on `sm_75` / XPU** | Hardcoding `eviction_policy="evict_last"` unconditionally | `ptxas` compilation error on Turing (`sm_75`) and unsupported modifier on Intel XPU. | Pass `EVICT_SHARED: tl.constexpr` gated by `profile.supports_eviction_hints` (`""` on `sm_75`/XPU). |

### 4.3 Triton Cache Security (`0o700` `ensure_secure_triton_cache_dir`)

Triton compiles kernels into native `.so` launcher wrappers and `.cubin` binaries stored in `TRITON_CACHE_DIR`. On multi-user Linux hosts, a shared `/tmp/triton_*` directory creates a **CWE-377 / CWE-379** symlink/cache-poisoning vulnerability where another local user can replace a cached `.so` for arbitrary code execution.

StoikovKV enforces cache isolation at **module import time** (lines [14–16](../../../src/stoikov_kv/triton_kernels.py#L14-L16)) *before* `import triton` via [`ensure_secure_triton_cache_dir()`](../../../src/stoikov_kv/_security.py#L91-L93):
1. Rejects the insecure legacy path `/tmp/triton_stoikov`.
2. Verifies via `os.lstat` that the directory is a **real directory (not a symlink)**, **owned by `os.getuid()`**, with strict **`0o700` permissions** (`(st_mode & 0o077) == 0`).
3. Prefers `~/.cache/stoikov_kv/triton_<uid>`, falling back to `tempfile.mkdtemp()` with `os.chmod(..., 0o700)`, and exports `os.environ["TRITON_CACHE_DIR"]`.

### 4.4 Rigorous GPU Profiling (`triton.testing.do_bench` & Peak VRAM)

Always follow four benchmarking rules:
1. **Warm up JIT & GPU clocks:** Run `warmup=25` iterations so compilation finishes and the GPU exits idle P8 clocks.
2. **Flush L2 cache between iterations:** `triton.testing.do_bench` allocates and zeroes a 256 MB L2-flush buffer between timed runs so small tensors don't artificially stay hot in the 32 MiB L2 cache on RTX 4060.
3. **Report median & quantiles (`quantiles=[0.5, 0.2, 0.8]`):** Laptop GPUs experience thermal/power throttling; median latency is far more reliable than arithmetic mean.
4. **Measure transient VRAM:** Wrap calls with `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()` to quantify fusion memory savings (e.g., `224.92 MB → ~2.4 MB` = `94×` reduction in Split-K `_fused_lexico_sdpa_kernel`).

---

## 5. Minimal Working Code

### 5.1 Numerical Parity, Peak VRAM & `do_bench` Harness

```python
import torch
import triton.testing


def verify_and_benchmark(triton_fn, ref_fn, *args, atol=1e-3, **kwargs):
    # 1. Numerical parity against PyTorch FP32 reference
    out_triton = triton_fn(*args, **kwargs)
    out_ref = ref_fn(*args, **kwargs)
    max_err = (out_triton.float() - out_ref.float()).abs().max().item()
    assert max_err <= atol, f"Parity failed: max_err={max_err:.6f} > atol={atol}"

    # 2. Transient peak VRAM delta
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    _ = triton_fn(*args, **kwargs)
    torch.cuda.synchronize()
    temp_vram_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 ** 2)

    # 3. L2-flushed CUDA-event latency via triton.testing.do_bench
    ms_med, ms_p20, ms_p80 = triton.testing.do_bench(
        lambda: triton_fn(*args, **kwargs),
        warmup=25,
        rep=100,
        quantiles=[0.5, 0.2, 0.8],
    )
    print(f"max_err={max_err:.6f} | median={ms_med:.3f} ms [{ms_p20:.3f}, {ms_p80:.3f}] | temp_vram={temp_vram_mb:.4f} MB")
```

### 5.2 Side-by-Side Comparison: Triton vs. Conceptual CUDA C++ (`_lexico_reconstruct_kernel`)

Compare StoikovKV's 38-line [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337) against a conceptual CUDA C++ equivalent (simplified for `D = 128, half_dim = 64`):

```cuda
template <bool HAS_SCALE, bool APPLY_ROPE>
__global__ void lexico_reconstruct_cuda(
    const int32_t* __restrict__ idx, const half* __restrict__ val,
    const float* __restrict__ scale, const half* __restrict__ dict,
    const half* __restrict__ cos_t,  const half* __restrict__ sin_t,
    half* __restrict__ out, int n_vecs, int seq_len, int m_atoms, int n_atoms, int s_total
) {
    int h = threadIdx.x;  // 64 threads handle half_dim=64 (scalar 16-bit loads!)
    int vec = blockIdx.x * blockDim.y + threadIdx.y;
    if (vec >= n_vecs || h >= 64) return;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (int k = 0; k < m_atoms; ++k) {
        int a = idx[vec * s_total + k];
        float c = __half2float(val[vec * s_total + k]);
        bool valid = (a >= 0) && (a < n_atoms);
        int safe_a = valid ? a : 0;
        c = valid ? c : 0.0f;
        const half* row = dict + safe_a * 128;
        acc_lo += __half2float(row[h])      * c;
        acc_hi += __half2float(row[h + 64]) * c;
    }
    if constexpr (HAS_SCALE) {
        float sc = scale[vec];
        acc_lo *= sc; acc_hi *= sc;
    }
    if constexpr (APPLY_ROPE) {
        int pos = vec % seq_len;
        float cv = __half2float(cos_t[pos * 64 + h]);
        float sv = __half2float(sin_t[pos * 64 + h]);
        float lo_r = acc_lo * cv - acc_hi * sv;
        float hi_r = acc_hi * cv + acc_lo * sv;
        acc_lo = lo_r; acc_hi = hi_r;
    }
    out[vec * 128 + h]      = __float2half(acc_lo);
    out[vec * 128 + h + 64] = __float2half(acc_hi);
}
```

Even at 38 lines, the CUDA C++ snippet above is **still missing** three optimizations Triton gives you automatically:
1. **128-bit vectorization (`uint4` / `LDG.E.128`):** Matching Triton requires rewriting the thread mapping to 8 threads/row × 8 `half` elements/thread plus a scalar fallback for non-contiguous strides.
2. **Inline PTX L2 eviction modifiers:** Requires `#if __CUDA_ARCH__ >= 800` inline PTX (`asm("ld.global.L2::evict_last.b128 ...")`).
3. **Cross-vendor portability:** Compiles only for NVIDIA; Triton runs identically on NVIDIA CUDA, AMD ROCm/HIP (`gfx942`), and Intel XPU (`xpu_xe`).

---

## 6. Performance Consequences: Triton vs. CUDA C++ Engineering Decision Matrix

| Engineering Dimension | Triton 3.7.0 | CUDA C++ / CUTLASS / Marlin | Winner & Guidance |
| :--- | :--- | :--- | :--- |
| **Development Velocity** | `5×–10×` fewer lines; rapid prototyping in pure Python | High boilerplate (build system, templates, pybind11, swizzle math) | **Triton** for almost all research & production custom ops |
| **Memory-Bound Fused Ops** (gather, RoPE, layernorm, write-probe, KV materialize) | `85%–98%` of peak hardware bandwidth; automatic `LDG.E.128` & L2 hints | `95%–100%` peak bandwidth | **Triton** (negligible gap, huge maintainability win) |
| **Custom FlashAttention / FlashDecoding** (e.g., Lexico Split-K + GQA SDPA) | `4.2×` faster than `mat+SDPA`, easy online-softmax & Split-K iteration | Marginal extra `10–15%` via hand-tuned warp specialization | **Triton first**; drop to CUTLASS only if final `10%` justifies weeks of engineering |
| **Ultra-Low-Bit Mixed-Precision GEMV/GEMM** (`W4A16`, `FP4/INT4` dequant-in-reg) | Cannot express custom `lop3.b32`/`prmt.b32` bit-unpacking interleaved with MMA fragments | Full register-fragment & PTX intrinsic control | **CUDA C++ / Marlin / CUTLASS** |
| **Hopper/Blackwell Warp-Specialized Persistent Kernels** (`TMA` + `WGMMA`/`tcgen05` + `mbarrier`) | Limited explicit producer/consumer warp-group choreography | Native CuTe / `mbarrier` / CTA cluster synchronization | **CUTLASS CuTe / CUDA C++** |
| **Sub-Microsecond Host-Bound Tiny Kernels** | `~15–30 µs` Python dispatch (eliminated by `CUDAGraphDecodeRunner`) | `~3–5 µs` C++ launch | **Triton + CUDA Graphs** |
| **Multi-Vendor Portability** | Single source across NVIDIA CUDA, AMD ROCm (`gfx942`), Intel XPU | NVIDIA-only (requires separate HIPify / SYCL ports) | **Triton** |
| **Debugging Ergonomics** | `TRITON_INTERPRET=1` CPU `pdb`, `tl.device_print`, `compiled.asm` | `compute-sanitizer`, `cuda-gdb`, Nsight Compute (`ncu`) | **Triton** for logic bugs; **Nsight Compute (`ncu`)** profiles *both*! |

---

## 7. Connection to StoikovKV

- **Import-Time Cache Hardening:** [`ensure_secure_triton_cache_dir`](../../../src/stoikov_kv/_security.py#L91-L93) runs at lines [14–16](../../../src/stoikov_kv/triton_kernels.py#L14-L16) of [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py#L14-L16) *before* `import triton`.
- **JIT-Cache-Safe Power-of-Two Bucketing:** [`_cached_live_config`](../../../src/stoikov_kv/triton_kernels.py#L287-L294) buckets `n_vecs` to `_next_pow2(min(n_vecs, 16384))` so dynamic decode lengths never trigger recompilation storms.
- **Built-In PyTorch FP32 Parity References:** [`_pytorch_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L711-L734) and [`_pytorch_write_probe`](../../../src/stoikov_kv/triton_kernels.py#L862-L877) serve both as CPU/MPS fallbacks and as golden references verifying `max_err = 0.0` (`_fused_kv_materialize_kernel`) and `max_err = 0.000061` (Split-K `_fused_lexico_sdpa_kernel`).
- **Zero-Overhead Decode Replay:** [`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108) warms up (`warmup_steps=3`) on a dedicated non-default CUDA stream, captures static-shape decode into `torch.cuda.CUDAGraph`, and replays it with near-zero CPU dispatch latency.

---

## 8. Revision Summary

- **Compilation Pipeline:** Triton 3.7.0 lowers `Python AST → TTIR → TTGIR → LLVM IR → PTX → CUBIN`. Inspect `compiled.asm["ttgir"]` and `["ptx"]` plus `entry.n_regs` / `entry.n_spills` to verify `LDG.E.128`, `L2::evict_last`, and zero register spills.
- **Debugging:** Use `TRITON_INTERPRET=1` for CPU step-debugging, `tl.static_print` / `tl.device_print` for compile/runtime inspection, and pure-PyTorch FP32 references with explicit `max_err` budgets.
- **Pitfalls to Avoid:** Always use power-of-two `tl.arange`, replace 3D broadcasts with 2D `tl.dot` (with `M, N, K >= 16`), never pass dynamic sequence lengths as `tl.constexpr`, and gate `eviction_policy` on `sm >= 80`.
- **Security & Profiling:** Isolate `TRITON_CACHE_DIR` to a non-symlink UID-owned `0o700` directory before importing Triton; benchmark with L2-flushed `triton.testing.do_bench` quantiles and `torch.cuda.max_memory_allocated()`.
- **Triton vs. CUDA C++:** Use Triton (+ CUDA Graphs) for fused memory-bound and custom attention kernels; reserve CUDA C++ / CUTLASS / Marlin for custom bit-level MMA dequantization or warp-specialized persistent TMA/TMEM pipelines.
