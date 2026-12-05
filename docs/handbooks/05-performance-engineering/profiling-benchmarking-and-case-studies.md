# Profiling, Benchmarking & Optimization Case Studies

> **Handbook 05 — Performance Engineering** | Prerequisite: [Roofline & Performance Models](./roofline-and-performance-models.md) · Related: [06-Benchmarks & Limitations](../06-project-specific-engineering/benchmarks-decisions-and-limitations.md)

---

## 1. Latency & Throughput Metrics

### 1.1 Intuition & Definitions
A single average `tokens/sec` number hides user-visible stalls, cold-start compilation, and tail-latency spikes. Production LLM engineering tracks four orthogonal metrics:

| Metric | Definition | Formula | Governed By |
|---|---|---|---|
| **TTFT** | Time to First Token | $t_{\text{first\_tok}} - t_{\text{req\_arrive}}$ | Prefill compute ($O(T^2)$ attention + GEMM) + queue wait |
| **TPOT / ITL** | Time Per Output Token / Inter-Token Latency | $(t_{\text{end}} - t_{\text{first\_tok}}) / (N_{\text{gen}} - 1)$ | Decode HBM weight + KV bandwidth + host dispatch |
| **Throughput** | Aggregate output tokens per second | $\sum N_{\text{gen}} / \Delta t_{\text{wall}}$ | Concurrency $B$ × per-stream decode speed |
| **Tail Latency (P95 / P99)** | 95th / 99th percentile latency | Empirical quantile over $N \ge 100$ trials | GC pauses, Triton JIT misses, cache eviction spikes, thermal throttling |

### 1.2 Thermal & Power-Cap Effects on Laptop GPUs (Empirical Evidence)
On mobile GPUs like our `NVIDIA GeForce RTX 4060 Laptop GPU`, OS power state dramatically alters clocks and throughput without changing a single line of code:
- **Battery Power Cap (`13.9–15.45 W`):** `Qwen2.5-7B-Instruct` NF4 achieves `14.89–18.60 tok/s`; `Inkling-2-Mini` speculative achieves `92.41 tok/s` (`2.40×` over FP16).
- **AC Wall Power (`65–115 W` TDP):** The exact same `Qwen2.5-7B-Instruct` NF4 code achieves `36.85 tok/s`; `Inkling-2-Mini` speculative achieves `180.99 tok/s` CLI (`2.53×`) and `240.36 tok/s` FastAPI (`3.30×`).
- **Rule:** Never compare a battery-power baseline against an AC-power optimization run. Always log `nvidia-smi --query-gpu=power.draw,clocks.gr,clocks.mem,temperature.gpu` alongside every benchmark.

---

## 2. Rigorous GPU Timing & Profiling Methodology

### 2.1 Why Naive `time.perf_counter()` Lies on CUDA
CUDA kernel launches are **asynchronous**: `model(x)` returns to Python in microseconds while the GPU is still executing. Timing without `torch.cuda.synchronize()` measures only Python host overhead!

### 2.2 Canonical Benchmarking Harness (CUDA Events + Warmup)
```python
import torch

def benchmark_cuda_fn(fn, warmup: int = 10, iters: int = 50) -> float:
    """Returns median GPU execution time in milliseconds using hardware CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2]
```

### 2.3 Profiling Tool Hierarchy & Warp-Stall Taxonomy
1. **System Timeline (`nsys profile` / `torch.profiler`):** Reveals CPU-GPU gaps (Python dispatch stalls, synchronous `.item()` D2H copies, `torch.cat` allocator churn).
2. **Kernel Microarchitecture (`ncu` — Nsight Compute):** Reports achieved HBM bandwidth %, L2 cache hit rate, register count/thread, achieved occupancy, and **warp stall reasons**:
   - **`Long Scoreboard`:** Warp waiting on global/HBM memory loads $\implies$ increase occupancy/Split-K, pack loads (`float4`/vectorized), or reduce bytes (quantization/fusion).
   - **`Barrier` / `Short Scoreboard`:** Warp waiting on `__syncthreads()` or shared-memory bank conflicts $\implies$ pad SRAM tiles or balance warp work.
   - **`Math Pipe Throttle`:** Tensor Core / ALU pipelines saturated $\implies$ compute-bound (great! Use FP8/INT8 or algorithmic FLOP reduction).
3. **Memory Profiler (`torch.cuda.max_memory_allocated()` / `reset_peak_memory_stats()`):** Separates persistent weights/cache from transient peak allocations (critical on 8 GB VRAM).

---

## 3. Concrete StoikovKV Optimization Case Studies

Every case study below is backed by unspoofed measurements from [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md) and our `2026-11-30` → `2026-12-02` RTX 4060 (`sm_89`) runs.

### Case Study 1 — Eliminating Eager Gather/RoPE HBM Round-Trips (`triton_kernels.py`)
- **Bottleneck:** Reconstructing sparse Lexico K/V vectors in PyTorch required `F.embedding` (materializing `[B, H, T, s, d]` = `16×` temp VRAM!), multiplying coefficients, summing over `s`, applying RoPE in 4 separate elementwise kernels, and `torch.cat` with the local window.
- **Optimization:** Fused into `_fused_kv_materialize_kernel` (single Triton launch with `evict_last` on dictionary `D` and `evict_first` on streaming indices).
- **Verified Result (`sm_89`):** `16.09×` speedup (`3.230 → 0.201 ms`, `max_err = 0.0`); 16K Lexico decode `26.20×` faster with `33.5×` less temporary VRAM; 64-token deferred write probe `_fused_write_probe_kernel` `254.04×` faster (`15.327 → 0.060 ms`).

### Case Study 2 (`2026-12-02`) — Split-K + GQA-Group FlashDecoding (`triton_fused_lexico_sdpa`: `7.58×` Speedup, `94×` Less Temp VRAM)
- **Hypothesis:** Eliminating the transient `[B, H_kv, T, D]` FP16 tensor between Lexico reconstruction and SDPA by fusing reconstruction + online softmax inside SRAM registers (`_fused_lexico_sdpa_kernel`) should save HBM capacity and bandwidth.
- **v1 Measurement (`RTX 4060`, `H_q=28, H_kv=4, D=128, m=16`):**
  - `T = 4096`: `mat+SDPA = 0.713 ms` (`56.92 MB` temp VRAM) vs. `v1 fused_SDPA = 1.339 ms` (`0.0000 MB` temp VRAM).
  - `T = 16384`: `mat+SDPA = 2.555 ms` (`224.92 MB` temp VRAM) vs. `v1 fused_SDPA = 4.616 ms` (`0.0000 MB` temp VRAM).
- **First-Principles Root-Cause Diagnosis:**
  1. **GQA `7×` Redundant Gather:** With $g = H_q / H_{kv} = 28 / 4 = 7$, launching 1 CTA per query head (`grid = (B * H_q,) = (28,)`) decompressed every KV head's dictionary atoms **7 times redundantly** from HBM/L2!
  2. **SM Under-Occupancy:** Launching only `28` CTAs on `24` SMs left 20 SMs idle during the second wave and serialized the entire `16,384`-token loop on a single warp group.
- **v2 Implemented Resolution (`2026-12-02`):** Upgraded `_fused_lexico_sdpa_kernel` to **Split-K + GQA-group query tiling** (`grid = (B * H_kv, num_splits)`) using FP16 Tensor Core `tl.dot(..., out_dtype=tl.float32)` (reconstructing each KV tile **once** for all $g$ query heads) + Stage-2 algebraically exact log-sum-exp reduction (`_fused_lexico_sdpa_reduce_kernel`):
  - **`T = 4096`:** `1.339 ms → 0.207 ms` (**`6.47×` faster** than v1; `0.33 MB` scratch vs `8.69 MB` materialized = **`26.3×` less temp VRAM**; `max_err = 0.000061`).
  - **`T = 16384`:** `4.616 ms → 0.609 ms` (**`7.58×` faster** than v1; `0.36 MB` scratch vs `33.85 MB` materialized = **`94.0×` less temp VRAM**; `max_err = 0.000061`).

### Case Study 3 (`2026-12-02`) — Looped GQA Decode Fusion: `F.rms_norm` (`6.86×`) & Fused `W_QKVG` (`1.21×`)
- **Bottleneck (`Inkling2LoopForCausalLM`, 48 logical passes, `B=1, T=1, D=2304`):**
  1. **Eager 5-Op RMSNorm:** Executing `x.float() → pow(2) → mean → rsqrt → mul/cast` dispatched 5 separate memory-bound kernels per norm (`~240` tiny launches/token across 48 passes), spending `2.024 ms/token` mostly in host dispatch and redundant HBM round-trips.
  2. **4-Way Separate Attention Projections (`W_Q`, `W_K`, `W_V`, `W_G`):** Calling 4 separate `nn.Linear` projections per pass issued `4 × 48 = 192` small GEMV launches/token and read `hidden_states` 4 separate times (`7.750 ms/token`).
- **Optimization (`src/stoikov_kv/inkling_engine.py`):**
  1. Replaced eager `_InklingRMSNorm` with PyTorch's native warp-shuffle fused **`F.rms_norm(x, (d,), w, eps)`** (`240 → 48` launches).
  2. Packed `[W_Q; W_K; W_V; W_G]` into a single contiguous **`W_QKVG`** matrix (`2304 → 8192`) using zero-copy strided views (`192 → 48` launches, zero extra VRAM).
- **Verified Results (`RTX 4060 sm_89`, `2026-12-02`):**
  - **48× `F.rms_norm`:** `2.024 ms → 0.295 ms` (**`6.86×` speedup**, `−1.73 ms/token`).
  - **48× Fused `W_QKVG`:** `7.750 ms → 6.388 ms` (**`1.21×` speedup**, `−1.36 ms/token`).
  - **Combined Savings:** **`−3.09 ms/token`** removed from the 48-pass decode hot path with `0 B` extra VRAM!

### Case Study 4 — Shape-Stable Speculative Window (`matryoshka_spec.py`)
- **Regression Discovered:** Allowing adaptive `dyn_gamma` to expand *above* `gamma_spec` cold-dispatched unseen cuBLAS/SDPA tensor shapes, dropping `Inkling-2-Mini` speedup from `3.2×` down to `1.29×`.
- **Fix:** Clamped `max_dyn_gamma = int(gamma_spec)` (contract on rejection, recover back up to `gamma_spec`, never exceed it) + 1 vector sync per cycle in greedy mode.
- **Verified Result:** Restored `2.40×` (`92.41 tok/s` battery) / `2.53×` CLI (`180.99 tok/s` AC) / `3.30×` FastAPI (`240.36 tok/s` AC) at `100%` acceptance on code generation.

### Case Study 5 — 4K `Qwen2.5-7B` Prefill OOM Prevention
- **Bottleneck:** Calling `model(input_ids=ids_4096)` materialized full `[1, 4096, 152064]` FP16 logits = `1.16 GiB`, triggering OOM on `8,188 MiB` VRAM.
- **Fix:** Chunked prefill in `1024`-token chunks with `logits_to_keep=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Verified Result:** `4/4` (`100%`) unseen 4-depth vault NIAH accuracy with `83.04%` KV VRAM saved (`38.58 MB` vs `227.50 MB`, `5.90×`).

---

## 4. Systematic Bottleneck Diagnosis & Optimization Playbook

When optimizing any LLM inference path, follow this diagnostic table from symptom to root cause before changing code:

| Observed Symptom | Diagnostic Check | Root Cause Regime | Primary Remediation in StoikovKV |
|---|---|---|---|
| Low GPU utilization (`<60%`) with many tiny gaps on `nsys` timeline | Count kernels/token & host `.item()` syncs in `torch.profiler` | **Host-Launch / Sync-Bound** | Fuse elementwise ops (`F.rms_norm`, QKVG projection), capture static decode via `CUDAGraphDecodeRunner`, remove per-token `.item()` stalls |
| High HBM bandwidth (`>75%` peak) during $B=1$ decode | Compute $I_{\text{decode}} = 2/b_w$ and compare against $I_{\text{ridge}}$ | **Weight-Bandwidth-Bound** | Quantize weights (NF4 / Marlin INT4), amortize weight reads via `matryoshka_speculative_generate` ($\gamma$ tokens/pass), or increase batch $B$ |
| Latency grows linearly with $T$ and `ncu` shows `<50%` active warps | Inspect CTA grid `(B * H_q,)` vs. SM count and GQA ratio $g$ | **Occupancy / Redundant-Read-Bound** | Add **Split-K FlashDecoding** (`grid = (B * H_kv, num_splits)`) + GQA-group query tiling inside `_fused_lexico_sdpa_kernel` |
| OOM during long prefill despite model + KV fitting in VRAM | Check `torch.cuda.max_memory_allocated()` during prefill | **Transient Activation / Logits Peak** | Chunk prefill (`1024` tokens), pass `logits_to_keep=1`, enable `triton_fused_lexico_sdpa` (`0 MB` temp KV), set `expandable_segments:True` |
| Repeated identical system-prompt TTFT across requests | Profile prefill vs. decode wall time per HTTP request | **Redundant Prefill Compute** | Reuse prefix/session `StoikovKVCache` across turns instead of allocating a fresh cache per request |
| `~2×` throughput drop with identical code & inputs | Run `nvidia-smi --query-gpu=power.draw,clocks.gr,pstate` | **Hardware Power / Thermal Cap** | Verify AC TDP (`65–115 W` vs. `13.9 W` battery); never mix power states in A/B benchmarks |

---

## 5. Revision Summary

- Always synchronize CUDA before timing, warm up JIT/caches, and log GPU power/clock state.
- Separate **memory-capacity wins** (e.g., `224.92 MB → 0.00 MB` in `triton_fused_lexico_sdpa`) from **wall-clock latency wins**; diagnose discrepancies with Roofline + CTA occupancy math rather than guessing.
- Never allow dynamic shapes to trigger cold cuBLAS/Triton dispatch on the decode hot path.
