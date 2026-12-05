# 03 — Why StoikovKV Is Fast: First-Principles Hardware Proof

> **Navigation:** [Master Index](./README.md) | **Prev:** [02 — Quantitative Microstructure Algorithms](./02-quantitative-microstructure-algorithms.md) | **Next:** [04 — Core KV Engine & GPU Kernels Code](./04-core-kv-engine-and-kernels-code.md)
> **Companion Handbooks:** [03 — GPU Architecture & CUDA](../handbooks/03-gpu-architecture-and-cuda/README.md) · [04 — Triton](../handbooks/04-triton/README.md) · [05 — Roofline & Performance Models](../handbooks/05-performance-engineering/roofline-and-performance-models.md)

Speed in LLM inference is governed by **hardware physics**, not marketing slogans. Every optimization in StoikovKV targets one of four physical bottlenecks on modern GPUs:
1. **GDDR6 / HBM Memory Bandwidth (Bytes Moved)** — autoregressive decode is overwhelmingly memory-bandwidth-bound.
2. **SM / CTA Occupancy & Tensor Core Utilization** — launching too few thread blocks starves SMs.
3. **Kernel Launch & Host Synchronization Overhead** — dozens of tiny eager PyTorch ops per layer create host-bound dispatch bubbles.
4. **Transient VRAM Allocation & Cache Fragmentation** — `torch.cat` copies and materialized temporary buffers exhaust VRAM and stall the CUDA caching allocator.

---

## 1. Hardware Physics Baseline: NVIDIA GeForce RTX 4060 Laptop (`sm_89`)

All verified numbers in this chapter were measured live on:
- **GPU:** NVIDIA GeForce RTX 4060 Laptop (`Ada Lovelace`, `sm_89`)
- **VRAM & Bandwidth:** `8,188 MiB` GDDR6, peak memory bandwidth $B_{\text{peak}} = \mathbf{256\text{ GB/s}}$
- **Compute:** `24` SMs, `3,072` CUDA cores, FP16 Tensor Core peak $P_{\text{peak}} \approx \mathbf{15.1\text{ TFLOPS}}$ (non-sparse)
- **Roofline Ridge Point:**
  $$
  I^* = \frac{P_{\text{peak}}}{B_{\text{peak}}} = \frac{15.1 \times 10^{12}\text{ FLOP/s}}{256 \times 10^9\text{ B/s}} \approx \mathbf{59\text{ FLOPs/byte}}
  $$

### Why Decode Is Bandwidth-Bound
During batch-1 autoregressive decode ($B = 1, T_{\text{new}} = 1$), each linear projection $y = x W^T$ performs $2 M K$ FLOPs while reading $2 M K$ bytes (FP16 weights):
$$
I_{\text{decode}} = \frac{2 M K\text{ FLOPs}}{2 M K\text{ bytes}} = \mathbf{1\text{ FLOP/byte}} \ll I^* = 59\text{ FLOPs/byte}
$$
Therefore, **decode latency is strictly bounded by total bytes read from VRAM plus kernel launch overhead**:
$$
t_{\text{token}} \ge \frac{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{KV}}}{B_{\text{eff}}} + N_{\text{launches}} \cdot t_{\text{launch}}
$$
Every major speedup in StoikovKV directly attacks one or more terms of this equation.

---

## 2. Optimization #1: `83.04%` (`5.90×`) KV VRAM Reduction with `100%` Recall (`Qwen2.5-7B-Instruct`)

### The Physics
For `Qwen2.5-7B-Instruct` ($L = 28$ layers, $H_{kv} = 4$ KV heads, $D = 128$, FP16 = 2 bytes):
$$
\text{Bytes/token}_{\text{FP16}} = 2 \times 28 \times 4 \times 128 \times 2 = \mathbf{57,344\text{ B/token}} \approx 56\text{ KiB/token}
$$
At $T = 4,160$ tokens, Full FP16 KV cache consumes **`227.50 MB`**. Uniform eviction (Standalone H2O) or uniform sparse coding (Standalone Lexico) cuts bytes, **but destroys needle recall (`0/4 = 0%`)** because ~5% of attention heads are exact retrieval heads.

### StoikovKV's Solution: 3-Tier Heterogeneous Head Routing
Offline calibration (`src/stoikov_kv/calibration.py`) partitions the `112` KV heads of `Qwen2.5-7B` into:
- `6` `ROLE_RETRIEVAL_FP16` heads (`5.4%`): lossless FP16 (`256 B/vec`) $\implies$ **`4/4` (`100%`) unseen passkey NIAH recall**.
- `100` `ROLE_PEAKED_H2O` heads (`89.3%`): sink + recent + Avellaneda–Stoikov/Almgren–Chriss dynamic heavy-hitters.
- `6` `ROLE_DIFFUSE_LEXICO` heads (`5.4%`): sparse dictionary codes (`3s + 2 = 50 B/vec` at $s = 16$, a `5.12×` reduction).

### Verified Measurement (`RTX 4060`, `Qwen2.5-7B-Instruct` 4-bit NF4, 100% GPU)
- **4K Physical KV Memory:** `227.50 MB` (Full FP16) $\rightarrow$ **`38.58 MB`** (**`83.04%` saved, `5.90×` reduction**).
- **4-Depth Unseen Vault NIAH (`73918`):** Full FP16 `4/4`, Standalone H2O **`0/4`**, Standalone Lexico **`0/4`**, **StoikovKV Hybrid `4/4` (`100%`)**.
- **Multi-Batch Throughput Ceiling (`Qwen2.5-1.5B`, `128 MB` KV Pool):** Full FP16 OOMs above $B = 4$ (`70.8 tok/s`); StoikovKV scales to $B = 12$ at **`149.1 tok/s`** (**`2.11×`** system throughput over FP16's physical ceiling).

---

## 3. Optimization #2: `3.30×` Looped GQA Speedup (`240.36 tok/s`) & the `dyn_gamma <= gamma_spec` Discovery

### The Physics of Speculative Decoding Arithmetic Intensity
Standard decode executes all 48 logical passes of `Inkling-2-Mini` per token ($I = 1$ FLOP/byte). With `MatryoshkaSpeculativeDecoder` (`gamma_spec = 6`, 6-layer pre-loop draft prefix):
- **Draft Phase:** Executes `6` tiny 6-layer passes ($6 \times 6 = 36$ layer-passes total) instead of $6 \times 48 = 288$ layer-passes — an **`8×` reduction** in draft compute/bandwidth.
- **Verify Phase:** Executes **one** parallel 48-pass forward over $\gamma + 1 = 7$ tokens, raising GEMM arithmetic intensity from $1 \to 7$ FLOPs/byte (amortizing the entire 48-pass weight read across 7 tokens!).
- **Effective Speedup Bound:** With $\alpha = 1.00$ acceptance, 7 tokens are produced for the cost of $48 + 36 = 84$ layer-passes instead of $7 \times 48 = 336$ layer-passes (theoretical upper bound $336/84 = 4.0\times$; measured **`3.30×`**, **`240.36 tok/s`** AC FastAPI, `180.99 tok/s` CLI AC, `92.41 tok/s` 13.9 W battery).

### The Critical Discovery: Why `dyn_gamma <= gamma_spec` Matters (ADR-01)
When adaptive speculation was initially allowed to expand `dyn_gamma` above `gamma_spec` during high-acceptance streaks, **every new sequence length (`T = 8, 9, 10...`) triggered cold cuBLAS/SDPA kernel selection and allocator fragmentation**, collapsing real speedup from **`3.2×` down to `1.29×`**. Strictly clamping `dyn_gamma <= gamma_spec` keeps verification tensor shapes 100% invariant, restoring **`3.30×`**.

---

## 4. Optimization #3: Four Fused Triton GPU Kernels (`254.04×`, `26.20×`, `16.09×`, `7.58×`)

Eager PyTorch materializes intermediate tensors to GDDR6/HBM between every operator. StoikovKV's Triton kernels (`src/stoikov_kv/triton_kernels.py`) fuse entire multi-step pipelines into SRAM/registers with **zero intermediate HBM round-trips**.

### 4.1 `_fused_write_probe_kernel` — **`254.04×` Speedup** (`15.327 ms → 0.060 ms`)
- **Problem:** Computing write-time subspace scores $\sigma((K_t U_Q)_0) \cdot \|K_t U_Q\|_2 \cdot \|V_t\|_2$ eagerly on every decode token launched 64× separate small matmuls, norms, and sigmoids.
- **Fix:** Batch-defer 64 decode tokens and compute the entire projection, norm, sigmoid, and value-norm product in **one** fused Triton kernel (`15.327 ms → 0.060 ms` = **`254.04×`**; `288.85×` on AC TDP).

### 4.2 `_lexico_reconstruct_kernel` — **`26.20×` Speedup** & **`33.5×` Less Temp VRAM**
- **Problem:** Eager sparse dictionary decode (`F.embedding(indices, D)` + `float32` broadcast multiply-sum + separate half-split RoPE) allocates a massive `[N, s, D]` FP32 intermediate tensor (`268.12 MB` at $N = 16,384, s = 16, D = 128$).
- **Fix:** Accumulate `sum_j (val_j * D[idx_j]) * scale` directly inside registers and apply half-split RoPE in-register before writing the single FP16 output vector (`8.00 MB` vs `268.12 MB` = **`33.5×` less temp VRAM**; `2.500 ms → 0.095 ms` = **`26.20×` faster** at `16K`, `1.0000000` cosine parity).

### 4.3 `_fused_kv_materialize_kernel` — **`16.09×` Speedup** (`3.230 ms → 0.201 ms`)
- **Problem:** Looping over `H_kv` heads and calling K/V reconstruction separately incurred `2 × H_kv` kernel launches per layer.
- **Fix:** A single 3D-grid Triton launch reconstructs both `K` (with fused RoPE) and `V` across all heads simultaneously (`3.230 ms → 0.201 ms` = **`16.09×`**, `max_err = 0.0`).

### 4.4 `_fused_lexico_sdpa_kernel` v2 (Split-K + GQA-Group + FP16 Tensor Core MMA) — **`7.58×` Speedup** & **`94.0×` Less Temp VRAM**
Why was v1 of fused Lexico SDPA (`4.616 ms` at $T = 16\text{K}$) slower than `materialize + SDPA`? Two hardware-physics flaws:
1. **7× Redundant Reconstruction:** In GQA (`H_q = 28, H_kv = 4`, `q_per_kv = 7`), v1 launched 1 CTA per query head, forcing 7 different CTAs to independently reconstruct the *exact same* KV head!
2. **SM Under-Occupancy:** Launching only 28 CTAs on a 24-SM GPU with long sequential $T = 16\text{K}$ loops left SMs stalled on latency and wasted Tensor Cores via scalar dot products.

**v2 Architecture (`triton_fused_lexico_sdpa`):**
- **GQA-Group Sharing:** Each CTA processes all `q_per_kv` query heads sharing one `kv_head` simultaneously, reconstructing `K` and `V` from sparse atoms **once** per KV group (`7×` fewer dictionary gathers).
- **Split-K FlashDecoding:** Splits $T$ across `NUM_SPLITS` CTAs along the sequence dimension (`grid = (B * H_kv, NUM_SPLITS)`), saturating all 24 SMs, then merges partial `(O_s, m_s, l_s)` via exact log-sum-exp reduction in `_fused_lexico_sdpa_reduce_kernel`.
- **FP16 Tensor Core MMA:** Uses `tl.dot(q_group, k_tile.T)` on Ada Tensor Cores instead of scalar FMA.

**Verified Measurement (`RTX 4060`, `H_q = 28, H_kv = 4, D = 128, m = 16`):**
| Context $T$ | v1 Latency | **v2 Latency** | **Speedup vs. v1** | Temp VRAM (v2 vs. Materialize) | Max Abs Error |
|---:|---:|---:|---:|---:|---:|
| **`4,096`** | `1.339 ms` | **`0.207 ms`** | **`6.47×`** | `0.33 MB` vs. `8.69 MB` (**`26.3×` less**) | `0.000061` |
| **`16,384`** | `4.616 ms` | **`0.609 ms`** | **`7.58×`** | `0.36 MB` vs. `33.85 MB` (**`94.0×` less**) | `0.000061` |

---

## 5. Optimization #4: `Inkling2LoopForCausalLM` Decode Fusion (`6.86×` RMSNorm & `1.21×` Packed `W_QKVG`)

Because `Inkling-2-Mini` runs **48 logical transformer passes per token**, even tiny per-layer launch overheads multiply by `48×`!

### 5.1 Fused `F.rms_norm` — **`6.86×` Speedup** (`2.024 ms → 0.295 ms`)
- **Before:** Eager `_InklingRMSNorm` executed 5 separate PyTorch ops (`x.float()`, `.pow(2)`, `.mean()`, `torch.rsqrt()`, `* weight`), generating `~250` kernel launches per decode token across 48 passes.
- **After:** Single C++/CUDA fused `F.rms_norm` call $\implies$ **`2.024 ms → 0.295 ms` (`6.86×` faster, `−1.73 ms/token`)**.

### 5.2 Zero-Copy Block-Packed `W_QKVG` — **`1.21×` Speedup** (`7.750 ms → 6.388 ms`)
- **Before:** 4 separate attention GEMVs (`q_proj`, `k_proj`, `v_proj`, `g_proj`) per pass = `192` cuBLAS GEMV launches per token, reading the input hidden state `x` (`D = 2304`) 4 separate times.
- **After:** `pack_qkvg_weights()` packs `[W_Q; W_K; W_V; W_G]` into a single contiguous `[8192, 2304]` matrix and rebinds `q_proj.weight`, `k_proj.weight`, `v_proj.weight`, `g_proj.weight` as **zero-copy strided views** of the packed buffer (**0 extra VRAM**!). During inference, a single `F.linear(x, W_QKVG)` replaces 4 GEMVs (`192 → 48` launches, **`7.750 ms → 6.388 ms` = `1.21×`**, `−1.36 ms/token`), while automatically falling back if forward hooks are registered during calibration.

---

## 6. Optimization #5: Zero-Copy Systems Hygiene (`O(1)` Slabs, Lazy Telemetry, `speculative_encode`)

| Systems Optimization | Mechanism | Verified Impact |
|---|---|---|
| **Unified Shared-Storage Slabs (`_bind_unified_slab`)** | Pre-allocate contiguous `[B, H_kv, cap, D]` slabs; write decode tokens in-place via slice pointer | Eliminates per-token `torch.cat` allocations (`+55%–+77%` end-to-end 28L GQA decode throughput) |
| **`O(1)` Speculative Rollback (`crop(max_length)`)** | Decrement slab length counter without copying or reallocating tensors | Zero-copy draft rollback during Matryoshka rejection sampling |
| **Lazy-on-Read Telemetry (`_telemetry_dirty`)** | Mark byte accounting dirty on write; compute only when `get_telemetry()` is called | `0.00 ms` monitoring overhead on decode hot path |
| **Bounded Controller History (`deque(maxlen=256)`)** | Ring buffer in `OnlineRegimeChangeController` | `O(1)` append, zero unbounded RAM growth in 24/7 sessions |
| **Two-Stage `ElasticLexicoCodec.speculative_encode`** | Fast 1-step Ridge encode first; invoke Cholesky least-squares refit *only* if residual $> \tau = 0.45$ | **`49.6%–50.0%` early exit**, **`1.56×` faster** than full LS (`11.18` vs `17.39 ms`), `+0.012` to `+0.050` cosine gain |

---

## 7. Complete Summary of Verified Speedups (`RTX 4060`, `sm_89`)

| Layer / Component | Baseline | StoikovKV Optimized | Verified Gain |
|---|---:|---:|---:|
| **Native Continuous Engine (`stoikov_native_v4_triton_cg`, AC `3×`)** | `vllm_fp16` (`371.6 tok/s`, `50.3 ms` p50 TTFT, `0%` KV saved) | **`369.4 tok/s`, `9.4 ms` p50 TTFT, `15.8/17.0/17.5 ms` ITL, `100%` Goodput, `85.0%` KV saved** | **`5.35×` p50 TTFT / `99.4%` throughput parity / `85%` KV saved** |
| **Native `vLLM 0.27.1` Async Stream Connector (`vllm_stoikov_plugin`, AC `3×`)** | `vllm_fp8` (`374.6 tok/s`, `50%` KV saved) | **`370.3 tok/s`, `95.8%` Goodput, `84.5%` compressed tier saved** | **`98.9%` `vllm_fp8` throughput / `+34.5 pp` KV saved** |
| **End-to-End `Inkling-2-Mini` 48L Code Gen (AC)** | `72.89 tok/s` (FP16) | **`240.36 tok/s`** | **`3.30×`** |
| **End-to-End `Qwen2.5-7B` 4K KV VRAM + NIAH** | `227.50 MB` (`0/4` H2O/Lexico) | **`38.58 MB` (`4/4` NIAH)** | **`83.04%` (`5.90×`)** |
| **`_fused_write_probe_kernel` (64-tok deferred)** | `15.327 ms` | **`0.060 ms`** | **`254.04×`** |
| **`_lexico_reconstruct_kernel` (`16K`)** | `2.500 ms` (`268 MB` temp) | **`0.095 ms` (`8 MB` temp)** | **`26.20×` / `33.5×` VRAM** |
| **`_fused_kv_materialize_kernel` (`4K, H=8`)** | `3.230 ms` | **`0.201 ms`** | **`16.09×`** |
| **`_fused_lexico_sdpa_kernel` v2 (`16K`, Split-K+GQA)** | `4.616 ms` (`33.85 MB` mat) | **`0.609 ms` (`0.36 MB` temp)** | **`7.58×` / `94.0×` VRAM** |
| **`_triton_ragged_gqa_flash_decode` (`qwen_engine.py`, Bucketed CG)** | PyTorch eager loop (`74.4 ms` ITL, `0%` Goodput) | **`15.8 ms` p50 ITL, `100%` Goodput (`max_err = 0.000244`)** | **`4.71×` ITL / `0% → 100%` Goodput** |
| **48× `F.rms_norm` (`Inkling2LoopForCausalLM`)** | `2.024 ms` | **`0.295 ms`** | **`6.86×`** |
| **48× Packed `W_QKVG` (`Inkling2LoopForCausalLM`)** | `7.750 ms` | **`6.388 ms`** | **`1.21×` (0 extra VRAM)** |
| **`ElasticLexicoCodec.speculative_encode`** | `17.39 ms` (Full LS) | **`11.18 ms` (50% exit)** | **`1.56×`** |

> **Full Roofline & Tiling Proofs:** See [Handbook 07 — Triton FlashDecoding, Speculation & Roofline Proofs](../handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md).
