# Chapter 3: Triton FlashDecoding, CUDA Graphs, Speculation, Roofline & Control-Plane Math

> **Source Modules:** [`triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py), [`qwen_engine.py`](../../../src/stoikov_kv/qwen_engine.py), [`inkling_engine.py`](../../../src/stoikov_kv/inkling_engine.py), [`matryoshka_spec.py`](../../../src/stoikov_kv/matryoshka_spec.py), [`vllm_connector.py`](../../../src/stoikov_kv/vllm_connector.py), [`event_bus.py`](../../../src/stoikov_kv/event_bus.py), [`_security.py`](../../../src/stoikov_kv/_security.py)

---

## 1. HBM Bandwidth Roofline & The KV-Crossover Law

During autoregressive decode for batch size $B$ and context length $T$, every generated token must stream all model weights $W$ and all active KV state from HBM:

$$t_{\text{step}}(B, T) \ge \frac{\text{Bytes}(W) + B \cdot T \cdot \text{KV}_{\text{eff}}}{\text{BW}_{\text{HBM}}}, \qquad \text{KV}_{\text{FP16}} = 2 \cdot L \cdot H_{kv} \cdot d \cdot 2\text{ bytes}$$

Setting the KV read traffic equal to weight read traffic defines the **KV-Crossover Context Length**:

$$T_{\text{crossover}}(B) = \frac{\text{Bytes}(W)}{B \cdot \text{KV}_{\text{FP16}}}$$

| Model | $\text{Bytes}(W)$ (FP16) | $\text{KV}_{\text{FP16}}$ / tok | $T_{\text{crossover}}$ @ $B=32$ | `32K` KV (`FP16` / `FP8` / **StoikovKV**) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` ($28\text{L}, 2 H_{kv}$) | `3.0 GB` | `28 KiB` | `3,348 tok` | `0.88` / `0.44` / **`0.18 GiB`** |
| `Qwen2.5-7B` ($28\text{L}, 4 H_{kv}$) | `14.0 GB` | `56 KiB` | `7,630 tok` | `1.75` / `0.88` / **`0.35 GiB`** |
| `Llama-3-70B` ($80\text{L}, 8 H_{kv}$) | `140.0 GB` | `320 KiB` | `13,672 tok` | `10.0` / `5.0` / **`2.0 GiB`** |

**Roofline Corollary:**
1. Below $T_{\text{crossover}}$, weight GEMV speed and kernel-launch latency dominate (why fused QKV/SwiGLU + CUDA Graphs are mandatory).
2. Above $T_{\text{crossover}}$, **KV HBM traffic dominates**—and decompressing a compressed KV cache into a temporary dense HBM buffer destroys the bandwidth gain! Compression only accelerates decode when **reconstruction is fused directly into SRAM registers inside FlashDecoding**.

---

## 2. Fused Triton Kernels & 13-Preset Dynamic SRAM Tiling (`triton_kernels.py`)

### 2.1 Hardware-Adaptive SRAM Budget (`select_kernel_config`, `triton_kernels.py:219–294`)
Across **13 hardware presets** (`turing_rtx2060` through `b200_blackwell`, `rtx5090_blackwell`, `mi300x_rocm`, `intel_xpu`, `apple_m3_mps`, `x86 AVX2/AVX-512`, `ARM64 NEON`), StoikovKV constrains tile size `BLOCK_N` and software pipeline depth `num_stages` strictly within `80%` of SM shared memory:

$$\text{fixed\_sram} + 2 \cdot \text{num\_stages} \cdot \text{BLOCK\_N} \cdot d_{\text{eff}} \le \lfloor 0.80 \cdot \text{max\_shared\_mem} \rfloor$$

Cache eviction hints (`evict_last` for shared dictionaries $D$ & RoPE tables; `evict_first` for streaming token indices/values) are enabled automatically on `sm >= 80` and AMD ROCm `gfx942`.

### 2.2 Fused Half-Split RoPE + Sparse Dictionary Decode (`_lexico_reconstruct_kernel`, `triton_kernels.py:300–337`)
Reconstructs pre-RoPE keys/values in FP32 accumulators and applies half-split RoPE in a single pass with zero intermediate HBM allocation (`26.20×` speedup at `16K`, cosine similarity `1.0000000`):

$$\hat{x}_{n,\text{lo}}[h] = s_n \sum_{k=0}^{m-1} c_{n,k}\, D[a_{n,k}, h], \qquad \hat{x}_{n,\text{hi}}[h] = s_n \sum_{k=0}^{m-1} c_{n,k}\, D[a_{n,k}, h + d/2]$$

$$x'_{\text{lo}} = \hat{x}_{\text{lo}} \odot \cos(p, h) - \hat{x}_{\text{hi}} \odot \sin(p, h), \qquad x'_{\text{hi}} = \hat{x}_{\text{hi}} \odot \cos(p, h) + \hat{x}_{\text{lo}} \odot \sin(p, h)$$

### 2.3 Split-K + GQA-Group-Shared Zero-HBM-Materialization FlashDecoding (`_fused_lexico_sdpa_kernel`, `triton_kernels.py:479–703, 913–1053`)
To saturate all GPU SMs at long contexts ($T = 16\text{K}$) without materializing dense `[B, H, T, D]` KV tensors in HBM (`33.85 MB → 0.36 MB`, `94.0×` less scratch VRAM, `7.58×` speedup `4.616 → 0.609 ms`):

1. **Split-K Partitioning:**
   $$S_{\text{raw}} = \min\!\left(64,\; \max\!\left(1, \left\lfloor \frac{T_{\text{total}}}{4\,\text{BLOCK\_N}} \right\rfloor\right),\; \max\!\left(1, \left\lceil \frac{\max(4\,\text{SMs}, 64)}{\max(1, B H_{kv})} \right\rceil\right)\right)$$
   $$\text{split\_size} = \left\lceil \frac{\lceil T_{\text{total}} / S_{\text{raw}} \rceil}{\text{BLOCK\_N}} \right\rceil \cdot \text{BLOCK\_N}, \qquad S_{\text{eff}} = \left\lceil \frac{T_{\text{total}}}{\text{split\_size}} \right\rceil$$
2. **Stage-1 Online Softmax Recurrence (grid `(B * H_kv, S_eff)`):** Each CTA loads all $G = H_q / H_{kv}$ query heads once into registers (eliminating $G\times$ redundant dictionary gathers!) and loops over history + local tiles:
   $$QK = \frac{Q_{\text{lo}} K_{\text{lo}}^\top + Q_{\text{hi}} K_{\text{hi}}^\top}{\sqrt{d}}, \qquad m_{\text{new}} = \max(m_i, \max(QK)), \qquad \alpha = e^{m_i - m_{\text{new}}}$$
   $$P = e^{QK - m_{\text{new}}}, \qquad \ell_i \leftarrow \ell_i \alpha + \sum P, \qquad \text{acc} \leftarrow \text{acc} \cdot \alpha + P V$$
3. **Stage-2 Exact Log-Sum-Exp Reduction (`_fused_lexico_sdpa_reduce_kernel`, grid `(B * H_q,)`):**
   $$m_{\text{global}} = \max_{0 \le s < S_{\text{eff}}} m_s, \qquad w_s = \mathbb{I}(\ell_s > 0)\,e^{m_s - m_{\text{global}}}$$
   $$\ell_{\text{global}} = \sum_{s=0}^{S_{\text{eff}}-1} \ell_s w_s, \qquad O = \frac{1}{\ell_{\text{global}}} \sum_{s=0}^{S_{\text{eff}}-1} \text{part\_o}_s \cdot w_s$$

---

## 3. Native Zero-Copy Slab Triton GQA Decode & Bucketed CUDA Graphs (`qwen_engine.py`)

In [`StoikovNativeQwenEngine`](../../../src/stoikov_kv/qwen_engine.py), eliminating HuggingFace's Python loop, 4D boolean `attn_mask` SDPA fallback, and 672+ per-token HBM copies closed the gap to native `vLLM 0.27.1`:

1. **Pre-Allocated Unified GPU KV Slab + O(1) Swap-and-Pop Compaction (`qwen_engine.py:495–525`):** Active slots are always packed contiguously in `0..B-1`. On request exit, `swap_slots(i, B-1)` compacts the slab in $O(1)$, turning every decode read into a **zero-copy view**.
2. **Fused Triton KV Slab Write (`_triton_slab_kv_write_kernel`, grid `(B, H_kv)`, `qwen_engine.py:44–71`):** Writes both `k_new` and `v_new` into `k_slab[b, h_kv, write_pos[b], :]` in a single vectorized kernel.
3. **Ragged-Length GQA FlashDecoding (`_triton_ragged_gqa_flash_decode_kernel`, grid `(B, H_kv)`, `qwen_engine.py:74–150`):**
   - Reads `seq_len = kv_lens[b]` directly on GPU (**zero CPU `.item()` sync, zero boolean `attn_mask`**).
   - Shares each `BLOCK_T = 64` K/V tile across all $G = 6$ query heads (`BLOCK_G = max(16, next_pow2(G))`) in FP32 with `allow_tf32=False`, cutting KV HBM reads by **$6\times$** and achieving **`max_err = 0.000244`** vs exact PyTorch SDPA.
4. **Bucketed CUDA Graph Capture (`_BucketCUDAGraph`, `B ∈ {1, 2, 4, 8, 12, 16, 24}`, `qwen_engine.py:345–398`):** Captures the entire 28-layer decode forward (`embed → 28 × [F.rms_norm + fused QKV + RoPE + Triton slab write + Triton GQA FlashDecode + W_o + F.rms_norm + fused GateUp/SiLU + W_down] → final RMSNorm → lm_head → argmax`) into a single `graph.replay()` launch.
   - **Measured AC Power Result (`Qwen2.5-1.5B`, `3×` bursty concurrency):** **`369.4 tok/s`** (`98.6%` of `vllm_fp8`), **`9.4 ms` p50 TTFT** (`4.7×` faster than `vllm_fp8`), **`15.8 / 17.0 / 17.5 ms` ITL**, **`100.0%` Goodput** at both `1×` and `3×`, **`85.0%` KV saved** (`3.33×` smaller than `vllm_fp8`).

---

## 4. Matryoshka Self-Speculative Decoding & Looped Readout (`matryoshka_spec.py`, `inkling_engine.py`)

### 4.1 Exact Rejection Sampling & Distributional Parity (`matryoshka_spec.py:473–558`)
Because Lexico atoms are sorted descending by magnitude, drafting uses only top $m = 4$ atoms (`14 B/vec`) while single-pass batched verification uses all $s = 16$ atoms (`50 B/vec`):

1. **Avellaneda–Stoikov Confidence-Margin Early Stop (`matryoshka_spec.py:410–418`):** With top-2 draft probabilities $p_{(1)} \ge p_{(2)}$, $\text{margin} = p_{(1)} - p_{(2)}$, and $\sigma_{\text{draft}}^2 = 1 - \text{margin}^2$, draft lookahead halts early when:
   $$\text{margin} < 0.15\,\tanh\!\left(\frac{1}{2}\gamma_r \sigma_{\text{draft}}^2 + \frac{1}{\gamma_r}\ln\!\left(1 + \frac{\gamma_r}{\kappa_d}\right)\right)$$
2. **Exact Acceptance & Residual Resampling (Leviathan et al., 2023):**
   $$A_j = \min\!\left(1,\; \frac{p_j(x_j)}{\max(q_j(x_j), 10^{-12})}\right), \qquad p_{\text{res}}(v) = \frac{\max(0, p_j(v) - q_j(v))}{\sum_{v'} \max(0, p_j(v') - q_j(v'))}$$
   On first rejection at $j$, rolls back KV cache losslessly via `cache.crop(base + j + 1)` and emits from $p_{\text{res}}$. Verified at **TVD = `0.0096` ($p = 0.4823$ over 10k Monte Carlo draws)**—statistically indistinguishable from target distribution.
3. **Sub-Vector Bandwidth Savings (`matryoshka_spec.py:586–675`):**
   $$B_{\text{eff}} = \frac{\gamma_{\text{spec}}(B_{\text{fixed}} + 2 n_{\text{lex}} L_{\text{hist}}(3m + 2)) + 2 n_{\text{lex}} L_{\text{hist}} \cdot 3(s - m)}{\gamma_{\text{spec}}}$$

### 4.2 48-Pass Looped `Inkling-2-Mini` & FP64 Closed-Form Ridge Readout (`inkling_engine.py:428, 630–754`)
- 24 physical layers execute as **48 logical passes**: $[0..5] \| [6..17]^3 \| [18..23]$; Matryoshka draft shortcut executes only the 6 pre-loop layers `(0..5)` (`8×` lighter), delivering **`2.40×–3.30×` wall-clock speedup** (`240.36 tok/s` AC, `100%` target acceptance, `77.6%` 2K KV saved).
- Row-wise INT8 embedding quantization ($s_v = \max(\|E_v\|_\infty / 127, 10^{-6})$) + closed-form FP64 ridge readout ($\lambda = 2 \times 10^{-3}$, target $+14.0$ / $-1.0$):
  $$W_{\text{target}} = (H_{48}^\top H_{48} + \lambda I)^{-1} H_{48}^\top Y, \qquad W_{\text{draft}} = (H_{24}^\top H_{24} + \lambda I)^{-1} H_{24}^\top Y$$

---

## 5. vLLM V1 Async Connector, Zero-JVM Event Bus & Security Invariants

### 5.1 Native `vLLM V1` Async Stream Offload (`vllm_connector.py:159–229`)
`StoikovKVConnector(KVConnectorBase_V1)` runs norm-product top-$k$ retention ($k_{\text{keep}} = \max(1, \lfloor N_{\text{tok}} \cdot 0.30 \rfloor)$) + per-token symmetric INT8 quantization on a dedicated `torch.cuda.Stream()` (`offload_stream.wait_stream(main_stream)`, `kv_layer.record_stream(offload_stream)`):

$$\text{comp\_bytes} = 2 \cdot k_{\text{keep}} \cdot (D + 2) \implies \frac{\text{comp\_bytes}}{\text{fp16\_bytes}} = \frac{D + 2}{2D}\cdot 0.30 \approx 0.152\;\; (\mathbf{84.8\%\text{ saved}})$$

Measured on `vLLM 0.27.1` (`3×` AC): **`370.3 tok/s`** (`98.9%` of raw `vllm_fp8`), **`84.5%` compressed tier savings**.

### 5.2 Zero-JVM Kafka-Style Event Bus & FinOps Equations (`event_bus.py`)
- **Deterministic Partitioning:** $\text{part}(k) = \text{uint64}_{\text{LE}}(\text{BLAKE2b}_8(k)) \bmod P$ (`P = 4`).
- **Hot-Path Conservation Law:** $\text{attempted} = \text{emitted} + \text{dropped}$; bounded `queue.Queue` (`16,384`) never blocks decode (`0.00 ms` stall).
- **SLO Goodput & Unit Economics (Strictly Bucketed by `(engine, model_id, power_state)`):**
  $$\text{Goodput\%} = \frac{100}{N}\sum_{i=1}^N \mathbb{I}\!\left(\text{TTFT}_i \le \text{SLO}_{\text{TTFT}} \;\land\; P_{95}(\text{ITL}_i) \le \text{SLO}_{\text{ITL}}\right)$$
  $$\text{Cost}_{1\text{M}}(g) = \frac{H_g}{3600} \cdot \frac{10^6}{R_{\text{tok/s}}}$$
- **Poisson + Periodic-Burst Trace Generator:** $\lambda_{\text{eff}}(i) = \lambda_0 \cdot \text{burst\_factor}$ when $i \bmod \text{burst\_every} = 0$, else $\lambda_0$; $\Delta t_i \sim \text{Exp}(\lambda_{\text{eff}}(i))$.
- **Zero-Trust Security Boundary (`_security.py`, `server/main.py`):** Constant-time `hmac.compare_digest` (CWE-208), `O_RDONLY | O_NOFOLLOW | O_CLOEXEC` + `weights_only=True` zero-TOCTOU loads (`<= 4 GiB`), atomic `0o600` writes, `0o700` private Triton cache, DNS-rebinding `Host` filter, and streaming chunked byte-ceiling enforcement (`413`).
