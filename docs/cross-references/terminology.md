# Canonical Terminology, Notation & Units

Shared glossary and mathematical notation used consistently across all six handbooks.

---

## Mathematical Symbols & Units

| Symbol | Meaning | Typical Units / Shape |
|---|---|---|
| $B$ | Batch size (concurrent sequences) | dimensionless integer |
| $T$ (or $T_{\text{hist}}, T_{\text{local}}$) | Sequence length (historical / local sliding window) | tokens |
| $L$ | Number of Transformer layers | layers (`28` for Qwen2.5-7B, `48` looped for Inkling-2-Mini) |
| $H_q, H_{kv}$ | Number of query heads and key-value heads | heads (`28/4` for Qwen2.5-7B, `24/8` for Inkling-2-Mini) |
| $g = H_q / H_{kv}$ | GQA repetition factor | dimensionless (`7` for Qwen2.5-7B, `3` for Inkling-2-Mini) |
| $d$ (or $d_{\text{head}}$) | Per-head hidden dimension | elements (`128`) |
| $D_{\text{model}}$ | Model hidden dimension ($H_q \cdot d$ or projection dim) | elements (`3584` for Qwen2.5-7B, `2304` for Inkling-2-Mini) |
| $N_{\text{atoms}}$ | Overcomplete Lexico dictionary size per layer | atoms (`256`) |
| $s$ (or `s_budget`) | Stored sparse atom count per KV vector | atoms (`16`, costing `3s + 2 = 50` bytes/vector) |
| $m$ (or `active_atoms`) | Matryoshka truncated atom count read during draft | atoms (`4` draft, `16` target) |
| $n_b$ | Uncompressed recent FP16 sliding window size | tokens (`64`) |
| $\gamma$ (`gamma_spec`) | Speculative draft lookahead length | tokens/cycle (`6` default) |
| $\alpha$ | Per-token speculative acceptance probability | $[0, 1]$ |
| $\beta_t$ | Online regime-change importance decay factor | $(0, 1]$ |
| $\kappa_t$ | Hawkes self-exciting arrival / regime-shift intensity | $\text{token}^{-1}$ |
| $I$ | Arithmetic intensity ($\text{FLOPs} / \text{Bytes}$) | FLOP/Byte |
| $\text{BW}_{\text{peak}}$ | Peak device memory bandwidth | GB/s (`256 GB/s` RTX 4060 GDDR6) |
| $\text{TTFT}$ | Time to First Token (prefill + first decode step) | ms |
| $\text{TPOT}$ / $\text{ITL}$ | Time Per Output Token / Inter-Token Latency | ms/tok |

---

## Core Engineering Terms

- **CTA (Cooperative Thread Array) / Thread Block:** Group of threads executing on a single Streaming Multiprocessor (SM) sharing on-chip Shared Memory and synchronizing via `__syncthreads()`.
- **FlashDecoding:** Parallelizing single-query decode attention over KV blocks using online softmax rescaling so intermediate $QK^\top$ scores never touch HBM.
- **GQA (Grouped-Query Attention):** Sharing $H_{kv}$ key/value heads across $H_q$ query heads ($g = H_q / H_{kv}$), reducing KV-cache VRAM and decode memory traffic by $g\times$.
- **HBM / GDDR6:** High-Bandwidth Memory (datacenter GPUs) or Graphics DDR6 (consumer/laptop GPUs like RTX 4060) — off-chip global GPU memory.
- **Matryoshka Representation:** Nested prefix-ordered representation where reading the first $m < s$ sorted dictionary atoms yields a coarse approximation suitable for fast speculative drafting.
- **NF4 (4-bit NormalFloat):** Information-theoretically optimal 4-bit quantization grid for normally distributed weights (`bitsandbytes`).
- **Pre-RoPE Frame:** Key vectors stored *before* applying Rotary Position Embeddings (or after inverse-RoPE un-rotation), allowing position-invariant dictionary compression and CPU offload.
- **Roofline Ridge Point:** Hardware balance point $I_{\text{ridge}} = \text{Peak FLOP/s} / \text{Peak Byte/s}$; kernels with $I < I_{\text{ridge}}$ are memory-bandwidth bound.
- **SIMT vs. SPMD:** CUDA's Single Instruction Multiple Threads (explicit per-thread indexing) vs. Triton's block-level Single Program Multiple Data (explicit tile operations compiled to SIMT warp instructions).
- **Unified Shared-Storage Slab:** Pre-allocated contiguous `[B, H_kv, cap, D]` buffer used by `StoikovKVCache` for zero-copy views and `O(1)` speculative `crop()`.
