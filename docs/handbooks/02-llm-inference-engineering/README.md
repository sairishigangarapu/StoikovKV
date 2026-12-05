# 02 — LLM Inference Engineering Handbook

> **Series Navigation:**
> [02 — LLM Inference Engineering](./README.md) (You are here) |
> [03 — GPU Architecture & CUDA](../03-gpu-architecture-and-cuda/README.md) |
> [04 — Triton Kernel Engineering](../04-triton/README.md) |
> [05 — Performance Engineering](../05-performance-engineering/README.md) |
> [06 — StoikovKV Project Engineering](../06-project-specific-engineering/README.md)

---

## Overview

Large Language Model (LLM) inference is a **two-regime systems problem**. During **prefill**, an entire prompt of $T$ tokens is processed in parallel, saturating GPU Tensor Cores with compute-bound matrix-matrix multiplications (GEMMs). During **autoregressive decode**, tokens are emitted one at a time, turning every linear projection and attention layer into a memory-bandwidth-bound matrix-vector product (GEMV) where reading model weights and the growing Key–Value (KV) cache from HBM dominates wall-clock latency.

This handbook builds LLM inference engineering from **first principles**—starting from the linear algebra and rotary geometry of a single Transformer decoder layer and progressing all the way to paged/slab KV memory managers, continuous-time stochastic eviction control, chunked prefill serving, weight/KV quantization, lossless speculative decoding, and multi-GPU parallelism. Every chapter follows an 8-part pedagogical spine (**Intuition → Mental Model → Mathematical Formulation → Computational Mechanics → Minimal Working Code → Performance Consequences → Connection to StoikovKV → Concise Revision Summary**) and anchors its derivations directly to measured numbers and production modules inside **StoikovKV** (`src/stoikov_kv/`).

---

## Chapter Map

| # | Chapter | Core Topics Covered | Primary StoikovKV Anchors |
|---|---|---|---|
| **1** | [**Transformer Computation**](./transformer-computation.md) | Q/K/V projections, Pre-RoPE vs. Post-RoPE key geometry, Scaled Dot-Product Attention (SDPA), FlashAttention-1/2/3 online softmax tiling & HBM I/O complexity, GQA memory reduction, exact layer-by-layer Prefill (GEMM) vs. Decode (GEMV) FLOP & byte accounting | `src/stoikov_kv/calibration.py`, `src/stoikov_kv/cache.py`, `src/stoikov_kv/atlas_memory.py` |
| **2** | [**KV Cache & Memory Management**](./kv-cache-and-memory-management.md) | Exact KV-cache memory formula ($2 \cdot L \cdot H_{kv} \cdot d \cdot T \cdot b$), heterogeneous head specialization (`ROLE_RETRIEVAL_FP16`, `ROLE_PEAKED_H2O`, `ROLE_DIFFUSE_LEXICO`), unified shared-storage KV slabs (`_bind_unified_slab`, $O(1)$ `crop()`), PagedAttention vs. unified slabs, StreamingLLM sinks, H2O, Avellaneda–Stoikov control, `ElasticLexicoCodec` ($3s+2$ B/vec) & Matryoshka truncation, `HiKVPStore` CPU/NVMe pre-RoPE offload | `src/stoikov_kv/cache.py`, `src/stoikov_kv/controller.py`, `src/stoikov_kv/elastic_lexico.py`, `src/stoikov_kv/hikvp.py` |
| **3** | [**Batching, Scheduling & Serving**](./batching-scheduling-and-serving.md) | Static vs. continuous batching, chunked prefill (`1024`-tok chunks + `logits_to_keep=1`), prefill/decode disaggregation, prefix caching & `MeMo` bidirectional `KG2KV`/`Doc2KV`, production serving (`stoikov-inference/` bounded `InferenceWorker`, async SSE `/infer/stream`, OOM escalation ladder + `RecoveryController` hysteresis FSM, `gpu_residency.lock` peer hot-swap) | `src/stoikov_kv/atlas_memory.py`, `src/stoikov_kv/server.py`, `server/main.py`, `stoikov-inference/stoikov_inference_service/` |
| **4** | [**Quantization, Speculation & Parallelism**](./quantization-speculation-and-parallelism.md) | Weight quantization (FP16/BF16, INT8, NF4 double quantization, AWQ/GPTQ/Marlin GEMV bandwidth math), KV-cache quantization (`QuantizedInt8Values` & 2-bit KIVI), complete Leviathan–Chen lossless speculative rejection sampling proof ($\alpha$, $\mathbb{E}[\tau]$, worked 3-token verification) + Matryoshka self-speculation speedup law, zero-stall greedy sync & `dyn_gamma <= gamma_spec` shape stability, Parallelism (TP, PP, SP/CP, EP) | `src/stoikov_kv/elastic_lexico.py`, `src/stoikov_kv/matryoshka_spec.py`, `src/stoikov_kv/cache.py` |

---

## System Architecture View

```mermaid
flowchart LR
    Req["Client Request (Prompt + Params)"] --> API["Serving Layer (server/main.py, stoikov_kv/server.py)"]
    API --> Sched["Scheduler: Chunked Prefill & Admission Control"]
    Sched --> Pre["Prefill Engine (Compute-Bound GEMM)"]
    Sched --> Dec["Decode Engine (Bandwidth-Bound GEMV)"]
    Pre --> KV["StoikovKVCache (Unified Slab + Hybrid Tiers)"]
    Dec --> KV
    KV --> H2O["Peaked H2O + Avellaneda-Stoikov Controller"]
    KV --> Lex["Diffuse Lexico (3s+2 B/vec + Matryoshka)"]
    KV --> HiKVP["HiKVPStore (Pre-RoPE CPU/NVMe + Atlas KG2KV)"]
    Lex --> Spec["Matryoshka Speculative Decoder (Lossless Verify)"]
    Spec --> API
```

---

## Prerequisites

To get the most out of this handbook, you should be comfortable with:
1. **Linear Algebra & Probability:** Matrix multiplication shapes, SVD/low-rank projections, softmax normalization, and discrete rejection sampling.
2. **PyTorch Internals:** Tensor strides, views vs. copies, `torch.nn.functional.scaled_dot_product_attention`, and CUDA asynchronous execution semantics.
3. **Basic Hardware Awareness:** The distinction between GPU compute throughput (TFLOP/s), HBM bandwidth (GB/s), on-chip SRAM, and PCIe host-device interconnects (covered in depth in [03 — GPU Architecture & CUDA](../03-gpu-architecture-and-cuda/README.md)).

---

## Quick Reference: Fundamental Inference Equations

| Quantity | Formula | Typical `Qwen2.5-7B-Instruct` Value (`FP16` KV, `NF4` Weights) |
|---|---|---|
| **KV Cache Footprint** | $M_{\text{KV}} = 2 \cdot L \cdot H_{kv} \cdot d \cdot T \cdot b_{\text{elem}}$ | $2 \cdot 28 \cdot 4 \cdot 128 \cdot 4096 \cdot 2 = 234.88\text{ MB}$ (`224 MiB` at $T=4096$) |
| **GQA Compression Factor** | $g = H_q / H_{kv}$ | $28 / 4 = 7\times$ KV reduction vs. MHA |
| **Decode Arithmetic Intensity** | $\text{AI}_{\text{GEMV}} \approx \frac{2 B}{b_w}$ FLOPs/byte | $1.0$ FLOP/byte at $B=1, \text{FP16}$; $4.0$ FLOP/byte at $B=1, \text{NF4}$ |
| **Sparse Lexico Record Size** | $B_{\text{lex}}(s) = 3s + 2$ bytes/vector | $50\text{ B/vec}$ at $s=16$ ($5.12\times$ vs. $256\text{ B}$ FP16) |
| **Avellaneda–Stoikov Skew & Spread** | $\text{skew}_t = q_t \gamma \sigma_t^2,\quad \delta_t^* = \frac{1}{2}\gamma\sigma_t^2 + \frac{1}{\gamma}\ln(1 + \gamma/\kappa)$ | Drives closed-loop `keep_ratio_t` in `OnlineRegimeChangeController` |
| **Expected Speculative Tokens/Cycle** | $\mathbb{E}[\tau] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$ | $4.71\text{ tok/cyc}$ at $\gamma=4, \alpha \approx 0.96$–$1.00$ |

---

## Cross-Handbook Links

- **Hardware & Memory Hierarchy:** Dive into Streaming Multiprocessors, warps, Tensor Cores, HBM coalescing, and PCIe DMA in [03 — GPU Architecture & CUDA](../03-gpu-architecture-and-cuda/README.md).
- **Custom Fused Kernels:** See how StoikovKV fuses sparse dictionary reconstruction, half-split RoPE, and 64-token write-time probing into single-launch Triton kernels (`16.09×` and `254.04×` faster) in [04 — Triton Kernel Engineering](../04-triton/README.md).
- **Profiling & Roofline Discipline:** Learn how to diagnose HBM bottlenecks, CPU-GPU synchronization stalls, and cold cuBLAS shapes in [05 — Performance Engineering](../05-performance-engineering/README.md).
- **StoikovKV Deep Dive:** Explore the full end-to-end architecture, calibration pipeline, security hardening, and benchmark methodology in [06 — StoikovKV Project Engineering](../06-project-specific-engineering/README.md).
