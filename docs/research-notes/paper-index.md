# Research Paper Index

Foundational papers and algorithms directly informing the theory handbooks and the **StoikovKV** implementation. Every entry separates the original paper's contribution from how StoikovKV adapts it.

---

## 1. Transformer & Attention Mechanics

| Paper / Work | Core Contribution | Connection to StoikovKV |
|---|---|---|
| **Attention Is All You Need** (Vaswani et al., 2017) | Scaled Dot-Product Attention & Multi-Head Transformer architecture | Foundational computation model ([01-AI Eng](../handbooks/01-ai-engineering/fundamentals-and-architectures.md), [02-LLM Inference](../handbooks/02-llm-inference-engineering/transformer-computation.md)) |
| **RoFormer: Enhanced Transformer with Rotary Position Embedding** (Su et al., 2021) | Relative position encoding via 2D rotational pairs (RoPE) | Pre-RoPE un-rotation in `StoikovKVCache` & fused half-split RoPE in `_lexico_reconstruct_kernel` and `_fused_lexico_sdpa_kernel` |
| **GQA: Training Generalized Multi-Query Transformer Models** (Ainslie et al., 2023) | Grouped-Query Attention reducing KV heads by $g\times$ | `Qwen2.5-7B` (`28Q/4KV`), `Inkling-2-Mini` (`24Q/8KV`), native `gqa_group` in `_fused_lexico_sdpa_kernel` |
| **FlashAttention / FlashAttention-2 / FlashDecoding** (Dao et al., 2022–2023) | IO-aware SRAM tiling + online softmax avoiding $O(T^2)$ HBM materialization | Online-softmax register accumulation in `_fused_lexico_sdpa_kernel` (`triton_kernels.py`) |

---

## 2. KV-Cache Compression, Eviction & Memory Management

| Paper / Work | Core Contribution | Connection to StoikovKV |
|---|---|---|
| **Efficient Streaming Language Models with Attention Sinks (StreamingLLM)** (Xiao et al., 2023) | Preserving initial sink tokens stabilizes sliding-window attention | `sink_tokens=4`, `sink_bonus=100.0` in `StoikovKVCache` & `_fused_write_probe_kernel` |
| **H2O: Heavy-Hitter Oracle for Efficient Generative Inference** (Zhang et al., 2023) | Retaining high-cumulative-attention heavy hitters alongside recent tokens | `ROLE_PEAKED_H2O` tier in `StoikovKVCache` (enhanced with write-time directional subspace scoring & Avellaneda–Stoikov decay) |
| **PagedAttention / vLLM** (Kwon et al., 2023) | Virtual-memory paging of KV cache blocks to eliminate fragmentation | Contrasted with StoikovKV's unified pre-allocated slabs (`_bind_unified_slab`) for single-tenant `O(1)` `crop()` |
| **Lexico / Sparse Dictionary KV Compression** (Sparse Coding / ElasticNet) | Representing diffuse KV vectors as sparse linear combinations of learned dictionary atoms | `ElasticLexicoCodec` (`3s+2` B/vec INT8, 1-step Ridge `encode`, 2-stage `speculative_encode`) |
| **Matryoshka Representation Learning** (Kusupati et al., 2022) | Coarse-to-fine nested prefix representations | `set_matryoshka_mode(active_atoms=m)` reading top $m=4$ atoms for fast draft and $s=16$ for exact target verification |

---

## 3. Speculative Decoding & Quantization

| Paper / Work | Core Contribution | Connection to StoikovKV |
|---|---|---|
| **Fast Inference from Transformers via Speculative Decoding** (Leviathan et al., 2023) & **Accelerating LLM Decoding with Speculative Sampling** (Chen et al., 2023) | Mathematically lossless draft-then-verify rejection sampling | `MatryoshkaSpeculativeDecoder` (`src/stoikov_kv/matryoshka_spec.py`) |
| **QLoRA / NF4 Double Quantization** (Dettmers et al., 2023) | 4-bit NormalFloat weight quantization for memory-constrained GPUs | `bitsandbytes 0.50.2` 4-bit NF4 execution of `Qwen2.5-7B-Instruct` on 8 GB RTX 4060 |

---

## 4. Market Microstructure & Stochastic Control (StoikovKV Original Synthesis)

| Paper / Work | Core Contribution | Connection to StoikovKV |
|---|---|---|
| **High-Frequency Trading in a Limit Order Book** (Avellaneda & Stoikov, 2008) | Optimal reservation price & spread under inventory risk via HJB PDE | Closed-loop KV-cache decay $\beta_t$ and budget reservation in `OnlineRegimeChangeController` (`controller.py`) |
| **Dealing with the Inventory Risk (GLFT)** (Guéant, Lehalle & Fernandez-Tapia, 2013) | Closed-form asymptotic solution to the Avellaneda–Stoikov HJB equation | Stable closed-form control update in `controller.py` |
| **Optimal Execution of Portfolio Transactions** (Almgren & Chriss, 2001) | Optimal liquidation trajectory balancing impact vs. variance | Smooth KV eviction rate control under memory pressure |
| **Hawkes Self-Exciting Point Processes** (Hawkes, 1971) & **VPIN** (Easley, López de Prado & O'Hara, 2012) | Clustering arrival intensity $\kappa_t$ and order-flow toxicity detection | Online regime-shift & topic-drift detection in `OnlineRegimeChangeController` |
