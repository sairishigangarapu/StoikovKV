# Handbook 01 — AI Engineering

> **Scope:** First-principles deep learning mechanics, modern Transformer architectures (MHA/MQA/GQA, RoPE, RMSNorm, SwiGLU, MoE, and Looped Transformers), training vs. inference physics, evaluation & distributional equivalence auditing, and production AI serving/security boundaries.
> **Codebase Grounding:** Every concept in this handbook is anchored directly to verified symbols in `src/stoikov_kv/` and measured results in [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md).

---

## Chapter Index

| Chapter | File | Core Topics | Primary StoikovKV Anchors |
|---|---|---|---|
| **1. Fundamentals & Architectures** | [`fundamentals-and-architectures.md`](./fundamentals-and-architectures.md) | Computational graphs, autograd vs. inference graphs, Pre-Norm residual stream, RMSNorm (scale-invariance proof + `6.86×` `F.rms_norm` benchmark), SwiGLU, Attention ($1/\sqrt{d_h}$ variance proof), MHA vs. MQA vs. GQA, RoPE (2D rotation matrix proof + pre-RoPE caching for dictionary compression & KG2KV), MoE, Looped Transformers (`Inkling-2-Mini` `24 -> 48L`) | `StoikovKVCache`, `_InklingRMSNorm`, `_InklingLoopedAttention`, `Inkling2LoopForCausalLM`, `_apply_rotary_pos_emb`, `AtlasMemoryBank` |
| **2. Training, Evaluation & Production** | [`training-evaluation-and-production.md`](./training-evaluation-and-production.md) | Training vs. inference memory & compute physics, Perplexity, NIAH / passkey recall (95% Wilson CI), next-token logit cosine, margin & KL divergence, speculative distributional equivalence (TVD, Pinsker's inequality & Pearson $\chi^2$), production serving architecture, defense-in-depth security boundaries | `matryoshka_speculative_generate`, `evaluate_compressed_cache_passkey`, `StoikovInferenceEngine`, `create_http_server`, `_security.py` |

---

## Reading Guide & Prerequisites

### Prerequisites
- **Linear Algebra:** Matrix multiplication, inner products, singular value decomposition (SVD), orthogonality, and vector norms ($\ell_1, \ell_2$).
- **Calculus & Probability:** Chain rule for multivariable functions, softmax distributions, cross-entropy, KL divergence, and hypothesis testing ($\chi^2$ goodness-of-fit, Wilson confidence intervals).
- **PyTorch & Systems Basics:** Familiarity with `torch.Tensor` shapes `(B, H, T, D)`, `torch.no_grad()`, and basic GPU memory hierarchy (HBM vs. SRAM).

### Recommended Reading Order
1. Start with **[Fundamentals & Architectures](./fundamentals-and-architectures.md)** to build an exact mathematical and tensor-shape mental model of modern decoder-only Transformers—specifically why **Grouped-Query Attention (GQA)**, **pre-RoPE key storage**, and **Looped Transformers** (`24 -> 48L`) determine KV-cache footprint and compression geometry.
2. Continue to **[Training, Evaluation & Production](./training-evaluation-and-production.md)** to understand how inference systems are rigorously audited (beyond superficial perplexity numbers) and hardened for real-world deployment.
3. Pair this handbook with **[Handbook 05 — Performance Engineering](../05-performance-engineering/README.md)** to connect these architectural equations directly to GPU Roofline bounds, hardware ridge points, and Triton kernel optimizations.

---

## Baseline Reference Environment

All empirical measurements cited in this handbook were collected on the following verified baseline:

| Dimension | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`, Ada Lovelace, `24` SMs, `8,188 MiB` GDDR6, `256 GB/s` peak bandwidth, `32 MiB` L2 cache) |
| **Software Stack** | PyTorch `2.12.0+cu130`, Triton `3.7.0`, `bitsandbytes 0.50.2`, CUDA `13.0` |
| **Primary Models** | `Qwen/Qwen2.5-1.5B-Instruct` (`28L`, `12Q/2KV`), `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` (`28L`, `28Q/4KV`, 4-bit NF4 & FP16), `Inkling-2-Mini` (`24 -> 48L` Looped GQA, `24Q/8KV`, `head_dim=128`) |
| **Verification Source** | [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md) |

---

## Pedagogical Structure

Each major concept across both chapters follows a consistent **8-step first-principles framework**:
1. **Intuition** — Why the concept exists and what problem it solves.
2. **Mental Model** — Visual or geometric framing (backed by Mermaid architecture/dataflow diagrams).
3. **Mathematical Formulation** — Exact equations with every variable, tensor shape, and unit defined.
4. **Computational Mechanics** — Memory layout, FLOPs, and data movement on real hardware.
5. **Minimal Working Code / Pseudocode** — Clean, self-contained PyTorch implementation.
6. **Performance Consequences** — Latency, VRAM, bandwidth, and numerical stability implications.
7. **Connection to StoikovKV** — Verified file paths, symbol names, and measured numbers from this repository.
8. **Concise Revision Summary** — High-density takeaways for rapid review.
