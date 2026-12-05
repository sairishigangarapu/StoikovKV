# Handbook 07: The Mathematical Architecture of StoikovKV

> **Purpose:** This monograph is the complete, code-exact mathematical specification of the **StoikovKV** LLM inference engine. Every equation, regularization constant, clamping bound, tiling invariant, stochastic control law, roofline bound, and coupled ablation failure mode is derived from first principles and cross-referenced directly to its exact source file and line numbers in [`src/stoikov_kv/`](../../../src/stoikov_kv/).

---

## 1. The Master Thesis: Why StoikovKV Works So Well

Modern autoregressive LLM serving is governed by a fundamental physical asymmetry: **prefill** is compute-bound ($O(T^2 d)$ arithmetic intensity), whereas **decode** is HBM memory-bandwidth and capacity bound:

$$t_{\text{step}}(B, T) \ge \frac{\text{Bytes}(W) + B \cdot T \cdot \text{KV}_{\text{eff}}}{\text{BW}_{\text{HBM}}}$$

Uniform KV-cache compression methods (FP8 quantization, uniform INT4/2-bit, or naive H2O eviction) all fail on one side of the **Memory–Quality–Speed Trilemma**:
1. **Uniform FP8 KV** (`vLLM --kv-cache-dtype fp8`) preserves quality and speed, but is **structurally capped at `50%` (`2.0×`) memory reduction** regardless of context length.
2. **Uniform H2O Eviction** achieves `75–80%` memory reduction, but **destroys needle retrieval (`0/4` `0%` NIAH on `Qwen2.5-7B`)** and fails on multi-turn topic shifts (`23.03%` freshness).
3. **Uniform Sparse Coding (Lexico)** compresses diffuse heads well, but **destroys needle retrieval (`0/4` `0%` NIAH on `Qwen2.5-7B`)** and bloats WikiText-103 perplexity (`8.827 → 12.170` on `Qwen2.5-1.5B`).
4. **Python/HuggingFace Serving Wrappers** suffer static batching stalls (`4–9 s` p95 TTFT), ragged `torch.cat` HBM copies, and boolean-mask SDPA fallbacks (`44–74 ms` ITL, `0–4%` SLO Goodput).

**StoikovKV resolves the trilemma by coupling five mathematically orthogonal mechanisms into one closed-loop system:**

$$\mathcal{E}_{\text{StoikovKV}} = \underbrace{\mathcal{P}_{U_Q}}_{\substack{\text{Write-Time} \\ \text{Subspace Probe}}} \circ \underbrace{\mathcal{R}_{\text{3-Tier}}}_{\substack{\text{Entropy + Retrieval} \\ \text{Head Router}}} \circ \underbrace{\mathcal{C}_{\text{ElasticNet}}}_{\substack{\text{1-Step Pre-RoPE} \\ \text{Sparse Codec}}} \circ \underbrace{\mathcal{U}_{\text{AS-Hawkes-VPIN}}}_{\substack{\text{Stochastic Inventory} \\ \text{\& Regime Controller}}} \circ \underbrace{\mathcal{K}_{\text{Triton-CG}}}_{\substack{\text{Fused SRAM GQA} \\ \text{FlashDecode + CUDA Graph}}}$$

Because each layer targets a **different mathematical bottleneck** (information geometry, spectral sparsity, non-stationary inventory control, hierarchical PCIe/CPU tiering, and GPU SRAM/SM rooflines), their gains **multiply rather than interfere**:

| Measured Proof Point (Real Pretrained Weights, RTX 4060 `sm_89`) | Baseline | StoikovKV | Mathematical Driver |
| :--- | :---: | :---: | :--- |
| **`Qwen2.5-7B` NF4 `4K` Physical KV Memory** | `227.50 MB` (FP16) | **`38.58 MB` (`83.04%` saved, `5.90×`)** | 3-Tier Router + `3s+2` ElasticLexico + Unified Zero-Copy Slab |
| **`Qwen2.5-7B` Unseen 4-Depth Vault NIAH & `multi_fact_qa`** | `0%` (H2O / Lexico) | **`100.0%` (`4/4` NIAH, `100%` QA)** | Top-`5%` FP16 Retrieval Heads + Bounded Prefill Decay Floor (`min=0.35`) |
| **Real Pretrained WikiText-103 PPL (`1.5B` / `7B`)** | `8.827` / `6.431` (FP16) | **`9.368` / `6.970`** (`+0.54`, `64%` KV saved) | Write-Time $U_Q$ Probing + Pre-RoPE Dictionary Conditioning |
| **`Qwen2.5-1.5B` `3×` Bursty Concurrency (`AC` Power)** | `113.1 tok/s` (`hf_fp16`), `374.6` (`vllm_fp8`) | **`369.4 tok/s`** (`stoikov_native_v4_triton_cg`) | Fused Triton Ragged GQA FlashDecoding (`6×` less KV HBM) + Bucketed CUDA Graphs |
| **`3×` Concurrency `TTFT p50 / p95` & `SLO Goodput` (`AC`)** | `44.1 / 399.8 ms` (`vllm_fp8`) | **`9.4 / 302.7 ms` · `100%` Goodput** | Compressed Prefix Bank (`85%` KV saved) + Continuous Batching |
| **`3×` Concurrency `ITL p50 / p95 / p99` (`AC`)** | `44.5 / 55.7 / 57.9 ms` (`v3`) | **`15.8 / 17.0 / 17.5 ms`** (`max_err=2.44e-4`) | Zero Boolean Mask + 1-Kernel Slab Write + CUDA Graph Replay |
| **`vLLM V1` + `StoikovKVConnector` (`3×`, `AC`)** | `374.6 tok/s`, `50%` KV cap (`vllm_fp8`) | **`370.3 tok/s` (`98.9%`), `84.5%` Tier Saved** | Async CUDA Offload Stream + Norm-Product Top-K INT8 Tiering |

---

## 2. System Coupling Topology

```mermaid
flowchart TD
    IN["Incoming Tokens (Prefill / Decode)"] --> PROBE["1. Write-Time Subspace Probe U_Q\n(O(B*T), output_attentions=False)"]
    PROBE --> CTRL["2. Avellaneda-Stoikov + Hawkes + VPIN Controller\n(q_t, sigma_t^2, skew_t, delta_t*, beta_t, keep_ratio)"]
    CTRL --> ROUTER["3. Per-Head 3-Tier Role Router"]
    ROUTER -->|"~5% Retrieval"| R0["Tier 0: Exact FP16\n(or HiKVP 3-Level O(N^1/3) Tree)"]
    ROUTER -->|"~84% Peaked"| R1["Tier 1: Decayed H2O + Bounded Prefill Floor (min=0.35)"]
    ROUTER -->|"~11% Diffuse"| R2["Tier 2: 1-Step Pre-RoPE ElasticNet Codec (3s+2 B/vec)"]
    R0 & R1 & R2 --> SLAB["4. Pre-Allocated Unified Zero-Copy GPU Slab\n+ O(1) Swap-and-Pop Compaction"]
    SLAB --> KERNEL["5. Fused Triton SRAM FlashDecoding\n(Split-K Lexico SDPA / Ragged GQA Decode)\n+ Bucketed CUDA Graphs"]
    KERNEL --> SPEC["6. Matryoshka Self-Speculation\n(Exact Rejection Sampling, TVD=0.0096)"]
    KERNEL -.->|"emit_nowait() (0.00 ms stall)"| BUS["7. Zero-JVM Kafka-Style WAL Event Bus\n+ OpenTelemetry Multi-Node Control Plane"]
```

---

## 3. Chapters in This Handbook

| Chapter | File | Core Mathematical Domains Covered |
| :---: | :--- | :--- |
| **Ch. 1** | [`01-subspace-probing-and-sparse-codec.md`](./01-subspace-probing-and-sparse-codec.md) | Query Subspace $U_Q$, Write-Time Importance $I_t$, Rarity Span Probing, Head-Role Classification, Pre-RoPE Dictionary Learning, FP64 Ridge/Woodbury Solve, 1-Step & Speculative ElasticNet Codec, `3s+2` Quantization, Break-Even $L^*$. |
| **Ch. 2** | [`02-stochastic-control-and-hierarchical-memory.md`](./02-stochastic-control-and-hierarchical-memory.md) | Avellaneda–Stoikov (2008) HJB Control, Almgren–Chriss Liquidation, GLFT Terminal Barrier, VPIN Toxicity, Hawkes Intensity, Bounded Prefill Decay Floor (`min=0.35`), Unified Zero-Copy Slabs, O(1) Rollback, HiKVP $O(N^{1/3})$ Tree, Quest Envelopes, AS Spread Gate, AtlasKV / MeMo Rectangular Attention. |
| **Ch. 3** | [`03-triton-flashdecoding-speculation-and-roofline.md`](./03-triton-flashdecoding-speculation-and-roofline.md) | HBM Bandwidth Roofline & $T_{\text{crossover}}$ Scaling (`1.5B`–`70B`), 13-Preset SRAM Tiling, Half-Split RoPE, Online FlashAttention Softmax, Split-K Log-Sum-Exp Reduction, Ragged GQA FlashDecoding, Bucketed CUDA Graphs, Matryoshka Rejection Sampling & TVD, Inkling FP64 Ridge Readout, vLLM V1 Async Connector, Zero-JVM Event Bus & Security Invariants. |
| **Ch. 4** | [`04-ablation-calculus-and-coupled-failure-modes.md`](./04-ablation-calculus-and-coupled-failure-modes.md) | **The $12 \times 6$ Component Coupling Matrix & Exact Failure Proofs:** What breaks simultaneously across memory, throughput, TTFT/ITL, NIAH/PPL, topic drift, and OOM stability when *any single component* is removed. |

---

## 4. Global Mathematical Notation Registry

| Symbol | Meaning | Canonical Code Symbol / Default |
| :---: | :--- | :--- |
| $L, H_q, H_{kv}, d, G$ | Layers, query heads, KV heads, head dim, GQA group ratio $G = H_q / H_{kv}$ | `num_layers`, `num_heads`, `num_kv_heads`, `head_dim` |
| $U_Q \in \mathbb{R}^{L \times H_{kv} \times d \times r}$ | Sign-aligned orthonormal query subspace basis ($r = 16$) | `artifacts["U_Q"]` (`calibration.py:1572`) |
| $I_t$ | Write-time importance score at token position $t$ | `score_write_time()` (`calibration.py:709`) |
| $D \in \mathbb{R}^{L \times d \times M}$ | Unit-column pre-RoPE overcomplete dictionary ($M = 1024$) | `artifacts["D"]` (`calibration.py:1040`) |
| $W_{\text{ridge}} \in \mathbb{R}^{L \times M \times d}$ | FP64 preconditioned ridge projection $(D^\top D + \lambda_2 I)^{-1} D^\top$ | `artifacts["W_ridge"]` (`calibration.py:1151`) |
| $s, m, \lambda_1, \lambda_2$ | Max atoms (`16`), Matryoshka draft atoms (`4`), L1 threshold (`0.04`), L2 ridge (`0.1`) | `s_budget`, `active_atoms`, `lambda1`, `ridge_lambda` |
| $q_t, \sigma_t^2, \text{skew}_t, \delta_t^*$ | Normalized VRAM inventory $[-1,1]$, drift variance, AS reservation skew, AS optimal half-spread | `stoikov_control_step()` (`controller.py:25`) |
| $\text{VPIN}_t, \kappa_t, \beta_t$ | Directional flow toxicity, Hawkes self-exciting arrival intensity, H2O decay factor (`1.0` or `0.65`) | `OnlineRegimeChangeController` (`controller.py:44`) |
| $n_b, k_{\text{budget}}$ | Local exact FP16 sliding window (`64`), H2O heavy-hitter budget $\max(1, \lfloor T \cdot k_{\text{dyn}} \rfloor)$ | `StoikovKVCache` (`cache.py:396, 1272`) |
| $P, f, k_r, k_i, k_p$ | HiKVP leaf page size (`64`), tree fanout (`8`), top-$k$ roots (`4`), inter (`8`), pages (`4`) | `HiKVPConfig` (`hikvp.py:262`) |
| $B, T, \text{BW}_{\text{HBM}}$ | Active batch size, context length, GPU HBM bandwidth (`256 GB/s` RTX 4060, `3.35 TB/s` H100) | Roofline model (`qwen_engine.py`, `triton_kernels.py`) |
