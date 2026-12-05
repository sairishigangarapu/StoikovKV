# The StoikovKV Master Handbook

> **Folder-Organized Engineering Reference (`docs/master-handbook/`)**
> **Scope:** 100% of StoikovKV (`v0.3.0`) — `src/stoikov_kv/` (including `qwen_engine.py`, `vllm_connector.py`, and `event_bus.py`), `server/` (including `routes/otel.py`), `stoikov-inference/`, inference-only `shared/stoikov_shared/`, and the OpenTelemetry Multi-Node Control Plane (`frontend/src/`) — including full textbook derivations of all quantitative market-microstructure control algorithms (Avellaneda–Stoikov, GLFT, Almgren–Chriss, Hawkes, VPIN), first-principles hardware proofs of why StoikovKV is fast, AST-verified function-by-function code references with verbatim key snippets, verified RTX 4060 benchmarks (including native `vLLM 0.27.1` parity and real pretrained WikiText-103/LongBench evaluations), ADRs, security hardening, and the Universal Plug-and-Play + Zero-JVM Event Bus architecture.

---

## Chapter Index (`docs/master-handbook/`)

| Chapter | Title | What You Will Master |
|---|---|---|
| **[01](./01-system-architecture-and-dataflow.md)** | **System Architecture & End-to-End Data Flows** | Full request lifecycle, prefill vs. unified-slab decode, Matryoshka self-speculation + `O(1)` rollback `crop()`, HiKVP + MeMo Bidirectional KG2KV Rectangular Attention, 13-preset hardware dispatch, and `stoikov-inference` residency locking + OOM ladder. |
| **[02](./02-quantitative-microstructure-algorithms.md)** | **Quantitative Market-Microstructure Algorithms** | Complete from-scratch textbook derivations of Avellaneda–Stoikov (2008), GLFT (2013), Almgren–Chriss (2001), Hawkes (1971), and VPIN (2012), worked numerical examples, and exact 1-to-1 verbatim code mapping to `src/stoikov_kv/controller.py`. |
| **[03](./03-why-stoikovkv-is-fast.md)** | **Why StoikovKV Is Fast — First-Principles Hardware Proof** | Roofline bounds, HBM byte accounting, CTA occupancy, launch overhead, zero-copy views, and every verified RTX 4060 (`sm_89`) speedup (`3.30×` Inkling, `83.04%` 7B KV savings, `254.04×` / `26.20×` / `16.09×` / `7.58×` Triton kernels, `6.86×` `F.rms_norm`, `1.21×` packed `W_QKVG`). |
| **[04](./04-core-kv-engine-and-kernels-code.md)** | **Core KV Engine & GPU Kernels — Complete Code Reference** | AST-verified class, method, and function reference with verbatim key code snippets for `src/stoikov_kv/__init__.py`, `cache.py`, `controller.py`, `calibration.py`, `elastic_lexico.py`, `triton_kernels.py`, and `matryoshka_spec.py`. |
| **[05](./05-models-memory-and-security-code.md)** | **Models, Paged Memory, KG2KV & Security — Complete Code Reference** | AST-verified class, method, and function reference with verbatim key code snippets for `inkling_engine.py`, `hikvp.py`, `atlas_memory.py` (Doc2KV & MeMo KG2KV), `artifacts.py`, `fallback_model.py`, and `_security.py`. |
| **[06](./06-serving-runtime-and-frontend-code.md)** | **Serving, 24/7 Inference Service, Shared Contracts & Frontend — Code Reference** | AST-verified reference + verbatim snippets for `src/stoikov_kv/server.py`, `cli.py`, `server/`, `stoikov-inference/`, inference-only `shared/stoikov_shared/`, and `frontend/src/`. |
| **[07](./07-benchmarks-adrs-and-universal-roadmap.md)** | **Benchmarks, ADRs, Security Matrix & Universal/Kafka Roadmap** | Unspoofed RTX 4060 benchmark tables, Architecture Decision Records (ADR-01..ADR-06), defense-in-depth security matrix, genuine hardware limitations, and the Universal Plug-and-Play Engine (`ModelRegistry` + `KernelRegistry`) + Kafka-style `TopicBroker` blueprint. |

---

## Companion Subject Handbooks (`docs/handbooks/`)

For deeper foundational theory in AI engineering, LLM inference systems, GPU/CUDA architecture, Triton programming, performance engineering, and the complete mathematical proof & ablation calculus, cross-reference the seven subject handbooks:

| # | Subject Handbook | Focus |
|---|---|---|
| **01** | [AI Engineering](../handbooks/01-ai-engineering/README.md) | Transformer residual stream, RMSNorm, GQA, RoPE, Looped Transformers, training & evaluation |
| **02** | [LLM Inference Engineering](../handbooks/02-llm-inference-engineering/README.md) | Prefill vs. decode compute/bandwidth regimes, KV-cache memory management, quantization, speculation, batching |
| **03** | [GPU Architecture & CUDA](../handbooks/03-gpu-architecture-and-cuda/README.md) | SMs, warps, registers, shared memory, L2/GDDR6/HBM hierarchy, coalescing, occupancy, CUDA Graphs |
| **04** | [Triton Kernel Engineering](../handbooks/04-triton/README.md) | Block-level SPMD, pointer arithmetic, software pipelining, autotuning, FlashDecoding, Triton vs. CUDA C++ |
| **05** | [Performance Engineering](../handbooks/05-performance-engineering/README.md) | Roofline & ridge-point models, KV-to-weight crossover $T^*$, Amdahl's & Little's laws, profiling case studies |
| **06** | [Project-Specific Engineering](../handbooks/06-project-specific-engineering/README.md) | StoikovKV architecture, algorithms, GPU kernels, benchmarks, ADRs, and conceptual future extensions |
| **07** | [The Mathematical Architecture](../handbooks/07-mathematical-architecture/README.md) | Code-exact formula canon across all 15 core modules, stochastic control & roofline proofs, and the $12 \times 6$ component ablation calculus |

---

## Recommended Reading Tracks

### Track 1 — Executive & Systems Architecture Overview (30 min)
1. [01 — System Architecture & End-to-End Data Flows](./01-system-architecture-and-dataflow.md)
2. [03 — Why StoikovKV Is Fast](./03-why-stoikovkv-is-fast.md)
3. [07 — Benchmarks, ADRs & Universal/Kafka Roadmap](./07-benchmarks-adrs-and-universal-roadmap.md)

### Track 2 — Quantitative Control & Algorithm Researcher (60 min)
1. [02 — Quantitative Market-Microstructure Algorithms](./02-quantitative-microstructure-algorithms.md)
2. [04 — Core KV Engine & GPU Kernels Code Reference](./04-core-kv-engine-and-kernels-code.md) (`controller.py`, `calibration.py`, `elastic_lexico.py`, `matryoshka_spec.py`)
3. [05 — Models, Paged Memory, KG2KV & Security Code Reference](./05-models-memory-and-security-code.md) (`atlas_memory.py`, `hikvp.py`)

### Track 3 — GPU Kernel & Inference Performance Engineer (90 min)
1. [03 — Why StoikovKV Is Fast](./03-why-stoikovkv-is-fast.md)
2. [04 — Core KV Engine & GPU Kernels Code Reference](./04-core-kv-engine-and-kernels-code.md) (`triton_kernels.py`, `cache.py`)
3. [05 — Models, Paged Memory, KG2KV & Security Code Reference](./05-models-memory-and-security-code.md) (`inkling_engine.py`)
4. Companion: [Handbook 03 (GPU/CUDA)](../handbooks/03-gpu-architecture-and-cuda/README.md) & [Handbook 04 (Triton)](../handbooks/04-triton/README.md)

### Track 4 — Full-Stack Serving, Production Ops & Security Engineer (60 min)
1. [01 — System Architecture & End-to-End Data Flows](./01-system-architecture-and-dataflow.md)
2. [06 — Serving, 24/7 Inference Service, Shared Contracts & Frontend](./06-serving-runtime-and-frontend-code.md)
3. [05 — `_security.py` Defense-in-Depth Reference](./05-models-memory-and-security-code.md) & [07 — Security Matrix & Universal/Kafka Blueprint](./07-benchmarks-adrs-and-universal-roadmap.md)

---

## Quick Verification Snapshot (`2026-12-05`)

- **Hardware & Runtime Baseline:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` GDDR6, `sm_89`, `256 GB/s` peak BW), CUDA `13.0`, PyTorch `2.12.0+cu130`, Triton `3.7.0`, `bitsandbytes 0.50.2`, **`vLLM 0.27.1`** (`/tmp/venv-vllm`).
- **Headline Results:**
  - **Native Triton + Bucketed CUDA-Graph Engine (`stoikov_native_v4_triton_cg`, `qwen_engine.py`, AC `3×` bursty):** **`369.4 tok/s`** (`99.4%` of `vllm_fp16` `371.6 tok/s`, `98.6%` of `vllm_fp8` `374.6 tok/s`), **`9.4 ms`** p50 TTFT (`5.35×` faster than `vllm_fp16` `50.3 ms`), **`15.8 / 17.0 / 17.5 ms`** p50/p95/p99 ITL, **`100.0%` Goodput** at both `1×` and `3×`, **`85.0%` KV saved**, `$0.226/1M`, Triton parity `max_err = 0.000244`.
  - **Native `vLLM 0.27.1` Async CUDA Stream Connector (`vllm_stoikov_plugin`, `vllm_connector.py`, AC `3×` bursty):** **`370.3 tok/s`** (`98.9%` of `vllm_fp8`), **`95.8%` Goodput**, **`84.5%` compressed tier saved**, `$0.225/1M`.
  - **Real Pretrained Quality (`WikiText-103`, `multi_fact_qa`, `LongBench`):** `Qwen2.5-1.5B` PPL `8.827 → 9.368` (`+0.54`, `64%` KV saved; H2O `9.940`, Lexico `12.170`); `Qwen2.5-7B` PPL `6.431 → 6.970` (`+0.54`, `64%` KV saved; H2O `7.506`). Both `1.5B` and `7B` achieve **`100.0%`** `multi_fact_qa` (512–2K, closed from `43.8%` via bounded prefill decay floor `min=0.35`) and **`100.0%`** `LongBench` (2K).
  - `Qwen2.5-7B-Instruct` (4-bit NF4, 100% GPU): **`83.04%`** 4K KV VRAM savings (`38.58 MB` vs. `227.50 MB`, **`5.90×`**) with **`4/4` (`100%`)** unseen passkey NIAH recall (vs. `0/4` for Standalone H2O and Standalone Lexico) at **`36.85 tok/s`** (AC TDP).
  - `Inkling-2-Mini` (48L Looped GQA, `gamma_spec=6`): **`3.30×`** speedup (**`240.36 tok/s`** FastAPI AC, `180.99 tok/s` CLI AC, `92.41 tok/s` 13.9 W battery) and **`77.6%`** 2K KV savings (`0.9837` logit cosine).
  - Live Triton Kernels: **`254.04×`** write probe, **`26.20×`** Lexico reconstruct, **`16.09×`** 3D KV materialize, **`7.58×`** Split-K + GQA-Group + FP16 Tensor Core fused Lexico SDPA (`94.0×` less temp VRAM, `max_err = 0.000061`).
  - `Inkling2LoopForCausalLM` Decode Fusion: **`6.86×`** `F.rms_norm` (`2.024 → 0.295 ms`) and **`1.21×`** zero-copy packed `W_QKVG` (`7.750 → 6.388 ms`).
  - Regression Suite: **`71/71` tests passing (`100%`)** (including `tests/test_event_bus.py` `4/4` and `tests/test_fused_sdpa_and_cuda_graph.py` `12/12`), plus `frontend/` `npm run build` (`0` errors).
