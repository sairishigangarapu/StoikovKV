# StoikovKV Engineering Handbook Collection

> **Dual-Purpose Technical Knowledge Base**
> 1. **General Technical Reference:** First-principles engineering handbooks covering AI Systems Engineering, LLM Inference Engineering, GPU Architecture & CUDA, Triton Kernel Programming, and Performance Engineering.
> 2. **Project-Specific Engineering Reference:** Code-grounded architectural, algorithmic, kernel, and benchmark documentation for **StoikovKV** (`/mnt/storage/Projects/HashCode`).

---

## Navigation & Reading Paths

Start here depending on your goal:

- **MASTER HANDBOOK (Folder-Organized, All Subjects + All StoikovKV Code + Microstructure Math + Why We Are Fast):** [`master-handbook/README.md`](./master-handbook/README.md) — 8 structured chapters covering end-to-end architecture & data flows, full from-scratch quantitative microstructure algorithms (`Avellaneda–Stoikov`, `GLFT`, `Almgren–Chriss`, `Hawkes`, `VPIN`), the complete *"Why StoikovKV Is Fast"* hardware physics proof, AST-verified code references with verbatim snippets across every StoikovKV inference file, and the Zero-JVM Event Bus / OpenTelemetry architecture.
- **THE MATHEMATICAL ARCHITECTURE (Handbook 07 — Every Formula, Constant & 12×6 Coupled Ablation Proof):** [`handbooks/07-mathematical-architecture/README.md`](./handbooks/07-mathematical-architecture/README.md) — Exhaustive, code-exact mathematical monograph proving why every subsystem works and what breaks simultaneously when any single piece is removed.
- **Master Roadmap & Learning Tracks:** [`ROADMAP.md`](./ROADMAP.md)
- **Consolidated Task Registry & Status:** [`TASK_REGISTRY.md`](./TASK_REGISTRY.md)
- **System Architecture Overview:** [`PROJECT_ARCHITECTURE.md`](./PROJECT_ARCHITECTURE.md)
- **Cross-References:**
  - [`cross-references/concept-index.md`](./cross-references/concept-index.md) — Alphabetical concept index across all 6 handbooks
  - [`cross-references/project-to-theory-map.md`](./cross-references/project-to-theory-map.md) — Maps StoikovKV subsystems to underlying theory
  - [`cross-references/code-to-concept-map.md`](./cross-references/code-to-concept-map.md) — Maps exact files & symbols to handbook chapters
  - [`cross-references/terminology.md`](./cross-references/terminology.md) — Canonical glossary, notation, and units
- **Research Notes & Citations:**
  - [`research-notes/paper-index.md`](./research-notes/paper-index.md) — Foundational papers & algorithms used in StoikovKV
  - [`research-notes/technical-references.md`](./research-notes/technical-references.md) — Hardware specs, ISA manuals, and software stack baselines
- **Validation & Audits:**
  - [`validation/documentation-audit.md`](./validation/documentation-audit.md) — Automated link, symbol, and consistency audit
  - [`validation/implementation-validation.md`](./validation/implementation-validation.md) — Test suite, Triton kernel parity, and GPU benchmark verification
  - [`validation/completion-report.md`](./validation/completion-report.md) — Final mission completion summary

---

## The Seven Engineering Handbooks

| # | Handbook | Scope | Primary Link |
|---|---|---|---|
| **01** | **AI Engineering** | Deep learning mechanics, Transformer & GQA/MoE/Looped architectures, training vs. inference, evaluation, and production AI systems | [`handbooks/01-ai-engineering/README.md`](./handbooks/01-ai-engineering/README.md) |
| **02** | **LLM Inference Engineering** | Prefill vs. decode physics, KV-cache mathematics & layouts, eviction/compression/offload, batching/scheduling, quantization, speculative decoding, FlashAttention, serving | [`handbooks/02-llm-inference-engineering/README.md`](./handbooks/02-llm-inference-engineering/README.md) |
| **03** | **GPU Architecture & CUDA** | SMs, warps, SIMT execution, register/shared/L2/HBM memory hierarchy, coalescing, bank conflicts, occupancy, streams, CUDA Graphs, profiling | [`handbooks/03-gpu-architecture-and-cuda/README.md`](./handbooks/03-gpu-architecture-and-cuda/README.md) |
| **04** | **Triton Programming & Optimization** | Tile-based SPMD programming model, pointer arithmetic & masking, memory eviction policies, software pipelining (`num_stages`/`num_warps`), Triton 3.7.0 vs. CUDA C++ | [`handbooks/04-triton/README.md`](./handbooks/04-triton/README.md) |
| **05** | **Performance Engineering** | Roofline model, arithmetic intensity, TTFT/TPOT/P50/P95/P99 latency distributions, profiling methodology, benchmarking discipline, StoikovKV optimization case studies | [`handbooks/05-performance-engineering/README.md`](./handbooks/05-performance-engineering/README.md) |
| **06** | **Project-Specific Engineering (StoikovKV)** | Complete code-grounded architecture, Avellaneda–Stoikov control, ElasticLexico, HiKVP, MeMo Atlas, Inkling-2-Mini looped GQA, Triton kernels, measured benchmarks, known limitations, and OpenTelemetry Control Plane | [`handbooks/06-project-specific-engineering/README.md`](./handbooks/06-project-specific-engineering/README.md) |
| **07** | **The Mathematical Architecture** | Exhaustive code-exact mathematical monograph: every formula, constant, roofline bound, Triton online-softmax recurrence, stochastic control law, and the 12×6 coupled ablation failure matrix | [`handbooks/07-mathematical-architecture/README.md`](./handbooks/07-mathematical-architecture/README.md) |

---

## Preserved Companion Documentation

All pre-existing project documentation and unspoofed benchmark ledgers remain intact and authoritative:

- [`TECHNICAL_HANDBOOK.md`](./TECHNICAL_HANDBOOK.md) — Original single-file StoikovKV technical reference
- [`SYSTEM_ARCHITECTURE_AND_EVOLUTION.md`](./SYSTEM_ARCHITECTURE_AND_EVOLUTION.md) — Architectural evolution log (`v0.1` → `v0.3.0`)
- [`benchmarks/01_BENCHMARK_NUMBERS.md`](./benchmarks/01_BENCHMARK_NUMBERS.md) — Unspoofed empirical benchmark ledger (Qwen2.5-7B-Instruct NF4, Inkling-2-Mini 48L, live Triton kernels)
- [`benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md`](./benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md) — Statistical methodology and metric interpretation
- [`benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](./benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md) — Phase 3 Client Proof: native `vLLM 0.27.1` (`vllm_fp16`, `vllm_fp8`, `vllm_stoikov_plugin`) vs. `stoikov_native_v4_triton_cg`, real pretrained WikiText-103 PPL, LongBench, 7B `multi_fact_qa` (`100%`), and strict AC vs. Battery separation
- [`reports/historical/README.md`](./reports/historical/README.md) — Historical validation reports and comparative audits
- [`../graphs/README.md`](../graphs/README.md) — Auto-generated dependency, hot-path, and hardware dispatch Mermaid graphs
- [`../loops/README.md`](../loops/README.md) — Agentic fast-dev, security-audit, and performance-tuning verification loops

---

## Baseline Environment & Truthfulness Standard

All measurements in this knowledge base are anchored to the verified local hardware/software baseline unless explicitly labeled as theoretical estimates or external hardware projections:

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` GDDR6 VRAM, Ada Lovelace `sm_89`, `256 GB/s` peak memory bandwidth, 24 SMs, `32 MiB` L2 cache; battery power cap `13.9–15.4 W`, AC TDP `65–115 W`)
- **Host:** Linux x86_64, `15 GiB` system RAM (`0 B` swap)
- **Software Stack:** Python `3.12.3`, PyTorch `2.12.0+cu130` (CUDA `13.0`), Triton `3.7.0`, `vLLM 0.27.1`, `bitsandbytes 0.50.2`, `transformers 5.20.2`, `accelerate 1.15.0`, `pytest 9.1.1`
- **Epistemic Hygiene:** Every handbook explicitly separates **established facts** (verified in code or live hardware runs), **theoretical models** (roofline/complexity derivations), and **unimplemented or hardware-blocked directions**.
