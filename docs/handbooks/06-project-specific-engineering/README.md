# Handbook 06 — Project-Specific Engineering (StoikovKV)

> **Parent Index:** [Documentation Hub (`docs/README.md`)](../../README.md) | **Architecture Overview:** [`docs/PROJECT_ARCHITECTURE.md`](../../PROJECT_ARCHITECTURE.md) | **Task Registry:** [`docs/TASK_REGISTRY.md`](../../TASK_REGISTRY.md)

This handbook is the deep, code-grounded engineering manual for **StoikovKV** (`src/stoikov_kv/`, `stoikov-inference/`, `shared/stoikov_shared/`, `server/`, `frontend/`, `deployment/`). Every symbol, file path, mathematical derivation, GPU kernel signature, and empirical benchmark number is verified directly against the live repository state (`v0.3.0`). For the exhaustive formula-by-formula monograph and 12×6 coupled ablation proofs, see **[Handbook 07: The Mathematical Architecture](../07-mathematical-architecture/README.md)**.

---

## Chapter Map

| Chapter | File | Scope & Primary Engineering Focus |
|---|---|---|
| **0. Index** | [`README.md`](./README.md) | Handbook navigation, module-to-chapter matrix, and pointers to pre-existing canonical docs. |
| **1. Architecture & Implementation** | [`architecture-and-implementation.md`](./architecture-and-implementation.md) | Complete code-level walkthrough of `StoikovKVCache` (unified shared-storage slabs, `O(1)` in-slab `crop()`, `q_len <= 16` in-place writes, lazy `_telemetry_dirty`), `OnlineRegimeChangeController`, `ElasticLexicoCodec`, `matryoshka_speculative_generate`, `Inkling2LoopForCausalLM`, `HiKVPStore`, `AtlasMemoryBank`, `_security.py`, the FastAPI/Next.js stack, and the **production `stoikov-inference` service + `stoikov_shared` contracts** (OOM recovery, GPU residency locking, systemd/Docker deployment). |
| **2. Algorithms & GPU Kernels** | [`algorithms-and-gpu-kernels.md`](./algorithms-and-gpu-kernels.md) | Mathematical derivations and exact code connections for Avellaneda–Stoikov / GLFT / Almgren–Chriss / Hawkes / VPIN control, streaming $O(B \cdot T)$ query-subspace $U_Q$ calibration and directional softplus write-time probing, 1-step vs. two-stage residual-gated `speculative_encode` (`3s+2` INT8 layout), all 4 Triton GPU kernels, `CUDAGraphDecodeRunner`, the 13-preset laptop-to-datacenter hardware matrix, and deep-dive kernel optimization designs (Split-K FlashDecoding, GQA-group sharing, QKVG/RMSNorm fusion). |
| **3. Benchmarks, Decisions & Limitations** | [`benchmarks-decisions-and-limitations.md`](./benchmarks-decisions-and-limitations.md) | Complete unspoofed empirical RTX 4060 measurements (including native `vLLM 0.27.1` vs. `stoikov_native_v4_triton_cg`, real pretrained WikiText-103 PPL / LongBench / 7B `multi_fact_qa` `100%`, T-01 CUDA Graph, and T-02 Split-K FlashDecoding), ADRs, prioritized optimization backlog, genuine hardware/environment blockers, and conceptual avionics adaptation. |

---

## Module-to-Chapter Navigation Matrix

| Repository Module / Subsystem | Primary Symbols | Covered In |
|---|---|---|
| `src/stoikov_kv/cache.py` | `StoikovKVCache`, `_HeadTierState`, `_bind_unified_slab`, `_get_or_build_lexico_pack`, `_materialize_layer_kv`, `_materialize_pending_slab_scores`, `update`, `crop`, `_ensure_telemetry_fresh` | [Chapter 1](./architecture-and-implementation.md#1-stoikovkvcache-unified-slab-tiered-memory-engine) |
| `src/stoikov_kv/controller.py` | `stoikov_control_step`, `OnlineRegimeChangeController` (`HMMTopicShiftController`) | [Chapter 1](./architecture-and-implementation.md#2-onlineregimechangecontroller-closed-loop-microstructure-control), [Chapter 2](./algorithms-and-gpu-kernels.md#1-market-microstructure-kv-control) |
| `src/stoikov_kv/calibration.py` | `calibrate_model`, `score_write_time`, `score_tokens_write_time`, `_train_layer_dictionary`, `_compute_streaming_layer_attention_stats` | [Chapter 2](./algorithms-and-gpu-kernels.md#2-streaming-ob-cdot-t-subspace-calibration--write-time-probe) |
| `src/stoikov_kv/elastic_lexico.py` | `ElasticLexicoCodec`, `QuantizedInt8Values`, `quantize_sorted_atoms`, `encode`, `speculative_encode`, `omp_encode`, `iterative_elasticnet_encode`, `decode` | [Chapter 1](./architecture-and-implementation.md#3-elasticlexicocodec-sparse-dictionary--two-stage-speculative-encoding), [Chapter 2](./algorithms-and-gpu-kernels.md#3-sparse-dictionary-encoding--matryoshka-layout) |
| `src/stoikov_kv/matryoshka_spec.py` | `matryoshka_speculative_generate`, `MatryoshkaSpecResult`, `_logits_to_probs` | [Chapter 1](./architecture-and-implementation.md#4-matryoshka-self-speculative-decoding-matryoshka_specpy), [Chapter 3](./benchmarks-decisions-and-limitations.md#2-architectural-decisions-adrs--lessons-learned) |
| `src/stoikov_kv/triton_kernels.py` | `_lexico_reconstruct_kernel`, `_fused_kv_materialize_kernel`, `_fused_write_probe_kernel`, `_fused_lexico_sdpa_kernel`, `_fused_lexico_sdpa_reduce_kernel`, `CUDAGraphDecodeRunner`, `GPUHardwareProfile`, `detect_gpu_profile`, `select_kernel_config`, `_SIMULATED_PRESETS` | [Chapter 2](./algorithms-and-gpu-kernels.md#4-triton-gpu-kernels-cuda-graphs--13-preset-hardware-matrix), [Chapter 3](./benchmarks-decisions-and-limitations.md#13-live-triton-kernels--bottleneck-remediation-2026-11-30) |
| `src/stoikov_kv/qwen_engine.py` | `StoikovNativeQwenEngine`, `triton_slab_kv_write_and_gqa_decode`, `_triton_slab_kv_write_kernel`, `_triton_ragged_gqa_flash_decode_kernel`, `_BucketCUDAGraph` | [Handbook 07 Ch. 3](../07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md), [Chapter 3](./benchmarks-decisions-and-limitations.md) |
| `src/stoikov_kv/vllm_connector.py` | `StoikovKVConnector`, `StoikovConnectorMetadata` (`vLLM 0.27.1` V1 async stream connector) | [Handbook 07 Ch. 3](../07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md), [Chapter 3](./benchmarks-decisions-and-limitations.md) |
| `src/stoikov_kv/event_bus.py` & `tests/test_event_bus.py` | `LocalWALBroker`, `RedpandaKafkaBroker`, `NonBlockingEventProducer`, `HardwareProbe`, `InferenceEconomicsConsumer`, `build_otel_cluster_snapshot`, `export_prometheus_metrics` | [Chapter 1](./architecture-and-implementation.md#9-fastapi--opentelemetry-multi-node-control-plane), [Handbook 07 Ch. 3](../07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) |
| `src/stoikov_kv/inkling_engine.py` | `Inkling2LoopForCausalLM`, `_InklingLoopedAttention`, `_InklingDecoderBlock`, `attach_or_fit_code_readout`, `load_inkling_model_and_tokenizer` | [Chapter 1](./architecture-and-implementation.md#5-inkling2loopforcausallm-48-pass-looped-gqa-engine), [Chapter 3](./benchmarks-decisions-and-limitations.md#3-known-limitations--genuine-hardwareenvironment-blockers) |
| `src/stoikov_kv/hikvp.py` | `HiKVPStore`, `HiKVPConfig`, `HierarchicalKVHeadIndex`, `GPULRUPageCache`, `HiKVPPage` | [Chapter 1](./architecture-and-implementation.md#6-hikvpstore-hierarchical-offloaded-kv-paging) |
| `src/stoikov_kv/atlas_memory.py` | `AtlasMemoryBank`, `AtlasTriple`, `consolidate_kg_triples`, `rectangular_attention` | [Chapter 1](./architecture-and-implementation.md#7-atlasmemorybank-persistent-kg2kv-memory) |
| `src/stoikov_kv/_security.py` | `ensure_secure_triton_cache_dir`, `validate_safe_path`, `safe_open_regular_read`, `safe_torch_load`, `secure_torch_save`, `verify_api_key`, `is_trusted_host_header`, `sanitize_chat_content` | [Chapter 1](./architecture-and-implementation.md#8-defense-in-depth-security-_securitypy) |
| `server/` & `frontend/` | `SecurityGuardASGIMiddleware`, `server/routes/otel.py` (`/api/v1/otel/{cluster,ingest,metrics}`), `otelApi.ts`, `ClusterOverviewBar`, `NodeFleetGrid`, `InferenceSLOCharts`, `TraceSpanTable` | [Chapter 1](./architecture-and-implementation.md#9-fastapi--opentelemetry-multi-node-control-plane) |
| `stoikov-inference/` & `shared/stoikov_shared/` | `ModelRuntime`, `RuntimeConfig`, `InferenceWorker`, `WorkerConfig`, `RecoveryController`, `build_app`, `InferenceRequest`, `InferenceResponse`, `load_settings` | [Chapter 1](./architecture-and-implementation.md#10-production-inference-service-stoikov-inference--shared-contracts) |

---

## Companion Canonical Documentation

These repository documents remain authoritative references for full mathematical derivations, multi-suite benchmark tables, and architectural evolution:

- **[`docs/handbooks/07-mathematical-architecture/README.md`](../07-mathematical-architecture/README.md)** — Exhaustive code-exact mathematical monograph and 12×6 coupled ablation proofs.
- **[`docs/TECHNICAL_HANDBOOK.md`](../../TECHNICAL_HANDBOOK.md)** — Original end-to-end technical handbook covering StoikovKV design invariants, calibration workflows, and operational runbooks.
- **[`docs/SYSTEM_ARCHITECTURE_AND_EVOLUTION.md`](../../SYSTEM_ARCHITECTURE_AND_EVOLUTION.md)** — Chronological system evolution from initial prototype through Triton fusion, microstructure control, Inkling-2-Mini, and Phase 3 (`v0.3.0`).
- **[`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md)** — Master unspoofed empirical numbers reference across `Qwen2.5-1.5B/3B/7B-Instruct`, `Inkling-2-Mini`, Paul Graham NIAH, and Triton microbenchmarks.
- **[`docs/benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md`](../../benchmarks/02_BENCHMARK_THEORY_AND_INTERPRETATION.md)** — Causal mechanics and statistical interpretation of every benchmark metric.
- **[`docs/benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](../../benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md)** — Phase 3 Client Proof: native `vLLM 0.27.1` vs. `stoikov_native_v4_triton_cg`, real pretrained WikiText-103 PPL / LongBench / 7B `multi_fact_qa` (`100%`), and strict `AC` vs. `BATTERY` separation.
