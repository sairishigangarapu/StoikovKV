# StoikovKV System Architecture

> **Scope:** Complete, code-grounded architectural blueprint of **StoikovKV** (`/mnt/storage/Projects/HashCode`, `v0.3.0`), connecting every runtime subsystem to its exact source files, data layouts, hardware dispatch paths, and underlying theoretical handbooks (including [Handbook 07: The Mathematical Architecture](./handbooks/07-mathematical-architecture/README.md)).

---

## 1. End-to-End Inference & Memory Control Architecture

StoikovKV treats LLM KV-cache management as a **closed-loop stochastic inventory control problem** coupled with **multi-tier memory engineering**, **Matryoshka speculative decoding**, **hardware-adaptive Triton GPU kernels**, **native `vLLM V1` KV-connector integration**, and a **Zero-JVM Kafka-style Event Bus + OpenTelemetry Multi-Node Control Plane**.

```mermaid
flowchart TD
    Req["Client Request\nOpenAI API / OTel Control Plane"] --> GW["FastAPI Gateway\nserver/main.py + routes/generate.py + routes/otel.py"]
    GW --> Sec["SecurityGuardASGIMiddleware\nsrc/stoikov_kv/_security.py"]
    Sec --> Engine["Inference Engines\nqwen_engine.py (v4 Triton+CG) · vllm_connector.py (vLLM V1) · inkling_engine.py"]
    Engine --> Spec["MatryoshkaSpeculativeDecoder\nsrc/stoikov_kv/matryoshka_spec.py"]
    Spec --> Cache["StoikovKVCache\nsrc/stoikov_kv/cache.py"]
    Cache --> Ctrl["OnlineRegimeChangeController\nsrc/stoikov_kv/controller.py"]
    Cache --> T0["Tier 0: Retrieval FP16\nExact Needle Retention"]
    Cache --> T1["Tier 1: Peaked H2O\nDecayed Heavy-Hitter + Bounded Floor (min=0.35)"]
    Cache --> T2["Tier 2: Diffuse Lexico\nElasticLexicoCodec 3s+2 B/vec"]
    Cache --> HiKVP["HiKVPStore\n3-Level Pre-RoPE O(N^1/3) CPU Offload"]
    Cache --> Atlas["MeMo Atlas Bank\nBidirectional KG2KV / Doc2KV"]
    T2 --> Triton["Hardware-Adaptive Kernel Engine\nsrc/stoikov_kv/triton_kernels.py"]
    Triton --> K1["_fused_write_probe_kernel"]
    Triton --> K2["_fused_kv_materialize_kernel"]
    Triton --> K3["_fused_lexico_sdpa_kernel (Split-K GQA)"]
    Triton --> K4["CUDAGraphDecodeRunner / _BucketCUDAGraph"]
    Engine -.->|"emit_nowait (0.00ms stall)"| Bus["Zero-JVM WAL / Redpanda Event Bus\nsrc/stoikov_kv/event_bus.py"]
    Bus --> OTel["OpenTelemetry Multi-Node UI\nfrontend/src/components/{ClusterOverviewBar,NodeFleetGrid,InferenceSLOCharts,TraceSpanTable}"]
```

---

## 2. Core Package Decomposition (`src/stoikov_kv/`)

| Module | Role | Key Symbols | Linked Handbook |
|---|---|---|---|
| [`cache.py`](../src/stoikov_kv/cache.py) | Hybrid 3-tier `DynamicCache` drop-in, unified shared-storage slabs, `O(1)` in-slab `crop()`, lazy telemetry | `StoikovKVCache`, `_bind_unified_slab`, `_route_overflow_to_tiers` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) |
| [`controller.py`](../src/stoikov_kv/controller.py) | Market-microstructure closed-loop memory controller (Avellaneda–Stoikov, GLFT, Almgren–Chriss, Hawkes $\kappa_t$, VPIN) | `OnlineRegimeChangeController`, `HMMTopicShiftController` | [06-Project Engineering](./handbooks/06-project-specific-engineering/algorithms-and-gpu-kernels.md) |
| [`elastic_lexico.py`](../src/stoikov_kv/elastic_lexico.py) | Sparse dictionary codec (`3s+2` B/vec INT8), 1-step Ridge `encode`, 2-stage residual-gated `speculative_encode`, Matryoshka truncation | `ElasticLexicoCodec`, `QuantizedInt8Values` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) |
| [`triton_kernels.py`](../src/stoikov_kv/triton_kernels.py) | 13-preset laptop-to-datacenter hardware engine + 4 fused Triton kernels + `CUDAGraphDecodeRunner` | `GPUHardwareProfile`, `select_kernel_config`, `triton_lexico_reconstruct`, `triton_fused_kv_lexico_materialize`, `triton_fused_write_probe`, `triton_fused_lexico_sdpa`, `CUDAGraphDecodeRunner` | [04-Triton](./handbooks/04-triton/kernel-design-and-optimization.md) |
| [`matryoshka_spec.py`](../src/stoikov_kv/matryoshka_spec.py) | Zero-stall greedy & exact rejection-sampling speculative decoder with shape-stable `dyn_gamma <= gamma_spec` | `MatryoshkaSpeculativeDecoder`, `SpeculativeMetrics` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/quantization-speculation-and-parallelism.md) |
| [`inkling_engine.py`](../src/stoikov_kv/inkling_engine.py) | Real-weights 24→48 looped GQA engine for `Inkling-2-Mini` (`O_NOFOLLOW` streaming, GPU INT8 embeddings, 6-layer draft prefix, FP64 Ridge bridge) | `Inkling2LoopForCausalLM`, `build_or_load_inkling_artifacts` | [01-AI Engineering](./handbooks/01-ai-engineering/fundamentals-and-architectures.md) |
| [`hikvp.py`](../src/stoikov_kv/hikvp.py) | 3-level pre-RoPE CPU/mmap offload with flat `258 KiB` GPU LRU | `HiKVPStore`, `HiKVPConfig` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) |
| [`atlas_memory.py`](../src/stoikov_kv/atlas_memory.py) | Zero-SFT bidirectional `KG2KV` / `Doc2KV` memory bank with rectangular attention | `AtlasMemoryBank` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/batching-scheduling-and-serving.md) |
| [`calibration.py`](../src/stoikov_kv/calibration.py) | Streaming `O(B*T)` $U_Q$ query-subspace calibration, head role classification, and dictionary fitting | `calibrate_model_artifacts`, `ROLE_RETRIEVAL_FP16`, `ROLE_PEAKED_H2O`, `ROLE_DIFFUSE_LEXICO` | [06-Project Engineering](./handbooks/06-project-specific-engineering/architecture-and-implementation.md) |
| [`artifacts.py`](../src/stoikov_kv/artifacts.py) | Artifact loading, mock synthesis, and safe serialization | `load_or_create_artifacts`, `create_mock_artifacts` | [06-Project Engineering](./handbooks/06-project-specific-engineering/architecture-and-implementation.md) |
| [`fallback_model.py`](../src/stoikov_kv/fallback_model.py) | Offline GQA `FallbackQwen2ForCausalLM` for deterministic unit testing | `FallbackQwen2Config`, `FallbackQwen2ForCausalLM` | [06-Project Engineering](./handbooks/06-project-specific-engineering/architecture-and-implementation.md) |
| [`_security.py`](../src/stoikov_kv/_security.py) | `weights_only=True` enforcement, `0o700` Triton cache, `O_NOFOLLOW` FD-pinned reads, path/symlink guards | `safe_torch_load`, `secure_torch_save`, `ensure_secure_triton_cache_dir` | [01-AI Engineering](./handbooks/01-ai-engineering/training-evaluation-and-production.md) |
| [`server.py`](../src/stoikov_kv/server.py) & [`cli.py`](../src/stoikov_kv/cli.py) | OpenAI-compatible HTTP server (`gamma_spec=6` default) and CLI entrypoint | `StoikovInferenceEngine`, `main` | [02-LLM Inference](./handbooks/02-llm-inference-engineering/batching-scheduling-and-serving.md) |
| [`qwen_engine.py`](../src/stoikov_kv/qwen_engine.py) | HF-free continuous-batching Qwen2.5 engine: pre-allocated GPU KV slab, O(1) swap-and-pop compaction, fused Triton ragged GQA FlashDecoding (`max_err=2.44e-4`), and bucketed CUDA Graphs (`369.4 tok/s`, `9.4 ms` p50 TTFT, `100%` Goodput, `85%` KV saved) | `StoikovNativeQwenEngine`, `triton_slab_kv_write_and_gqa_decode`, `_BucketCUDAGraph` | [07-Mathematical Architecture](./handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) |
| [`vllm_connector.py`](../src/stoikov_kv/vllm_connector.py) | Native `vLLM 0.27.1` V1 `KVConnectorBase_V1` plugin with async CUDA offload stream (`84.5%` tier savings at `370.3 tok/s`, `98.9%` of raw vLLM FP8) | `StoikovKVConnector`, `StoikovConnectorMetadata` | [07-Mathematical Architecture](./handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) |
| [`event_bus.py`](../src/stoikov_kv/event_bus.py) | Zero-JVM Kafka-style partitioned WAL + pluggable `RedpandaKafkaBroker`, multi-hardware `HardwareProbe` (`CUDA`/`ROCm`/`MPS`/`XPU`/`Neuron`/`CPU` + `AC`/`BATTERY` tag), `InferenceEconomicsConsumer`, and OpenTelemetry/Prometheus projection | `LocalWALBroker`, `RedpandaKafkaBroker`, `NonBlockingEventProducer`, `InferenceEconomicsConsumer`, `build_otel_cluster_snapshot` | [07-Mathematical Architecture](./handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) |
| [`server/routes/otel.py`](../server/routes/otel.py) & [`frontend/`](../frontend/src/app/page.tsx) | OpenTelemetry Multi-Node Control Plane (`GET /api/v1/otel/cluster`, `POST /api/v1/otel/ingest`, `GET /api/v1/otel/metrics`) and Next.js fleet dashboard (`ClusterOverviewBar`, `NodeFleetGrid`, `InferenceSLOCharts`, `TraceSpanTable`) | `get_otel_cluster`, `ingest_otel_events`, `get_prometheus_metrics` | [06-Project Engineering](./handbooks/06-project-specific-engineering/architecture-and-implementation.md) |
| [`stoikov-inference/`](../stoikov-inference/stoikov_inference_service/service.py) & [`shared/`](../shared/stoikov_shared/contracts/inference.py) | Production 24/7 inference microservice (`ModelRuntime`, `InferenceWorker`, OOM escalation ladder, `gpu_residency.lock` peer `/unload`) and typed Pydantic contracts | `ModelRuntime`, `InferenceWorker`, `RecoveryController`, `InferenceRequest`, `InferenceResponse` | [06-Project Engineering](./handbooks/06-project-specific-engineering/architecture-and-implementation.md#10-production-inference-service-stoikov-inference--shared-contracts) |

---

## 3. Memory & Execution Hot-Path Invariants

The following invariants (codified in [`loops/AGENT_LOOP_SPEC.md`](../loops/AGENT_LOOP_SPEC.md)) govern every optimization in StoikovKV:

1. **Zero-Copy Unified Slabs & `O(1)` Speculative Rollback:** `StoikovKVCache._bind_unified_slab` allocates contiguous `[B, H_kv, cap, D]` slabs; `q_len <= 16` decode steps write in-place (`slab[:, :, pos:pos+q_len, :] = kv`) and `crop(max_length)` rolls back rejected draft tokens in `O(1)` by decrementing `len` pointers without reallocation.
2. **Shape-Stable Speculative Window (`dyn_gamma <= gamma_spec`):** Adaptive draft length contracts on rejection and recovers up to `gamma_spec`, never expanding past `gamma_spec` so cuBLAS/SDPA never cold-dispatch unseen tensor shapes.
3. **Lazy-on-Read Telemetry (`_telemetry_dirty`):** Per-step telemetry recalculation is deferred until property reads (`fp16_bytes`, `compressed_bytes`, `per_tier_token_counts`), removing Python bookkeeping from the decode critical path.
4. **Zero-HBM-Materialization Sparse Attention (`triton_fused_lexico_sdpa`):** Single-token decode can attend directly over compressed Lexico atoms + local FP16 window inside SRAM registers via FlashDecoding online softmax, avoiding transient `[B, H_kv, T, D]` FP16 HBM round-trips.
5. **13-Preset Hardware Dispatch:** `detect_gpu_profile()` + `select_kernel_config()` adapts block tiles, warp counts, pipeline stages, and L2 eviction hints (`evict_first`/`evict_last`) across laptop GPUs (`RTX 2060`/`4060`), datacenter GPUs (`A100`/`H100`/`B200`/`MI300X`), Intel XPU, Apple Silicon MPS, and SIMD CPUs (`AVX-512`/`AVX2`/`NEON`).

---

## 4. Machine-Readable Dependency & Hot-Path Graphs

Live auto-generated architecture graphs are maintained under [`graphs/`](../graphs/README.md) via `python graphs/refresh_graphs.py`:
- [`graphs/module_dependency_graph.mmd`](../graphs/module_dependency_graph.mmd) (AST-extracted `23` nodes, `78` edges)
- [`graphs/inference_hotpath_graph.mmd`](../graphs/inference_hotpath_graph.mmd)
- [`graphs/hardware_dispatch_graph.mmd`](../graphs/hardware_dispatch_graph.mmd)
