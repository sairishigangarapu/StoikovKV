# Concept Index

Alphabetical cross-handbook index of core concepts, linking each term to its primary theoretical explanation and its StoikovKV implementation.

| Concept | Primary Theory Handbook | StoikovKV Implementation / Reference |
|---|---|---|
| **Ablation Calculus ($12 \times 6$ Matrix)** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/04-ablation-calculus-and-coupled-failure-modes.md) | Coupled-failure proofs across all 12 core StoikovKV components |
| **Almgren–Chriss Execution** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md) | `OnlineRegimeChangeController` (`src/stoikov_kv/controller.py`) |
| **Arithmetic Intensity ($I$)** | [05-Performance Engineering](../handbooks/05-performance-engineering/roofline-and-performance-models.md) | Prefill vs. decode roofline on RTX 4060 `sm_89` |
| **Attention Sinks (StreamingLLM)** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) | `sink_tokens=4`, `sink_bonus=100.0` in `StoikovKVCache` & `_fused_write_probe_kernel` |
| **Avellaneda–Stoikov Control** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md) | `OnlineRegimeChangeController` (`src/stoikov_kv/controller.py`) |
| **Bank Conflicts (Shared Memory)** | [03-GPU & CUDA](../handbooks/03-gpu-architecture-and-cuda/gpu-architecture-and-memory-hierarchy.md) | Tiled SRAM layouts in `triton_kernels.py` |
| **Bounded Prefill Decay Floor (`min=0.35`)** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md) | `_compress_peaked_head` (`src/stoikov_kv/cache.py:L1256–L1264`) + Anchor Shield (`score >= 60.0`) |
| **Bucketed CUDA Graphs** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) | `StoikovQwenContinuousEngine` (`src/stoikov_kv/qwen_engine.py`), `CUDAGraphDecodeRunner` (`triton_kernels.py`) |
| **Chunked Prefill** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/batching-scheduling-and-serving.md) | 1024-tok chunks + `logits_to_keep=1` for 4K 7B; 256-tok chunks in `Inkling2LoopForCausalLM.generate` |
| **Coalesced Memory Access** | [03-GPU & CUDA](../handbooks/03-gpu-architecture-and-cuda/gpu-architecture-and-memory-hierarchy.md) | `tl.max_contiguous` & `CONTIG_DICT` in `triton_kernels.py` |
| **CUDA Graphs** | [03-GPU & CUDA](../handbooks/03-gpu-architecture-and-cuda/cuda-programming-and-execution-model.md) | `CUDAGraphDecodeRunner` (`src/stoikov_kv/triton_kernels.py`) |
| **Dictionary Sparse Coding (Lexico)** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) | `ElasticLexicoCodec` (`src/stoikov_kv/elastic_lexico.py`) |
| **Eviction Policies (L2 Cache)** | [04-Triton](../handbooks/04-triton/programming-model-and-layouts.md) | `evict_first` (streaming) vs. `evict_last` (shared dictionary) in `select_kernel_config` |
| **FlashAttention / FlashDecoding** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/transformer-computation.md) | `_fused_lexico_sdpa_kernel` (`src/stoikov_kv/triton_kernels.py`) |
| **GLFT Closed-Form Spread** | [06-Project Engineering](../handbooks/06-project-specific-engineering/algorithms-and-gpu-kernels.md) | `OnlineRegimeChangeController` (`src/stoikov_kv/controller.py`) |
| **Grouped-Query Attention (GQA)** | [01-AI Engineering](../handbooks/01-ai-engineering/fundamentals-and-architectures.md) | `Qwen2.5-7B` (28Q/4KV), `Inkling-2-Mini` (24Q/8KV), `gqa_group` in `_fused_lexico_sdpa_kernel` |
| **H2O (Heavy-Hitter Oracle)** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) | `ROLE_PEAKED_H2O` in `StoikovKVCache` (`src/stoikov_kv/cache.py`) |
| **Hawkes Process ($\kappa_t$)** | [06-Project Engineering](../handbooks/06-project-specific-engineering/algorithms-and-gpu-kernels.md) | Self-exciting topic-shift intensity in `OnlineRegimeChangeController` |
| **Hierarchical KV Offload** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) | `HiKVPStore` (`src/stoikov_kv/hikvp.py`) |
| **Kernel Fusion** | [03-GPU & CUDA](../handbooks/03-gpu-architecture-and-cuda/cuda-optimization-and-profiling.md) | `_fused_kv_materialize_kernel`, `_fused_write_probe_kernel`, `_fused_lexico_sdpa_kernel` |
| **KV-Cache Sizing & Fragmentation** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) | `_bind_unified_slab` & `O(1)` `crop()` in `src/stoikov_kv/cache.py` |
| **Looped Transformers** | [01-AI Engineering](../handbooks/01-ai-engineering/fundamentals-and-architectures.md) | `Inkling2LoopForCausalLM` 24→48L (`src/stoikov_kv/inkling_engine.py`) |
| **Matryoshka Speculative Decoding** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/quantization-speculation-and-parallelism.md) | `MatryoshkaSpeculativeDecoder` (`src/stoikov_kv/matryoshka_spec.py`) |
| **MeMo / Bidirectional KG2KV** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/batching-scheduling-and-serving.md) | `AtlasMemoryBank` (`src/stoikov_kv/atlas_memory.py`) |
| **NF4 Quantization (bitsandbytes)** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/quantization-speculation-and-parallelism.md) | `Qwen2.5-7B-Instruct` 4-bit NF4 GPU validation |
| **Occupancy & Latency Hiding** | [03-GPU & CUDA](../handbooks/03-gpu-architecture-and-cuda/cuda-programming-and-execution-model.md) | `num_warps` / `num_stages` in `select_kernel_config` |
| **OpenTelemetry Control Plane** | [Master 06 — Serving & Frontend](../master-handbook/06-serving-runtime-and-frontend-code.md) | `server/routes/otel.py`, `frontend/src/lib/otelApi.ts`, `ClusterOverviewBar`, `NodeFleetGrid` |
| **Pre-RoPE vs. Post-RoPE Keys** | [02-LLM Inference](../handbooks/02-llm-inference-engineering/transformer-computation.md) | `dict_key_frame="pre_rope"` in `StoikovKVCache` & `HiKVPStore` |
| **Ragged GQA FlashDecoding** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) | `_triton_ragged_gqa_flash_decode` (`src/stoikov_kv/qwen_engine.py`, `max_err = 0.000244`) |
| **Roofline Model** | [05-Performance Engineering](../handbooks/05-performance-engineering/roofline-and-performance-models.md) | RTX 4060 `256 GB/s` ridge point & decode throughput ceiling |
| **Software Pipelining (`num_stages`)** | [04-Triton](../handbooks/04-triton/kernel-design-and-optimization.md) | Dynamic stage selection in `select_kernel_config` (`triton_kernels.py`) |
| **Speculative Encoding** | [06-Project Engineering](../handbooks/06-project-specific-engineering/algorithms-and-gpu-kernels.md) | `ElasticLexicoCodec.speculative_encode` & `StoikovKVCache(use_speculative_encode=True)` |
| **TTFT / TPOT / ITL / Goodput** | [05-Performance Engineering](../handbooks/05-performance-engineering/profiling-benchmarking-and-case-studies.md) | [`01_BENCHMARK_NUMBERS.md`](../benchmarks/01_BENCHMARK_NUMBERS.md) · [`03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](../benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md) |
| **`vLLM 0.27.1` V1 Async Connector** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) | `StoikovVLLMConnector` (`src/stoikov_kv/vllm_connector.py`, `370.3 tok/s`, `84.5%` compressed tier saved) |
| **VPIN (Order-Flow Toxicity)** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md) | Regime-shift volatility detector in `controller.py` |
| **Zero-JVM Event Bus (`TopicBroker`)** | [07-Mathematical Architecture](../handbooks/07-mathematical-architecture/03-triton-flashdecoding-speculation-and-roofline.md) | `src/stoikov_kv/event_bus.py` (`tests/test_event_bus.py` `4/4` PASS) |
