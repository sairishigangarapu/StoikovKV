# Learning & Engineering Roadmap

This roadmap organizes the StoikovKV Engineering Handbook Collection into structured reading tracks and engineering milestones.

---

## Recommended Reading Tracks

### Track A — LLM Inference Systems Engineer (Core Mastery)
1. [`01-ai-engineering/fundamentals-and-architectures.md`](./handbooks/01-ai-engineering/fundamentals-and-architectures.md) — Transformer, GQA, RoPE, and Looped Transformer mechanics
2. [`02-llm-inference-engineering/transformer-computation.md`](./handbooks/02-llm-inference-engineering/transformer-computation.md) — Prefill vs. decode arithmetic intensity
3. [`02-llm-inference-engineering/kv-cache-and-memory-management.md`](./handbooks/02-llm-inference-engineering/kv-cache-and-memory-management.md) — KV-cache sizing, fragmentation, eviction, sparse dictionary compression, and offload
4. [`02-llm-inference-engineering/quantization-speculation-and-parallelism.md`](./handbooks/02-llm-inference-engineering/quantization-speculation-and-parallelism.md) — NF4/INT8 quantization, Matryoshka speculative decoding, and tensor/pipeline parallelism
5. [`05-performance-engineering/roofline-and-performance-models.md`](./handbooks/05-performance-engineering/roofline-and-performance-models.md) — Roofline bounds and bottleneck diagnosis
6. [`06-project-specific-engineering/architecture-and-implementation.md`](./handbooks/06-project-specific-engineering/architecture-and-implementation.md) — How StoikovKV realizes these principles in Python, PyTorch, and Triton

### Track B — GPU Kernel & Triton Specialist
1. [`03-gpu-architecture-and-cuda/gpu-architecture-and-memory-hierarchy.md`](./handbooks/03-gpu-architecture-and-cuda/gpu-architecture-and-memory-hierarchy.md) — SMs, warps, registers, shared memory, L2, HBM/GDDR6
2. [`03-gpu-architecture-and-cuda/cuda-programming-and-execution-model.md`](./handbooks/03-gpu-architecture-and-cuda/cuda-programming-and-execution-model.md) — Thread hierarchy, coalescing, occupancy, synchronization, streams, CUDA Graphs
3. [`03-gpu-architecture-and-cuda/cuda-optimization-and-profiling.md`](./handbooks/03-gpu-architecture-and-cuda/cuda-optimization-and-profiling.md) — Kernel fusion, latency hiding, Nsight Compute / PyTorch Profiler workflows
4. [`04-triton/programming-model-and-layouts.md`](./handbooks/04-triton/programming-model-and-layouts.md) — Block-level SPMD, `tl.arange`, pointer arithmetic, masking, eviction policies
5. [`04-triton/kernel-design-and-optimization.md`](./handbooks/04-triton/kernel-design-and-optimization.md) — Software pipelining, autotuning, FlashDecoding, and StoikovKV's 4 fused kernels
6. [`04-triton/debugging-profiling-and-cuda-comparison.md`](./handbooks/04-triton/debugging-profiling-and-cuda-comparison.md) — Triton 3.7.0 vs. CUDA C++, numerical parity testing, and compiler pitfalls

### Track C — StoikovKV Contributor & Maintainer
1. [`PROJECT_ARCHITECTURE.md`](./PROJECT_ARCHITECTURE.md) — End-to-end architecture and module boundaries
2. [`TASK_REGISTRY.md`](./TASK_REGISTRY.md) — Active, completed, and hardware-blocked engineering tasks
3. [`06-project-specific-engineering/algorithms-and-gpu-kernels.md`](./handbooks/06-project-specific-engineering/algorithms-and-gpu-kernels.md) — Avellaneda–Stoikov control, ElasticLexico, HiKVP, MeMo Atlas, and Triton kernels
4. [`06-project-specific-engineering/benchmarks-decisions-and-limitations.md`](./handbooks/06-project-specific-engineering/benchmarks-decisions-and-limitations.md) — Measured numbers, tradeoffs, and hardware boundaries
5. [`../loops/AGENT_LOOP_SPEC.md`](../loops/AGENT_LOOP_SPEC.md) — Hot-path invariants and verification loops

---

## Engineering Evolution Milestones

```mermaid
flowchart LR
    M1["v0.1: Core StoikovKV\n3-Tier KV Cache + Ridge Lexico"] --> M2["v0.2.0: Inkling-2-Mini\n48L Looped GQA + O(1) Slab Crop"]
    M2 --> M3["v0.2.1: Modularization\n13-Preset Hardware Matrix + Speculative Encode"]
    M3 --> M4["v0.2.2: Bottleneck Remediation\nFused Lexico SDPA + CUDA Graph Runner + Handbooks"]
    M4 --> M5["v0.2.3: Split-K GQA FlashDecoding\n+ QKVG/RMSNorm Fusion + Prefix Cache"]
    M5 --> M6["v0.3.0 (Completed — Phase 3):\nstoikov_native_v4 (Triton GQA+CG) + vLLM 0.27.1 Plugin\n+ Zero-JVM Event Bus + OTel Control Plane + Handbook 07"]
    M6 --> M7["Future (24GB+ Hardware):\nMarlin/FP8 GEMV + Depth-2 vLLM AttentionBackend + Multi-GPU TP"]
```

| Milestone | Key Deliverables | Verification Gate |
|---|---|---|
| **v0.2.0** | `Inkling2LoopForCausalLM`, `MatryoshkaSpeculativeDecoder`, unified slabs | `3.30×` Inkling speedup (`240.36 tok/s` AC), `83.04%` 4K 7B KV saved |
| **v0.2.1** | Modular `controller.py`/`artifacts.py`/`fallback_model.py`, 13-preset `triton_kernels.py`, `speculative_encode`, lazy telemetry, `graphs/` & `loops/` | `55/55` tests passing, zero quality degradation |
| **v0.2.2** | `triton_fused_lexico_sdpa` (Split-K GQA zero-HBM FlashDecoding), `CUDAGraphDecodeRunner`, `StoikovKVCache(use_speculative_encode=True)`, `stoikov-inference/` + `shared/` service layer, 6-handbook technical guide | All unit tests (`65/65`) + live GPU parity & microbenchmarks + zero broken doc links |
| **v0.3.0 (Completed — Phase 3)** | `src/stoikov_kv/qwen_engine.py` (`stoikov_native_v4_triton_cg`: fused Triton ragged GQA + bucketed CUDA Graphs), `src/stoikov_kv/vllm_connector.py` (native `vLLM 0.27.1` V1 async connector), `src/stoikov_kv/event_bus.py` (Zero-JVM Kafka-style WAL + Redpanda adapter + multi-hardware `HardwareProbe`), `server/routes/otel.py` + Next.js OpenTelemetry Multi-Node Control Plane, bounded prefill decay floor (`min=0.35`), **Handbook 07: The Mathematical Architecture** | `max_err=0.000244`, `369.4 tok/s` AC, `9.4 ms` p50 TTFT, `15.8/17.0/17.5 ms` ITL, `100%` Goodput at `1×`/`3×`, `85%` KV saved; `vllm_stoikov_plugin` `370.3 tok/s` (`98.9%` of vLLM FP8); 7B `multi_fact_qa` `100.0%`; real WikiText-103 PPL (`6.431 → 6.970`); `tests/test_event_bus.py` (`4/4`) + `npm run build` (`0` errors) |
| **Future (24GB+ Datacenter Hardware)** | Depth-2 custom `vLLM` `AttentionBackend` wrapping `triton_fused_lexico_sdpa`, INT4 Marlin/`torchao` weight-only GEMV, full `14.5 GB` NVFP4 MoE FFN for `Inkling-2-Mini`, multi-GPU Tensor Parallelism | Requires `torchao`/`flash_attn` + `24–80 GB` datacenter GPU (`L40S`/`A100`/`H100`) |
