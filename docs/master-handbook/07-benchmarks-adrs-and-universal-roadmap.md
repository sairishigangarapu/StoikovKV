# 07 — Verified Benchmarks, ADRs, Security Matrix & Universal/Kafka Roadmap

> **Navigation:** [Master Index](./README.md) | **Prev:** [06 — Serving, Runtime & Frontend Code](./06-serving-runtime-and-frontend-code.md)
> **Companion Ledgers:** [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](../benchmarks/01_BENCHMARK_NUMBERS.md) · [`docs/benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](../benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md) · [Handbook 06 — Benchmarks, Decisions & Limitations](../handbooks/06-project-specific-engineering/benchmarks-decisions-and-limitations.md) · [Handbook 07 — The Mathematical Architecture](../handbooks/07-mathematical-architecture/README.md)

This chapter consolidates all unspoofed empirical benchmarks on real pretrained models, live Triton GPU kernels, and native `vLLM 0.27.1` parity, the Architecture Decision Records (ADRs) behind StoikovKV's design, the defense-in-depth security matrix, genuine local hardware boundaries, and the **Universal Plug-and-Play Engine (`ModelRegistry` + `KernelRegistry`)** and implemented **Zero-JVM Kafka-style `TopicBroker`** (`src/stoikov_kv/event_bus.py`).

---

## 1. Verified Unspoofed Empirical Benchmarks (`RTX 4060 Laptop`, `sm_89`)

**Hardware & Software Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` GDDR6, `256 GB/s` peak BW, `24` SMs), CUDA `13.0`, PyTorch `2.12.0+cu130`, Triton `3.7.0`, `bitsandbytes 0.50.2`, **`vLLM 0.27.1`** (`/tmp/venv-vllm`). Full regression suite: **`71/71` tests passing (`100%`)** as of `2026-12-05`.

### 1.0 Native `vLLM 0.27.1` Parity & Continuous Batching Benchmark (`AC`, `3×` Bursty Traffic)
Full ledger in [`docs/benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](../benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md):

| Engine (`AC`, `3×` Bursty) | Throughput (`tok/s`) | TTFT `p50 / p95 / p99` (ms) | ITL `p50 / p95 / p99` (ms) | SLO Goodput (`1×` / `3×`) | KV Saved | Cost (`$/1M`) |
|---|---:|---:|---:|---:|---:|---:|
| **`stoikov_native_v4_triton_cg`** (`qwen_engine.py`) | **`369.4`** (`99.4%` FP16) | **`9.4` / `302.7` / `366.1`** | **`15.8` / `17.0` / `17.5`** | **`100.0%` / `100.0%`** | **`85.0%`** | `$0.226` |
| **`vllm_stoikov_plugin`** (`vllm_connector.py`) | **`370.3`** (`98.9%` FP8) | — | — | `100.0%` / **`95.8%`** | **`84.5%`** (compressed tier) | `$0.225` |
| **`vllm_fp16`** (`vLLM 0.27.1` native) | `371.6` | `50.3` / `389.8` / — | — / `20.7` / `23.0` | `100.0%` / `100.0%` | `0.0%` | `$0.224` |
| **`vllm_fp8`** (`vLLM 0.27.1` native) | `374.6` | `44.1` / `399.8` / — | — / `15.6` / `16.6` | `100.0%` / `100.0%` | `50.0%` | `$0.222` |

- **Real Pretrained Quality (`WikiText-103`, `multi_fact_qa`, `LongBench`):**
  - `Qwen2.5-1.5B` WikiText-103 PPL: `8.827 → 9.368` (`+0.54`, `64%` KV saved; Standalone H2O `9.940`, Standalone Lexico `12.170`).
  - `Qwen2.5-7B` WikiText-103 PPL: `6.431 → 6.970` (`+0.54`, `64%` KV saved; Standalone H2O `7.506`).
  - `multi_fact_qa` (512–2K) & `LongBench` (2K): **`100.0%`** on both `Qwen2.5-1.5B` and `Qwen2.5-7B` (7B `multi_fact_qa` closed from `43.8% → 100.0%` via the bounded prefill decay floor `min=0.35` in `cache.py:L1256–L1264`).

### 1.1 Real `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, 100% CUDA GPU)
Evaluated with `339/339` real weight tensors, chunked `1024`-token prefill + `logits_to_keep=1`, and unseen vault passkey `73918` across 4 depths:

| Policy (`Qwen2.5-7B-Instruct` NF4) | 4-Depth NIAH (`73918`) | 2K KV (`2,112` tok) | 4K KV (`4,160` tok) | 4K KV Savings | Decode (`tok/s`, Battery `13.9 W` / AC TDP) |
|---|---:|---:|---:|---:|---:|
| **Full FP16** | **4/4 (100.0%)** | `115.50 MB` | `227.50 MB` | `0.0%` | `19.96` / **`38.63`** |
| **Standalone H2O** | `0/4` (`0.0%` FAIL) | `20.78 MB` | `37.62 MB` | `83.46%` | `20.41` / `38.97` |
| **Standalone Lexico** | `0/4` (`0.0%` FAIL) | `25.38 MB` | `47.25 MB` | `79.23%` | `17.10` / `35.10` |
| **StoikovKV Hybrid** | **4/4 (100.0% PASS)** | **`26.21 MB`** (`77.30%`) | **`38.58 MB`** | **`83.04%` (`5.90×`)** | `14.89–18.60` / **`36.85`** (`95.4%` FP16) |

### 1.2 External Paul Graham Essays Audit Across `1.5B`, `3B`, and `7B` (~21% Equalized KV Budget)

| Real Pretrained Model | Full FP16 NIAH | Standalone H2O | SnapKV | KIVI-2bit | Standalone Lexico | **StoikovKV Hybrid** |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-1.5B-Instruct`** ($N=20$) | `20/20` (`100%`) | `0/20` (`0%`) | `12/20` (`60%`) | `0/20` (`0%`) | `5/20` (`25%`) | **`17/20` (`85.0%`, cos `0.9351`)** |
| **`Qwen/Qwen2.5-3B-Instruct`** ($N=16$) | `16/16` (`100%`) | `0/16` (`0%`) | `16/16` (`100%`, cos `0.7161`) | `1/16` (`6.2%`) | `5/16` (`31.2%`) | **`16/16` (`100.0%`, cos `0.9371`)** |
| **`Qwen/Qwen2.5-7B-Instruct`** ($N=16$) | `16/16` (`100%`) | `0/16` (`0%`) | `16/16` (`100%`, cos `0.7729`) | — | — | **`16/16` (`100.0%`, cos `0.8926`)** |

### 1.3 Real-Weights `Inkling-2-Mini` (`24 → 48` Looped GQA, `384` KV Heads/Token, `0.87 GB` VRAM)

| Benchmark Track | Full FP16 | StoikovKV + Matryoshka | Verified Gain | KV Savings | Target Accept $\alpha$ |
|---|---:|---:|---:|---:|---:|
| **Code Gen (`gamma_spec=6`, AC FastAPI UI)** | `72.89 tok/s` | **`240.36 tok/s`** | **`3.30×`** | `49.26%` (CLI) | **`100.0%`** |
| **Code Gen (`gamma_spec=6`, AC CLI)** | `71.68 tok/s` | **`180.99 tok/s`** | **`2.53×`** | **`49.26%`** | **`100.0%`** |
| **Code Gen (`gamma_spec=6`, `13.9 W` Battery)** | `38.53 tok/s` | **`92.41 tok/s`** | **`2.40×`** (`−58.3%` lat) | **`40.05%`** | **`100.0%`** |
| **2K Non-Speculative Context Compression** | `395.81 MB` | **`88.82 MB`** (`0.9837` cos) | — | **`77.6%` (`4.46×`)** | N/A |
| **OOD Unseen Filler (8 GB Ridge Bridge)** | `34.51 tok/s` | `17.69 tok/s` *(OOD caveat)* | `0.51×` | **`65.16%`** | `10.99%` *(needs 32 GB+ MoE)* |

### 1.4 Live Triton GPU Kernels, `Inkling` Decode Fusion & HiKVP / Atlas (`2026-11-30` → `2026-12-02`)

| Kernel / Subsystem | Baseline | StoikovKV Result | Verified Gain / Parity |
|---|---:|---:|---|
| **`_fused_write_probe_kernel` (64-tok deferred)** | `15.327 ms` eager | **`0.060 ms`** Triton | **`254.04×`** speedup (`288.85×` AC) |
| **`_lexico_reconstruct_kernel` (`16K`)** | `2.500 ms` (`268.12 MB` temp) | **`0.095 ms`** (`8.00 MB` temp) | **`26.20×`** speedup, **`33.5×`** less temp VRAM, `1.0000000` cos |
| **`_fused_kv_materialize_kernel` (`4K, H=8`)** | `3.230 ms` eager | **`0.201 ms`** Triton | **`16.09×`** speedup, `max_err = 0.0` |
| **`_fused_lexico_sdpa_kernel` v2 (`4K` / `16K`)** | v1 `1.339` / `4.616 ms` | **`0.207` / `0.609 ms`** | **`6.47×`–`7.58×`** faster, **`26.3×`–`94.0×`** less temp VRAM (`0.36` vs `33.85 MB`), `max_err = 0.000061` |
| **48× `F.rms_norm` (`Inkling2LoopForCausalLM`)** | `2.024 ms` eager 5-op | **`0.295 ms`** fused | **`6.86×`** speedup (`−1.73 ms/tok`) |
| **48× Packed `W_QKVG` (`Inkling2LoopForCausalLM`)** | `7.750 ms` (4 GEMVs/layer) | **`6.388 ms`** (1 GEMV/layer) | **`1.21×`** speedup (`−1.36 ms/tok`), **0 extra VRAM** |
| **`ElasticLexicoCodec.speculative_encode` (`tau=0.45`)** | `17.39 ms` Full LS | **`11.18 ms`** (`50%` exit) | **`1.56×`** faster, `+0.012` to `+0.050` cosine over 1-step Ridge |
| **HiKVP Paged Pool (`2K → 32K`)** | Linear VRAM growth | **`258.0 KiB`** flat GPU LRU | **`0.79%`** GPU/CPU at `32K`, `100%` recall, `100%` hit rate, `0` Draft PCIe transfers |
| **MeMo `AtlasMemoryBank` KG2KV (`64` triples)** | — | Build `71.39 ms`, 5-step RectAttn `203.31 ms` | Inverse `Port 8443` entity surfaced = **`True`** |
| **10,000-Draw Speculative Distribution Audit (`Qwen2.5-1.5B`)** | i.i.d. Ref. $\text{TVD}=0.0128$ | `m=4`: $\text{TVD}=0.0096$ ($p=0.4823$); `m=8`: $\text{TVD}=0.0080$ ($p=0.9980$) | Analytical marginal error `2.8e-17`–`6.2e-17` (mathematically lossless) |

---

## 2. Architecture Decision Records (ADRs)

| ADR | Decision | Root Cause & Empirical Justification |
|---|---|---|
| **ADR-01** | **Clamp `dyn_gamma <= gamma_spec`** in `matryoshka_spec.py` | Expanding `dyn_gamma > gamma_spec` cold-dispatched unseen cuBLAS/SDPA shapes and collapsed Inkling speedup from `3.2× → 1.29×`. Strict clamping restored **`3.30×` (`240.36 tok/s`)**. |
| **ADR-02** | **Unified Shared-Storage Slabs & `O(1)` `crop()`** in `cache.py` | Eliminated per-token `torch.cat` allocations (`+55%–+77%` 28L GQA decode throughput) and made speculative rollback a zero-copy slice pointer decrement. |
| **ADR-03** | **Chunked `1024`-Token Prefill + `logits_to_keep=1`** | Unchunked `[1, 4096, 152064]` FP16 logits consume `1.16 GiB`, triggering OOM on `8,188 MiB` VRAM during 4K `Qwen2.5-7B` prefill. |
| **ADR-04** | **Lazy-on-Read Telemetry (`_telemetry_dirty`)** | Eliminated per-step Python byte-counting loops from the decode hot path (`0.00 ms` monitoring overhead) with exact byte accounting on read. |
| **ADR-05** | **Zero-Copy Packed `W_QKVG` with Hook Fallback** in `inkling_engine.py` | Delivers `4×` fewer attention GEMV launches (`192 → 48` per token, `1.21×` faster) with zero extra VRAM via strided views, while automatically falling back when forward hooks are active during calibration. |
| **ADR-06** | **Dual Decode Path: Split-K Fused Lexico SDPA + Materialize** | Split-K + GQA-Group + FP16 Tensor Core `_fused_lexico_sdpa_kernel` v2 achieves `0.609 ms` at `16K` with **`94.0×` less transient VRAM** (`0.36 MB` vs `33.85 MB`), while retaining `triton_fused_kv_lexico_materialize` for drop-in HuggingFace `past_key_values` compatibility. |

---

## 3. Defense-in-Depth Security Matrix (`src/stoikov_kv/_security.py` & `server/main.py`)

| Threat Vector (CWE) | Control Implemented | Source Location |
|---|---|---|
| **Arbitrary Pickle RCE (CWE-502)** | `safe_torch_load()` enforces `weights_only=True` and `MAX_CHECKPOINT_BYTES = 4 GiB`. | `src/stoikov_kv/_security.py` |
| **TOCTOU Symlink Swap (CWE-367)** | `O_NOFOLLOW` file-descriptor pinning before reading checkpoints or artifacts. | `src/stoikov_kv/_security.py` |
| **Path Traversal (CWE-22)** | `validate_safe_path()` resolves canonical paths and rejects escapes outside allowed roots. | `src/stoikov_kv/_security.py` |
| **`/tmp` `.so` Hijacking (CWE-377/379)** | `ensure_secure_triton_cache_dir()` creates per-UID `0o700` directories for Triton & Matplotlib caches. | `src/stoikov_kv/_security.py` |
| **Partial / Race File Writes** | `secure_atomic_write_bytes()` uses `mkstemp` (`0o600`) + `fsync` + atomic `os.replace`. | `src/stoikov_kv/_security.py` |
| **DNS Rebinding & CSRF** | `SecurityGuardASGIMiddleware` validates loopback `Host` headers and `Origin` allowlists. | `server/main.py` |
| **DoS / Oversized Payloads** | Streaming chunked body byte limits returning HTTP `413`; typed client timeout & bounded response parsing in `frontend/src/lib/otelApi.ts`. | `server/main.py`, `frontend/src/lib/otelApi.ts` |
| **Timing Attacks on Auth** | Constant-time `hmac.compare_digest` API key verification across `server/`, `src/stoikov_kv/server.py`, and `stoikov-inference/`. | `server/main.py`, `stoikov-inference/.../service.py` |
| **Prompt Role Injection** | Control-token & chat-role boundary sanitization on incoming user prompts. | `src/stoikov_kv/server.py`, `server/routes/generate.py` |

---

## 4. Genuine Local Hardware Limitations

1. **Battery Power-Cap Throttling (`13.9–15.45 W` vs. `65–115 W` AC TDP):** Unplugged operation cuts `Qwen2.5-7B` throughput by `~2×` (`18.6` vs. `36.85 tok/s`) and `Inkling-2-Mini` by `~2.6×` (`92.41` vs. `240.36 tok/s`).
2. **8 GB VRAM & `0 B` Swap:** Prevents simultaneous residency of two 7B/1.5B models (`T-03` dual-model 7B speculation) and prevents loading `Inkling-2-Mini`'s full `14.5 GB` NVFP4 128-expert MoE FFN (`32 GB+` VRAM required; bridged locally by the FP64 Ridge readout, which exhibits `10.99%` draft acceptance on OOD unseen filler).
3. **GDDR6 Bandwidth Ceiling (`256 GB/s`) & Missing Marlin/torchao:** Streaming `~4.5 GB` of 4-bit 7B weights at `90 tok/s` physically requires $\ge 405\text{ GB/s}$ sustained bandwidth — exceeding the RTX 4060 Laptop's `256 GB/s` theoretical peak. Reaching `90+ tok/s` on 7B requires higher-bandwidth GPUs (RTX 4090 `1,008 GB/s`, H100 `3,350 GB/s`) or Marlin/FP8 Tensor Core GEMV + a tiny draft model.

---

## 5. Universal Plug-and-Play Engine & Apache Kafka-Style `TopicBroker` Blueprint

To scale StoikovKV cleanly from a single-GPU research engine into a multi-model, multi-accelerator, horizontally scalable serving platform without modifying core cache logic, the next architecture introduces three clean Service Provider Interfaces (SPIs):

```mermaid
flowchart TB
    subgraph Producers["Ingress & Control Producers"]
        API["FastAPI / gRPC Gateway"]
        MON["ResourceSnapshot & Telemetry"]
    end

    subgraph Broker["Kafka-Style TopicBroker SPI (InProcessTopicBroker | aiokafka / Redpanda)"]
        T1["Topic: inference.requests\nPartition Key: session_id\n(Guarantees Prefix KV Cache Affinity!)"]
        T2["Topic: inference.tokens\nPartition Key: request_id\n(SSE / WebSocket Fan-Out)"]
        T3["Topic: kv.telemetry & recovery.events\n(Observability, Audit & Alerting)"]
    end

    subgraph Engine["Universal Plug-and-Play Engine"]
        MR["ModelRegistry (ModelAdapter SPI)\nQwen/Llama/Mistral/Gemma | Inkling2Loop | Fallback"]
        KR["KernelRegistry (KernelBackend SPI)\nTriton CUDA | PyTorch SDPA | Marlin/ROCm/MLX\n(Bound once at init -> 0.00 ms hot-path dispatch)"]
        KVC["StoikovKVCache + OnlineRegimeChangeController"]
    end

    API --> T1
    MON --> T3
    T1 -->|"Consumer Group (1 worker/GPU)"| MR
    MR <--> KR
    MR <--> KVC
    MR --> T2
    KVC --> T3
```

### 5.1 `ModelRegistry` (`ModelAdapter` SPI)
Unifies HuggingFace `CausalLM` (`Qwen`, `Llama`, `Mistral`, `Gemma`), looped architectures (`Inkling2LoopForCausalLM`), and synthetic test models (`FallbackQwen2ForCausalLM`) behind one registration contract:
- `can_handle(model_id_or_config) -> bool`
- `load(config) -> (model, tokenizer)`
- `prepare_for_inference(model)` (e.g., `pack_qkvg_weights()`, `torch.compile`, CUDA Graph capture)
- `supports_draft_shortcut() -> bool` (advertises pre-loop or early-exit Matryoshka draft capability)

### 5.2 `KernelRegistry` (`KernelBackend` SPI)
Decouples `StoikovKVCache` from hardware-specific kernel imports by binding the optimal backend **once at initialization** (`0.00 ms` per-step dispatch overhead):
- `triton_cuda`: `_fused_write_probe_kernel`, `_lexico_reconstruct_kernel`, `_fused_kv_materialize_kernel`, `_fused_lexico_sdpa_kernel` v2 (Split-K + GQA-Group + Tensor Core).
- `pytorch_sdpa`: Vectorized portable fallback for CPU / Intel XPU / MPS.
- `future_backends`: Drop-in slots for `Marlin` / `torchao` INT4 GEMV, `ROCm` Wave64 Triton, and `Apple MLX`.

### 5.3 Zero-JVM Kafka-Style `TopicBroker` (**Implemented in `src/stoikov_kv/event_bus.py`**)
- **Implemented Local Zero-Dependency Mode (`TopicBroker` in `src/stoikov_kv/event_bus.py`, `tests/test_event_bus.py` `4/4` PASS):** Provides partitioned ring-buffered topics, monotonic offsets, FNV-1a key hashing (`hash(session_id) % P`), optional JSONL write-ahead log (WAL), and consumer-group replay inside a single Python process with zero JVM overhead. Powers `server/routes/otel.py` and the Next.js OpenTelemetry Multi-Node Control Plane (`frontend/src/`).
- **Distributed Scale-Out Mode (`KafkaTopicBroker` via `aiokafka` / Redpanda — Planned):** Drop-in replacement where:
  - `inference.requests` is partitioned by `session_id`, **automatically routing multi-turn requests to the exact GPU worker holding that session's warm prefix KV cache**.
  - `inference.tokens` streams generated tokens asynchronously to any number of SSE/WebSocket gateways.
  - `kv.telemetry` and `recovery.events` decouple observability (OpenTelemetry Control Plane, Prometheus, audit logs) completely from the inference hot path.
