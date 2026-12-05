# 01 — System Architecture & End-to-End Data Flows

> **Navigation:** [Master Index](./README.md) | **Next:** [02 — Quantitative Microstructure Algorithms](./02-quantitative-microstructure-algorithms.md)
> **Companion Handbooks:** [02 — LLM Inference Engineering](../handbooks/02-llm-inference-engineering/README.md) · [06 — Architecture & Implementation](../handbooks/06-project-specific-engineering/architecture-and-implementation.md)

This chapter documents the complete end-to-end architecture of **StoikovKV** across all runtime layers: the interactive Next.js dashboard and FastAPI serving stack (`frontend/src/`, `server/`), the standalone `stoikov-inference/` 24/7 microservice, the core `src/stoikov_kv/` heterogeneous KV-cache and GPU kernel engine, Matryoshka self-speculative decoding, HiKVP paged CPU/GPU offload, and MeMo Bidirectional KG2KV memory consolidation.

---

## 1. End-to-End Request & Serving Pipeline

Every inference request enters through one of three front doors — the **Next.js Telemetry Dashboard** (`frontend/src/`), the **CLI** (`src/stoikov_kv/cli.py`), or the **24/7 Production Inference Service** (`stoikov-inference/`) — and converges on `StoikovInferenceEngine` + `StoikovKVCache`.

```mermaid
flowchart TB
    subgraph Clients["1. Client & Control Plane"]
        UI["Next.js OpenTelemetry Control Plane\n(ClusterOverviewBar, NodeFleetGrid,\nInferenceSLOCharts, TraceSpanTable)"]
        CLI["stoikov-kv CLI\n(src/stoikov_kv/cli.py)"]
        HTTP["External HTTP/SSE Clients"]
    end

    subgraph Security["2. Defense-in-Depth Ingress"]
        SG["SecurityGuardASGIMiddleware\n(DNS-rebinding Host check, CSRF Origin,\n413 body cap, constant-time API key)"]
    end

    subgraph Serving["3. Serving, Telemetry & Event Bus Layer"]
        FA["FastAPI Serving & OTel API\n(server/main.py + routes/generate.py + routes/otel.py)\n/api/v1/generate, /compare, /metrics, /otel/*"]
        SI["stoikov-inference Service\n(service.py + worker.py + runtime.py)\nPOST /infer, POST /infer/stream (SSE)"]
        BUS["Zero-JVM Unified Event Bus\n(src/stoikov_kv/event_bus.py)\nTopicBroker + WAL + OTel Spans"]
        LOCK["fcntl.flock Residency Lock +\nRecoveryController + is_oom_error Ladder"]
    end

    subgraph Engine["4. Core StoikovKV Inference Engine"]
        SIE["StoikovInferenceEngine\n(src/stoikov_kv/server.py)"]
        QEN["StoikovQwenContinuousEngine\n(src/stoikov_kv/qwen_engine.py)\nRagged GQA FlashDecoding + Bucketed CUDA Graphs"]
        VLLM["StoikovVLLMConnector\n(src/stoikov_kv/vllm_connector.py)\nvLLM 0.27.1 V1 Async CUDA Stream Offload"]
        MAT["MatryoshkaSpeculativeDecoder\n(matryoshka_spec.py)\nDraft m=4 / Verify s=16 / O(1) crop"]
        MODEL["Model Backend\nQwen2ForCausalLM (NF4/FP16) |\nInkling2LoopForCausalLM (48L Looped GQA) |\nFallbackGQACausalLM"]
    end

    subgraph Cache["5. 3-Tier Heterogeneous KV-Cache & Kernels"]
        KVC["StoikovKVCache (cache.py)\nUnified Shared-Storage Slabs + Bounded Decay Floor"]
        CTRL["OnlineRegimeChangeController (controller.py)\nAvellaneda-Stoikov + GLFT + AC + Hawkes + VPIN"]
        LEX["ElasticLexicoCodec (elastic_lexico.py)\n1-Step Ridge + Speculative Cholesky (s=16)"]
        TRI["Triton GPU Kernels (triton_kernels.py)\n13-Preset Hardware Dispatch\n5 Fused Kernels + Ragged GQA FlashDecoding"]
        HIKVP["HiKVP + MeMo Atlas\n(hikvp.py, atlas_memory.py)\nPaged CPU/GPU LRU + KG2KV RectAttn"]
    end

    UI --> SG
    HTTP --> SG
    SG --> FA
    SG --> SI
    CLI --> SIE
    FA --> SIE
    FA <--> BUS
    SI --> LOCK --> SIE
    SI --> BUS
    SIE --> MAT --> MODEL
    SIE --> QEN
    SIE --> VLLM
    QEN <--> KVC
    VLLM <--> KVC
    MODEL <--> KVC
    KVC <--> CTRL
    KVC <--> LEX
    KVC <--> TRI
    KVC <--> HIKVP
```

### Module Responsibility Boundaries

| Layer | Package / Path | Primary Responsibilities |
|---|---|---|
| **Control Plane UI** | `frontend/src/` | OpenTelemetry Multi-Node Control Plane (`otelApi.ts`, `ClusterOverviewBar.tsx`, `NodeFleetGrid.tsx`, `InferenceSLOCharts.tsx`, `TraceSpanTable.tsx`, `page.tsx`) monitoring cluster goodput, TTFT/ITL SLOs, KV compression ratios, and live OTel trace spans. |
| **Serving & OTel API** | `server/` | FastAPI app with `SecurityGuardASGIMiddleware`, session-scoped `CacheManager`, `ModelLoader`, SSE `/api/v1/generate`, `/api/v1/compare`, and OpenTelemetry endpoints (`server/routes/otel.py`: `/api/v1/otel/cluster`, `/traces`, `/spans`, `/ingest`). |
| **24/7 Microservice** | `stoikov-inference/` | Single-GPU residency lock (`fcntl`), bounded worker queue, OOM fallback ladder (`OomLadder`), health/metrics probes, crash recovery (`RecoveryManager`), and async SSE `POST /infer/stream`. |
| **Shared Contracts** | `shared/stoikov_shared/` | Pydantic inference contracts (`InferenceRequest`, `InferenceResponse`, `HealthResponse`, `ServiceEvent`), env-overridable `InferenceSettings` / `ModelLifecycleSettings` / `ResourceSettings`, structured JSON logging, and UTC time helpers. |
| **Core KV Engine** | `src/stoikov_kv/` | `StoikovKVCache` (3-tier routing + unified slabs + bounded prefill decay floor), `OnlineRegimeChangeController`, `calibration.py` (offline $U_Q$ + head roles + dictionary), `ElasticLexicoCodec`, `triton_kernels.py`, `qwen_engine.py` (Option A native Triton + CUDA-Graph engine), `vllm_connector.py` (Option B native `vLLM 0.27.1` V1 connector), `event_bus.py` (Zero-JVM Kafka-style `TopicBroker`), `MatryoshkaSpeculativeDecoder`, `Inkling2LoopForCausalLM`, `HiKVP`, `AtlasMemoryBank`, `artifacts.py`, `_security.py`. |

---

## 2. Prefill vs. Unified-Slab Decode Data Flow

A foundational design choice in StoikovKV is separating **compute-bound prefill** from **memory-bandwidth-bound decode**, and eliminating per-token `torch.cat` allocations via **unified shared-storage slabs** (`_bind_unified_slab` in `src/stoikov_kv/cache.py`).

```mermaid
flowchart LR
    subgraph Input["Incoming Layer (K_new, V_new)"]
        KV_IN["K_new, V_new\n[B, H_kv, T_new, D]"]
    end

    subgraph Routing["Static Offline Head-Role Router (calibration.py)"]
        R0["ROLE_RETRIEVAL_FP16 (~5%)\nExact Lossless FP16"]
        R1["ROLE_PEAKED_H2O (~85%)\nHeavy-Hitter + Sink + Recent"]
        R2["ROLE_DIFFUSE_LEXICO (~10%)\nSparse Dictionary (3s+2 B/vec)"]
    end

    subgraph Slab["Unified Shared-Storage Slab (Zero-Copy Decode)"]
        BIND["k_slab, v_slab: [B, H_kv, cap, D]\nPre-allocated contiguous FP16 arena"]
        PTR["In-place slice write:\nk_slab[:, :, pos:pos+T_new] = K_new\nO(1) pointer advance (0 torch.cat)"]
    end

    subgraph Deferred["Batch-Deferred Write Probe & Controller"]
        BUF["Pending Decode Buffer\n(flushes every 64 tokens)"]
        PROBE["_fused_write_probe_kernel\nscore = sigmoid((K·U_Q)[0]) * ||K·U_Q||_2 * ||V||_2"]
        CTRL_UP["OnlineRegimeChangeController\nUpdates q_t, VPIN, kappa_t, beta_t, keep_ratio_t"]
    end

    KV_IN --> R0 & R1 & R2
    R0 --> BIND
    R1 --> BIND
    R2 -->|"Prefill: ElasticLexicoCodec.encode\nDecode: append to slab, compress on flush"| BIND
    BIND --> PTR
    PTR --> BUF --> PROBE --> CTRL_UP
    CTRL_UP -->|"Evict low-score H2O slots\nApply beta_t decay on toxic shift"| R1
```

### Prefill Path (`T_new > 1`)
1. **Chunked Prefill Guard (ADR-03):** For long contexts (e.g., 4K tokens on 8 GB VRAM with `Qwen2.5-7B-Instruct`), prefill is sliced into `1024`-token chunks with `logits_to_keep=1` so the `[1, 4096, 152064]` FP16 logits tensor (`1.16 GiB`) is never materialized all at once.
2. **Pre-RoPE Storage:** Keys are stored **pre-RoPE** (or unrotated before dictionary encoding) for Lexico heads so dictionary atoms remain position-invariant; half-split RoPE is fused on the fly during Triton reconstruction (`_lexico_reconstruct_kernel` / `_fused_kv_materialize_kernel`).
3. **Role-Specific Ingestion:**
   - `ROLE_RETRIEVAL_FP16` (`role == 0`): Stored verbatim in FP16 with zero eviction or compression — guarantees `100%` passkey/needle recall.
   - `ROLE_PEAKED_H2O` (`role == 1`): Scored via the write-time subspace probe `triton_fused_write_probe`, retaining attention sinks (`0..3`), a recent sliding window, and top-`keep_ratio_t` heavy hitters.
   - `ROLE_DIFFUSE_LEXICO` (`role == 2`): Compressed into `(indices: int16/uint8, values: int8, scales: fp16)` at `3s + 2` bytes/vector (`50 B/vec` at `s = 16`, a `5.12×` reduction vs. `256 B` FP16).

### Decode Path (`T_new == 1`)
1. **Unified Slab Write:** New single-token `K, V` writes directly into pre-allocated contiguous slab views (`k_slab[:, :, pos:pos+1, :]`), eliminating Python list appends and `torch.cat` memory copies.
2. **64-Token Batch-Deferred Flush:** Rather than running subspace scoring, H2O eviction, and dictionary encoding on every single decode token, decode tokens accumulate in the slab tail and flush every 64 tokens via a single `_fused_write_probe_kernel` launch (`254.04×` faster than per-token eager scoring).
3. **Lazy Telemetry (`_telemetry_dirty`):** Exact byte counts (`compressed_bytes`, `physical_resident_bytes`, `memory_ratio`) are marked dirty on write and computed only when queried (`get_telemetry()`), keeping hot-path monitoring overhead at `0.00 ms`.

---

## 3. Matryoshka Self-Speculative Cycle & `O(1)` In-Slab `crop()`

`MatryoshkaSpeculativeDecoder` (`src/stoikov_kv/matryoshka_spec.py`) exploits two properties simultaneously:
1. **Matryoshka Atom Prefixing:** In Lexico heads, the `s = 16` sparse dictionary atoms are sorted by descending coefficient magnitude. Drafting reads only the top `m = 4` atoms (`14 B/vec`), while verification reads all `s = 16` atoms (`50 B/vec`).
2. **Pre-Loop Draft Shortcut (Inkling-2-Mini):** For `Inkling2LoopForCausalLM` (24 physical layers looped twice to 48 logical passes), the draft phase executes only the **6-layer pre-loop prefix** (`draft_layers=6`), then verifies all `gamma_spec + 1` tokens in a single parallel 48-pass forward call.

```mermaid
sequenceDiagram
    participant Dec as MatryoshkaSpeculativeDecoder
    participant Cache as StoikovKVCache (Unified Slabs)
    participant Model as Target Model (Qwen / Inkling 48L)

    Note over Dec,Cache: Save checkpoint: prev_len = cache.get_seq_length()
    Dec->>Cache: set_speculative_mode("draft", active_atoms=m=4)

    loop k = 1 .. dyn_gamma (clamped: dyn_gamma <= gamma_spec)
        Dec->>Model: Forward 1 token (6L prefix for Inkling, or m=4 atoms for Qwen)
        Model->>Cache: O(1) in-slab append at pos = prev_len + k - 1
        Model-->>Dec: Draft distribution q_k, sampled token x_k
    end

    Note over Dec,Cache: Rollback draft KV state in O(1) (0 tensor copies)
    Dec->>Cache: crop(prev_len) [pointer decrement only]
    Dec->>Cache: set_speculative_mode("verify", active_atoms=s=16)

    Dec->>Model: Single batched parallel verify of [x_0, x_1, ..., x_{dyn_gamma}]
    Model->>Cache: Write verified KV for all dyn_gamma + 1 positions
    Model-->>Dec: Target distributions p_1 .. p_{dyn_gamma + 1}

    Note over Dec: Strict Leviathan et al. (2023) rejection sampling
    alt All dyn_gamma tokens accepted
        Dec->>Dec: Emit all dyn_gamma tokens + bonus token from p_{dyn_gamma + 1}
        Note over Cache: Cache already holds exact length prev_len + dyn_gamma + 1
    else First rejection at index j
        Dec->>Dec: Resample x_j* ~ norm(max(0, p_j - q_j))
        Dec->>Cache: O(1) crop(prev_len + j + 1)
    end
```

### Shape-Stability Invariant (ADR-01)
`dyn_gamma` is dynamically adapted from the EMA acceptance rate $\hat{\alpha}$, **but strictly clamped to `dyn_gamma <= gamma_spec`**. Allowing `dyn_gamma` to expand beyond `gamma_spec` triggers cold cuBLAS/SDPA kernel dispatches for unseen sequence lengths, which empirically collapsed Inkling speedup from `3.2×` down to `1.29×`. Clamping `max_dyn_gamma = gamma_spec` restores **`3.30×` (`240.36 tok/s`)**.

---

## 4. HiKVP Paged CPU/GPU Offload & MeMo Bidirectional KG2KV

For ultra-long contexts (`32K+` tokens) and structured external memory, StoikovKV pairs two complementary subsystems:

```mermaid
flowchart TB
    subgraph HiKVP["HiKVP Hierarchical Paged KV Pool (src/stoikov_kv/hikvp.py)"]
        CPU_POOL["Pinned CPU RAM Pool\nFixed-size KV pages (page_size=64)\nHolds 32K+ tokens with 0 VRAM growth"]
        DMA["Async CUDA Copy Stream\nOverlaps PCIe H2D prefetch with compute"]
        GPU_LRU["Flat GPU LRU Page Cache\n258.0 KiB flat footprint (0.79% GPU/CPU at 32K)\n0 Draft PCIe transfers"]
    end

    subgraph MeMo["MeMo Bidirectional KG2KV Atlas (src/stoikov_kv/atlas_memory.py)"]
        DOCS["Raw Documents & Knowledge Triples\n(Subject, Relation, Object)"]
        FWD["Forward Pass Encoding\nSubject -> Relation -> Object"]
        REV["Inverse Pass Encoding (arXiv:2605.15156)\nObject -> Inverse-Relation -> Subject"]
        BANK["AtlasMemoryBank\nConsolidated KV Memory Blocks"]
        RECT["Bidirectional Rectangular Attention\nQuery attends over [Prompt KV || Atlas KG2KV]"]
    end

    CPU_POOL -->|"Async Prefetch"| DMA --> GPU_LRU
    DOCS --> FWD & REV --> BANK --> RECT
    GPU_LRU --> RECT
```

- **HiKVP (`src/stoikov_kv/hikvp.py`):** Maintains a fixed-capacity GPU LRU page table (`258.0 KiB` flat across `2K → 32K` tokens in `bench_hikvp_atlas.py`, `100%` hit rate, `100%` recall) backed by pinned host memory and asynchronous CUDA stream DMA. Draft steps reuse resident GPU pages with zero PCIe stalls.
- **MeMo Bidirectional KG2KV (`src/stoikov_kv/atlas_memory.py`):** Implements zero-SFT consolidation of knowledge-graph triples in both forward (`Subject → Object`) and inverse (`Object → Subject`) directions into pre-computed KV blocks (`AtlasMemoryBank`). During inference, rectangular attention attends directly over concatenated `[Active KV || Consolidated KG2KV]`, enabling reverse-lookup queries (e.g., recovering the service name from `Port 8443`) without retraining.

---

## 5. 13-Preset Multi-Architecture Hardware Dispatch (`triton_kernels.py`)

`detect_hardware_profile()` and `select_kernel_config()` in `src/stoikov_kv/triton_kernels.py` inspect the active accelerator at initialization and select tile dimensions (`BLOCK_N`, `BLOCK_D`, `BLOCK_M`, `num_warps`, `num_stages`) from a 13-preset matrix covering consumer laptops, datacenter GPUs, AMD ROCm, Intel XPU, and CPU fallback:

```mermaid
flowchart LR
    DET["detect_hardware_profile()\nQuery torch.cuda / xpu / cpu"] --> DISP{"Accelerator & Compute Capability"}
    DISP -->|"CUDA sm_89\n(RTX 4060/4070/4080/4090, L4, L40S)"| ADA["Ada Lovelace Presets\n48 KB–100 KB SRAM/SM\nnum_stages=2..3, Split-K tuned"]
    DISP -->|"CUDA sm_80 / sm_86\n(A100, A10, RTX 3090)"| AMP["Ampere Presets\n164 KB SRAM (A100)\nnum_stages=3..4"]
    DISP -->|"CUDA sm_90 / sm_100 / sm_120\n(H100, H200, B200, RTX 5090)"| HOP["Hopper / Blackwell Presets\n228 KB SRAM, TMA-friendly tiles\nnum_stages=4..5, 8 warps"]
    DISP -->|"ROCm gfx942 (MI300X)"| ROC["CDNA3 Wave64 Presets\n64-lane wavefront alignment"]
    DISP -->|"Intel XPU (Arc / Ponte Vecchio)"| XPU["XPU Presets\nPyTorch SDPA + vectorized fallback"]
    DISP -->|"CPU / No Triton"| CPU["Pure PyTorch Vectorized Fallback\n100% numerical parity"]
```

---

## 6. `stoikov-inference/` 24/7 Residency Locking & OOM Recovery Ladder

On single-GPU hosts (such as an 8 GB RTX 4060 Laptop with `0 B` swap), concurrent model loads or transient VRAM spikes can trigger fatal CUDA OOMs. `stoikov-inference/stoikov_inference_service/` enforces strict single-GPU hygiene:

```mermaid
stateDiagram-v2
    [*] --> Idle: Service Boot (service.py)
    Idle --> AcquiringLock: Request arrives / Startup load
    AcquiringLock --> Resident: fcntl.flock(LOCK_EX) + _evict_peer_if_needed()
    Resident --> Executing: Bounded InferenceWorker Queue (max_concurrency=1)
    Executing --> Resident: Success (latency logged to deque(maxlen=512))
    Executing --> OomLadder: is_oom_error(exc) == True
    OomLadder --> RetryReduced: Step 1: empty_cache() + shrink max_new_tokens
    RetryReduced --> Executing: Retry (up to oom_retry_limit=2)
    OomLadder --> UnloadReload: Step 2: ModelRuntime.unload() + gc.collect() + reload
    UnloadReload --> Executing: Retry
    OomLadder --> DegradedError: Ladder exhausted -> HTTP 503 + ServiceEvent
    DegradedError --> Resident: RecoveryController.should_relax() cooldown
    Resident --> Idle: Idle unload timeout (idle_unload_s=600)
```

- **Residency Locking (`runtime.py`):** `ModelRuntime.load()` acquires an OS-level `fcntl.flock(LOCK_EX)` lockfile and calls `_evict_peer_if_needed()` so only one heavy model (`Qwen2.5-7B` or `Inkling-2-Mini`) is resident on the GPU at a time when `MODEL_SIMULTANEOUS_RESIDENCY=false`.
- **OOM Fallback Ladder (`runtime.py`, `recovery.py`, `worker.py`):** Catches CUDA OOMs deterministically via `is_oom_error()`, transitions `RecoveryController` through hysteresis-guarded states (`RecoveryState`), clears allocator caches, trims generation budgets, and records `RecoveryTransition` history without crashing the process.
- **Resource Telemetry & Streaming (`resources.py`, `service.py`, `worker.py`):** `snapshot()` captures live `ResourceSnapshot` RAM/VRAM/disk pressure; `build_app()` exposes both synchronous `POST /infer` and async Server-Sent Events `POST /infer/stream`, using `collections.deque(maxlen=512)` for `O(1)` latency tracking.
