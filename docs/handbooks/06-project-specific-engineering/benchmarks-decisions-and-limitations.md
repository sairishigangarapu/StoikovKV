# Benchmarks, Engineering Decisions, Limitations & Conceptual Extensions

> **Handbook 06 — Project-Specific Engineering** | Prerequisite: [Algorithms & GPU Kernels](./algorithms-and-gpu-kernels.md) · Companion Ledgers: [`01_BENCHMARK_NUMBERS.md`](../../benchmarks/01_BENCHMARK_NUMBERS.md) · [`03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md`](../../benchmarks/03_CLIENT_PROOF_AND_VLLM_BENCHMARK.md) · [Handbook 07: Mathematical Architecture](../07-mathematical-architecture/README.md)

---

## 1. Verified Unspoofed Empirical Benchmarks (Nov 29–30, 2026)

All measurements below were executed live on `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188 MiB` GDDR6, `sm_89`, `256 GB/s` peak BW), PyTorch `2.12.0+cu130`, Triton `3.7.0`, `bitsandbytes 0.50.2`.

### 1.1 Real `Qwen2.5-7B-Instruct` (4-bit NF4, 100% CUDA)
- **4-Depth Unseen Vault NIAH (4K context, chunked 1024-tok prefill + `logits_to_keep=1`):**
  - **StoikovKV Hybrid:** **`4/4` (`100%`)** exact needle recall
  - **Standalone H2O / Standalone Lexico:** `0/4` (`0%`)
- **4K KV-Cache Memory:** **`38.58 MB`** vs. `227.50 MB` Full FP16 (**`83.04%` saved, `5.90×` reduction**)
- **Real Pretrained Quality Regression Suite (`bench_real_quality_and_multifact.py`, after bounded prefill decay floor `min=0.35`):**
  - **WikiText-103 PPL:** `Qwen2.5-7B` `6.431 → 6.970` (`+0.54`, `64%` KV saved; beats Standalone H2O `7.506`); `Qwen2.5-1.5B` `8.827 → 9.368` (`+0.54`; beats H2O `9.940` & Lexico `12.170`)
  - **`multi_fact_qa` (512–2K):** **`100.0%`** on both `Qwen2.5-7B` *(closed from `43.8%`)* and `Qwen2.5-1.5B` *(vs `66.7%` H2O)*
  - **LongBench (2K):** **`100.0%`** on both `Qwen2.5-7B` and `Qwen2.5-1.5B`
- **Decode Throughput:** `14.89–18.60 tok/s` (`13.9 W` battery power cap); **`36.85 tok/s`** (AC wall TDP)

### 1.1b Concurrent `1×`/`3×` Bursty Trace: Native `vLLM 0.27.1` vs. `stoikov_native_v4_triton_cg` (`AC` Power, `Qwen2.5-1.5B`, `L≈1K`)
- **`vllm_fp16` (`3×`):** `371.6 tok/s`, `TTFT p50/p95 = 50.3 / 389.8 ms`, `ITL p95/p99 = 20.7 / 23.0 ms`, `100%` Goodput, `0.0%` KV saved (`$0.224/1M`)
- **`vllm_fp8` (`3×`):** `374.6 tok/s`, `TTFT p50/p95 = 44.1 / 399.8 ms`, `ITL p95/p99 = 15.6 / 16.6 ms`, `100%` Goodput, `50.0%` KV saved (`$0.222/1M`)
- **`vllm_stoikov_plugin` (`3×`, `vllm_connector.py`):** **`370.3 tok/s`** (`98.9%` of `vllm_fp8`), `95.8%` Goodput, **`84.5%` compressed tier saved** (`$0.225/1M`)
- **`stoikov_native_v4_triton_cg` (`3×`, `qwen_engine.py`, `max_err=0.000244`):** **`369.4 tok/s`** (`98.6%` of `vllm_fp8`), **`TTFT p50/p95 = 9.4 / 302.7 ms`** (**`4.7×` faster p50 TTFT**), **`ITL p50/p95/p99 = 15.8 / 17.0 / 17.5 ms`**, **`100.0%` Goodput** at both `1×` & `3×`, **`85.0%` KV saved** (`$0.226/1M`)

### 1.2 Real-Weights `Inkling-2-Mini` (48L Looped GQA, 6-Layer Draft Prefix)
- **Code Generation (`gamma_spec=6`, `100%` draft acceptance):**
  - Battery (`13.9 W`): **`92.41 tok/s`** (**`2.40×`** over Full FP16)
  - AC TDP (CLI): **`180.99 tok/s`** (**`2.53×`** over Full FP16)
  - AC TDP (Next.js + FastAPI `/api/v1/compare`): **`240.36 tok/s`** (**`3.30×`** over Full FP16)
- **2K KV-Cache Memory:** **`88.82 MB`** vs. `395.81 MB` Full FP16 (**`77.6%` saved**, `0.9837` logit cosine)
- **OOD Unseen Filler Caveat:** `10.99%` draft acceptance on out-of-distribution filler using the 8 GB FP64 Ridge readout bridge (full 14.5 GB NVFP4 128-expert MoE FFN requires `32 GB+` VRAM).

### 1.3 Live Triton Kernels & Bottleneck Remediation (`2026-11-30` → `2026-12-02`)
- **`_fused_kv_materialize_kernel`:** `16.09×` speedup (`3.230 → 0.201 ms`, `max_err = 0.0`)
- **`_fused_write_probe_kernel` (64-tok deferred):** `254.04×` speedup (`15.327 → 0.060 ms`)
- **`_lexico_reconstruct_kernel` (16K decode):** `26.20×` speedup, `33.5×` less temp VRAM
- **`speculative_encode` (`residual_threshold=0.45`):** `49.6%–50.0%` early exit, `+0.012` to `+0.050` cosine over 1-step Ridge, `1.56×` faster than full least-squares
- **`triton_fused_lexico_sdpa` v2 — Split-K + GQA-Group + FP16 Tensor Core MMA (`2026-12-02`, `H_q=28, H_kv=4, D=128, m=16`):**
  - `T = 4096`: v1 `1.339 ms` → **v2 `0.207 ms`** (**`6.47×` faster** than v1; `0.33 MB` scratch vs `8.69 MB` materialized KV = **`26.3×` less temp VRAM**; `max_err = 0.000061`)
  - `T = 16384`: v1 `4.616 ms` → **v2 `0.609 ms`** (**`7.58×` faster** than v1; `0.36 MB` scratch vs `33.85 MB` materialized KV = **`94.0×` less temp VRAM**; `max_err = 0.000061`)
- **`Inkling2LoopForCausalLM` Decode Fusion (`2026-12-02`, `B=1, T=1, D=2304`, 48 passes):**
  - **48× `F.rms_norm` vs. eager 5-op `_InklingRMSNorm`:** `2.024 ms → 0.295 ms` (**`6.86×` speedup**, `−1.73 ms/token`)
  - **48× Fused `W_QKVG` (`2304 → 8192`) vs. 4 separate GEMVs:** `7.750 ms → 6.388 ms` (**`1.21×` speedup**, `−1.36 ms/token`, zero extra VRAM via strided views)
- **`CUDAGraphDecodeRunner` (T-01, 48-layer `2304×2304` FP16 static decode):**
  - `eager = 2.248 ms` vs. `CUDAGraph = 2.204 ms` (`1.02×`; pure HBM weight read is `509 MB / 256 GB/s ≈ 1.99 ms`, confirming GEMV bandwidth dominance)

---

## 2. Key Architectural Decisions (ADRs) & Lessons Learned

| Decision | Choice Made | Why (Empirical Evidence) |
|---|---|---|
| **ADR-01: Speculative Window Clamping** | Clamp `dyn_gamma <= gamma_spec` in `matryoshka_spec.py` | Expanding `dyn_gamma > gamma_spec` cold-dispatched unseen cuBLAS/SDPA shapes and dropped Inkling speedup from `3.2× → 1.29×`. |
| **ADR-02: Unified Pre-Allocated Slabs** | Contiguous `[B, H_kv, cap, D]` slabs + `O(1)` `crop()` | Eliminated per-token `torch.cat` reallocation and made speculative rollback zero-copy. |
| **ADR-03: Chunked 4K 7B Prefill** | 1024-tok chunks + `logits_to_keep=1` | Unchunked `[1, 4096, 152064]` FP16 logits consume `1.16 GiB`, causing OOM on `8,188 MiB` VRAM. |
| **ADR-04: Lazy-on-Read Telemetry** | `_telemetry_dirty` flag in `StoikovKVCache` | Removed per-step Python byte-counting loops from the decode hot path without losing exactness. |
| **ADR-05: Keep Both `materialize+SDPA` and Split-K `triton_fused_lexico_sdpa`** | Split-K GQA v2 fused SDPA for both speed & zero transient VRAM | Split-K + GQA-group v2 (`0.609 ms` at `T=16K`, `7.58×` faster than v1, `94.0×` less temp VRAM) eliminates the v1 single-CTA latency penalty while keeping `materialize+SDPA` as a fallback. |

---

## 3. Known Limitations & Genuine Hardware/Environment Blockers

1. **Battery Power-Cap Throttling (`13.9–15.45 W` vs. `65–115 W` AC TDP):** Cuts `Qwen2.5-7B` throughput by `~2×` (`18.6` vs. `36.85 tok/s`). `HardwareProbe` in `event_bus.py` automatically tags every WAL event with `AC` vs. `BATTERY` so runs are never conflated.
2. **8 GB VRAM & `0 B` Swap:** Prevents loading two 7B/1.5B models simultaneously (`T-03` dual-model 7B speculation blocked) and prevents loading `Inkling-2-Mini`'s full `14.5 GB` NVFP4 128-expert MoE FFN (`32 GB+` VRAM required).
3. **Remaining Missing GEMV Libraries (`T-03`):** Native `vLLM 0.27.1` is **now installed and integrated** via `src/stoikov_kv/vllm_connector.py`; `torchao` and `flash_attn` remain uninstalled. `bitsandbytes 0.50.2` NF4 dequantization still caps standalone HF 7B decode throughput below Marlin/FP8 Tensor Core ceilings.
4. **Why 90 tok/s on 7B Requires Different Hardware/Stack:** Streaming `~4.5 GB` 4-bit weights at `90 tok/s` requires $\ge 405\text{ GB/s}$ sustained memory bandwidth — physically exceeding the RTX 4060 Laptop's `256 GB/s` theoretical GDDR6 peak! Achieving `90+ tok/s` on a 7B model requires either higher-bandwidth silicon (e.g., RTX 4090 `1,008 GB/s`, M3 Max `400 GB/s`, H100 `3,350 GB/s`) or speculative decoding with a tiny draft model + Marlin INT4 kernels.
5. **Repository Visibility:** `github.com/sairishigangarapu/StoikovKV` is currently Private (returns HTTP 404 to unauthenticated requests).

---

## 3.5 Active Optimization Backlog

The highest-leverage engineering optimizations across the core KV engine, GPU kernels, model runtime, and serving stack are ranked below by impact and feasibility:

| Priority | Optimization | Bottleneck Targeted | Primary Files | Status & Verified Gain |
|---|---|---|---|---|
| **P0** | **Split-K + GQA-Group Shared `_fused_lexico_sdpa_kernel` (FP16 Tensor Core MMA)** | `7×` redundant KV reconstruction & single-CTA-per-Q-head SM under-occupancy (`4.616 ms` at `T=16K`) | `src/stoikov_kv/triton_kernels.py`, `tests/test_fused_sdpa_and_cuda_graph.py` | **Implemented & Verified (`2026-12-02`):** `4.616 → 0.609 ms` (**`7.58×` faster**), `0.36 MB` vs `33.85 MB` temp VRAM (**`94×` saved**), `max_err = 0.000061` |
| **P0** | **QKVG Projection Fusion + `F.rms_norm` in `Inkling2LoopForCausalLM`** | `192` separate Q/K/V/Gate GEMVs + `~250` eager RMSNorm ops per 48-pass decode token | `src/stoikov_kv/inkling_engine.py`, `tests/test_fused_sdpa_and_cuda_graph.py` | **Implemented & Verified (`2026-12-02`):** `48×` RMSNorm **`6.86×` faster** (`2.024 → 0.295 ms`), `48×` QKVG **`1.21×` faster** (`7.750 → 6.388 ms`), zero extra VRAM, 100% hook-compatible |
| **P1** | **Expose `use_speculative_encode` End-to-End** | `StoikovKVCache(use_speculative_encode=True)` not yet wired into serving/runtime configs | `src/stoikov_kv/server.py`, `server/routes/generate.py`, `stoikov-inference/stoikov_inference_service/runtime.py` | **Implemented (`2026-12-02`):** Exposed across `StoikovInferenceEngine`, `GenerateRequest`, and `RuntimeConfig` |
| **P1** | **Async SSE Streaming & Worker Cleanup in `stoikov-inference/`** | Blocking `POST /infer`, `O(N)` `latencies.pop(0)`, dead no-op block in `worker.py` | `stoikov-inference/stoikov_inference_service/service.py`, `worker.py` | **Implemented (`2026-12-02`):** Added async `POST /infer/stream` SSE + `collections.deque(maxlen=512)` |
| **P1** | **Wire `CUDAGraphDecodeRunner` into 6-Layer Draft Loop & Prefix KV Reuse** | Host launch overhead on 6L draft steps + redundant system-prompt prefill across turns | `src/stoikov_kv/inkling_engine.py`, `src/stoikov_kv/server.py`, `server/services/cache_manager.py` | **Next Up:** Lower 6L draft overhead + multi-turn TTFT |
| **P2** | **Remove Per-Token `.item()` Sync in `server/routes/generate.py`** | `_sample_tokens` forces a synchronous GPU→CPU stall (`int(token.item())`) on every single token | `server/routes/generate.py` | **Next Up:** Smoother inter-token latency (ITL) under SSE streaming |
| **P3** | **Marlin / `torchao` INT4 GEMV + `0.5B` Draft Model (`T-03`)** | `bitsandbytes` NF4 dequantization ceiling on `Qwen2.5-7B-Instruct` | `pyproject.toml`, `src/stoikov_kv/` | **Hardware/Env Blocked:** Requires `torchao`/`vLLM` + `24 GB+` GPU |

---

## 4. Conceptual Future Architecture: Avionics / Aircraft Inference Controller

> **EXPLICIT SEPARATION NOTICE:** Nothing in this section is implemented in the current Python/PyTorch StoikovKV repository. This is a **conceptual systems-architecture design** answering how StoikovKV's bounded-memory closed-loop control ideas would need to be re-engineered for safety-critical aerospace / avionics edge inference.

### 4.1 Why Standard Python/PyTorch LLM Runtimes Cannot Fly
Safety-critical avionics software (DO-178C Design Assurance Levels DAL-A through DAL-C) forbids non-deterministic latency, dynamic heap allocation (`malloc`/Python GC), unverified JIT compilation (runtime Triton compilation), and unbounded memory growth.

### 4.2 Conceptual Mapping from StoikovKV to an Avionics Inference Controller

```mermaid
flowchart LR
    Sens["Avionics Bus\nARINC 429 / AFDX"] --> Det["Deterministic Pre-Processor\nStatic Arena Buffers"]
    Det --> TMR["Triple Modular Redundancy\n3x Isolated Inference Lanes"]
    TMR --> Ctrl["Bounded-Memory Controller\nFixed-Point Avellaneda-Stoikov"]
    Ctrl --> Vote["2-of-3 Voter & Watchdog\nWCET Deadline Guard"]
    Vote --> Act["Advisory / Flight Display\nNon-Flight-Critical Partition"]
```

| StoikovKV Concept | Avionics / Edge Adaptation Required |
|---|---|
| `StoikovKVCache` unified slabs | **Static compile-time memory arenas** (zero runtime allocation, mathematically bounded SRAM/DRAM footprint) |
| `OnlineRegimeChangeController` | **Fixed-point / deterministic bounded-iteration control law** with formally verified Worst-Case Execution Time (WCET) |
| `triton_kernels.py` runtime JIT | **Ahead-of-Time (AOT) compiled, signed TensorRT / C++ / CUDA-Safe binaries** — zero runtime compiler on aircraft |
| `MatryoshkaSpeculativeDecoder` | **Anytime-bounded inference** (if deadline approaches, emit verified coarse draft state rather than missing real-time frame) |
| `_security.py` guards | **DO-326A / ED-202A airworthiness cybersecurity**, hardware root-of-trust, ARINC 653 time/space partitioning |

### 4.3 Certification Boundary
In practice, LLM-based reasoning belongs in **DAL-D / DAL-E pilot advisory or maintenance partitions** (strictly isolated via ARINC 653 hypervisor from DAL-A flight-control laws), with hard deterministic watchdogs and fallback to classical verified avionics logic.
