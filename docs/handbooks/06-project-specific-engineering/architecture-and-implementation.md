# Chapter 1 — Architecture & Implementation Walkthrough

> **Handbook:** [06 — Project-Specific Engineering (StoikovKV)](./README.md) | **Next:** [Chapter 2 — Algorithms & GPU Kernels](./algorithms-and-gpu-kernels.md)

This chapter walks through the live implementation of StoikovKV across `src/stoikov_kv/`, `server/`, and `frontend/`. Every class, method, invariant, and memory-layout decision is tied directly to its source file.

---

## High-Level System Dataflow

```mermaid
flowchart LR
    REQ["Client / Next.js UI / CLI"] --> MW["SecurityGuardASGIMiddleware (server/main.py)"]
    MW --> RTE["FastAPI Routes (/api/v1/generate, /compare, /metrics)"]
    RTE --> ENG["Model Engine (HF Qwen2.5 / Inkling2LoopForCausalLM)"]
    ENG --> SPEC["matryoshka_speculative_generate (matryoshka_spec.py)"]
    SPEC --> CACHE["StoikovKVCache (cache.py)"]
    CACHE --> CTRL["OnlineRegimeChangeController (controller.py)"]
    CACHE --> CODEC["ElasticLexicoCodec (elastic_lexico.py)"]
    CACHE --> TRITON["Triton GPU Kernels (triton_kernels.py)"]
    CACHE --> HIKVP["HiKVPStore (hikvp.py)"]
    CACHE --> ATLAS["AtlasMemoryBank (atlas_memory.py)"]
```

---

## 1. `StoikovKVCache`: Unified-Slab Tiered Memory Engine

**Source:** `src/stoikov_kv/cache.py` (`StoikovKVCache`, `_HeadTierState`, `_ensure_hf_sdpa_compact_mask_support`).

`StoikovKVCache` subclasses HuggingFace `transformers.cache_utils.DynamicCache` with `super().__init__(config=None)` so `DynamicCache` never allocates duplicate uncompressed `DynamicLayer` buffers across layers (`self.layers = []`, `self.key_cache = []`, `self.value_cache = []`).

### 1.1 Per-Head Heterogeneous Routing (`_HeadTierState`)

Each `(layer_idx, kv_head_idx)` is assigned a static calibrated role from `artifacts["head_roles"]` (overridden by `policy_mode` in `{"hybrid", "full_fp16", "standalone_h2o", "snapkv", "quant_int4", "standalone_lexico"}`):

| Role Constant | Tier Policy | Physical Resident Storage |
|---|---|---|
| `ROLE_RETRIEVAL_FP16 (0)` | Lossless retrieval anchor | Full-precision FP16 history (`st.fp16_k`, `st.fp16_v`) |
| `ROLE_PEAKED_H2O (1)` | Heavy-Hitter eviction | Top-$k$ tokens by decayed write-time probe score (`st.h2o_k`, `st.h2o_v`, `st.h2o_scores`, `st.h2o_indices`) |
| `ROLE_DIFFUSE_LEXICO (2)` | Sparse dictionary compression | Sorted `int16` atom indices + `QuantizedInt8Values` (`int8` values + `fp16` per-vector scale), `3s + 2` bytes/vector (`st.lex_k_idx`, `st.lex_k_val`, `st.lex_v_idx`, `st.lex_v_val`) |
| `ROLE_QUANT_LOWBIT (3)` | KIVI-2bit baseline | 2-bit asymmetric packed quantization (`44` bytes/vector) |

To avoid per-token GPU-to-CPU `.item()` synchronization stalls, `__init__` precomputes layer homogeneity flags: `_layer_all_fp16`, `_layer_all_h2o`, `_layer_all_lexico`, `_layer_has_h2o`, `_layer_lex_heads`, `_layer_ret_heads`, and `_layer_pure_ret_lex`.

### 1.2 Unified Shared-Storage Decode Slabs (`_bind_unified_slab`)

During autoregressive decoding, naïve KV caches execute `torch.cat([hist_k, local_k], dim=-2)` at every layer on every token, triggering `2 * L` HBM allocations and copies per step.

`_bind_unified_slab` (`src/stoikov_kv/cache.py`, lines 1476–1521) eliminates this completely for pure-FP16 and pure-H2O layers:
1. Allocates one contiguous slab `uk, uv` of shape `[B, H_kv, hist_kept + cap, D]`, where `cap = n_b + _decode_flush_stride` (`_decode_flush_stride = max(1, min(64, n_b))`).
2. Copies historical `ck_src`/`cv_src` into `uk[:, :, :hist_kept, :]` and the active local window into `uk[:, :, hist_kept : hist_kept + win_len, :]`.
3. **Rebinds views over the same underlying storage** (zero duplicate VRAM):
   - Historical tier views `st.h2o_k` / `st.fp16_k` point to `uk[:, :, :hist_kept, :]`.
   - Active decode staging buffer `_local_buf_k[layer_idx]` points to `uk[:, :, hist_kept : hist_kept + cap, :]`.
   - Active local window `_local_k[layer_idx]` points to `uk[:, :, hist_kept : hist_kept + win_len, :]`.
4. Subsequent decode materializations return an **$O(1)$ zero-copy slice** `uk[:, :, :hist_kept + win_len, :]`.

Similarly, `_get_or_build_lexico_pack` (lines 1524–1572) packs all `ROLE_DIFFUSE_LEXICO` heads in a layer into shared-storage 4D `[B, H_lex, T_hist, s]` tensors and rebinds per-head tier views to slices of the 4D pack so `triton_fused_kv_lexico_materialize` runs in a single kernel launch with zero duplicate VRAM.

### 1.3 In-Place `q_len <= 16` Decode & Batch-Deferred Scoring

In `StoikovKVCache.update` (lines 2449–2699):
- **In-place slab writes (`q_len <= 16` and `cur_w + q_len <= cap`):** Incoming `key_states` and `value_states` (covering both 1-token decode and short speculative verify passes up to 16 tokens) are copied directly into `_local_buf_k[layer_idx][:, :, cur_w : cur_w + q_len, :]` with zero `torch.cat`.
- **Batch-deferred write-time probing (`_materialize_pending_slab_scores`, lines 2323–2361):** On layers not driving the Layer-0 regime controller, write-time scoring is deferred until the slab flushes (`total_w >= cap`), decays (`decay_factor < 1.0`), or crops. This collapses `64 * L` single-token kernel launches into `L` batched Tensor Core `tl.dot` calls via `triton_fused_write_probe`.
- **Opt-in two-stage speculative encoding:** Passing `use_speculative_encode=True` (default `False`, `speculative_residual_threshold=0.45`) routes both batched and per-head Lexico overflow encoding inside `_route_overflow_to_tiers` through `ElasticLexicoCodec.speculative_encode` instead of 1-step `encode`.

### 1.4 `O(1)` Zero-Alloc In-Slab `crop()`

Matryoshka speculative decoding calls `cache.crop(max_length)` after every draft cycle to roll back unaccepted tokens. `StoikovKVCache.crop` (lines 2702–2855) implements a two-tier rollback:
1. **Fast path (`O(1)` zero-allocation in-slab rollback):** When `max_length >= cur_hist_floor` (where `cur_hist_floor = l_cur - cur_w`), the rejected tokens still reside inside `_local_buf_k[l_idx]`. `crop()` simply updates `_layer_seq_len[l_idx] = max_length`, slices `_local_k[l_idx] = bk_cur[:, :, :new_w, :]`, clamps `_slab_scored_len[l_idx]`, and preserves `_local_buf`, `_unified_k/v`, and `_layer_lex_pack` intact.
2. **Slow path (cross-boundary rollback):** If a draft crossed a flush boundary, `crop()` stitches `_flushed_ring_k/v` (a bounded rollback ring buffer of size `max_rollback_window`) back with `_local_k/v`, trims historical tiers (`fp16_k`, `h2o_k`, `lex_k_idx`, `quant_k_packed`, and `hikvp_store`), and invalidates cached slabs.

### 1.5 Lazy On-Read Telemetry (`_telemetry_dirty`)

Prior to `v0.2.0`, `_refresh_telemetry()` scanned all `L * H_kv` tier states on every decode token. Now, `update()` and `crop()` simply set `self._telemetry_dirty = True` (`0.00 ms` hot-path overhead). All byte-accounting properties (`fp16_bytes`, `compressed_bytes`, `physical_resident_bytes`, `raw_tensor_bytes`, `raw_fp16_tensor_bytes`, `dictionary_bytes`, `per_tier_token_counts`) call `_ensure_telemetry_fresh()` (lines 2102–2104) only when explicitly read by a caller or `get_telemetry_summary()`.

---

## 2. `OnlineRegimeChangeController`: Closed-Loop Microstructure Control

**Source:** `src/stoikov_kv/controller.py` (`stoikov_control_step`, `OnlineRegimeChangeController`, backward-compatible alias `HMMTopicShiftController`).

Invoked from Layer 0 of `StoikovKVCache` on query-subspace projection energy `proj_energy`:
- Maintains a spherical EMA centroid (`ema_centroid`), signed directional drift (`ema_signed_drift`), absolute step EMA (`ema_abs_step`), and volatility estimate (`ema_dev`, with $\sigma_t^2 = \text{ema\_dev}^2$).
- Evaluates directional order-flow toxicity (`last_vpin`), Hawkes self-exciting arrival intensity (`last_kappa_t`), normalized inventory pressure (`last_inventory_q`), Avellaneda–Stoikov reservation skew (`last_reservation_skew`), optimal half-spread (`last_half_spread`), and liquidity rebate (`last_liquidity_rebate`).
- Emits `(beta_t, keep_ratio_t, s_budget)`: when a toxic regime shift fires (`z_score > shift_z_threshold` and `vpin >= vpin_threshold` or `z_score > 2.2 * shift_z_threshold`), `beta_t = beta_shift = 0.65` decays stale H2O scores in one step; otherwise `beta_t = beta_stationary = 1.0`.
- Telemetry history is stored in a bounded ring buffer `step_history: deque(maxlen=max_history)` (`max_history = 256` by default) to guarantee $O(1)$ RAM over arbitrarily long sessions.

*(Full mathematical derivations are in [Chapter 2](./algorithms-and-gpu-kernels.md#1-market-microstructure-kv-control).)*

---

## 3. `ElasticLexicoCodec`: Sparse Dictionary & Two-Stage Speculative Encoding

**Source:** `src/stoikov_kv/elastic_lexico.py` (`QuantizedInt8Values`, `quantize_sorted_atoms`, `ElasticLexicoCodec`).

- **`QuantizedInt8Values`:** A `torch.Tensor` subclass wrapping `int8` quantized atom coefficients alongside a per-vector `fp16` `.scale` tensor (`max(|y|) / 127.0`). Together with `int16` atom indices, each compressed vector occupies exactly **`3s + 2` bytes** (`2s` bytes for `int16` indices + `s` bytes for `int8` coefficients + `2` bytes for `fp16` scale).
- **`encode()` (1-Step Ridge + Soft-Thresholding):** Single GEMM `Z = X_scaled @ W_ridge[l].T`, soft-thresholding, descending `topk(s)` sort (critical for Matryoshka prefix slicing), and exact $L_2$ norm rescaling.
- **`speculative_encode()` (Two-Stage Residual-Gated):** Runs Stage-1 1-step ridge + exact optimal scalar projection $\alpha^* = \langle x, \hat{x}\rangle / \|\hat{x}\|_2^2$, evaluates exact relative residual $e_i = \|x_i - \hat{x}_i\|_2 / \|x_i\|_2$, exits immediately for easy tokens ($e_i \le \tau$), and runs batched $s \times s$ Cholesky least-squares refit (`float64` on CUDA/CPU, `float32` on MPS) **only** on hard residual tokens ($e_i > \tau$), re-sorting by descending $|c|$ to preserve Matryoshka ordering.
- **`decode()`:** Slices `[:active_atoms]` and dispatches directly to `triton_lexico_reconstruct` with optional fused half-split RoPE.
- **Baselines included for ablation:** `omp_encode()` (Orthogonal Matching Pursuit) and `iterative_elasticnet_encode()` (FISTA).

---

## 4. Matryoshka Self-Speculative Decoding (`matryoshka_spec.py`)

**Source:** `src/stoikov_kv/matryoshka_spec.py` (`matryoshka_speculative_generate`, `MatryoshkaSpecResult`).

Because `ElasticLexicoCodec` stores atoms sorted by descending magnitude $|y_{(1)}| \ge \dots \ge |y_{(s)}|$, a single resident KV cache serves both a lightweight **draft model** (`cache.set_matryoshka_mode(active_atoms=m)`, reading `3m + 2` bytes/vec) and the full **target verifier** (`active_atoms=s`, reading `3s + 2` bytes/vec) with zero second-model VRAM.

Key implementation details in `matryoshka_speculative_generate` (lines 124–682):
- **Prefill + loop invariant:** Prefills the prompt (with optional `prefill_chunk_size` to cap activation VRAM on 8 GB GPUs) at `verify_atoms`, then calls `cache.crop(prompt_len - 1)` so `last_token = input_ids[:, -1:]` initiates cycle 1 cleanly.
- **Fast zero-stall greedy verification path (`strict_rejection_sampling=True` and greedy):** Drafts `cur_gamma` tokens at `draft_atoms` (with `set_hikvp_draft_mode(True)` to guarantee zero PCIe traffic during drafting), crops back to `base_cache_len`, runs a single parallel verification pass over `[last_token, d_1, ..., d_gamma]`, and performs **one single GPU-to-CPU sync** (`pair_cpu = torch.cat([d_vec_gpu, p_argmax_gpu]).tolist()`) for the entire cycle.
- **Exact stochastic rejection sampling:** When `do_sample=True` and `temperature > 0`, applies standard Leviathan/Chen lossless rejection sampling: accept if $u < \min(1, p(x)/q(x))$, else sample from $\text{norm}(\max(0, p - q))$.
- **Shape-stable dynamic horizon (`dyn_gamma <= gamma_spec`):** Initializes `dyn_gamma = gamma_spec` and `max_dyn_gamma = gamma_spec` (lines 256–257). On rejection, contracts to `max(2, min(gamma_spec, n_accepted + 2))`; on 100% acceptance, recovers up to `max_dyn_gamma` (`min(max_dyn_gamma, dyn_gamma + 2)`). Strictly capping `dyn_gamma <= gamma_spec` prevents variable-length verification shapes from breaking Triton/SDPA kernel caches (see [Chapter 3 ADR-1](./benchmarks-decisions-and-limitations.md#adr-1-shape-stable-speculative-horizon-dyn_gamma--gamma_spec)).

---

## 5. `Inkling2LoopForCausalLM`: 48-Pass Looped GQA Engine

**Source:** `src/stoikov_kv/inkling_engine.py` (`Inkling2LoopForCausalLM`, `_InklingLoopedAttention`, `_InklingDecoderBlock`, `attach_or_fit_code_readout`).

`Inkling2LoopForCausalLM` loads real pretrained BF16 attention, RMSNorm, and row-wise INT8-quantized embedding weights (`200,058` vocab) directly from `/mnt/storage/AI/Inkling-2-Mini/model-00001-of-00001.safetensors` using `O_NOFOLLOW` byte-offset streaming (avoiding a 20 GB `mmap` OOM on 8 GB VRAM / 15 GB RAM machines):
- **24 → 48-Pass Recurrent Loop Schedule:** Loads 24 physical GQA layers (`hidden_size=2304`, `24 Q` heads, `8 KV` heads, `head_dim=128`, `rope_theta=1e6`) once onto GPU and unrolls them into 48 logical passes sharing parameter storage:
  $$\text{schedule} = [0..5] \;+\; [6..17] \times 3 \;+\; [18..23]$$
  yielding `384` KV heads/token (`48 × 8`) in just `0.87 GB` of weight VRAM.
- **6-Layer Pre-Loop Draft Prefix (`DRAFT_LAYER_INDICES = (0, 1, 2, 3, 4, 5)`):** When `StoikovKVCache` is in Matryoshka draft mode (`active_atoms < s_budget`), `forward()` automatically executes only the 6 contiguous pre-loop layers (`8×` lighter per draft step, zero hidden-space mismatch with the 48-layer KV cache), while verification executes all 48 passes in parallel.
- **Closed-Form FP64 Ridge Readout Bridge (`attach_or_fit_code_readout`):** Because Inkling-2-Mini's native 128-expert NVFP4 MoE FFN layers occupy `14.5 GB` (requiring `32 GB+` VRAM), the 8 GB engine bridges hidden states to active vocabulary logits via dual FP64 Ridge readout matrices (`w_target_readout` for 48-pass hidden states and `w_draft_readout` for 6-layer draft states).

---

## 6. `HiKVPStore`: Hierarchical Offloaded KV Paging

**Source:** `src/stoikov_kv/hikvp.py` (`HiKVPConfig`, `HiKVPPage`, `GPULRUPageCache`, `HierarchicalKVHeadIndex`, `HiKVPStore`).

Inspired by AtlasKV, `HiKVPStore` offloads cold `ROLE_RETRIEVAL_FP16` (and optionally other) historical pages to pinned CPU RAM or `mmap` disk while keeping a compact 3-level GPU routing tree:
- **Page Hierarchy:** Fixed-size leaf pages (`HiKVPPage`, e.g., 16–32 tokens) summarized into intermediate centroids and root centroids on GPU (`gpu_index_bytes()`).
- **GPU LRU Hot-Page Cache (`GPULRUPageCache`):** Bounded-capacity LRU cache on GPU holding recently fetched pages (`resident_bytes()`, `hit_rate()`), plus async CUDA-stream prefetching (`prefetch_layer`) for layer $l+1$ while layer $l$ computes attention.
- **Zero-PCIe Draft Mode (`set_draft_mode(True)`):** During Matryoshka speculative drafting, `HiKVPStore` serves exclusively from GPU-resident index summaries and hot LRU pages, incurring **0 bytes** of PCIe traffic until the parallel target verification step.
- **Security:** Deserialized `mmap` directories are validated via `_validate_deserialized_mmap_dir` + `validate_safe_path` to block path traversal and symlink attacks.

---

## 7. `AtlasMemoryBank`: Persistent KG2KV Memory

**Source:** `src/stoikov_kv/atlas_memory.py` (`AtlasTriple`, `AtlasDocumentChunk`, `consolidate_kg_triples`, `rectangular_attention`, `AtlasMemoryBank`).

Implements zero-SFT persistent external knowledge injection (`KG2KV`) and `MeMo`-style bidirectional consolidation:
- **`consolidate_kg_triples()`:** Synthesizes both forward `(subject, relation, object)` and inverse `(object, inverse_relation, subject)` declarative statements so multi-hop reverse queries (e.g., querying by `"Port 8443"` to retrieve the owning service) succeed without fine-tuning.
- **`build_from_texts()` / `build_from_kg_triples()`:** Extracts pre-RoPE K/V pairs per layer via forward hooks and indexes them into a persistent `HiKVPStore`.
- **`retrieve_and_rope_for_layer()` & `rectangular_attention()`:** Retrieves top-$k$ memory pages using pre-RoPE queries captured by `StoikovKVCache.attach_query_hooks()`, applies contiguous negative/offset RoPE positions, and prepends them to the active KV window.

---

## 8. Defense-in-Depth Security (`_security.py`)

**Source:** `src/stoikov_kv/_security.py` (376 lines).

Every filesystem, deserialization, and network boundary in StoikovKV is hardened against OWASP / CWE classes:

| Primitive | CWE Mitigated | Mechanism |
|---|---|---|
| `ensure_secure_triton_cache_dir()`, `ensure_secure_mpl_cache_dir()` | CWE-377/379 (`/tmp` `.so` hijacking) | Creates per-UID `0o700` non-symlink cache directories verified via `os.lstat`; rejects legacy world-writable `/tmp/triton_stoikov`. |
| `validate_safe_path()` | CWE-22/59 (path traversal / symlinks) | Rejects NUL bytes, `..` segments, leaf and ancestor symlinks (`os.lstat`), and enforces optional `allowed_roots` containment. |
| `safe_open_regular_read()`, `safe_torch_load()` | CWE-367/502 (TOCTOU / pickle RCE) | Opens via `O_RDONLY \| O_NOFOLLOW \| O_CLOEXEC`, validates regular file and `MAX_CHECKPOINT_BYTES` (`4 GiB`) on the open FD via `os.fstat(fd)`, and loads with `torch.load(..., weights_only=True)`. |
| `secure_atomic_write_bytes()`, `secure_torch_save()` | CWE-367/732 (race / permission leak) | Writes to `mkstemp` with `0o600` mode, `fsync()`, re-checks target is not a symlink, then atomically `os.replace()`. |
| `verify_api_key()`, `generate_session_id()`, `validate_session_id()` | CWE-208/330 (timing / weak IDs) | Constant-time `hmac.compare_digest` Bearer/API-key check; 192-bit `secrets.token_urlsafe(24)` session IDs validated against `^[A-Za-z0-9_-]{1,64}$`. |
| `is_trusted_host_header()`, `sanitize_chat_content()` | DNS rebinding / prompt role spoofing | Restricts `Host` header to loopback on local binds; strips NULs and neutralizes raw line-start `System:`/`User:`/`Assistant:` headers. |

---

## 9. FastAPI & OpenTelemetry Multi-Node Control Plane

- **FastAPI Backend (`server/main.py`, `server/routes/generate.py`, `server/routes/otel.py`, `server/services/`):**
  - `SecurityGuardASGIMiddleware` (pure ASGI middleware) enforces loopback DNS-rebinding checks (`400`), cross-origin CSRF `Origin` validation on `POST`/`DELETE` (`403`), both `Content-Length` and chunked-stream cumulative byte limits (`413`), optional constant-time `STOIKOV_API_KEY` auth (`401`), and strict response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`).
  - **Inference Endpoints:** `/api/v1/generate` (SSE streaming), `/api/v1/compare`, `/api/v1/metrics`, and `/api/v1/health`.
  - **OpenTelemetry Multi-Node Control Plane (`server/routes/otel.py` + `src/stoikov_kv/event_bus.py`):**
    - `GET /api/v1/otel/cluster` — live multi-node topology, per-GPU VRAM/util/temp/power, AC vs. BATTERY SLO Goodput & `$/1M` FinOps reports, and distributed OTel trace spans (`trace_id`, `span_id`, `partition:offset`).
    - `POST /api/v1/otel/ingest` — bounded non-blocking batch ingest (`max 512` events) from remote `vLLM`, `SGLang`, `TRT-LLM`, or `StoikovKV` nodes into `LocalWALBroker` / `RedpandaKafkaBroker`.
    - `GET /api/v1/otel/metrics` — Prometheus / OpenMetrics `0.0.4` exposition.
  - **High-Throughput Engines:** Native HF-free `src/stoikov_kv/qwen_engine.py` (`StoikovNativeQwenEngine`, fused Triton ragged GQA FlashDecoding + bucketed CUDA Graphs) and native `vLLM 0.27.1` V1 `src/stoikov_kv/vllm_connector.py` (`StoikovKVConnector`, async CUDA offload stream).
- **OpenTelemetry Next.js Control Plane (`frontend/src/`):**
  - `frontend/src/lib/otelApi.ts` queries `/api/v1/otel/cluster`, `/api/v1/otel/metrics`, and `/api/v1/otel/ingest`.
  - Fleet observability components: `ClusterOverviewBar.tsx` (nodes, GPUs, cluster VRAM, event-bus drop stats), `NodeFleetGrid.tsx` (heterogeneous `CUDA`/`ROCm`/`MPS`/`XPU`/`Neuron` node & GPU cards + `AC`/`BATTERY` badges), `InferenceSLOCharts.tsx` (throughput, KV savings, `TTFT p95` charts + FinOps GPU pricing selector), and `TraceSpanTable.tsx` (live distributed OTel spans).

---

## 10. Production Inference Service (`stoikov-inference/`) & Shared Contracts

To decouple long-running 24/7 GPU serving from interactive benchmarks and downstream consumers, the repository includes a dedicated inference microservice package (`stoikov-inference/`) built over typed Pydantic contracts in `shared/stoikov_shared/`.

```mermaid
flowchart LR
    CLI["HTTP Client / Platform Service"] --> API["stoikov_inference_service/service.py\n(/infer, /health, /readiness, /metrics, /unload)"]
    API --> WRK["InferenceWorker (worker.py)\nBounded FIFO Queue + OOM Ladder"]
    WRK --> REC["RecoveryController (recovery.py)\nHysteresis State Machine"]
    WRK --> RT["ModelRuntime (runtime.py)\nLazy Load + flock GPU Lock + Peer /unload"]
    RT --> ENG["StoikovInferenceEngine (src/stoikov_kv/server.py)"]
```

### 10.1 Key Components
- **Typed Contracts & Settings (`shared/stoikov_shared/`):**
  - `contracts/inference.py` defines `InferenceRequest`, `InferenceResponse`, `HealthReport`, `ReadinessReport`, and `MetricsReport`.
  - `config.py` loads environment-driven settings (`load_settings()`) for both primary (`Inkling-2-Mini`) and secondary (`Qwen2.5-7B`) roles without importing `torch` at module load time.
  - `logging.py` enforces structured logging with automatic secret scrubbing (`api_key`, `password`, `secret`, `token`, `authorization`, `credential`).
- **Lazy GPU Residency & Cross-Model Hot-Swap (`stoikov_inference_service/runtime.py`):**
  - `ModelRuntime` calls only public `stoikov_kv` entry points (`load_model_and_tokenizer`, `load_or_create_artifacts`, `StoikovInferenceEngine`), sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and coordinates exclusive 8 GB GPU residency across sibling services (`Inkling <-> Qwen`) via an advisory `fcntl.flock` lock (`run/gpu_residency.lock`) plus a peer `POST /unload` handshake before loading weights.
- **Bounded Worker & OOM Escalation Ladder (`stoikov_inference_service/worker.py`, `recovery.py`):**
  - `InferenceWorker` serializes GPU execution over a bounded `queue.Queue(maxsize=queue_capacity)` with per-request timeouts, optional `idle_unload_s` VRAM release, and automatic CUDA OOM detection (`is_oom_error`).
  - On OOM, it reclaims VRAM (`gc.collect()` + `torch.cuda.empty_cache()`), transitions `RecoveryController` (`OOM_DETECTED -> RECOVERING -> FALLBACK_ACTIVE`), and retries with exponentially halved prompt/output budgets (`shrink *= 0.5`) up to `oom_retry_limit`.
- **Deployment & Supervision (`deployment/`, `scripts/platform.sh`):**
  - Managed via `./scripts/platform.sh {start|stop|restart|status|doctor}` and production `deployment/systemd/stoikov-inference.service`, `stoikov-qwen.service`, and `deployment/docker/Dockerfile.inference` with `MemoryHigh`/`MemoryMax` and crash-loop backoff.
