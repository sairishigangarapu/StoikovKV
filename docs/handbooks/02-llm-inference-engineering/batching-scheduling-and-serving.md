# Chapter 3 — Batching, Scheduling & Serving Architecture

> **Navigation:** **Prev:** [Chapter 2 — KV Cache & Memory Management](./kv-cache-and-memory-management.md) | [Handbook Overview](./README.md) | **Next:** [Chapter 4 — Quantization, Speculation & Parallelism](./quantization-speculation-and-parallelism.md)

---

## 1. Intuition

A single LLM request in autoregressive decode utilizes less than 2% of a GPU's Tensor Cores because every weight matrix must be read from HBM just to multiply a single token vector. The only way to turn that idle compute into useful throughput is **batching**—multiplying the same loaded weights against $B$ concurrent requests at once.

However, naive batching collides immediately with three real-world serving realities:
1. **Variable Request Lengths:** In a static batch, a 20-token reply sits idle waiting for a 1,500-token essay to finish, wasting GPU memory and compute on padding tokens.
2. **Prefill–Decode Interference:** A single 4,096-token prefill monopolizes the GPU for hundreds of milliseconds, stalling all active decode users (spiking inter-token latency) *and* creating massive temporary activation/logit spikes that can OOM an 8 GB GPU.
3. **Repeated Contexts & External Knowledge:** Multi-turn chat, system prompts, and RAG/Knowledge-Graph workflows repeatedly inject the same static context. Re-prefilling it on every request wastes compute and worsens Time-to-First-Token (TTFT).

Modern serving engines resolve these tensions through **continuous (iteration-level) batching**, **chunked prefill**, **prefill/decode disaggregation**, **prefix caching / persistent KV memory injection**, and strict **admission control & backpressure**.

---

## 2. Mental Model

```mermaid
flowchart LR
    C1["Client Requests"] --> Guard["ASGI Security & Admission Guard (Content-Length, Stream Cap, Auth)"]
    Guard --> Queue["Bounded Request Queue (Backpressure / 429 / 413)"]
    Queue --> Sched["Iteration-Level Scheduler"]
    Sched -->|"Chunked Prefill (1024 tok + logits_to_keep=1)"| Pre["Prefill Step (Compute-Bound)"]
    Sched -->|"Active Decode Batch"| Dec["Decode Step (Bandwidth-Bound)"]
    Atlas["AtlasMemoryBank (Pre-RoPE Doc2KV / MeMo KG2KV)"] -->|"Rectangular Attention Prefix"| Dec
    Pre --> KVPool["KV Cache Pool (StoikovKVCache Sessions)"]
    Dec --> KVPool
    Dec -->|"SSE Token Stream"| C1
```

Serving performance is governed by two competing Service Level Objectives (SLOs):
- **TTFT (Time-To-First-Token):** Time from request arrival to emitting token 1. Dominated by queueing delay + prefill compute.
- **TPOT (Time-Per-Output-Token, or ITL — Inter-Token Latency):** Time between consecutive generated tokens. Dominated by HBM bandwidth during decode (and prefill stalls if not chunked or disaggregated).

Every scheduling decision trades off **TTFT**, **TPOT**, and **Goodput** (requests/sec meeting both SLOs).

---

## 3. Mathematical Formulation

### Symbol & Unit Table

| Symbol | Meaning | Units / Typical Value |
|---|---|---|
| $\text{TTFT}$ | Time to First Token ($t_{\text{queue}} + t_{\text{prefill}}$) | milliseconds (ms) |
| $\text{TPOT}$ | Time Per Output Token (mean inter-token latency) | ms/token |
| $T_{\text{in}}, T_{\text{out}}$ | Prompt length, generated output length | tokens |
| $C$ | Chunked prefill chunk size | tokens (e.g. `1024`) |
| $V$ | Vocabulary size (`vocab_size`) | tokens (`152,064` in `Qwen2.5`) |
| $D_{\text{ff}}$ | SwiGLU MLP intermediate dimension | channels (`18,944` in `Qwen2.5-7B`) |
| $M_{\text{logits}}$ | Peak LM-head logits VRAM | bytes |
| $M_{\text{act}}$ | Peak per-chunk MLP activation VRAM | bytes |
| $B_{\max}$ | Maximum concurrent batch size before KV pool OOM | sequences |
| $\lambda, \mu$ | Request arrival rate, service rate | requests/sec |

### 3.1 End-to-End Latency & Goodput

For a request with $T_{\text{in}}$ prompt tokens and $T_{\text{out}}$ generated tokens:

$$
t_{\text{total}} = \text{TTFT} + (T_{\text{out}} - 1) \cdot \text{TPOT}
$$

In a batch of size $B$, **system throughput** scales as:

$$
\text{Throughput}(B) = \frac{B}{\text{TPOT}(B)} \quad [\text{tok/s}]
$$

Because decode at small $B$ is weight-bandwidth-bound, $\text{TPOT}(B)$ remains nearly flat as $B$ increases until KV-cache bandwidth or compute saturates—meaning system throughput scales almost linearly with $B$ up to the **KV memory ceiling** $B_{\max} = \lfloor M_{\text{KV\_pool}} / M_{\text{KV}}(1, \bar{T}) \rfloor$.

### 3.2 Why `Qwen2.5-7B` 4K Prefill on 8 GB VRAM Requires 1024-Token Chunks + `logits_to_keep=1`

Consider running `Qwen/Qwen2.5-7B-Instruct` (`4-bit NF4`, $V = 152{,}064$, $D_{\text{model}} = 3{,}584$, $D_{\text{ff}} = 18{,}944$) on an **8 GB VRAM** laptop GPU (RTX 4060 Laptop, `~6.5 GiB` usable budget after OS/CUDA context):
1. **Static Weights:** `~5.35 GB` VRAM (leaving only **`~1.15–1.50 GB`** of free headroom for KV cache + activations + logits!).
2. **Naive Monolithic 4K Prefill ($C = 4{,}096$, full logits):**
   - **LM-Head Logits Tensor** (`[1, 4096, 152064]` in FP16):
     $$M_{\text{logits}}^{\text{full}} = 4{,}096 \times 152{,}064 \times 2 = 1{,}245{,}708{,}288\text{ B} \approx \mathbf{1.16\text{ GiB}}$$
     (and **`2.32 GiB`** if cast to FP32 for softmax/sampling!).
   - **SwiGLU MLP Intermediates** (`gate_proj`, `up_proj`, `silu(gate) * up`, each `[1, 4096, 18944]` in FP16):
     $$M_{\text{act}}^{\text{full}} \approx 3 \times 4{,}096 \times 18{,}944 \times 2 \approx \mathbf{444\text{ MiB}}$$
   - **Total Peak:** $5.35\text{ GB} + 0.22\text{ GB (KV)} + 0.44\text{ GB (MLP)} + 1.16\text{ GB (Logits)} = \mathbf{7.17\text{ GB}}$ (or `8.33 GB` with FP32 cast) $\implies$ **Immediate CUDA OOM!**
3. **Chunked Prefill ($C = 1{,}024$) + `logits_to_keep=1`:**
   - **LM-Head Logits Tensor** (`[1, 1, 152064]` in FP16 — only the final token's hidden state enters `lm_head`):
     $$M_{\text{logits}}^{\text{keep1}} = 1 \times 152{,}064 \times 2 = \mathbf{304\text{ KiB}} \quad (\mathbf{4{,}096\times\text{ smaller}})$$
   - **SwiGLU MLP Intermediates** (4 chunks of `1024` tokens):
     $$M_{\text{act}}^{\text{chunk}} \approx 3 \times 1{,}024 \times 18{,}944 \times 2 \approx \mathbf{111\text{ MiB}} \quad (\mathbf{4\times\text{ smaller}})$$
   - **Total Peak:** Fits comfortably inside `~5.8 GB` VRAM with zero OOM and identical exact mathematical output (since causal attention over chunks `0..1023`, `1024..2047`, etc. produces bit-identical KV states to monolithic prefill).

---

## 4. Computational Mechanics

### 4.1 Static vs. Continuous (Iteration-Level) Batching

- **Static Batching:** Groups $B$ requests together; pads all prompts to $\max_i T_{\text{in}, i}$; runs until *every* request hits EOS. Early-finishing slots waste compute and KV memory.
- **Continuous (Iteration-Level) Batching (Orca, vLLM, SGLang):** The scheduler re-evaluates the active batch **at every single decode step**. As soon as request $i$ emits `<eos>`, its KV pages are freed and a waiting request from the queue is admitted on the very next iteration. Linear projections run on a flattened packed tensor `[total_active_tokens, D_model]` (ragged batching), while attention reads each sequence's own KV slice/pages.

### 4.2 Chunked Prefill & Prefill/Decode Disaggregation

- **Chunked Prefill (Sarathi-Serve):** Splits long prefills into fixed-size chunks (e.g. `512`–`1024` tokens) and piggybacks active decode tokens into the same forward pass. This keeps every iteration's token count near the GPU's compute ridge point (maximizing Tensor Core utilization) while bounding worst-case TPOT jitter to a single chunk's duration.
- **Prefill/Decode (P/D) Disaggregation (DistServe, Splitwise, Mooncake):** At datacenter scale, prefill nodes (high-FLOP compute-optimized GPUs) and decode nodes (high-HBM-bandwidth pools) are physically separated. Prefill nodes compute the prompt KV cache and transfer it over RDMA/NVLink to decode nodes. This completely eliminates prefill-induced TPOT spikes and allows independent scaling of TTFT vs. TPOT capacity.

### 4.3 Prefix Caching & Bidirectional External Memory Injection (`MeMo` `KG2KV` / `Doc2KV`)

Standard **RadixAttention / Prefix Caching** hashes token-ID blocks so requests sharing a common system prompt reuse the same physical KV pages with zero prefill compute.

**External Pre-RoPE KV Memory Injection (`Doc2KV` & `KG2KV`)** goes a step further: documents or Knowledge Graph `(subject, relation, object)` triples are pre-encoded *once* into position-free **pre-RoPE** KV pages (`AtlasMemoryBank`), then dynamically retrieved per query and re-rotated to virtual prefix positions via **Rectangular Attention**—bypassing prompt re-prefill entirely.

**The Causal Value Blindness Problem & `MeMo` Bidirectional Consolidation (`arXiv:2605.15156`):**
In a forward-only KG triple `"ServiceA | listens_on: Port 8443."`, causal masking means `"Port 8443"` attends to `"ServiceA"`, but `"ServiceA"` can *never* attend forward to `"Port 8443"`. If a user later asks an inverse query (*"Which service listens on Port 8443?"*), the KV entry for `"ServiceA"` has zero causal knowledge of `"Port 8443"`.

`consolidate_kg_triples()` in `src/stoikov_kv/atlas_memory.py` cures this in $O(N)$ CPU time with zero SFT:
1. Groups outgoing attributes per subject (`"ServiceA | listens_on: Port 8443; env: prod."`) so related facts co-locate in sharp-centroid HiKVP leaf pages.
2. Synthesizes bounded inverse records (`"Port 8443 | inverse_listens_on: ServiceA."`) so subject tokens follow object tokens in causal order—enabling exact inverse entity recall via Rectangular Attention.

### 4.4 Admission Control, Backpressure & Production Serving (`stoikov-inference/`)

A production LLM server must protect GPU memory, event-loop responsiveness, and latency SLOs *before* and *during* CUDA execution. In StoikovKV's production microservice (`stoikov-inference/stoikov_inference_service/`), this is implemented across four coordinated layers:

```mermaid
flowchart LR
    HTTP["FastAPI ASGI (service.py)"] -->|"POST /infer/stream (asyncio.to_thread)"| Q["Bounded Queue (maxsize=16)"]
    Q -->|"Single-Thread Consumer"| W["InferenceWorker (worker.py)"]
    W -->|"CUDA OOM"| Ladder["OOM Ladder: normal -> cut max_new_tokens -> cut prompt_chars"]
    Ladder --> FSM["RecoveryController FSM (hysteresis_s=30s)"]
    W --> RT["ModelRuntime (runtime.py)"]
    RT -->|"fcntl.flock(LOCK_EX)"| Lock["run/gpu_residency.lock + POST /unload Peer Hot-Swap"]
```

1. **Bounded Single-GPU Worker (`InferenceWorker`, `WorkerConfig`):**
   - A single dedicated consumer thread drains a bounded `queue.Queue(maxsize=16)`. If the queue is full, `submit()` immediately returns a structured degraded response (`error="queue_full"`, `degraded=True`) instead of unboundedly piling up requests.
   - Enforces per-request timeouts (`request_timeout_ms = 180,000`), cooperative cancellation (`POST /infer/cancel`), `O(1)` bounded latency ring buffer (`deque(maxlen=512)`), and optional `idle_unload_s` to release VRAM when idle.
2. **Non-Blocking Async SSE Streaming (`POST /infer/stream`):**
   - Calling blocking GPU work directly inside a FastAPI `async def` route freezes the entire ASGI event loop—starving `/health`, `/readiness`, `/metrics`, and `/infer/cancel`.
   - `infer_stream()` offloads `worker.submit` onto a worker thread via `await asyncio.to_thread(worker.submit, request)` and yields incremental Server-Sent Events (`event: "delta"` chunks followed by `event: "done"` carrying `prompt_tokens`, `completion_tokens`, `latency_ms`, and `telemetry`).
3. **OOM Escalation Ladder & Hysteresis Recovery FSM (`RecoveryController`):**
   - On any CUDA OOM (`is_oom_error()` catching `OutOfMemoryError`, `CUBLAS_STATUS_ALLOC_FAILED`, `CUDA_ERROR_OUT_OF_MEMORY`), `InferenceWorker` frees cached blocks and escalates down a deterministic ladder:
     $$\text{normal} \;\longrightarrow\; \text{reduced } \texttt{max\_new\_tokens}\;(\ge 16) \;\longrightarrow\; \text{reduced prompt chars}\;(\ge 4{,}000) \;\longrightarrow\; \text{retry-exhausted}$$
   - `RecoveryController` records every state transition (`HEALTHY → OOM_DETECTED → RECOVERING → DEGRADED / FALLBACK_ACTIVE`) in a bounded audit log (`GET /recovery`) and enforces a `hysteresis_s = 30.0` cooldown before relaxing back to `HEALTHY`, preventing rapid OOM flapping.
4. **Cross-Process GPU Residency Lock (`run/gpu_residency.lock`) & Peer Hot-Swap (`ModelRuntime`):**
   - On an 8 GB GPU running two 24/7 services (`Inkling-2-Mini` and `Qwen2.5-7B` NF4), loading both simultaneously causes immediate OOM.
   - When `simultaneous_residency=False`, `ModelRuntime.load()` acquires an exclusive OS file lock (`fcntl.flock(LOCK_EX)` on `run/gpu_residency.lock`), sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and issues an authenticated `POST /unload` to the peer service before loading weights—guaranteeing atomic, race-free model hot-swapping.
5. **Boundary Hardening (`server/main.py`, `src/stoikov_kv/server.py`):**
   - Enforce oversized HTTP body rejection (`413 Payload Too Large` on both `Content-Length` and streaming chunked transfers), loopback `Host` validation (anti-DNS-rebinding `400`), `Origin` CSRF validation (`403`), and constant-time `hmac.compare_digest` API key checks (`401`).

---

## 5. Minimal Working Code / Pseudocode

The following snippet illustrates **chunked prefill with `logits_to_keep=1`** (matching `src/stoikov_kv/matryoshka_spec.py`) and **iteration-level scheduler pseudocode**:

```python
import torch

@torch.no_grad()
def chunked_prefill_low_vram(
    model,
    input_ids: torch.Tensor,
    cache,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Prefills a long prompt in bounded chunks to cap MLP activation VRAM, and requests
    `logits_to_keep=1` on the final chunk to avoid allocating a [1, T, V] logits tensor.
    """
    seq_len = input_ids.shape[1]
    last_logits = None
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        is_last = (end == seq_len)
        kwargs = {
            "input_ids": input_ids[:, start:end],
            "past_key_values": cache,
            "use_cache": True,
            "output_attentions": False,
        }
        # Only compute lm_head for the final token of the final chunk (304 KiB vs 1.16 GiB)
        if hasattr(model, "config") and is_last:
            kwargs["logits_to_keep"] = 1
        out = model(**kwargs)
        if is_last:
            last_logits = out.logits[:, -1:, :]
    return last_logits
```

---

## 6. Performance Consequences

1. **Chunked Prefill Enables 4K Context on 8 GB GPUs:**
   - Without chunking + `logits_to_keep=1`, `Qwen2.5-7B-Instruct` (4-bit NF4, `~5.35 GB` weights) hits CUDA OOM during 4K prefill (`1.16 GiB` logits + `444 MiB` MLP activations).
   - With `1024`-token chunks + `logits_to_keep=1`, peak VRAM drops by **`>1.4 GiB`**, enabling stable 4K evaluation (`227.50 MB` FP16 KV vs. **`38.58 MB`** StoikovKV Hybrid KV, `83.04%` savings).
2. **External `AtlasMemoryBank` (`KG2KV`) Build & Retrieval Latency:**
   - Measured in `bench_hikvp_atlas.py`: building a 64-triple `KG2KV` bank takes **`71.39 ms`**, and 5-step Rectangular Attention takes **`203.31 ms`**.
   - With `MeMo` bidirectional consolidation on `Inkling-MTP-3L`, forward tokens (`378`) expand to `792` consolidated tokens and inverse entity lookup (`Port 8443`) flips from blind (`False`) to **`True`**.
3. **Batch Scaling Under Fixed KV Pool (`128 MB`):**
   - Continuous batching can only admit requests while KV pool blocks remain. Compressing KV by `4.56×` with StoikovKV raises $B_{\max}$ from `4` to `12+`, boosting served throughput from `70.8 tok/s` to **`149.1 tok/s`** (`2.11×`).

---

## 7. Connection to StoikovKV

- **Chunked Prefill Hook:** [`matryoshka_speculative_generate`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L215-L231) supports `prefill_chunk_size` to bound activation VRAM during prompt prefill on 8 GB GPUs before rolling back 1 token (`cache.crop(prompt_len - 1)`) for speculative cycles.
- **Bidirectional `KG2KV` & `Doc2KV` Memory Injection:** [`consolidate_kg_triples`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L99-L137), [`AtlasMemoryBank.build_from_texts`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L519-L720), [`AtlasMemoryBank.build_from_kg_triples`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L724-L772), and [`rectangular_attention`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L207-L340) implement zero-SFT bidirectional pre-RoPE memory indexing and virtual-prefix SDPA injection.
- **OpenAI-Compatible Local Server (`src/stoikov_kv/server.py`):** [`StoikovInferenceEngine`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/server.py#L89-L285) exposes `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/telemetry`, and `/health` with bounded prompt/token validation (`MAX_REQUEST_BODY_BYTES = 1 MiB`, `MAX_PROMPT_CHARS = 131,072`, `MAX_ALLOWED_NEW_TOKENS = 4096`), `threading.Lock()` GPU serialization (`_gpu_lock`), and per-request `stoikov_telemetry`.
- **FastAPI Production Server (`server/main.py`):** [`SecurityGuardASGIMiddleware`](file:///mnt/storage/Projects/HashCode/server/main.py#L21-L144) enforces DNS-rebinding `Host` checks, `Origin` CSRF checks, streaming chunked-body byte caps (`413`), constant-time `STOIKOV_API_KEY` verification (`401`), and security headers, while [`_lifespan`](file:///mnt/storage/Projects/HashCode/server/main.py#L148-L167) binds `cache_manager.max_sessions` for bounded session admission.
- **24/7 Microservice (`stoikov-inference/stoikov_inference_service/`):** [`build_app`](file:///mnt/storage/Projects/HashCode/stoikov-inference/stoikov_inference_service/service.py#L47-L249) exposes `/infer`, async SSE `/infer/stream`, `/infer/cancel`, `/health`, `/readiness`, `/metrics`, `/recovery`, `/load`, and `/unload`; [`InferenceWorker`](file:///mnt/storage/Projects/HashCode/stoikov-inference/stoikov_inference_service/worker.py#L49-L120) implements the bounded queue & OOM ladder; [`RecoveryController`](file:///mnt/storage/Projects/HashCode/stoikov-inference/stoikov_inference_service/recovery.py#L66-L150) enforces the hysteresis FSM; and [`ModelRuntime`](file:///mnt/storage/Projects/HashCode/stoikov-inference/stoikov_inference_service/runtime.py#L64-L120) coordinates `gpu_residency.lock` (`fcntl.flock`) and peer `/unload` hot-swapping.

---

## 8. Concise Revision Summary

- **Batching:** Continuous (iteration-level) batching eliminates static padding waste by admitting/evicting sequences at every decode step; KV compression directly raises $B_{\max}$ and system throughput (`2.11×` at `128 MB` KV pool).
- **Chunked Prefill:** Splitting 4K prefills into `1024`-token chunks + `logits_to_keep=1` cuts peak logits (`1.16 GiB → 304 KiB`) and MLP activations (`4×`), preventing OOM on 8 GB GPUs while bounding TPOT jitter.
- **Disaggregation & Prefix Reuse:** P/D disaggregation isolates TTFT from TPOT at cluster scale; `AtlasMemoryBank` (`Doc2KV`/`KG2KV` + `MeMo` bidirectional consolidation) injects pre-RoPE knowledge without re-prefilling and cures causal value blindness.
- **Serving Discipline:** Production servers (`server/main.py`, `src/stoikov_kv/server.py`) enforce streaming byte caps, bounded token/session limits, GPU locking, and constant-time auth at the ASGI/HTTP boundary.
