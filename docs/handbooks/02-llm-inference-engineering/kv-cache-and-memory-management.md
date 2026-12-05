# Chapter 2 — KV Cache & Memory Management

> **Navigation:** **Prev:** [Chapter 1 — Transformer Computation](./transformer-computation.md) | [Handbook Overview](./README.md) | **Next:** [Chapter 3 — Batching, Scheduling & Serving](./batching-scheduling-and-serving.md)

---

## 1. Intuition

Without caching, generating token $T+1$ requires recomputing keys and values for all $T$ previous tokens at every layer—turning a $T$-token generation into $O(T^3)$ compute. Caching past $(K, V)$ tensors reduces generation compute to $O(T^2)$, but it creates the central bottleneck of modern LLM inference: **stateful, unboundedly growing VRAM consumption**.

Unlike model weights—which are **fixed** at startup—the KV cache grows linearly with both **context length $T$** and **batch size $B$**. At long contexts or high concurrency, KV cache memory dwarfs the model weights themselves, causing two distinct failures:
1. **Capacity Wall (OOM):** Total KV bytes exceed free GPU VRAM, capping maximum concurrent batch size $B$ (and therefore system throughput).
2. **Allocator & Copy Overhead:** Naive `torch.cat([past_k, new_k], dim=-2)` on every decode token allocates a brand-new buffer of length $T+1$, copies all $T$ old vectors, and fragments the CUDA caching allocator.

Solving both walls requires **three complementary layers of systems engineering**:
- **Zero-copy physical layout** (PagedAttention or unified pre-allocated slabs).
- **Heterogeneous per-head compression & closed-loop eviction** (retaining retrieval heads in FP16, evicting peaked heads via Heavy-Hitter + Avellaneda–Stoikov control, and sparsely coding diffuse heads via dictionary atoms).
- **Hierarchical CPU/NVMe offload** for ultra-long contexts with sub-linear GPU index footprints.

---

## 2. Mental Model

```mermaid
flowchart TD
    In["New Token (K_t, V_t) at Layer l"] --> Win["Uncompressed FP16 Local Window (n_b = 64 + flush_stride)"]
    Win -->|"Batch Flush (every 64 tokens)"| Router{"Per-KV-Head Role Router (head_roles[l, h])"}
    Router -->|"ROLE_RETRIEVAL_FP16 (0)"| Ret["Full FP16 Tier or HiKVPStore (CPU/NVMe Pre-RoPE)"]
    Router -->|"ROLE_PEAKED_H2O (1)"| H2O["Heavy-Hitter Eviction (Sinks 0..3 + Top-k V_i(t))"]
    Router -->|"ROLE_DIFFUSE_LEXICO (2)"| Lex["ElasticLexicoCodec (Pre-RoPE -> 3s+2 B/vec)"]
    Ctrl["OnlineRegimeChangeController (Avellaneda-Stoikov + Hawkes + VPIN)"] -->|"beta_t, keep_ratio_t"| H2O
    Ret --> Slab["Unified Pre-Allocated Slab (_bind_unified_slab)"]
    H2O --> Slab
    Lex --> Mat["Matryoshka Nested Slice (m atoms Draft / s atoms Verify)"]
    Slab --> SDPA["Zero-Copy O(1) Slice -> FlashAttention / SDPA"]
    Mat --> SDPA
```

Think of the KV cache not as a monolithic dense array, but as a **tiered memory hierarchy** governed by head-level specialization:
- **Hot Tier (Local Window `n_b = 64`):** Every head keeps the newest tokens in contiguous uncompressed FP16 inside a pre-allocated slab.
- **Retrieval Tier (`ROLE_RETRIEVAL_FP16`, ~5% of heads):** Exact needle-finding heads are protected from lossy eviction/compression (or offloaded losslessly to `HiKVPStore` in pinned CPU RAM / NVMe).
- **Peaked Tier (`ROLE_PEAKED_H2O`, ~85–89% of heads):** Attention mass concentrates on attention sinks and a sparse set of Heavy Hitters; closed-loop stochastic control dynamically adapts retention under topic shifts and VRAM pressure.
- **Diffuse Tier (`ROLE_DIFFUSE_LEXICO`, ~5–10% of heads):** Broad-context heads cannot be evicted without losing distributed semantics, so they are compressed into magnitude-sorted sparse dictionary atoms (`3s + 2` bytes/vector).

---

## 3. Mathematical Formulation

### Symbol & Unit Table

| Symbol | Meaning | Units / Typical Value |
|---|---|---|
| $M_{\text{KV}}$ | Total uncompressed KV cache memory | bytes |
| $L, H_{kv}, d$ | Decoder layers, KV heads/layer, head dimension | integers (`28, 4, 128` for `Qwen2.5-7B`) |
| $T, B$ | Context length (tokens), batch size (sequences) | integers |
| $b_{\text{elem}}$ | Bytes per KV element | bytes (`2` for FP16/BF16, `1` for FP8/INT8) |
| $s, m$ | Stored sparsity budget (`16`), active Matryoshka draft atoms (`4`) | integer atoms/vector |
| $I_t, V_i(t)$ | Write-time importance score, decayed cumulative Heavy-Hitter score | dimensionless |
| $\beta_t$ | Exponential decay factor (`1.0` stationary, `0.65` regime shift) | dimensionless |
| $q_t$ | Normalized KV inventory pressure $\operatorname{clip}((L_t - L_{\text{target}})/L_{\text{target}}, -1, 1)$ | dimensionless |
| $\sigma_t^2$ | Instantaneous drift volatility (`ema_dev^2`) | dimensionless |
| $\gamma, \kappa_t$ | Risk aversion (`0.5`), Hawkes self-exciting arrival intensity ($\ge 1.5$) | dimensionless |
| $\text{skew}_t, \delta_t^*$ | Avellaneda–Stoikov reservation skew and optimal half-spread | dimensionless |

### 3.1 Exact KV-Cache Memory Formula

Every token at every layer stores two tensors ($K$ and $V$), each of shape $[H_{kv}, d]$:

$$
M_{\text{KV}}(B, T) = 2 \cdot B \cdot L \cdot H_{kv} \cdot d \cdot T \cdot b_{\text{elem}} \quad [\text{bytes}]
$$

Evaluating for real `Qwen2.5` checkpoints in FP16 ($b_{\text{elem}} = 2$, $d = 128$):
- **`Qwen2.5-1.5B-Instruct`** ($L=28, H_{kv}=2$): $2 \cdot 28 \cdot 2 \cdot 128 \cdot 2 = 28{,}672\text{ B/token}$ (`28 KiB/tok`). At $T = 1{,}024, B = 1$: `28.00 MiB`. At $B = 12$: `336 MiB` (exceeds a `128 MB` KV pool by `2.6×`).
- **`Qwen2.5-7B-Instruct`** ($L=28, H_{kv}=4$): $2 \cdot 28 \cdot 4 \cdot 128 \cdot 2 = 57{,}344\text{ B/token}$ (`56 KiB/tok`). At $T = 4{,}096$: `224 MiB`. At $T = 131{,}072$ (`128K` context, $B=1$): **`7.00 GiB`**—nearly twice the size of the `~3.8 GB` 4-bit NF4 model weights!
- **`Inkling-2-Mini` (48-pass Looped GQA)** ($L=48, H_{kv}=8$): $2 \cdot 48 \cdot 8 \cdot 128 \cdot 2 = 196{,}608\text{ B/token}$ (`192 KiB/tok`). At $T = 2{,}048$: **`384 MiB`** (measured `395.81 MB` with framing), which is `45%` of the entire `0.87 GB` model weight footprint at just 2K context!

### 3.1B Worked Numerical Budget: Heterogeneous Head Specialization on `Qwen2.5-7B-Instruct`
Why does StoikovKV route every `(layer, kv_head)` pair to a distinct tier (`ROLE_RETRIEVAL_FP16`, `ROLE_PEAKED_H2O`, `ROLE_DIFFUSE_LEXICO`) instead of applying one uniform compression method?
Consider `Qwen2.5-7B-Instruct` ($L = 28, H_{kv} = 4 \implies 112$ total KV heads) at $T = 4{,}160$ tokens (`n_b = 64` uncompressed local window, `4,096` historical tokens):
- **Full FP16 Baseline:** $112 \text{ heads} \times 4{,}160 \text{ tok} \times 512 \text{ B/tok (K+V)} \approx \mathbf{227.50\text{ MB}}$.
- **StoikovKV Hybrid Partitioning (calibrated via `calibrate_model`):**
  1. **`ROLE_RETRIEVAL_FP16 (0)` — `6 / 112` heads (`5.4%`):** 100% lossless FP16 (`6 × 4,160 × 512 B ≈ 12.2 MB`). Protects sharp needle-retrieval circuits so 4-depth vault NIAH stays **`4/4` (`100.0%`)**.
  2. **`ROLE_PEAKED_H2O (1)` — `96 / 112` heads (`85.7%`):** Keeps `n_b = 64` local window + `~10–15%` heavy hitters & sinks (`4` sinks + top-$k$ `V_i(t)`). Total historical + window footprint: **`~18–20 MB`** (`~85%` reduction on these heads).
  3. **`ROLE_DIFFUSE_LEXICO (2)` — `10 / 112` heads (`8.9%`):** Compresses all `4,096` historical tokens without evicting a single token using `ElasticLexicoCodec` at $s = 16$ (`50 B/vec × 2 (K+V) = 100 B/tok` vs `512 B/tok` FP16 = `5.12×` smaller $\implies$ **`~4.1 MB`** + `~2–3 MB` shared dictionaries).
- **Combined Physical Footprint:** `~38.58 MB` total vs. `227.50 MB` FP16 = **`83.04%` KV savings (`5.90×` smaller)** with **`100.0%` NIAH** (whereas uniform H2O and uniform Lexico both score `0/4` at the exact same byte budget!).

### 3.2 Write-Time Importance & Heavy-Hitter Eviction (Sinks + H2O)

Because FlashAttention never materializes attention weights ($P = \operatorname{softmax}(QK^\top / \sqrt{d})$), StoikovKV scores each incoming token at write time using a calibrated rank-$r$ query-subspace basis $U_Q^{(l, h)} \in \mathbb{R}^{d \times r}$:

$$
I_t = \sigma\left((K_t U_Q)_0\right) \cdot \|K_t U_Q\|_2 \cdot \|V_t\|_2 + \mathbb{1}[t < n_{\text{sink}}] \cdot B_{\text{sink}}
$$

where $n_{\text{sink}} = 4$ and $B_{\text{sink}} = 100.0$ enforce **StreamingLLM attention-sink protection** (Xiao et al., 2023): initial BOS/prefix tokens absorb excess softmax probability mass, so evicting them catastrophically collapses perplexity.

For each historical token $i$ in a `ROLE_PEAKED_H2O` head, its running Heavy-Hitter score evolves as:

$$
V_i(t) = \beta_t \cdot V_i(t-1) + I_i(t)
$$

Retaining the top $k_t = \lfloor T \cdot \text{keep\_ratio}_t \rfloor$ historical tokens plus the `n_b = 64` recent sliding window preserves both sinks and high-salience heavy hitters.

### 3.3 Avellaneda–Stoikov Continuous-Time Control (`OnlineRegimeChangeController`)

Static H2O uses a fixed `keep_ratio` and no regime decay ($\beta_t \equiv 1$), causing **topic-shift staleness**: when a multi-turn conversation abruptly pivots from Python backend logs to CSS glassmorphism, stale Turn-1 heavy hitters monopolize the cache budget.

StoikovKV models KV cache retention as an **Avellaneda–Stoikov (2008) market-making inventory control problem** over normalized VRAM inventory pressure $q_t = \operatorname{clip}\left(\frac{L_t - L_{\text{target}}}{L_{\text{target}}}, -1, 1\right)$ and drift volatility $\sigma_t^2 = (\text{ema\_dev}_t)^2$:

$$
\text{skew}_t = q_t \gamma \sigma_t^2, \qquad
\delta_t^*(\kappa_t) = \frac{1}{2} \gamma \sigma_t^2 + \frac{1}{\gamma} \ln\left(1 + \frac{\gamma}{\kappa_t}\right)
$$

Extended with three microstructure controls in `src/stoikov_kv/controller.py`:
1. **Directional VPIN Toxicity & Regime Decay:** Tracks spherical EMA centroid $\mu_t$ and directional drift ratio $\text{VPIN}_t = \|\text{ema\_signed\_drift}_t\|_2 / \text{ema\_abs\_step}_t \in [0, 1]$. When $z_t > 1.4$ and $\text{VPIN}_t \ge 0.42$ (or $z_t > 3.08$), it triggers a single-step shift decay $\beta_t = \beta_{\text{shift}} = 0.65$, rapidly flushing stale Turn-1 H2O scores.
2. **Hawkes (1971) Self-Exciting Arrival $\kappa_t$:** Entity/topic bursts excite $\kappa_t \ge \kappa_0$, narrowing $\delta_t^*(\kappa_t)$ and yielding a non-negative liquidity rebate $\Delta \delta_t = \delta^*(\kappa_0) - \delta^*(\kappa_t) \ge 0$ that expands admission during dense information bursts.
3. **Almgren–Chriss (2001) Overload Urgency:** When $q_t > 0$ (over target length), a convex urgency term $\frac{\sinh(2 q_t)}{\sinh(2)}$ tightens `keep_ratio_t` even if $\sigma_t^2 \to 0$.
4. **Bounded Prefill Decay Floor & Anchor Shield (`cache.py:L1256–L1264`):** During long single-turn prefills ($n_{\text{over}} = T_{\text{prefill}} - W_{\text{recent}}$), age weighting uses $\text{decay\_scale} = \max(16.0, n_{\text{over}} / 4.0)$ with a hard floor `min=0.35` plus an Anchor Shield (`score >= 60.0`) so early-document facts never underflow (closing `Qwen2.5-7B` `multi_fact_qa` from `43.8% → 100.0%`). See [Handbook 07 — Stochastic Control & Hierarchical Memory](../07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md).

### 3.4 Sparse Dictionary Compression (`ElasticLexicoCodec`) & Matryoshka Prefix

For `ROLE_DIFFUSE_LEXICO` heads, each pre-RoPE vector $x \in \mathbb{R}^d$ is projected in a single GEMM using a calibrated dictionary $D_l \in \mathbb{R}^{d \times M}$ (unit-norm columns) and FP64-solved ridge preconditioner $W_{\text{ridge}, l} = (D_l^\top D_l + \lambda_2 I_M)^{-1} D_l^\top$:

$$
Z = \tilde{x} W_{\text{ridge}, l}^\top, \qquad
Y = \operatorname{sign}(Z) \odot \operatorname{ReLU}(|Z| - \lambda_1)
$$

Selecting the top-$s$ entries sorted by descending magnitude $|y_{(1)}| \ge |y_{(2)}| \ge \dots \ge |y_{(s)}|$ and quantizing to symmetric INT8 with a per-vector FP16 scale gives an exact logical record size:

$$
B_{\text{lex}}(s) = \underbrace{2s}_{\text{int16 indices}} + \underbrace{1s}_{\text{int8 coeffs}} + \underbrace{2}_{\text{fp16 scale}} = 3s + 2 \quad [\text{bytes/vector}]
$$

Compared to FP16 (`256 B` at $d=128$):
- $s = 16$: `50 B/vec` (**`5.12×`** compression).
- $s = 12$: `38 B/vec` (**`6.74×`** compression).
- **Matryoshka Nested Truncation ($m < s$):** Because atoms are stored sorted by descending $|y_{(j)}|$, slicing the first $m$ atoms yields an instant lower-bandwidth approximation reading only $3m + 2$ bytes/vector (e.g., $m = 4 \implies 14\text{ B/vec}$, **`18.29×`** vs. FP16) with zero re-encoding!

**Online Adaptation Break-Even Length:** Adding $M_{\text{adapt}}$ residual SVD atoms costs $2 d M_{\text{adapt}}$ bytes in FP16 and saves $3(s_{\text{univ}} - s_{\text{adapt}})$ bytes per vector, breaking even at:

$$
L^* = \frac{2 d M_{\text{adapt}}}{3(s_{\text{univ}} - s_{\text{adapt}})} \quad [\text{vectors/head}] \qquad \text{(finite iff } s_{\text{univ}} > s_{\text{adapt}}\text{)}
$$

---

## 4. Computational Mechanics

### PagedAttention vs. Unified Pre-Allocated Slabs

| Dimension | PagedAttention (vLLM) | Unified Pre-Allocated Slab (`StoikovKVCache`) |
|---|---|---|
| **Physical Layout** | Non-contiguous fixed-size blocks (e.g. `16` tokens/block) indexed by a logical-to-physical block table | Single contiguous buffer `[B, H_kv, hist_kept + n_b + flush_stride, d]` sharing storage between historical tier and local decode window |
| **Memory Fragmentation** | Eliminates external fragmentation across thousands of variable-length multi-tenant sequences; internal fragmentation $< 4\%$ (last block only) | Zero `torch.cat` copies during 1-token decode; `k_out = uk[:, :, :hist_kept + win_len, :]` is an $O(1)$ strided view |
| **Kernel Compatibility** | Requires custom PagedAttention CUDA/Triton kernels to dereference block tables inside SDPA | 100% compatible with stock PyTorch `F.scaled_dot_product_attention` / FlashAttention-2 with zero indirection overhead |
| **Speculative Rollback** | Frees tail block table entries | $O(1)$ zero-alloc pointer rewind in `crop(max_length)` when `max_length >= cur_hist_floor` |

### Unified Shared-Storage KV Slabs & `O(1)` Speculative Rollback (`crop()`)
In naive PyTorch decoding, every new token runs `k = torch.cat([past_k, new_k], dim=-2)`. Over $G = 256$ decode steps at $T = 4{,}096$, that triggers $256 \times 28 \times 2 = 14{,}336$ full-history CUDA allocations and HBM copies!

`StoikovKVCache._bind_unified_slab` eliminates this completely by allocating **one single contiguous tensor** per layer of shape `[B, H_kv, hist_kept + n_b + flush_stride, d]`:
```text
Logical Slab Layout: [ 0 ... hist_kept-1 | hist_kept ... hist_kept+win_len-1 | free capacity ... ]
                       ^-- Historical --^  ^------- Active Local Window -----^  ^-- Pre-alloc --^
```
1. **Zero-Copy Decode Append (`O(1)`):** New token `(K_t, V_t)` writes in-place into `slab[:, :, hist_kept + win_len, :]`, increments `win_len += 1`, and returns the zero-copy strided view `slab[:, :, :hist_kept + win_len, :]` directly to FlashAttention/SDPA.
2. **Zero-Copy Speculative Rollback (`O(1)` `crop(max_length)`):** When Matryoshka speculative decoding proposes $\gamma = 6$ draft tokens and rejects at position $j = 2$, `cache.crop(base_len + 2)` simply checks `max_length >= cur_hist_floor` and decrements the integer pointer `win_len = max_length - cur_hist_floor`—**zero memory allocation, zero HBM copy, zero fragmentation**, while cleanly invalidating tokens $j+1 \dots \gamma-1$!

### Hierarchical CPU/NVMe Offload (`HiKVPStore`)
When `ROLE_RETRIEVAL_FP16` heads grow to 32K–1M tokens, keeping even 5% of heads in FP16 VRAM becomes expensive. `HiKVPStore` (`src/stoikov_kv/hikvp.py`) stores sealed leaf pages (`page_size = 64` tokens) in **pinned CPU RAM** or **memory-mapped NVMe files** (`mmap_dir`) in the **pre-RoPE frame**, organized into a 3-level balanced tree (`inter_fanout = 8`):
- **Level 2 (Leaves):** Raw FP16 `(K_pre, V)` pages on CPU/NVMe + per-page centroid and elementwise `(k_min, k_max)` envelopes.
- **Level 1 (Intermediate):** Groups of 8 leaves with token-weighted centroids and min/max envelopes.
- **Level 0 (Root, GPU-resident):** Groups of 8 intermediate nodes projected into the rank-$r$ `U_Q` subspace, occupying only $O(N^{1/3})$ GPU bytes.

At query time, each node is scored by blending normalized centroid dot product with the **Quest-style per-dimension upper bound**:

$$
s_{\text{upper}}(q, P) = \sum_{i=1}^{d'} \max(q_i k_{\min, i}, q_i k_{\max, i}) = q_+^\top k_{\max} + q_-^\top k_{\min}
$$

Only the `top_k_pages` leaves are fetched over PCIe into a fixed-capacity `GPULRUPageCache` (with asynchronous CUDA stream prefetching via `prefetch_layer` and **zero PCIe transfers during speculative drafting** via `draft_zero_pcie=True`).

---

## 5. Minimal Working Code / Pseudocode

The snippet below illustrates the exact **unified slab $O(1)$ slice**, **$O(1)$ speculative `crop()`**, and **Quest-style min/max upper-bound scoring** used in StoikovKV:

```python
import torch

class MinimalUnifiedSlab:
    """Zero-copy contiguous slab backing historical + local window KV tokens."""
    def __init__(self, B: int, H_kv: int, hist_k: torch.Tensor, cap: int):
        hist_len, d = hist_k.shape[-2], hist_k.shape[-1]
        self.hist_len = hist_len
        self.win_len = 0
        self.cap = cap
        # Single contiguous allocation: [hist | local_window_capacity]
        self.buf_k = torch.empty((B, H_kv, hist_len + cap, d), dtype=hist_k.dtype, device=hist_k.device)
        self.buf_k[:, :, :hist_len, :].copy_(hist_k)

    def append_one(self, new_k: torch.Tensor) -> torch.Tensor:
        """O(1) in-place write + O(1) view return (zero torch.cat, zero alloc)."""
        assert self.win_len < self.cap
        pos = self.hist_len + self.win_len
        self.buf_k[:, :, pos : pos + 1, :].copy_(new_k)
        self.win_len += 1
        return self.buf_k[:, :, : self.hist_len + self.win_len, :]

    def crop(self, target_total_len: int) -> None:
        """O(1) speculative rollback preserving the slab buffer."""
        assert target_total_len >= self.hist_len
        self.win_len = target_total_len - self.hist_len

def quest_upper_bound_score(q: torch.Tensor, k_min: torch.Tensor, k_max: torch.Tensor) -> torch.Tensor:
    """Exact sum_d max(q_d * k_min_d, q_d * k_max_d) = q_+ @ k_max^T + q_- @ k_min^T."""
    q_pos = torch.clamp(q, min=0.0)   # [B, Q, D]
    q_neg = torch.clamp(q, max=0.0)
    return torch.bmm(k_max, q_pos.transpose(1, 2)) + torch.bmm(k_min, q_neg.transpose(1, 2))
```

---

## 6. Performance Consequences

Measured on `NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM, CUDA 13.0, PyTorch `2.12.0+cu130`; source: [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](file:///mnt/storage/Projects/HashCode/docs/benchmarks/01_BENCHMARK_NUMBERS.md)):

1. **Multi-Batch Throughput Ceiling (`Qwen2.5-1.5B-Instruct`, `128 MB` KV Pool, $T=1{,}024$):**
   - Full FP16 hits `KV_POOL_OOM` at $B=8$ (`227.50 MB`), capping throughput at **`70.8 tok/s`** ($B=4$).
   - `StoikovKV Hybrid` uses `4.56×` less physical KV memory (`48.22 MB` at $B=8$, `72.33 MB` at $B=12$), scaling to **`149.1 tok/s`**—a **`2.11×`** system throughput gain over Full FP16's memory ceiling!
2. **Equal-Budget (~20% KV Memory) Multi-Turn NIAH (`Qwen2.5-7B-Instruct` 4-bit NF4, 4 Depths):**
   - Standalone H2O: `0/4` (`0.0%` NIAH) because early passkeys get evicted without retrieval head protection.
   - Standalone Lexico: `0/4` (`0.0%` NIAH) because uniform sparse compression degrades sharp retrieval heads.
   - `StoikovKV Hybrid`: **`4/4` (`100.0%` NIAH)** at `38.58 MB` (`83.04%` KV savings at 4K, **`5.90×`** smaller than `227.50 MB` FP16).
3. **1-Step ElasticNet Codec Speedup vs. OMP / FISTA (`1,024` Real Paul Graham Prose KV Vectors, $s=16$):**
   - 1-Step Ridge+Soft-Threshold: **`0.849 ms`** (`cos = 0.7167`) vs. OMP `8.208 ms` (**`9.66×` faster**) and FISTA `10.287 ms` (**`12.11×` faster**).
   - At $s = 32$: **`0.877 ms`** vs. OMP `32.959 ms` (**`37.58×` faster**).
4. **Unified Slab + Fused Triton Materialize Speedup (28-Layer GQA, $T=4{,}096$):**
   - `StoikovKV Hybrid` jumped from `50.67 → 89.58 tok/s` (**`+76.8%`**), eliminating `torch.cat` allocations and Python loop overhead.
5. **HiKVP Flat GPU Footprint (`2K → 32K` Context):**
   - Maintains a flat **`258.0 KiB`** GPU LRU cache (`0.79%` GPU/CPU ratio at `32K` tokens) with **`100.0%`** recall, **`100.0%`** hit rate, and **`0` Draft PCIe transfers**.

---

## 7. Connection to StoikovKV

- **Unified Slab & $O(1)$ Rollback:** [`StoikovKVCache._bind_unified_slab`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L1476-L1521) packs historical kept tokens and the `n_b + _decode_flush_stride` local decode window into one contiguous tensor; [`StoikovKVCache.crop`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L2702-L2736) executes an $O(1)$ zero-alloc pointer rewind when rolling back speculative draft tokens within the slab.
- **Avellaneda–Stoikov Controller:** [`stoikov_control_step`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/controller.py#L25-L41) and [`OnlineRegimeChangeController`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/controller.py#L45-L237) implement the exact reservation skew, optimal half-spread, VPIN toxicity detector, Hawkes arrival intensity $\kappa_t$, and Almgren–Chriss overload urgency with an $O(1)$-memory bounded `step_history` deque.
- **Sparse Codec & Speculative Two-Stage Refit:** [`ElasticLexicoCodec.encode`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/elastic_lexico.py#L457-L541) implements the $3s+2$ B/vec 1-step encoder, [`ElasticLexicoCodec.speculative_encode`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/elastic_lexico.py#L544-L654) adds exact residual-gated Cholesky refinement (`50.0%` early exit on real calibrated dictionaries), and [`compute_break_even_length`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/elastic_lexico.py#L152-L211) audits online SVD adaptation break-even.
- **Hierarchical Pre-RoPE Offload:** [`HiKVPStore`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/hikvp.py) and [`HierarchicalKVHeadIndex`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/hikvp.py#L464-L800) manage the 3-level CPU/NVMe pre-RoPE page tree, Quest-style [`_score_nodes`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/hikvp.py#L181-L254), and [`GPULRUPageCache`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/hikvp.py#L375-L457).

---

## 8. Concise Revision Summary

- **KV Formula:** $M_{\text{KV}} = 2 B L H_{kv} d T b_{\text{elem}}$ grows linearly with $B$ and $T$, dominating VRAM at long contexts (`7.0 GiB` at 128K on `Qwen2.5-7B`).
- **Physical Layout:** PagedAttention solves multi-tenant fragmentation with block tables; StoikovKV's unified pre-allocated slab (`_bind_unified_slab`) eliminates decode `torch.cat` copies and enables $O(1)$ `crop()` while staying 100% compatible with stock FlashAttention/SDPA.
- **Hybrid Tiering:** Uniform eviction (H2O) drops early needles; uniform compression (Lexico) degrades retrieval heads. Routing heads into Retrieval FP16, Peaked H2O (with Sinks + Avellaneda–Stoikov control), and Diffuse Lexico (`3s+2` B/vec) achieves `100%` NIAH at `~20%` KV memory and `2.11×` higher batch throughput.
- **Pre-RoPE Offload:** `HiKVPStore` offloads retrieval leaves to pinned CPU RAM / NVMe in pre-RoPE space with an $O(N^{1/3})$ GPU root index and Quest-style min/max upper bounds, keeping GPU cache memory flat at `258 KiB` up to 32K tokens.
