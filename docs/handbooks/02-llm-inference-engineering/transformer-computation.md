# Chapter 1 — Transformer Computation from First Principles

> **Navigation:** [Handbook Overview](./README.md) | **Next:** [Chapter 2 — KV Cache & Memory Management](./kv-cache-and-memory-management.md)

---

## 1. Intuition

A decoder-only Transformer (such as `Qwen2.5` or `Llama-3`) is a stack of $L$ identical residual blocks that iteratively refine a sequence of token representations. Each block performs two conceptually simple operations:
1. **Token Mixing (Multi-Head / Grouped-Query Attention):** Every token asks a question (*Query*), compares it against what every earlier token advertises (*Key*), and computes a weighted average of what those earlier tokens carry (*Value*).
2. **Channel Mixing (Feed-Forward / SwiGLU MLP):** Each token independently transforms its own feature vector through an expanded hidden dimension to retrieve parametric knowledge stored in the weights.

From a systems perspective, however, **the exact same mathematical equations execute in two radically different hardware regimes** depending on how many new tokens $q$ are processed at once:
- **Prefill ($q = T \gg 1$):** Every linear projection and attention block is a dense matrix-matrix multiplication (**GEMM**). Each weight byte loaded from High Bandwidth Memory (HBM) is reused across $T$ tokens, so execution is **compute-bound** (limited by GPU Tensor Core TFLOP/s).
- **Autoregressive Decode ($q = 1$):** Generating the next token requires multiplying weight matrices by a single vector (**GEMV**) and attending one query vector against $T$ historical Key/Value vectors. Almost no weight or KV byte is reused, so execution is strictly **memory-bandwidth-bound** (limited by HBM GB/s).

Understanding this compute-vs.-bandwidth duality—and how **Rotary Position Embeddings (RoPE)**, **Grouped-Query Attention (GQA)**, and **FlashAttention** reshape memory traffic—is the foundation of all LLM inference engineering.

---

## 2. Mental Model

```mermaid
flowchart TD
    X["Hidden State X: [B, q, D_model]"] --> LN1["RMSNorm"]
    LN1 --> QKV["Q / K / V Projections"]
    QKV --> Q["Q: [B, H_q, q, d]"]
    QKV --> Kpre["K_pre (Pre-RoPE): [B, H_kv, q, d]"]
    QKV --> V["V: [B, H_kv, q, d]"]
    Q --> RoPEQ["Apply RoPE(pos)"]
    Kpre --> RoPEK["Apply RoPE(pos)"]
    RoPEK --> Cache["KV Cache Update (Append K_rot, V)"]
    V --> Cache
    RoPEQ --> SDPA["Tiled FlashAttention / SDPA (SRAM Online Softmax)"]
    Cache --> SDPA
    SDPA --> OProj["O Projection: [B, q, D_model]"]
    OProj --> Res1["Residual Add (+)"]
    Res1 --> LN2["RMSNorm"]
    LN2 --> MLP["SwiGLU MLP (Gate, Up, Down)"]
    MLP --> Res2["Residual Add (+) -> Next Layer"]
```

Two architectural invariants in this diagram drive everything in StoikovKV:
1. **Pre-RoPE vs. Post-RoPE Geometry:** Before `Apply RoPE(pos)`, keys $K_{\text{pre}}$ live in a **position-invariant** semantic subspace. After `Apply RoPE(pos)`, every 2D plane of $K$ is rotated by an angle proportional to its token index $p$. Compressing or clustering keys *after* RoPE destroys low-rank structure; un-rotating to the pre-RoPE frame restores it.
2. **SRAM-Resident Attention:** Naive attention materializes an $O(T^2)$ attention matrix in HBM. FlashAttention keeps the $Q K^\top$ score tiles strictly inside on-chip SRAM, making attention $O(T)$ in HBM space and never exposing the full attention matrix to Python—which is why StoikovKV's write-time probe and calibration must strictly enforce `output_attentions=False`.

---

## 3. Mathematical Formulation

### Symbol & Unit Table

| Symbol | Meaning | Shape / Units |
|---|---|---|
| $B$ | Batch size (concurrent sequences) | integer (sequences) |
| $T$ | Total context length (past + current tokens) | integer (tokens) |
| $q$ | Query length in the current forward pass ($q=T$ in prefill, $q=1$ in decode) | integer (tokens) |
| $L$ | Number of Transformer decoder layers | integer (e.g. `28` in `Qwen2.5-1.5B` & `7B`) |
| $D_{\text{model}}$ | Model hidden dimension ($H_q \cdot d$) | integer (e.g. `1536` in `1.5B`, `3584` in `7B`) |
| $H_q$ | Number of Query attention heads | integer (`12` in `1.5B`, `28` in `7B`) |
| $H_{kv}$ | Number of Key/Value heads ($H_{kv} \mid H_q$) | integer (`2` in `1.5B`, `4` in `7B`) |
| $g$ | GQA group size ($g = H_q / H_{kv}$) | integer (`6` in `1.5B`, `7` in `7B`) |
| $d$ | Per-head dimension ($D_{\text{model}} / H_q$) | integer (`128` in `Qwen2.5`) |
| $D_{\text{ff}}$ | SwiGLU intermediate MLP dimension | integer (`8960` in `1.5B`, `18944` in `7B`) |
| $\theta$ | RoPE base frequency (`rope_theta`) | dimensionless (`1,000,000.0` in `Qwen2.5`) |
| $M_{\text{SRAM}}$ | GPU per-SM on-chip SRAM capacity | bytes (e.g. `100–228 KB` per SM) |
| $b_w, b_a$ | Bytes per weight / activation element | bytes/elem (`2` for FP16/BF16, `0.5` for NF4) |

### 3.1 Q/K/V Projections & Grouped-Query Attention (GQA)

Given input hidden states $X \in \mathbb{R}^{B \times q \times D_{\text{model}}}$ after RMSNorm:

$$
Q = X W_Q \in \mathbb{R}^{B \times q \times (H_q d)}, \qquad
K_{\text{pre}} = X W_K \in \mathbb{R}^{B \times q \times (H_{kv} d)}, \qquad
V = X W_V \in \mathbb{R}^{B \times q \times (H_{kv} d)}
$$

Reshaped into head axes: $Q \in \mathbb{R}^{B \times H_q \times q \times d}$ and $K_{\text{pre}}, V \in \mathbb{R}^{B \times H_{kv} \times q \times d}$. In **Multi-Head Attention (MHA)**, $H_{kv} = H_q$ ($g=1$). In **Multi-Query Attention (MQA)**, $H_{kv} = 1$ ($g=H_q$). **Grouped-Query Attention (GQA)** partitions the $H_q$ query heads into $H_{kv}$ groups of size $g = H_q / H_{kv}$, where all $g$ query heads in group $h$ share the same key/value tensors $(K^{(h)}, V^{(h)})$.

This reduces both KV projection parameters and KV-cache HBM footprint by exactly a factor of $g$:

$$
\frac{\text{KV Bytes}_{\text{GQA}}}{\text{KV Bytes}_{\text{MHA}}} = \frac{H_{kv}}{H_q} = \frac{1}{g}
$$

For `Qwen2.5-1.5B-Instruct` ($H_q=12, H_{kv}=2$), GQA gives a **$6\times$** KV reduction; for `Qwen2.5-7B-Instruct` ($H_q=28, H_{kv}=4$), GQA gives a **$7\times$** KV reduction.

### 3.2 Rotary Position Embeddings (RoPE): Pre-RoPE vs. Post-RoPE Geometry

RoPE injects relative positional information by rotating pairs of dimensions in $Q$ and $K_{\text{pre}}$ by an angle determined by absolute token position $p \in \{0, 1, \dots, T-1\}$. For the half-split convention used by HuggingFace `Qwen2` and `Llama`, define inverse frequencies:

$$
\omega_i = \theta^{-2i / d}, \qquad i \in \{0, 1, \dots, d/2 - 1\}
$$

For a vector $x = [x^{(1)}, x^{(2)}] \in \mathbb{R}^d$ split into two halves of size $d/2$, the rotary operator $R_p \in \mathbb{R}^{d \times d}$ is block-orthogonal:

$$
R_p x = x \odot \cos(p \boldsymbol{\omega}) + \operatorname{rotate\_half}(x) \odot \sin(p \boldsymbol{\omega}), \qquad \operatorname{rotate\_half}([x^{(1)}, x^{(2)}]) = [-x^{(2)}, x^{(1)}]
$$

Because $R_p$ is orthogonal ($R_p^\top = R_p^{-1} = R_{-p}$) and satisfies the group homomorphism $R_{p_q}^\top R_{p_k} = R_{p_k - p_q}$, the dot product between a rotated query at position $p_q$ and a rotated key at position $p_k$ depends **strictly on their relative distance** $\Delta = p_k - p_q$:

$$
\langle R_{p_q} q_{\text{pre}},\, R_{p_k} k_{\text{pre}} \rangle = q_{\text{pre}}^\top R_{p_q}^\top R_{p_k} k_{\text{pre}} = q_{\text{pre}}^\top R_{p_k - p_q} k_{\text{pre}}
$$

**Why Pre-RoPE vs. Post-RoPE Geometry Matters for KV Compression & Offload:**
- **Post-RoPE keys** $k_p = R_p k_{\text{pre}}$ trace high-frequency spirals as $p$ increases. Two semantically identical tokens at positions $p_1$ and $p_2$ can have nearly orthogonal or anti-parallel post-RoPE keys. A static sparse dictionary $D \in \mathbb{R}^{d \times M}$ or a spatial page centroid $\bar{k} = \frac{1}{|P|}\sum_{p \in P} k_p$ suffers severe destructive interference when applied to post-RoPE keys.
- **Pre-RoPE keys** $k_{\text{pre}} = R_{-p} k_p$ strip away the position spiral, exposing the true low-rank semantic manifold of the key projection $W_K$. Moreover, pre-RoPE keys can be re-rotated to *any* virtual position $p'$ at retrieval time via $R_{p'} k_{\text{pre}}$—which is the mathematical enabler of both `ElasticLexicoCodec` (`dict_key_frame="pre_rope"`) and `AtlasMemoryBank` virtual prefix re-indexing.

### 3.3 Scaled Dot-Product Attention (SDPA)

For a single head with queries $Q \in \mathbb{R}^{q \times d}$, keys $K \in \mathbb{R}^{T \times d}$, and values $V \in \mathbb{R}^{T \times d}$:

$$
S = \frac{Q K^\top}{\sqrt{d}} + M_{\text{causal}} \in \mathbb{R}^{q \times T}, \qquad
P = \operatorname{softmax}(S) \in \mathbb{R}^{q \times T}, \qquad
O = P V \in \mathbb{R}^{q \times d}
$$

where the causal mask sets $M_{\text{causal}}[i, j] = -\infty$ whenever key position $j$ lies in the future of query position $(T - q + i)$, and $0$ otherwise. The $1/\sqrt{d}$ factor prevents dot-product variance from growing as $O(d)$ and saturating softmax into one-hot gradients.

### 3.4 FlashAttention-1/2/3: Online Softmax Tiling & HBM I/O Complexity

Standard SDPA writes $S \in \mathbb{R}^{T \times T}$ and $P \in \mathbb{R}^{T \times T}$ to HBM, incurring $\Theta(T^2)$ HBM reads/writes and $\Theta(T^2)$ temporary VRAM. **FlashAttention** eliminates this HBM round-trip by tiling $Q$ into blocks of size $B_r \times d$ and $(K, V)$ into blocks of size $B_c \times d$ inside on-chip SRAM, updating the softmax numerator and denominator incrementally using the **online safe-softmax recurrence** (Milakov & Gimelshein, 2018; Dao et al., 2022).

For a query row block $Q_i$, let $(m^{(j-1)}, \ell^{(j-1)}, \tilde{O}^{(j-1)})$ be the running row-wise maximum, running exponential sum, and running unnormalized output after processing KV blocks $1 \dots j-1$. When KV block $(K_j, V_j)$ arrives in SRAM:

$$
S_{ij} = \frac{Q_i K_j^\top}{\sqrt{d}}, \qquad
m^{(j)} = \max\left(m^{(j-1)},\, \operatorname{rowmax}(S_{ij})\right)
$$

$$
\tilde{P}_{ij} = \exp\left(S_{ij} - m^{(j)}\right), \qquad
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \operatorname{rowsum}(\tilde{P}_{ij})
$$

$$
\tilde{O}^{(j)} = \operatorname{diag}\left(e^{m^{(j-1)} - m^{(j)}}\right) \tilde{O}^{(j-1)} + \tilde{P}_{ij} V_j
$$

After all $T_c = \lceil T / B_c \rceil$ KV blocks finish, a single division produces the exact output $O_i = \operatorname{diag}(\ell^{(T_c)})^{-1} \tilde{O}^{(T_c)}$ without ever writing $S$ or $P$ to HBM.

**HBM I/O Complexity:** With SRAM size $M_{\text{SRAM}}$, choosing block sizes $B_r, B_c = \Theta(M_{\text{SRAM}} / d)$ reduces total HBM accesses per head from $\Theta(T d + T^2)$ to:

$$
\text{HBM I/O}_{\text{Flash}} = \Theta\left(\frac{T^2 d^2}{M_{\text{SRAM}}}\right)
$$

Since $d = 128$ and $M_{\text{SRAM}} \approx 100\text{–}228\text{ KB}$, $d^2 / M_{\text{SRAM}} \ll 1$, yielding a **$5\times$–$10\times$ HBM traffic reduction** over naive attention and **$O(T)$ peak memory** instead of $O(T^2)$.

### 3.5 Exact Layer-by-Layer FLOP & Byte Accounting: Prefill (GEMM) vs. Decode (GEMV)

Consider a single linear projection $Y = X W^\top$ where $W \in \mathbb{R}^{N \times K}$ (stored at $b_w$ bytes/element) and $X \in \mathbb{R}^{M \times K}$ with $M = B \cdot q$ active tokens:
- **FLOPs:** $F = 2 M N K$ (one multiply + one add per MAC).
- **HBM Bytes Transferred:** $I \approx (N K) b_w + (M K + M N) b_a$.
- **Arithmetic Intensity (AI):**

$$
\text{AI}(M) = \frac{F}{I} = \frac{2 M N K}{N K b_w + M(K + N) b_a}
$$

- **Decode regime ($M = 1$, $B=1, q=1$):** Since $N K \gg N + K$, the weight read dominates:
  $$\text{AI}(1) \approx \frac{2}{b_w} \text{ FLOPs/byte}$$
  For FP16 weights ($b_w = 2$), $\text{AI}(1) \approx 1.0\text{ FLOP/byte}$. Even on an RTX 4060 Laptop GPU (peak FP16 Tensor Core $\approx 58.2\text{ TFLOP/s}$ AC TDP, GDDR6 bandwidth $\approx 256\text{ GB/s}$), the hardware ridge point is $\text{AI}_{\text{ridge}} \approx 227\text{ FLOPs/byte}$. Thus decode at $B=1$ utilizes $<1\%$ of compute and is **100% memory-bandwidth-bound**.
- **Prefill regime ($M = T \ge 256$):** Weight reads are amortized across $M$ tokens until $\text{AI}(M) > \text{AI}_{\text{ridge}}$, making prefill **compute-bound**.

#### Complete Per-Layer FLOP & HBM Byte Breakdown
For one GQA + SwiGLU Transformer layer with active tokens $M = B \cdot q$ and total context length $T$:

| Sub-Operator | Exact FLOPs (per layer) | Weight Bytes Read ($b_w$) | KV Cache Bytes Read ($b_{\text{kv}}$) |
|---|---|---|---|
| **$W_Q$ Projection** ($D \to H_q d$) | $2 M D^2$ | $b_w D^2$ | `0` |
| **$W_K, W_V$ Projections** ($D \to 2 H_{kv} d$) | $4 M D (H_{kv} d) = \frac{4}{g} M D^2$ | $\frac{2}{g} b_w D^2$ | `0` (writes $2 M H_{kv} d b_{\text{kv}}$) |
| **Attention ($QK^\top$ + $PV$)** | $4 B H_q q T d$ (halved by causal mask in prefill: $2 B H_q T^2 d$) | `0` | $2 B H_{kv} T d b_{\text{kv}}$ (decode) |
| **$W_O$ Projection** ($H_q d \to D$) | $2 M D^2$ | $b_w D^2$ | `0` |
| **SwiGLU ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$)** | $6 M D D_{\text{ff}}$ | $3 b_w D D_{\text{ff}}$ | `0` |
| **Layer Total (Linear + Attn)** | $2 M \big((2 + \frac{2}{g}) D^2 + 3 D D_{\text{ff}}\big) + F_{\text{attn}}$ | $b_w \big((2 + \frac{2}{g}) D^2 + 3 D D_{\text{ff}}\big)$ | $2 B H_{kv} T d b_{\text{kv}}$ |

#### Worked Numerical Example: `Qwen2.5-7B-Instruct` ($L=28, D=3584, H_q=28, H_{kv}=4, g=7, d=128, D_{\text{ff}}=18944$)
Per-layer linear parameter count:
$$P_{\text{layer}} = \left(2 + \frac{2}{7}\right)(3584)^2 + 3(3584)(18944) = 29{,}360{,}128 + 203{,}685{,}888 = \mathbf{233{,}046{,}016\text{ params/layer}}$$
Across $L = 28$ layers (excluding embeddings/`lm_head`): $28 \times P_{\text{layer}} = \mathbf{6.525\text{ B}}$ transformer-block params (`~3.37 GB` in 4-bit NF4 DQ at $b_w \approx 0.516\text{ B/param}$, or `~13.05 GB` in FP16).

| Regime ($B=1$, 4-bit NF4 Weights, FP16 KV) | Linear FLOPs (28L) | Attention FLOPs (28L) | Total FLOPs | Total Bytes Read (Weights + KV) | Arithmetic Intensity | Regime |
|---|---:|---:|---:|---:|---:|---|
| **Prefill ($q = T = 1{,}024$)** | `13.36 TFLOP` | `0.21 TFLOP` (causal) | **`13.57 TFLOP`** | `3.37 GB` + `0.056 GB` = **`3.43 GB`** | **`~3,956 FLOP/B`** | **Compute-Bound** ($\gg 227$) |
| **Decode ($q = 1, T = 4{,}096$)** | `13.05 GFLOP` | `0.82 GFLOP` | **`13.87 GFLOP`** | `3.37 GB` + `0.224 GB` = **`3.59 GB`** | **`~3.86 FLOP/B`** | **Memory-Bound** ($\ll 227$) |

*(Notice that a single 1,024-token prefill executes **978× more FLOPs** than a 4K decode step while reading roughly the **same weight bytes**, explaining why prefill saturates Tensor Cores while decode sits at $<2\%$ compute utilization!)*

---

## 4. Computational Mechanics

### Evolution of FlashAttention-1 → 2 → 3

| Generation | Loop Order & Parallelism | Key Hardware Mechanism | Practical Consequence |
|---|---|---|---|
| **FlashAttention-1** (2022) | Outer loop over KV blocks, inner loop over Q blocks; parallelized over $(B, H_q)$ | Online softmax tiling in SRAM; avoids $O(T^2)$ HBM writes | Eliminates attention OOM; under-utilizes SMs when $B \cdot H_q$ is small |
| **FlashAttention-2** (2023) | Swaps loop order: **outer loop over Q blocks**, inner loop over KV blocks; parallelized over $(B, H_q, \text{Q-tiles})$ | Splits warps across Q rows (not K columns) to avoid inter-warp shared-memory reductions; defers rescaling | ~$2\times$ faster than FA-1; reaches 50–73% of theoretical Tensor Core FLOPs on A100/Ada |
| **FlashAttention-3** (2024, Hopper) | Warp-specialized producer/consumer pipelines | Asynchronous TMA loads + WGMMA Tensor Core overlap + FP8 incoherent processing (Hadamard) | Reaches ~75% H100 FP16 utilization and up to 1.2 PFLOP/s in FP8 |

### Decode-Time Attention: FlashDecoding
During single-token decode ($q=1$), FA-2's Q-tile parallelism collapses to 1 tile per head, leaving most SMs idle when $B \cdot H_q$ is small. **FlashDecoding** splits the KV sequence $T$ into parallel chunks across SMs, computes partial online-softmax statistics $(m_c, \ell_c, \tilde{O}_c)$ per chunk, and executes a tiny final log-sum-exp reduction across chunks to saturate HBM bandwidth.

---

## 5. Minimal Working Code / Pseudocode

The following minimal PyTorch snippet demonstrates **pre-RoPE vs. post-RoPE inversion** and **tiled online-softmax SDPA** (matching the exact half-split RoPE convention in `src/stoikov_kv/atlas_memory.py` and `src/stoikov_kv/cache.py`):

```python
import math
import torch

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float = 1_000_000.0, inverse: bool = False) -> torch.Tensor:
    """Applies forward (R_p) or inverse (R_{-p}) half-split RoPE to [B, H, T, d]."""
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    freqs = torch.outer(positions.float(), inv_freq)          # [T, d/2]
    emb = torch.cat((freqs, freqs), dim=-1)                   # [T, d]
    cos = emb.cos().to(x.dtype)[None, None, :, :]
    sin = emb.sin().to(x.dtype)[None, None, :, :]
    if inverse:
        sin = -sin
    return (x * cos) + (rotate_half(x) * sin)

def online_softmax_sdpa_tiled(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_c: int = 64) -> torch.Tensor:
    """Reference FlashAttention-style tiled online softmax for [B, H, q_len, d] without O(T^2) storage."""
    B, H, q_len, d = q.shape
    T = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    m = torch.full((B, H, q_len, 1), float("-inf"), device=q.device, dtype=torch.float32)
    l = torch.zeros((B, H, q_len, 1), device=q.device, dtype=torch.float32)
    o = torch.zeros((B, H, q_len, d), device=q.device, dtype=torch.float32)

    for start in range(0, T, block_c):
        end = min(T, start + block_c)
        s_ij = torch.matmul(q.float(), k[:, :, start:end, :].float().transpose(-1, -2)) * scale
        m_new = torch.maximum(m, s_ij.amax(dim=-1, keepdim=True))
        alpha = torch.exp(m - m_new)
        p_tilde = torch.exp(s_ij - m_new)
        l = alpha * l + p_tilde.sum(dim=-1, keepdim=True)
        o = alpha * o + torch.matmul(p_tilde, v[:, :, start:end, :].float())
        m = m_new

    return (o / l).to(q.dtype)
```

---

## 6. Performance Consequences

1. **Prefill vs. Decode Latency Scaling:**
   - Because prefill is compute-bound, doubling prompt length from $2\text{K}$ to $4\text{K}$ roughly doubles linear projection FLOPs and quadruples attention FLOPs.
   - Because decode is HBM-bandwidth-bound, decode time per token is governed by total bytes read per step:
     $$t_{\text{decode}} \approx \frac{\text{Weight Bytes} + \text{Active KV Cache Bytes}}{\text{Effective HBM Bandwidth}}$$
   - On `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4, `~3.8 GB` weights, `168 MB` FP16 KV at `2K` context) on an RTX 4060 Laptop GPU, Full FP16 achieves `38.63 tok/s` (`25.89 ms/tok`), whereas `StoikovKV Hybrid` trims KV bytes by `79.0%` (`35.33 MB`) while retaining `36.85 tok/s` (`95.4%` of FP16 speed) and `100.0%` NIAH accuracy.
2. **Never Pass `output_attentions=True` in Production:**
   - Requesting attention weights forces PyTorch/HuggingFace out of FlashAttention/SDPA into eager attention, materializing $[B, H_q, T, T]$ tensors in HBM. At $T=4096, H_q=28, \text{FP16}$, that single tensor is $28 \times 4096^2 \times 2 = 939.5\text{ MB}$ per layer!
3. **Why Compact H2O Caches Need Lower-Right Causal Mask Alignment:**
   - When an H2O cache evicts historical tokens, `kv_len < total_seq_len`. If HuggingFace passes a 4D causal mask of width `total_seq_len` into `sdpa_attention_forward`, shapes mismatch or truncate keys unless sliced to `attention_mask[..., -kv_len:]`.

---

## 7. Connection to StoikovKV

- **Pre-RoPE Key Frame (`dict_key_frame="pre_rope"`):** In [`StoikovKVCache.__init__`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L497-L519), StoikovKV stores `self._rope_inv_freq` from `rope_theta` (`1,000,000.0` for `Qwen2.5`) and applies inverse RoPE ($R_{-p}$) before encoding keys with `ElasticLexicoCodec` and forward RoPE ($R_p$) inside the fused Triton decode kernel (`stoikov_kv/triton_kernels.py`), preventing rotary spirals from destroying sparse dictionary fidelity.
- **Pre-RoPE Re-Indexing for External Memory:** [`apply_rope_to_atlas_keys`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L148-L192) and [`rectangular_attention`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/atlas_memory.py#L207-L340) capture position-free keys directly from `self_attn.k_proj` hooks (`use_cache=False, output_attentions=False`) and re-rotate retrieved external KV chunks to virtual prefix positions before calling `F.scaled_dot_product_attention(..., enable_gqa=True)`.
- **SDPA Compact Mask Patch:** [`_ensure_hf_sdpa_compact_mask_support`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L305-L365) wraps HuggingFace's `ALL_ATTENTION_FUNCTIONS["sdpa"]` so compact H2O KV tensors (`kv_len < total_seq_len`) execute through native Flash/SDPA kernels without ever falling back to eager attention.

---

## 8. Concise Revision Summary

- **Two Regimes:** Prefill ($q = T$) is a compute-bound **GEMM**; autoregressive decode ($q = 1$) is a memory-bandwidth-bound **GEMV** with $\text{AI}(1) \approx 2/b_w$ FLOPs/byte.
- **GQA:** Sharing $H_{kv}$ KV heads across $H_q$ query heads shrinks KV memory and bandwidth by $g = H_q / H_{kv}$ (`6×` on `Qwen2.5-1.5B`, `7×` on `Qwen2.5-7B`).
- **RoPE Geometry:** RoPE is an orthogonal rotation $R_p$ whose dot product depends only on relative offset $p_k - p_q$; un-rotating to **pre-RoPE** space is essential for sparse dictionary compression and position-decoupled KV retrieval.
- **FlashAttention:** Online softmax tiling keeps $Q K^\top$ inside SRAM, cutting HBM I/O from $\Theta(T^2)$ to $\Theta(T^2 d^2 / M_{\text{SRAM}})$ and peak memory to $O(T)$—requiring `output_attentions=False` at all times.
