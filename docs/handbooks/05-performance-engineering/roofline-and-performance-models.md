# Roofline & Performance Models

> **Handbook 05 — Performance Engineering** | Prerequisite: [03-GPU Architecture](../03-gpu-architecture-and-cuda/gpu-architecture-and-memory-hierarchy.md) · Related: [02-Transformer Computation](../02-llm-inference-engineering/transformer-computation.md)

---

## 1. The Roofline Model

### 1.1 Intuition
Every GPU kernel is constrained by at least one of two physical ceilings: how fast the silicon can execute arithmetic instructions (**peak compute throughput**) and how fast it can stream operands from off-chip memory (**peak memory bandwidth**). Optimizing arithmetic on a kernel starved for memory bytes yields zero speedup; compressing memory traffic on a compute-saturated kernel yields zero speedup. The **Roofline Model** (Williams, Waterman, & Patterson, 2009) plots both ceilings on a single log-log chart so you know *before writing a single line of code* which ceiling governs your kernel.

### 1.2 Mental Model
Imagine a factory assembly line (Tensor Cores) fed by a single highway (GDDR6/HBM memory bus):
- If each truck carries raw materials that require 500 minutes of assembly work, the factory floor is the bottleneck (**compute-bound**).
- If each truck carries materials that take 0.5 minutes to assemble, the assembly line sits idle waiting for trucks (**memory-bandwidth-bound**).

### 1.3 Mathematical Formulation
Define **Arithmetic Intensity** $I$ (units: $\text{FLOP}/\text{Byte}$):
$$I = \frac{W_{\text{FLOPs}}}{Q_{\text{Bytes}}}$$
where $W_{\text{FLOPs}}$ is the total floating-point operations executed and $Q_{\text{Bytes}}$ is total bytes transferred between off-chip memory (HBM/GDDR6) and on-chip SRAM/registers.

The attainable performance $P$ (units: $\text{FLOP/s}$) is bounded by:
$$P(I) \le \min\!\left(P_{\text{peak}},\; I \cdot \text{BW}_{\text{peak}}\right)$$
where $P_{\text{peak}}$ is peak hardware compute ($\text{FLOP/s}$) and $\text{BW}_{\text{peak}}$ is peak off-chip memory bandwidth ($\text{Bytes/s}$).

The **Ridge Point** $I_{\text{ridge}}$ is the exact arithmetic intensity where compute and memory ceilings intersect:
$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

- If $I < I_{\text{ridge}}$: **Memory-Bandwidth-Bound** — speedup requires reducing $Q_{\text{Bytes}}$ (quantization, KV compression, kernel fusion) or increasing batch size $B$ to reuse loaded weights.
- If $I \ge I_{\text{ridge}}$: **Compute-Bound** — speedup requires Tensor Core utilization, algorithmic FLOP reduction, or sparsity.

#### Worked Numerical Examples: Elementwise Op vs. Dense GEMM
1. **Elementwise RMSNorm** on $x \in \mathbb{R}^{2304}$ in FP16 ($2\text{ B/elem}$):
   - Reads $x$ (`4,608 B`) + scale $\gamma$ (`4,608 B`) and writes $y$ (`4,608 B`) $\implies Q_{\text{Bytes}} = 13{,}824\text{ B}$.
   - Computes $x_i^2$, sum, `rsqrt`, and scale multiply: $W_{\text{FLOPs}} \approx 4 \times 2{,}304 = 9{,}216\text{ FLOPs}$.
   - Arithmetic Intensity: $I = 9{,}216 / 13{,}824 = \mathbf{0.67\text{ FLOP/Byte}}$ — **340× below** the RTX 4060 ridge point! That is why an eager 5-op PyTorch RMSNorm (which does 5 HBM round-trips!) runs `6.86×` slower than a single fused `F.rms_norm` kernel.
2. **Large FP16 GEMM** ($M = 1{,}024, N = 3{,}584, K = 3{,}584$):
   - $W_{\text{FLOPs}} = 2 \cdot 1024 \cdot 3584 \cdot 3584 = 26.30\text{ GFLOP}$.
   - $Q_{\text{Bytes}} = 2 \cdot (1024 \cdot 3584 + 3584^2 + 1024 \cdot 3584) = 40.37\text{ MB}$.
   - Arithmetic Intensity: $I = 26.30 \times 10^9 / 40.37 \times 10^6 = \mathbf{651.5\text{ FLOP/Byte}}$ — cleanly **compute-bound** on RTX 4060 (`227`), A100 (`153`), and H100 (`295`)!

### 1.4 Worked Hardware Comparison: RTX 4060 Laptop vs. A100 SXM4 vs. H100 SXM5

For single-token decode of a dense linear layer with weight width $b_w$ bytes/param and batch size $B$, $I_{\text{decode}}(B) \approx \frac{2 B}{b_w}$. The **minimum batch size to reach the compute ridge point** (saturate Tensor Cores) is therefore:

$$B_{\text{ridge}} = \left\lceil \frac{b_w}{2} \cdot I_{\text{ridge}} \right\rceil$$

| Hardware | Precision | $P_{\text{peak}}$ (TFLOP/s) | $\text{BW}_{\text{peak}}$ (GB/s) | Ridge $I_{\text{ridge}}$ (FLOP/B) | $B_{\text{ridge}}$ (FP16, $b_w=2$) | $B_{\text{ridge}}$ (NF4, $b_w=0.5$) | Theoretical `Qwen2.5-7B` NF4 ($4.5\text{ GB}$, 75% BW) |
|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 4060 Laptop (`sm_89`, AC TDP)** | FP16 Tensor Core (dense) | `~58.2` | `256` (GDDR6) | **`~227`** | `227` | `57` | **`~42.7 tok/s`** (`36.85` measured) |
| **RTX 4060 Laptop (`sm_89`, 15W battery)** | FP16 Tensor Core (throttled) | `~18–25` | `~180–220` | **`~90–125`** | `~105` | `~27` | **`~30–36 tok/s`** (`18.6` under power cap) |
| **A100 SXM4 80GB (`sm_80`)** | FP16 Tensor Core | `312` | `2,039` (HBM2e) | **`153`** | `153` | `39` | **`~340 tok/s`** (`~102 tok/s` in FP16) |
| **H100 SXM5 80GB (`sm_90`)** | FP16 Tensor Core | `989.5` | `3,350` (HBM3) | **`295`** | `295` | `74` | **`~558 tok/s`** (`~168 tok/s` in FP16) |

**Worked Calculation (Why `90 tok/s` on 7B NF4 Is Physically Impossible on RTX 4060 without Speculation):**
Streaming $Q_W \approx 4.5\text{ GB}$ of 4-bit weights per token at `90 tok/s` requires sustained bandwidth of $4.5\text{ GB} \times 90\text{ s}^{-1} = \mathbf{405\text{ GB/s}}$ — exceeding the RTX 4060's `256 GB/s` theoretical hardware pin ceiling by **`1.58×`**! On A100 (`2,039 GB/s`) or H100 (`3,350 GB/s`), the exact same 7B NF4 model clears `340–558 tok/s` easily, whereas on an RTX 4060 the *only* way past `42.7 tok/s` at $B=1$ is **speculative decoding** (amortizing one weight read across $\gamma + 1$ tokens).

> **Epistemic Note:** RTX 4060 AC peak bandwidth (`256 GB/s`, 128-bit bus @ 16 Gbps GDDR6) and datacenter A100/H100 specs are architectural datasheet values; battery-throttled effective throughput depends on dynamic power-cap clocks (`13.9–15.45 W` measured via `nvidia-smi`).

```mermaid
flowchart LR
    A["Measure Kernel\nW_FLOPs and Q_Bytes"] --> B["Compute Intensity\nI = W_FLOPs / Q_Bytes"]
    B --> C{"I < I_ridge ?"}
    C -->|Yes: Memory-Bound| D["Reduce HBM Bytes:\nQuantization, KV Compression,\nKernel Fusion, Larger Batch B"]
    C -->|No: Compute-Bound| E["Reduce FLOPs / Raise Utilization:\nTensor Cores, Speculative Draft,\nTiled GEMM"]
```

---

## 2. Prefill vs. Autoregressive Decode on the Roofline

Consider a linear projection $Y = X W^{\top}$ with $X \in \mathbb{R}^{(B \cdot T) \times D_{\text{in}}}$ and $W \in \mathbb{R}^{D_{\text{out}} \times D_{\text{in}}}$ stored in $b_w$ bytes/weight (FP16: $b_w = 2$; NF4/INT4: $b_w = 0.5$):
- **FLOPs:** $W_{\text{FLOPs}} = 2 \cdot (B T) \cdot D_{\text{in}} \cdot D_{\text{out}}$
- **Weight Bytes:** $Q_W = b_w \cdot D_{\text{in}} \cdot D_{\text{out}}$
- **Activation Bytes:** $Q_A \approx 2 \cdot (B T) \cdot (D_{\text{in}} + D_{\text{out}})$

For **Decode ($B=1, T=1$)**, $Q_W \gg Q_A$, so:
$$I_{\text{decode}} \approx \frac{2 \cdot 1 \cdot D_{\text{in}} D_{\text{out}}}{b_w \cdot D_{\text{in}} D_{\text{out}}} = \frac{2}{b_w}$$
- **FP16 weights ($b_w = 2$):** $I_{\text{decode}} \approx 1\text{ FLOP/Byte}$ — **227× below the RTX 4060 ridge point!**
- **4-bit NF4 weights ($b_w = 0.5$):** $I_{\text{decode}} \approx 4\text{ FLOP/Byte}$ — still **56× below the ridge point**, but streaming $4\times$ fewer bytes/token directly raises the theoretical decode ceiling by $4\times$.
- **Prefill ($B=1, T=1024$):** $I_{\text{prefill}} \approx \frac{2 \cdot 1024}{2} \approx 1024\text{ FLOP/Byte} > I_{\text{ridge}}$ — cleanly **compute-bound**.

### 2.1 Minimal Roofline & Crossover $T^*$ Analyzer (Python)
```python
def decode_roofline_tok_s(
    model_weight_gb: float,
    kv_read_gb_per_tok: float,
    peak_bw_gb_s: float = 256.0,
    bw_efficiency: float = 0.75,
) -> float:
    """Upper-bound B=1 decode throughput assuming pure HBM bandwidth limit."""
    total_gb_per_tok = model_weight_gb + kv_read_gb_per_tok
    effective_bw = peak_bw_gb_s * bw_efficiency
    return effective_bw / max(total_gb_per_tok, 1e-9)

def kv_weight_crossover_tokens(
    model_weight_gb: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    batch_size: int = 1,
    kv_bytes_per_elem: float = 2.0,
) -> float:
    """Exact context length T* where KV-cache HBM reads equal model weight reads."""
    bytes_per_token = 2 * batch_size * num_layers * num_kv_heads * head_dim * kv_bytes_per_elem
    return (model_weight_gb * 1e9) / bytes_per_token

# Qwen2.5-7B NF4 (4.5 GB) on RTX 4060 (256 GB/s @ 75% eff = 192 GB/s)
print(f"Qwen-7B short-ctx ceiling: {decode_roofline_tok_s(4.5, 0.0):.1f} tok/s")
print(f"Qwen-7B FP16 T* (B=1):     {kv_weight_crossover_tokens(4.5, 28, 4, 128, 1):.0f} tok")
print(f"Inkling-2-Mini T* (B=1):   {kv_weight_crossover_tokens(0.87, 48, 8, 128, 1):.0f} tok")
```

### 2.2 GQA Attention & The KV-Cache Bandwidth Crossover ($T^*$)
During autoregressive decode, each token streams both **model weights** ($Q_W$) and **KV-cache history** ($Q_{\text{KV}}(B, T)$):
$$Q_{\text{KV}}(B, T) = 2 \cdot B \cdot L \cdot H_{\text{kv}} \cdot T \cdot D \cdot b_{\text{kv}}$$
where $b_{\text{kv}}$ is bytes per KV element ($2\text{ B}$ for FP16; $\approx 0.39\text{ B/elem}$ effective for ElasticLexico at $s=16, D=128$, since $50\text{ B} / 128 = 0.3906\text{ B}$).

The **KV-to-Weight Crossover Context Length $T^*$** is the sequence length where KV-cache reads equal model weight reads ($Q_{\text{KV}}(B, T^*) = Q_W$):
$$T^* = \frac{Q_W}{2 \cdot B \cdot L \cdot H_{\text{kv}} \cdot D \cdot b_{\text{kv}}}$$

| Model | $Q_W$ (Weights) | $L \times H_{\text{kv}} \times D$ | Full FP16 KV ($B=1$) $T^*$ | StoikovKV Hybrid ($B=1$) $T^*$ | Effect of Batch $B$ |
|---|---:|---|---:|---:|---|
| **`Qwen2.5-7B-Instruct` (NF4)** | `~4.5 GB` | `28 × 4 × 128` | `~78,600` tokens | `~464,000` tokens (`5.90×` higher) | $T^* \propto 1/B$ (at $B=8$, FP16 crosses at `~9.8K`) |
| **`Inkling-2-Mini` (48L Looped FP16)** | `~0.87 GB` | `48 × 8 × 128` | `~4,420` tokens | `~19,700` tokens (`4.46×` higher) | KV dominates **far earlier** because 24 physical layers loop to 48 logical KV layers! |

**Engineering Insight:** Because `Inkling-2-Mini` reuses 24 physical weight layers across 48 logical KV passes, its $Q_W$ is tiny (`0.87 GB`) while its KV footprint is huge (`384` KV heads/token). That is why KV compression delivers immediate decode throughput gains on looped/small-weight models and on batched serving ($B \ge 4$), whereas on $B=1$ `Qwen2.5-7B` at $4\text{K}$ context, KV compression is primarily a **VRAM capacity & concurrency multiplier** until $T$ or $B$ grows.

### 2.3 Speculative Decoding, QKV Fusion & Split-K FlashDecoding on the Roofline
1. **Speculative Verification Raises Weight Arithmetic Intensity:** Verifying $\gamma$ draft tokens plus the anchor token in one parallel pass runs GEMM with batch dimension $M = \gamma + 1$ over the same weight tensor $W$:
   $$I_{\text{verify}}(\gamma) \approx \frac{2 (\gamma + 1)}{b_w}$$
   At $\gamma = 6$, each HBM weight read produces up to $7\times$ more useful FLOPs (and up to $7$ tokens), turning $B=1$ decode into a mini-GEMM that moves rightward up the Roofline slope.
2. **QKV + Gate Projection Fusion:** Computing `Q`, `K`, `V`, and `Gate` via 4 separate `nn.Linear` calls reads `hidden_states` 4 times and incurs 4 kernel launches per layer (`4 × 48 = 192` launches on Inkling). Packing $[W_Q; W_K; W_V; W_G]$ into one contiguous matrix cuts launch count by $4\times$ and improves L2/register reuse of the input activation vector.
3. **GQA-Group Sharing & Split-K in Fused Sparse Attention:** In `_fused_lexico_sdpa_kernel`, launching 1 CTA per query head (`grid = (B * H_q,)`) causes two Roofline penalties:
   - **Memory Amplification:** With GQA ratio $g = H_q / H_{\text{kv}}$ (`g = 7` on Qwen-7B, `g = 3` on Inkling), each compressed KV head is decompressed $g$ times redundantly from HBM/L2. Tiling all $g$ query heads into a single CTA per KV head cuts KV/dictionary traffic by $g\times$.
   - **SM Under-Occupancy:** Launching only `H_q` CTAs (e.g., `28` CTAs on `24` SMs) leaves SMs idle during tail waves and serializes the entire $T$-token loop on a single warp group. Partitioning $T$ into $P$ splits (`grid = (B * H_kv, P)`, Split-K FlashDecoding) followed by a lightweight log-sum-exp reduction saturates all SMs while preserving `0 MB` transient KV HBM allocation.

---

## 3. Amdahl's Law & Little's Law in LLM Serving

### 3.1 Amdahl's Law for Speculative Decoding & Kernel Fusion
If a fraction $f \in [0, 1]$ of total token latency is accelerated by factor $S$, end-to-end speedup is:
$$S_{\text{total}} = \frac{1}{(1 - f) + f / S}$$

**Worked Numerical Examples from StoikovKV:**
1. **CUDA Graphs on Bandwidth-Bound GEMVs (`T-01`):** On a 48-layer `2304×2304` FP16 decode (`509 MB` weights), pure HBM transfer takes $509\text{ MB} / 256\text{ GB/s} \approx 1.99\text{ ms}$, while Python/CUDA host launch overhead is only `~0.25 ms` ($f \approx 0.25 / 2.25 = 0.111$). Even if CUDA Graphs sped up host dispatch by $S = 5\times$, Amdahl's Law caps total speedup at:
   $$S_{\text{total}} = \frac{1}{(1 - 0.111) + 0.111 / 5} = \mathbf{1.10\times}$$
   (Matching our measured `2.248 → 2.204 ms` = `1.02×` on pure GEMVs; whereas on 480 tiny cache/norm/RoPE ops, $f > 0.5$ and kernel fusion/CUDA Graphs yield massive wins!)
2. **48-Pass `F.rms_norm` + `W_QKVG` Fusion on `Inkling-2-Mini` (`2026-12-02`):** Combined eager time for `48× RMSNorm` (`2.024 ms`) + `48× 4-way Q/K/V/G` (`7.750 ms`) was `9.774 ms/token`. Fusing `F.rms_norm` (`6.86× → 0.295 ms`) and `W_QKVG` (`1.21× → 6.388 ms`) cut those two stages to `6.683 ms/token` — saving **`3.09 ms/token`** directly on the hot path!
3. **4K `Qwen2.5-7B` KV Compression:** KV reads are `227.5 MB` vs `~4.5 GB` weights ($f \approx 4.8\%$ of bytes). Compressing KV by `83.04%` (`5.90×`) saves massive VRAM (enabling long contexts on 8 GB GPUs) while $B=1$ end-to-end `tok/s` remains weight-bandwidth limited until context grows to `32K+` or batch size $B$ increases.

### 3.2 Little's Law for Serving Systems
In steady-state serving (`server/main.py`, `src/stoikov_kv/server.py`, `stoikov-inference/`), average concurrent in-flight requests $N$ equals arrival rate $\lambda$ (req/s) times mean end-to-end latency $W$ (s):
$$N = \lambda \cdot W$$

**Worked Numerical Example (`128 MB` KV Pool on `Qwen2.5-1.5B-Instruct`, $T = 1{,}024$):**
- Suppose each request takes $W = 1.6\text{ s}$ and requires `28.4 MB` of Full FP16 KV cache. A `128 MB` KV pool caps concurrency at $N_{\max} = \lfloor 128 / 28.4 \rfloor = \mathbf{4}$ requests, limiting sustainable arrival rate to $\lambda_{\max} = 4 / 1.6 = \mathbf{2.5\text{ req/s}}$ (`70.8 tok/s` measured).
- With StoikovKV Hybrid (`4.56×` smaller KV = `6.03 MB/req`), $N_{\max}$ rises to `12+` concurrent requests (`72.33 MB` at $B=12$), raising measured system throughput to **`149.1 tok/s` (`2.11×`)**!
- Similarly, on `Qwen2.5-7B` at `4K` context, reducing per-request KV footprint by `5.90×` (`83.04%` saved: `227.50 → 38.58 MB`) increases maximum safe concurrency $N_{\max}$ by **`~5.9×`** before VRAM exhaustion.

---

## 4. Revision Summary

- **Key Formula:** $I = W_{\text{FLOPs}} / Q_{\text{Bytes}}$, $I_{\text{ridge}} = P_{\text{peak}} / \text{BW}_{\text{peak}}$.
- **Decode Physics:** $B=1$ decode has $I \approx 2 / b_w \ll I_{\text{ridge}}$ — strictly memory-bandwidth bound.
- **StoikovKV Takeaway:** Compressing KV cache (`ElasticLexicoCodec`, `StoikovKVCache`) slashes VRAM and increases batch concurrency $N_{\max}$; beating the $B=1$ weight-bandwidth wall requires **speculative decoding** (`MatryoshkaSpeculativeDecoder` amortizing target weight reads over $\gamma$ tokens) and **kernel fusion** (`triton_kernels.py`).
