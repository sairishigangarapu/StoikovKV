# Chapter 4 — Quantization, Speculative Decoding & Parallelism

> **Navigation:** **Prev:** [Chapter 3 — Batching, Scheduling & Serving](./batching-scheduling-and-serving.md) | [Handbook Overview](./README.md)

---

## 1. Intuition

Chapter 1 established the central physics of autoregressive LLM decode: **every generated token forces the GPU to stream the entire model's weights and active KV cache out of HBM just to perform a single matrix-vector product**. Once we have minimized KV cache bytes (Chapter 2) and maximized batch utilization (Chapter 3), three orthogonal levers remain to break through the HBM bandwidth and capacity walls:

1. **Quantization (Shrink the Bytes):** Store weights (and/or KV cache coefficients) in 8-bit or 4-bit formats instead of 16-bit floats. Because decode is bandwidth-bound, halving weight bytes roughly doubles decode speed *and* halves VRAM footprint—letting a 7B model (`14 GB` in FP16) fit 100% on an 8 GB laptop GPU.
2. **Speculative Decoding (Amortize the Weight Read):** Reading model weights for $q = 1$ token takes nearly the same wall-clock time as reading them for $q = \gamma + 1$ tokens in parallel (until we hit the compute ridge point). If a cheap draft step proposes $\gamma$ candidate tokens and the full target verifies all $\gamma + 1$ positions in **one** parallel forward pass using mathematically exact rejection sampling, we emit up to $\gamma + 1$ tokens per target weight read with **zero distributional distortion**.
3. **Parallelism (Multiply HBM & Compute):** When a model or context exceeds a single GPU's VRAM or latency budget, we partition weights, layers, sequence chunks, or MoE experts across $N$ GPUs—trading HBM bandwidth for NVLink/InfiniBand communication.

---

## 2. Mental Model

```mermaid
flowchart TD
    B["Memory-Bandwidth Wall (Decode GEMV: AI ~ 1 FLOP/B)"] --> Q["1. Quantization (Shrink b_w & b_kv)"]
    B --> S["2. Speculative Decoding (Amortize 1 Weight Read Across gamma+1 Tokens)"]
    B --> P["3. Parallelism (Aggregate N x HBM Bandwidth & VRAM)"]
    Q --> Q1["Weight-Only W4A16 (NF4 Double Quant, AWQ, GPTQ, Marlin)"]
    Q --> Q2["KV Quant (QuantizedInt8Values per-vector scale)"]
    S --> S1["Matryoshka Self-Speculation (m=4 Draft -> s=16 Parallel Verify)"]
    S1 --> S2["Exact Rejection Sampling (100% Lossless Distribution p(x))"]
    P --> P1["TP (Intra-Node NVLink) / PP (Inter-Node) / CP (Long Context) / EP (MoE)"]
```

Each lever attacks a different factor in the decode latency equation:

$$
t_{\text{tok}} \approx \frac{1}{\mathbb{E}[\tau]} \cdot \frac{\left(N_{\text{params}} \cdot b_w + M_{\text{KV}}\right) / N_{\text{TP}}}{\text{BW}_{\text{HBM}}} + t_{\text{comm}}
$$

- **Quantization** reduces $b_w$ (and $M_{\text{KV}}$).
- **Speculative Decoding** divides total time by $\mathbb{E}[\tau] > 1$ expected tokens per cycle.
- **Parallelism** divides per-GPU bytes by $N_{\text{TP}}$ at the cost of collective communication $t_{\text{comm}}$.

---

## 3. Mathematical Formulation

### Symbol & Unit Table

| Symbol | Meaning | Units / Typical Value |
|---|---|---|
| $b_w$ | Effective bits (or bytes) per weight parameter | bytes/param (`2.0` FP16, `1.0` INT8, `~0.51` NF4 DQ) |
| $s_q, z_q$ | Quantization scale factor and zero-point | FP16 scalar |
| $p(x), q(x)$ | Target distribution, draft distribution over vocabulary $\mathcal{V}$ | probability in $[0, 1]$ |
| $\gamma$ | Speculative draft horizon (`gamma_spec`, e.g. `4` or `6`) | integer tokens/cycle |
| $\alpha$ | Per-token acceptance probability $\mathbb{E}_{x \sim q}[\min(1, p(x)/q(x))]$ | dimensionless in $[0, 1]$ |
| $\mathbb{E}[\tau]$ | Expected number of committed tokens per verify cycle | tokens/cycle in $[1, \gamma+1]$ |
| $\text{TVD}(p, q)$ | Total Variation Distance $\frac{1}{2}\sum_x \lvert p(x) - q(x)\rvert$ | dimensionless in $[0, 1]$ |
| $N_{\text{TP}}, N_{\text{PP}}$ | Tensor Parallel / Pipeline Parallel degree | integer GPUs |

### 3.1 Weight-Only Quantization & GEMV Bandwidth Math

In **weight-only quantization (W4A16 / W8A16)**, weights $W$ are stored in 4-bit or 8-bit in HBM, dequantized on-the-fly into FP16 registers inside the GEMV kernel, and multiplied by FP16 activations $x$:

- **FP16 vs. BF16:** FP16 has 5 exponent / 10 mantissa bits (higher precision, narrow range $\pm 65{,}504$); BF16 has 8 exponent / 7 mantissa bits (same dynamic range as FP32, immune to overflow). Both cost `2.0 bytes/param`.
- **INT8 (`W8A16` / `LLM.int8()`):** Symmetric affine quantization $w_q = \operatorname{clamp}(\operatorname{round}(w / s_q), -127, 127)$ cuts HBM weight traffic by **`2×`** (`1.0 byte/param`).
- **NF4 + Double Quantization (`bitsandbytes`):** Neural network weights follow a zero-centered Normal distribution $\mathcal{N}(0, \sigma^2)$. **NormalFloat4 (NF4)** places its 16 quantization levels at the exact quantiles of $\mathcal{N}(0, 1)$ (information-theoretically optimal for normal weights). With blocksize `64`, each FP32 block scale adds `32 / 64 = 0.5 bits/param`. **Double Quantization (DQ)** quantizes the block scales themselves to FP8 with a second-level blocksize of `256`, reducing scale overhead from `0.5` to `8/64 + 32/(64·256) ≈ 0.127 bits/param`—yielding **`~4.13 bits/param` (`0.516 B/param`)**, a **`3.88×`** reduction vs. FP16!
- **AWQ / GPTQ / Marlin:**
  - **GPTQ** uses second-order Hessian information ($H = 2 X X^\top$) to compensate quantization error in unquantized columns.
  - **AWQ** observes that `~1%` of salient weight channels (identified by activation magnitude) dominate error; per-channel scaling protects them without mixed-precision kernels.
  - **Marlin** is a hand-tuned FP16×INT4 CUDA kernel using asynchronous global-to-shared copies (`cp.async`), register-level bit-unpacking (L2/LUT-free ALU shifts), and warp-level Tensor Core MMA (`mma.sync`), sustaining near-100% HBM bandwidth up to $B \approx 16$–$32$.

For a `7B` model (`~7.6B` params), HBM weight read per decode step drops from **`15.2 GB` (FP16)** to **`~3.9 GB` (W4A16)**—raising single-token GEMV arithmetic intensity from `1.0` to **`4.0 FLOPs/byte`** and unlocking up to **`~3.8×`** bandwidth speedup (and fitting 100% in 8 GB VRAM!).

### 3.2 KV-Cache Quantization (`QuantizedInt8Values` vs. KIVI-2bit)

In `src/stoikov_kv/elastic_lexico.py`, sparse dictionary coefficients $y \in \mathbb{R}^s$ are quantized symmetrically per vector:

$$
s_{\text{fp16}} = \operatorname{fp16}\!\left(\frac{\max_j |y_j|}{127.0}\right), \qquad
q_j = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{y_j}{s_{\text{fp16}}}\right),\, -127,\, 127\right) \in \text{int8}
$$

Because each vector keeps its own FP16 scale, dynamic range is preserved across heads and tokens with exact zero-vector safety (`max_abs <= 1e-12 -> scale = 0, q = 0`).

By contrast, **uniform 2-bit asymmetric group quantization** (`_quantize_lowbit_2bit` in `src/stoikov_kv/cache.py`: 44 B/vec = `32 B` packed 2-bit codes + `12 B` min/scale across 3 channel groups) has only 4 discrete levels per channel group. On real `Qwen2.5-1.5B` and `Qwen2.5-3B` NIAH benchmarks (`01_BENCHMARK_NUMBERS.md`), uniform KIVI-2bit collapses needle accuracy to **`0.0%` (`0/20`)** and **`6.2%` (`1/16`)** because sharp retrieval keys cannot survive 2-bit quantization noise.

### 3.3 Exact Lossless Speculative Decoding Proof (Leviathan et al., 2023; Chen et al., 2023)

Let $p(x)$ be the target model's next-token probability distribution and $q(x)$ be the draft distribution over vocabulary $\mathcal{V}$. We sample a candidate $x \sim q$, draw $u \sim \text{Uniform}(0, 1)$, and:
- **Accept $x$** if $u < \min\!\left(1, \frac{p(x)}{q(x)}\right)$ (convention: if $q(x) = 0$, $x$ is never drafted, so its acceptance contribution is $0$).
- **Reject $x$** otherwise, and resample a corrected token $x' \sim p_{\text{res}}(x)$ from the normalized residual distribution:
  $$p_{\text{res}}(x) = \frac{\max(0, p(x) - q(x))}{\sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))}$$

**Complete Proof of Exact Marginal Equivalence ($\mathbb{P}(X = x) = p(x)$):**
First, compute the total acceptance probability $\alpha$ and total rejection probability $1 - \alpha$:

$$
\alpha = \sum_{y \in \mathcal{V}} q(y) \min\!\left(1, \frac{p(y)}{q(y)}\right) = \sum_{y \in \mathcal{V}} \min(q(y), p(y))
$$

Note that even if $q(y) = 0$ for some $y$, $q(y)\min(1, p(y)/q(y)) = 0 = \min(0, p(y))$, so the identity holds for all $y \in \mathcal{V}$. Using the pointwise identity $p(y) - \min(p(y), q(y)) = \max(0, p(y) - q(y))$:

$$
1 - \alpha = \sum_{y \in \mathcal{V}} p(y) - \sum_{y \in \mathcal{V}} \min(p(y), q(y)) = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y)) = \text{TVD}(p, q)
$$

Notice that the normalization constant of $p_{\text{res}}(x)$ is **identically $1 - \alpha$**! (If $\alpha = 1$, then $p \equiv q$ everywhere and rejection never occurs.) For $\alpha < 1$, compute the total probability of emitting any token $x \in \mathcal{V}$ via either acceptance or rejection-resampling:

$$
\begin{aligned}
\mathbb{P}(X = x) &= \mathbb{P}(\text{draft } x \text{ and accept}) + \mathbb{P}(\text{reject}) \cdot p_{\text{res}}(x) \\
&= q(x) \min\!\left(1, \frac{p(x)}{q(x)}\right) + (1 - \alpha) \cdot \frac{\max(0, p(x) - q(x))}{1 - \alpha} \\
&= \min(q(x), p(x)) + \max(0, p(x) - q(x)) \\
&= p(x) \qquad \forall x \in \mathcal{V} \quad \blacksquare
\end{aligned}
$$

*(Case check: if $p(x) \ge q(x)$, $\min = q(x)$ and $\max = p(x) - q(x)$, summing to $p(x)$; if $p(x) < q(x)$, $\min = p(x)$ and $\max = 0$, also summing to $p(x)$.)*

**Worked Numerical Example (3-Token Vocabulary $\mathcal{V} = \{A, B, C\}$):**
Let target $p = [0.60,\; 0.30,\; 0.10]$ and draft $q = [0.40,\; 0.50,\; 0.10]$:
1. **Acceptance Probabilities:** $\min(p, q) = [0.40,\; 0.30,\; 0.10] \implies \alpha = 0.40 + 0.30 + 0.10 = \mathbf{0.80}$ (rejection rate $1 - \alpha = \mathbf{0.20} = \text{TVD}(p, q)$).
2. **Residual Distribution:** $\max(0, p - q) = [0.20,\; 0.00,\; 0.00] \implies p_{\text{res}} = [1.00,\; 0.00,\; 0.00]$.
3. **Verify Exact Output Marginals:**
   - $\mathbb{P}(X = A) = 0.40 \cdot 1 + 0.20 \cdot 1.00 = \mathbf{0.60} = p(A)$
   - $\mathbb{P}(X = B) = 0.50 \cdot \frac{0.30}{0.50} + 0.20 \cdot 0.00 = \mathbf{0.30} = p(B)$
   - $\mathbb{P}(X = C) = 0.10 \cdot 1 + 0.20 \cdot 0.00 = \mathbf{0.10} = p(C)$ — **100% lossless!**

#### Expected Tokens per Cycle & Matryoshka Self-Speculation Speedup Law
Under an i.i.d. per-token acceptance rate $\alpha$ over a draft horizon $\gamma$ (with 1 guaranteed bonus/correction token per verify pass), the expected number of committed tokens per cycle is a truncated geometric sum:

$$
\mathbb{E}[\tau] = \sum_{k=0}^{\gamma} \alpha^k = \begin{cases} \dfrac{1 - \alpha^{\gamma + 1}}{1 - \alpha}, & \alpha < 1 \\ \gamma + 1, & \alpha = 1 \end{cases}
$$

Let $c_{\text{draft}} = t_{\text{draft}} / t_{\text{target}}$ be the relative wall-clock cost of one draft step and $c_{\text{verify}} \approx 1.0$ be the relative cost of one parallel $\gamma + 1$ verification pass (since $B=1$ decode is weight-bandwidth-bound up to $\gamma + 1 \ll I_{\text{ridge}}$). The **end-to-end speculative wall-clock speedup** is:

$$
S_{\text{spec}}(\gamma, \alpha, c_{\text{draft}}) = \frac{\mathbb{E}[\tau]}{\gamma \cdot c_{\text{draft}} + c_{\text{verify}}}
$$

**Worked Matryoshka Self-Speculation Examples:**
1. **`Inkling-2-Mini` (6-Layer Pre-Loop Draft $\to$ 48-Layer Target, $\gamma = 6$):** The 6-layer prelude draft runs `8×` fewer layers ($c_{\text{draft}} \approx 1/8 = 0.125$). On in-domain code generation ($\alpha \approx 1.0 \implies \mathbb{E}[\tau] = 7.0$):
   $$S_{\text{theoretical}} = \frac{7.0}{6(0.125) + 1.0} = \frac{7.0}{1.75} = \mathbf{4.00\times}$$
   Accounting for verification compute overhead ($c_{\text{verify}} \approx 1.15$) and host Python/HTTP framing yields our measured **`2.40×` (battery)**, **`2.53×` (AC CLI)**, and **`3.30×` (AC FastAPI)**!
2. **`Qwen2.5-1.5B` (Matryoshka KV Draft $m=4$ $\to$ $s=16$, $\gamma = 4$):** At $\alpha = 0.96$, $\mathbb{E}[\tau] = (1 - 0.96^5)/0.04 \approx \mathbf{4.62\text{ tokens/cycle}}$ (measured `4.71 tok/cyc` at `66.25%` KV bandwidth saved). Because $m=4$ still runs all 28 model weight layers, it maximizes **KV bandwidth savings** (`66.25%`), whereas combining it with layer-early-exit (`Inkling-2-Mini` 6L) maximizes **wall-clock `tok/s`**.

---

## 4. Computational Mechanics

### 4.1 Zero-Stall Greedy Sync & Why `dyn_gamma > gamma_spec` Regresses

In Python/PyTorch speculative loops, two subtle CUDA engineering pitfalls can erase theoretical speedups:
1. **Per-Token `.item()` Synchronization Stalls:** Calling `int(draft_ids[j].item())` inside a `for j in range(gamma)` loop forces a full CPU–GPU pipeline stall (`cudaStreamSynchronize`) on every single token. In `matryoshka_speculative_generate` (`src/stoikov_kv/matryoshka_spec.py`, lines 264–308), the greedy verification fast path keeps all `cur_gamma` draft tokens on GPU, computes `p_argmax_gpu = logits[0].argmax(dim=-1)` on GPU, and executes **one single GPU→CPU transfer per cycle**:
   ```python
   pair_cpu = torch.cat([d_vec_gpu, p_argmax_gpu], dim=0).tolist()
   ```
   This eliminates $\gamma$ intermediate host-device synchronizations per cycle!
2. **Why `dyn_gamma > gamma_spec` Regresses (Cold cuBLAS/SDPA Shapes):** It is tempting to let adaptive horizon control expand `dyn_gamma` beyond `gamma_spec` (e.g., `6 → 8 → 10`) on 100% acceptance streaks. In practice, expanding `dyn_gamma > gamma_spec` **regresses wall-clock throughput** because `verify_inp` has shape `[1, cur_gamma + 1]`. Every novel `cur_gamma + 1` sequence length triggers cold cuBLAS GEMM heuristic selection / workspace re-allocation and SDPA kernel dispatch misses, while also amplifying wasted draft steps on the first rejection. Therefore, `matryoshka_spec.py` strictly enforces `max_dyn_gamma = int(gamma_spec)`—allowing `dyn_gamma` to *contract* on rejection (`max(2, min(gamma_spec, n_accepted + 2))`) and recover up to `gamma_spec` on 100% acceptance, never exceeding it.

### 4.2 Multi-GPU Parallelism Modes

| Parallelism | What Is Sharded | Communication Primitive | Best Hardware Topology |
|---|---|---|---|
| **Tensor Parallelism (TP)** | Attention heads & MLP columns/rows (`Megatron-LM`: column-parallel `W_QKV`, `W_gate/up` → row-parallel `W_O`, `W_down`) | 2× `AllReduce` per Transformer layer (after `O_proj` and `down_proj`) | Intra-node NVLink / NVSwitch (`2–8` GPUs); minimizes per-token latency |
| **Pipeline Parallelism (PP)** | Contiguous blocks of Transformer layers across GPUs | Point-to-point `Send/Recv` of activations `[B, q, D_model]` between stages | Inter-node InfiniBand/Ethernet; increases throughput, adds pipeline bubble latency |
| **Sequence / Context Parallelism (SP / CP)** | Sequence length $T$ across GPUs (**DeepSpeed Ulysses** all-to-all across heads; **Ring Attention** overlaps KV block P2P transfers with FlashAttention compute) | `AllToAll` (Ulysses) or ring `Send/Recv` of KV blocks (Ring Attention) | Ultra-long contexts ($128\text{K}$–$1\text{M}+$ tokens) where single-GPU KV OOMs |
| **Expert Parallelism (EP)** | Distinct MoE experts placed on different GPUs | `AllToAll` token dispatch & combine around MoE FFN layers | Sparse MoE models (`Mixtral`, `DeepSeek-V3`, `Qwen3-MoE`) |

---

## 5. Minimal Working Code / Pseudocode

The snippet below implements **exact Leviathan et al. speculative rejection sampling** (both stochastic and zero-stall greedy verification):

```python
import torch

@torch.no_grad()
def exact_speculative_verify_stochastic(
    draft_ids: torch.Tensor,   # [gamma]
    q_probs: torch.Tensor,     # [gamma, V]
    p_probs: torch.Tensor,     # [gamma + 1, V] (from 1 parallel target pass)
) -> tuple[list[int], int]:
    """Lossless Leviathan et al. (2023) rejection sampling. Returns (accepted_tokens, n_accepted_draft)."""
    gamma = draft_ids.shape[0]
    emitted: list[int] = []
    n_accepted = 0
    for j in range(gamma):
        tok = int(draft_ids[j].item())
        ratio = min(1.0, float(p_probs[j, tok].item()) / max(float(q_probs[j, tok].item()), 1e-12))
        if torch.rand(1).item() < ratio:
            emitted.append(tok)
            n_accepted += 1
        else:
            # Resample from normalized residual max(0, p - q)
            residual = torch.relu(p_probs[j] - q_probs[j])
            res_probs = residual / residual.sum().clamp_min(1e-12)
            corr_tok = int(torch.multinomial(res_probs, num_samples=1).item())
            emitted.append(corr_tok)
            return emitted, n_accepted
    # All gamma drafts accepted -> emit free bonus token from p_probs[gamma]
    bonus_tok = int(torch.multinomial(p_probs[gamma], num_samples=1).item())
    emitted.append(bonus_tok)
    return emitted, n_accepted
```

---

## 6. Performance Consequences

Measured on real pretrained HuggingFace weights (`RTX 4060 Laptop GPU`, source: [`docs/benchmarks/01_BENCHMARK_NUMBERS.md`](file:///mnt/storage/Projects/HashCode/docs/benchmarks/01_BENCHMARK_NUMBERS.md)):

1. **NF4 Weight Quantization Enables 100% GPU `Qwen2.5-7B-Instruct` on 8 GB VRAM:**
   - Offloaded FP16 (`7` GPU / `5` CPU / `16` NVMe layers) crawls at **`0.23–0.82 tok/s`** (PCIe/CPU bound).
   - 4-bit NF4 (`bitsandbytes`, `~5.35 GB` allocated VRAM, zero CPU offload) runs **`38.63 tok/s`** (Full FP16 KV) and **`36.85 tok/s`** (`StoikovKV Hybrid`, `79.0%` KV savings, `100.0%` NIAH)—a **`45×–160×`** end-to-end speedup over CPU/NVMe weight offload!
2. **$10{,}000$-Draw Monte Carlo Speculative Distributional Equivalence Audit (`Qwen2.5-1.5B`, $T=1.0$):**
   - Analytical marginal error: **`2.8e-17` to `6.2e-17`** (machine epsilon FP64 exactness).
   - Draft atoms $m = 4$ (`14 B/vec`): empirical $\alpha = \mathbf{0.9721}$ (vs. theoretical $\mathbb{E}[\alpha] = 0.9732$), 10k-draw $\text{TVD}(\hat{p}_{\text{spec}}, p) = \mathbf{0.0096}$ (better than i.i.d. reference `0.0128`), Pearson $\chi^2$ $p = \mathbf{0.4823}$ (statistically indistinguishable from exact target $p$).
   - Draft atoms $m = 8$ (`26 B/vec`): empirical $\alpha = \mathbf{0.9914}$, $\text{TVD} = \mathbf{0.0080}$, $p = \mathbf{0.9980}$.
3. **Matryoshka Self-Speculative Throughput & Bandwidth Gains:**
   - **`Qwen2.5-1.5B-Instruct`** ($\gamma=4, m=4$ vs. $s=16$): **`100.0%`** greedy exact parity (`32/32`), **`4.71 tok/cyc`**, **`66.25%`** KV bandwidth saved vs. Full FP16.
   - **`Inkling-2-Mini` (48L Looped GQA, $\gamma=6$):** **`2.40×`** speedup on `13.9W` battery (`38.53 → 92.41 tok/s`) and **`2.53×–3.30×`** on AC TDP (`71.68 → 180.99 tok/s` CLI / `72.89 → 240.36 tok/s` UI) at `100.0%` acceptance and `40.05%–49.26%` KV savings.

---

## 7. Connection to StoikovKV

- **Per-Vector INT8 Sparse Quantizer:** [`QuantizedInt8Values`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/elastic_lexico.py#L49-L120) and [`quantize_sorted_atoms`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/elastic_lexico.py#L123-L149) implement the `torch.int8` tensor subclass preserving per-vector FP16 `.scale` across Matryoshka atom slicing `values[..., :m]`.
- **Matryoshka Self-Speculative Decoder:** [`matryoshka_speculative_generate`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L124-L682) implements:
  - Zero-stall single-sync greedy verification ([lines 264–356](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L264-L356)) with `max_dyn_gamma = int(gamma_spec)` shape-stability capping ([lines 256–257](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L256-L257)).
  - Exact Leviathan et al. stochastic rejection sampling with residual resampling ([lines 473–558](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L473-L558)).
  - Avellaneda–Stoikov confidence-spread early stopping during drafting ([lines 410–418](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/matryoshka_spec.py#L410-L418)) and zero-PCIe HiKVP draft mode (`set_hikvp_draft_mode(True)`).
- **2-Bit Quantization Baseline:** [`_quantize_lowbit_2bit`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L209-L236) and [`_dequantize_lowbit_2bit`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/cache.py#L239-L259) provide the equal-budget KIVI-2bit ablation baseline (`44 B/vec`) demonstrating why hybrid tiering outperforms uniform low-bit KV quantization on NIAH.

---

## 8. Concise Revision Summary

- **Weight Quantization:** W4A16 (NF4 Double Quant `~0.516 B/param`, AWQ/GPTQ/Marlin) cuts HBM weight traffic `~3.88×`, lifting single-token decode AI from `1.0 → 4.0 FLOPs/byte` and fitting `Qwen2.5-7B` 100% on an 8 GB GPU (`36.85–38.63 tok/s`).
- **KV Quantization:** Per-vector INT8 (`QuantizedInt8Values`) preserves sparse atom fidelity across Matryoshka slices, whereas uniform 2-bit KIVI destroys retrieval heads (`0.0%–6.2%` NIAH).
- **Speculative Decoding:** Leviathan et al. rejection sampling guarantees $\mathbb{P}(X=x) = p(x)$ identically (`~10^{-17}` analytical error), yielding $\mathbb{E}[\tau] = (1 - \alpha^{\gamma+1})/(1-\alpha)$ tokens/cycle; zero-stall greedy sync and `dyn_gamma <= gamma_spec` shape capping prevent CUDA sync and cuBLAS/SDPA dispatch regressions.
- **Parallelism:** Use **TP** inside NVLink nodes for latency, **PP** across nodes for capacity, **SP/CP** (Ulysses/Ring Attention) for ultra-long contexts, and **EP** for sparse MoE layers.
