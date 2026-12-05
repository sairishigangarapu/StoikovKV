# Chapter 2 — Training vs. Inference Physics, Evaluation & Production Systems

> **Navigation:** [Handbook 01 Index](./README.md) | **Prev:** [Chapter 1 — Fundamentals & Architectures](./fundamentals-and-architectures.md)

Building an AI system that works in a notebook is easy; proving that its compressed or accelerated outputs are **mathematically faithful** and **production-safe** is the heart of AI engineering. This chapter covers the physical asymmetry between training and inference, rigorous evaluation metrics beyond perplexity, statistical proofs of distributional equivalence, and the architecture and security boundaries of a production inference server.

---

## 1. Training vs. Inference Physics

### 1.1 Intuition
Training and inference run the *exact same* Transformer equations, yet they behave like completely different workloads on silicon. Training processes thousands of tokens in parallel across large batches to maximize GPU Tensor Core utilization, while interactive autoregressive inference generates one token at a time, starving Tensor Cores and saturating memory bandwidth.

### 1.2 Mental Model
Contrast the **Memory Budget** and **Compute Regime** of a $P$-parameter model ($P$ in parameters):

```mermaid
flowchart LR
    subgraph "Training Memory (Mixed-Precision AdamW: ~16-20 Bytes/Param + Activations)"
        TW["FP16 Weights (2P B)"] --- TG["FP16 Gradients (2P B)"] --- TO["FP32 Master + Adam m,v (12P B)"] --- TA["Saved Activations (O(B*T*L*d))"]
    end
    subgraph "Inference Memory (Weights + Dynamic KV Cache)"
        IW["Weights (2P B FP16 or 0.5P B NF4)"] --- IKV["KV Cache (2*L*B*H_kv*T*d_h*b_dtype)"] --- IB["Small Workspace (~10-50 MB)"]
    end
```

### 1.3 Mathematical Formulation
For a Transformer with $P$ parameters:
- **Mixed-Precision AdamW Training Memory** (excluding activations):

$$M_{\text{train,static}} = \underbrace{2P}_{\text{FP16 weights}} + \underbrace{2P}_{\text{FP16 grads}} + \underbrace{4P}_{\text{FP32 master}} + \underbrace{4P + 4P}_{\text{Adam } m_t, v_t} = 16 P \;\text{Bytes}$$

For a `7B` model ($P \approx 7.6 \times 10^9$), $M_{\text{train,static}} \approx 121.6\text{ GB}$—impossible on an `8,188 MiB` consumer GPU without heavy sharding or LoRA/QLoRA.

- **Inference Memory** with weight width $b_w$ bytes/param ($b_w = 2$ for FP16, $b_w \approx 0.55$ for 4-bit NF4 with block scales) and KV compression factor $\rho_{\text{KV}} \in (0, 1]$:

$$M_{\text{infer}}(B, T) = b_w P + \rho_{\text{KV}} \cdot \big(2 L B H_{kv} T d_h b_{\text{dtype}}\big) + M_{\text{workspace}}$$

For `Qwen2.5-7B-Instruct` in 4-bit NF4 on RTX 4060 Laptop GPU (`8,188 MiB`), $b_w P \approx 5.35\text{ GB}$ leaves only `~2.5 GB` for KV cache, activations, and CUDA allocator overhead.

### 1.4 Computational Mechanics
- **Training:** Large micro-batches ($B \cdot T \ge 4{,}096$) push arithmetic intensity far above the GPU ridge point (compute-bound). Activation checkpointing trades extra forward FLOPs for lower activation VRAM.
- **Inference Prefill:** Processing a prompt of length $T$ computes $Q, K, V$ and MLP projections across all $T$ tokens in parallel—compute-bound like training, establishing **Time to First Token (TTFT)**.
- **Inference Decode:** Generating one token ($T_q = 1$) reads all $b_w P$ weight bytes and all $\rho_{\text{KV}} \text{Bytes}_{\text{KV}}$ cache bytes to perform only $\approx 2 P$ FLOPs—strictly **memory-bandwidth-bound**, establishing **Time Per Output Token (TPOT)**.

### 1.5 Minimal Working Code
```python
def estimate_memory_gb(
    params_billions: float,
    weight_bytes: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    batch_size: int,
    seq_len: int,
    kv_ratio: float = 1.0,
) -> dict:
    weights_gb = (params_billions * 1e9 * weight_bytes) / (1024**3)
    kv_bytes = 2 * num_layers * batch_size * num_kv_heads * seq_len * head_dim * 2
    kv_gb = (kv_bytes * kv_ratio) / (1024**3)
    return {
        "weights_gb": round(weights_gb, 3),
        "kv_gb": round(kv_gb, 3),
        "total_gb": round(weights_gb + kv_gb, 3),
    }

# Qwen2.5-7B NF4 at 4K context: Full FP16 vs StoikovKV (83.04% savings -> kv_ratio=0.1696)
print(estimate_memory_gb(7.6, 0.70, 28, 4, 128, 1, 4160, kv_ratio=1.0))
print(estimate_memory_gb(7.6, 0.70, 28, 4, 128, 1, 4160, kv_ratio=0.1696))
```

### 1.6 Performance Consequences
- When a `7B` FP16 model (`~14 GB` weights) overflows `8 GB` VRAM and offloads layers `10..27` to CPU/NVMe, decode speed collapses from `~20–38 tok/s` (100% GPU NF4) to `0.23–0.82 tok/s` (PCIe/CPU offload bound, `docs/benchmarks/01_BENCHMARK_NUMBERS.md` Sections 0.2 & 7.2).
- Keeping weights *and* KV cache 100% GPU-resident via 4-bit weight quantization + hybrid KV compression delivers a `50×–160×` speedup over CPU offloading.

### 1.7 Connection to StoikovKV
- `load_model_and_tokenizer(..., load_in_4bit=True)` (`src/stoikov_kv/calibration.py`) loads `Qwen/Qwen2.5-7B-Instruct` (`339/339` real weight tensors) 100% onto `cuda:0` in `~5.35 GB` VRAM via `bitsandbytes 0.50.2` NF4, while `StoikovKVCache` (`src/stoikov_kv/cache.py`) compresses the `4K` (`4,160`-token) KV cache from `227.50 MB` down to `38.58 MB` (`83.04%` savings, `5.90×` smaller).
- For ultra-long contexts (`2K -> 32K`), `HiKVPStore` (`src/stoikov_kv/hikvp.py`) bounds GPU residency to a flat `258.0 KiB` LRU cache (`0.79%` GPU/CPU ratio at `32K` tokens) with `0` draft PCIe transfers.

### 1.8 Concise Revision Summary
- Training is static-memory heavy (`16P` bytes) and compute-bound; inference is weight+KV heavy and memory-bandwidth-bound during decode.
- Avoiding CPU/NVMe offload is the single highest-leverage systems constraint on 8 GB GPUs.

---

## 2. Evaluation & Fidelity Metrics: Perplexity, NIAH, Logit Cosine & KL Divergence

### 2.1 Intuition
A compressed KV cache can achieve an almost unchanged **perplexity** on WikiText-103 while completely forgetting a 5-digit passkey planted 800 tokens earlier! Why? Because 95% of tokens in natural prose are locally predictable from the last 64 tokens (which sit uncompressed in the sliding window). Therefore, rigorous LLM systems evaluation requires **four orthogonal metrics**: Perplexity (local fluency), NIAH / Passkey Recall (long-range exact retrieval), Next-Token Logit Cosine (geometric preservation), and Forward KL Divergence (probabilistic fidelity).

### 2.2 Mental Model
Think of evaluation as a four-quadrant radar:
- **Perplexity** measures average surprise over common tokens (blind to rare needles).
- **NIAH / Passkey Recall (with 95% Wilson CI)** tests whether rare, high-entropy facts survive compression across early/middle/late context depths.
- **Logit Cosine & Margin** measure whether the pre-softmax logit vector $\hat{\ell}$ still points in the same direction as the Full FP16 reference $\ell$, and whether the target token beats its strongest rival.
- **KL Divergence $D_{\text{KL}}(p \| \hat{p})$** penalizes *any* probability mass collapse on tokens the reference model considers plausible.

### 2.3 Mathematical Formulation

#### 1. Perplexity (PPL)
Given a token sequence $x_{1:T}$ and model conditional probabilities $p_\theta(x_t \mid x_{<t})$:

$$\text{NLL} = -\frac{1}{T} \sum_{t=1}^{T} \ln p_\theta(x_t \mid x_{<t}) \;\; [\text{nats/token}], \qquad \text{PPL} = \exp(\text{NLL}) \in [1, V]$$

#### 2. Needle-in-a-Haystack (NIAH) Accuracy & 95% Wilson Score Confidence Interval
For $k$ exact passkey hits out of $N$ independent trials ($\hat{p} = k/N$) and standard normal quantile $z = 1.96$ ($\alpha = 0.05$):

$$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}$$

*(Wilson intervals remain well-calibrated even at $\hat{p} = 0\%$ or $\hat{p} = 100\%$ for small $N \in \{16, 20\}$, unlike naive Wald intervals $\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/N}$ which collapse to zero width.)*

#### 3. Next-Token Logit Cosine Similarity & Logit Margin
Let $\ell \in \mathbb{R}^{V}$ be the Full FP16 reference logits and $\hat{\ell} \in \mathbb{R}^{V}$ be the compressed-cache logits over vocabulary size $V$:

$$\cos(\ell, \hat{\ell}) = \frac{\ell^{\top} \hat{\ell}}{\|\ell\|_2 \|\hat{\ell}\|_2} \in [-1, 1], \qquad \text{Margin}(y^*) = \hat{\ell}_{y^*} - \max_{j \neq y^*} \hat{\ell}_j$$

where $y^* \in \{0, \dots, V-1\}$ is the ground-truth needle token. Greedy decoding succeeds if and only if $\text{Margin}(y^*) > 0$.

#### 4. Forward KL Divergence
Let $p = \text{softmax}(\ell)$ and $\hat{p} = \text{softmax}(\hat{\ell})$:

$$D_{\text{KL}}(p \| \hat{p}) = \sum_{v=1}^{V} p_v \ln \frac{p_v}{\hat{p}_v} \ge 0 \;\; [\text{nats}]$$

By Gibbs' inequality, $D_{\text{KL}}(p \| \hat{p}) = 0$ if and only if $\hat{p} = p$ almost everywhere. Notice that Forward KL is **mode-covering** (asymmetric): if the reference assigns $p_v = 0.20$ to a token and the compressed cache drops $\hat{p}_v \to 0.001$, that single token adds $0.20 \ln(200) \approx 1.06\text{ nats}$ of penalty!

**Worked Numerical Example (Why Perplexity Misses Needles & How Cosine/Margin/KL Catch Them):**
1. *Perplexity Blindness:* Suppose a 1,000-token document has 999 easy prose tokens ($\text{NLL} = 2.00\text{ nats}$) and 1 passkey token whose probability drops from $p = 0.90$ ($\text{NLL} = 0.105$) to $\hat{p} = 0.01$ ($\text{NLL} = 4.605$). Average NLL shifts by only $+4.5 / 1000 = +0.0045$, moving PPL from `7.375` to `7.408` (`+0.45%` — invisible!), yet **100% of passkey recall is destroyed**.
2. *3-Token Logit Cosine, Margin & KL:* Suppose vocabulary $V = 3$ with target token $y^* = 0$:
   - Reference logits $\ell = [4.0,\; 2.0,\; 1.0] \implies p = \text{softmax}(\ell) = [0.8438,\; 0.1142,\; 0.0420]$.
   - Candidate logits $\hat{\ell} = [2.5,\; 2.8,\; 0.9] \implies \hat{p} = \text{softmax}(\hat{\ell}) = [0.3913,\; 0.5282,\; 0.0805]$.
   - **Logit Cosine:** $\cos(\ell, \hat{\ell}) = \frac{4(2.5) + 2(2.8) + 1(0.9)}{\sqrt{21}\sqrt{14.9}} = \frac{16.5}{17.69} = \mathbf{0.9328}$ (looks high!).
   - **Logit Margin:** $\text{Margin}(0) = 2.5 - 2.8 = \mathbf{-0.3 < 0}$ (**greedy flip!** Token 1 beats the true needle token 0).
   - **Forward KL:** $D_{\text{KL}}(p \| \hat{p}) = 0.8438 \ln\!\frac{0.8438}{0.3913} + 0.1142 \ln\!\frac{0.1142}{0.5282} + 0.0420 \ln\!\frac{0.0420}{0.0805} = 0.6484 - 0.1749 - 0.0273 = \mathbf{0.4462\text{ nats}}$ (immediately flags severe distributional drift).

### 2.4 Computational Mechanics
- **Numerical Stability:** Always compute KL divergence in FP32 using `F.log_softmax` (`p * (log_p - log_q)`) rather than `torch.log(p / q)` to prevent `NaN` from FP16 underflow.
- **Equal-Budget Ablation:** Comparing compression policies at different memory budgets is invalid. Every policy must be solved to an equal physical KV byte budget (e.g., $\sim 20\%\text{–}21\%$ of FP16) *including* auxiliary metadata such as shared dictionaries (`+Dict %`).

### 2.5 Minimal Working Code
```python
import math
import torch
import torch.nn.functional as F

def wilson_ci_95(hits: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))) / denom
    return max(0.0, center - half), min(1.0, center + half)

def logit_fidelity_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    r = ref_logits.float().view(-1)
    c = cand_logits.float().view(-1)
    cos = F.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(c, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum().item()
    return {"logit_cosine": cos, "kl_nats": kl}
```

### 2.6 Performance Consequences
Real external **Paul Graham Essays NIAH** numbers (`docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 0.2, equalized $\sim 21\%$ KV budget) expose dramatic failure modes that perplexity alone would miss:
- On `Qwen/Qwen2.5-1.5B-Instruct` ($N=20$, $L \approx 1{,}024$): **Standalone H2O** gets `0/20` (`0.0%`, CI `[0.0%, 16.1%]`) despite `0.8912` logit cosine; **KIVI-2bit Quant** gets `0/20` (`0.0%`, `0.5882` cos); **SnapKV** gets `12/20` (`60.0%`); **StoikovKV Hybrid** achieves **`17/20` (`85.0%`, CI `[64.0%, 94.8%]`)** with `0.9351` logit cosine.
- On `Qwen/Qwen2.5-3B-Instruct` ($N=16$) and `Qwen/Qwen2.5-7B-Instruct` ($N=16$): **StoikovKV Hybrid** achieves **`16/16` (`100.0%`, CI `[80.6%, 100.0%]`)** with `0.9371` (`3B`) and `0.8926` (`7B`) logit cosine, while Standalone H2O fails `0/16` (`0.0%`).
- On `Qwen2.5-7B-Instruct` NF4 (`docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 10.1A, unseen passkey `73918`, 4 depths): Standalone H2O (`0/4`) and Standalone Lexico (`0/4`) both fail completely, while StoikovKV Hybrid passes **`4/4` (`100.0%`)** at `83.04%` KV savings (`4K`).

### 2.7 Connection to StoikovKV
- `evaluate_compressed_cache_passkey` and `evaluate_write_time_probe` in `src/stoikov_kv/calibration.py` compute held-out passkey accuracy, passkey probability retention, next-token logit cosine, KL divergence, Spearman $\rho$, and Recall@20%.
- `StoikovKVCache` (`src/stoikov_kv/cache.py`) exposes exact byte accounting properties (`fp16_bytes`, `compressed_bytes`, `physical_resident_bytes`, `dictionary_bytes`) so all ablations verify `physical_resident_bytes == compressed_bytes`.

### 2.8 Concise Revision Summary
- Never trust perplexity alone for KV compression: pair it with multi-depth NIAH (with Wilson CIs), next-token logit cosine/margin, and FP32 KL divergence at an **equalized physical byte budget**.

---

## 3. Distributional Equivalence & Exactness Auditing

### 3.1 Intuition
Lossy compression changes the output distribution. **Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) turns a fast, approximate draft model $q(x)$ into a **mathematically lossless** sampler for a slower target distribution $p(x)$. By using a coarse Matryoshka slice ($m$ atoms) of the *same* compressed KV cache as the draft model $q$ and the full $s$-atom cache as the target $p$, StoikovKV accelerates generation while guaranteeing that every sampled token comes from the **exact** distribution $p(x)$—not an approximation!

### 3.2 Mental Model
Rejection sampling is a probability "water-level" transfer:
1. Draw a candidate token $x \sim q(x)$.
2. If $p(x) \ge q(x)$, always accept $x$ (probability $1$).
3. If $p(x) < q(x)$, accept $x$ with probability $p(x) / q(x)$.
4. If rejected, resample from the normalized positive residual $p'(x) \propto \max(0, p(x) - q(x))$—which fills in the exact deficit left wherever $p > q$.

### 3.3 Mathematical Formulation
Let $p, q \in \Delta^{V-1}$ be the target and draft categorical distributions over vocabulary $\{1, \dots, V\}$.

#### Total Variation Distance (TVD) and Expected Acceptance Rate
$$\text{TVD}(p, q) = \frac{1}{2} \sum_{v=1}^{V} |p_v - q_v| = 1 - \sum_{v=1}^{V} \min(p_v, q_v) \in [0, 1]$$

The expected single-token acceptance probability is:

$$\mathbb{E}[\alpha] = \sum_{v=1}^{V} q_v \min\!\left(1, \frac{p_v}{q_v}\right) = \sum_{v=1}^{V} \min(p_v, q_v) = 1 - \text{TVD}(p, q)$$

#### Proof of Exact Distributional Equivalence
The probability of emitting token $v$ under rejection sampling is:

$$\mathbb{P}_{\text{spec}}(X = v) = \underbrace{q_v \min\!\left(1, \frac{p_v}{q_v}\right)}_{\text{accepted directly}} + \underbrace{(1 - \mathbb{E}[\alpha])}_{\text{rejection prob}} \cdot \underbrace{\frac{\max(0, p_v - q_v)}{\sum_{u=1}^{V} \max(0, p_u - q_u)}}_{\text{residual distribution } p'(v)}$$

Since $\sum_{u} \max(0, p_u - q_u) = \text{TVD}(p, q) = 1 - \mathbb{E}[\alpha]$, the factor cancels identically:

$$\mathbb{P}_{\text{spec}}(X = v) = \min(p_v, q_v) + \max(0, p_v - q_v) = p_v \quad \forall v \in \{1, \dots, V\}$$

#### Empirical Goodness-of-Fit Audit (Pearson $\chi^2$) & Pinsker's Inequality
TVD and KL divergence are formally linked by **Pinsker's Inequality**:

$$\text{TVD}(p, q) \le \sqrt{\frac{1}{2} D_{\text{KL}}(p \| q)}$$

Across $M$ independent Monte Carlo draws ($M = 10{,}000$) binned into $K$ categories with observed counts $O_k$ and expected counts $E_k = M p_k$:

$$\chi^2 = \sum_{k=1}^{K} \frac{(O_k - E_k)^2}{E_k} \;\overset{H_0}{\sim}\; \chi^2_{K - 1}$$

A high $p$-value ($p > 0.05$) and empirical $\text{TVD}(\hat{p}_{\text{spec}}, p) \approx \text{TVD}_{\text{i.i.d.}}$ confirm that the implementation has zero sampling bias.

**Worked Numerical Example (Pearson $\chi^2$ with $K = 3, M = 10{,}000$):**
Suppose $p = [0.50,\; 0.30,\; 0.20]$, giving expected counts $E = [5000,\; 3000,\; 2000]$. Suppose our speculative sampler produces observed counts $O = [5040,\; 2970,\; 1990]$:
- $\chi^2 = \frac{(5040 - 5000)^2}{5000} + \frac{(2970 - 3000)^2}{3000} + \frac{(1990 - 2000)^2}{2000} = 0.32 + 0.30 + 0.05 = \mathbf{0.67}$.
- With $K - 1 = 2$ degrees of freedom, $p = \mathbb{P}(\chi^2_2 \ge 0.67) = e^{-0.67 / 2} \approx \mathbf{0.715} \gg 0.05$ — confirming the sampler is statistically indistinguishable from exact target $p$.
- Empirical TVD: $\frac{1}{2}\big(|0.504 - 0.500| + |0.297 - 0.300| + |0.199 - 0.200|\big) = \mathbf{0.0040}$.

### 3.4 Computational Mechanics
- **Parallel Verification:** Drafting $\gamma$ tokens sequentially takes $\gamma$ cheap steps ($m$ atoms read/vec). Verifying all $\gamma$ tokens plus computing the $(\gamma + 1)$-th bonus token executes in **one single parallel forward pass** of length $\gamma + 1$ at $s$ atoms, amortizing model weight reads across up to $\gamma + 1$ tokens.
- **Clean KV Rollback:** On the first rejected draft position $j \in \{0, \dots, \gamma - 1\}$, any KV entries written for tokens $j+1, \dots, \gamma - 1$ must be cleanly truncated (`cache.crop(base_len + j)`) without leaking stale pointers or corrupting tier counts.

### 3.5 Minimal Working Code
```python
import torch

def speculative_rejection_step(
    p_probs: torch.Tensor,  # (V,) target distribution
    q_probs: torch.Tensor,  # (V,) draft distribution
    draft_token: int,
    generator: torch.Generator,
) -> tuple[int, bool]:
    p_val = p_probs[draft_token].item()
    q_val = max(q_probs[draft_token].item(), 1e-12)
    accept_prob = min(1.0, p_val / q_val)
    u = torch.rand((), generator=generator, device=p_probs.device).item()
    if u < accept_prob:
        return draft_token, True
    residual = torch.clamp(p_probs - q_probs, min=0.0)
    residual_sum = residual.sum()
    if residual_sum <= 0:
        return int(torch.argmax(p_probs).item()), False
    corrected = int(torch.multinomial(residual / residual_sum, 1, generator=generator).item())
    return corrected, False
```

### 3.6 Performance Consequences
From the $10{,}000$-draw Monte Carlo audit on real `Qwen/Qwen2.5-1.5B-Instruct` ($T = 1.0$, `top_k = 32`, $H(p) = 1.881\text{ nats}$, i.i.d. reference $\text{TVD} = 0.0128$, `docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 0.5):
- Even at **$m = 2$ draft atoms (`8 B/vec`)** where raw logit diff $\|\ell_p - \ell_q\|_2 = 26.001$ and draft $\text{TVD}(q, p) = 0.0443$: analytical marginal error is **`2.9e-17`**, empirical $\alpha = 0.9539$ ($\mathbb{E}[\alpha] = 0.9557$), 10k-draw $\text{TVD}(\hat{p}_{\text{spec}}, p) = 0.0129$, and Pearson $\chi^2$ $p = 0.2280$ (indistinguishable from exact i.i.d. sampling).
- At **$m = 8$ draft atoms (`26 B/vec`)**: $\alpha = 0.9914$, 10k-draw $\text{TVD} = 0.0080$, $p = 0.9980$.
- Under greedy decoding (`strict_rejection_sampling=True`, Section 0.4), all $m \in \{2, 4, 8, 12\}$ achieve **`32/32` (`100.0%`) exact token parity** and **`65.90%–66.34%`** KV bandwidth savings vs. Full FP16.

### 3.7 Connection to StoikovKV
- `matryoshka_speculative_generate` (`src/stoikov_kv/matryoshka_spec.py`) implements the full draft-verify-rollback cycle using `StoikovKVCache.set_matryoshka_mode(active_atoms=m)` and `StoikovKVCache.crop(...)`.
- Volatility-gated stopping (`stoikov_volatility_stop=True`, `gamma_risk`, `kappa_draft`) adapts draft horizon using the Stoikov microstructure control law.

### 3.8 Concise Revision Summary
- Speculative rejection sampling guarantees $\mathbb{P}_{\text{spec}}(X = v) \equiv p_v$ identically, with acceptance rate $\mathbb{E}[\alpha] = 1 - \text{TVD}(p, q)$.
- Empirical verification requires both analytical marginal error ($\sim 10^{-17}$) and finite-sample Pearson $\chi^2$ / TVD checks against an i.i.d. reference.

---

## 4. Production AI System Architecture

### 4.1 Intuition
A research script runs one prompt and exits. A production AI serving system must handle concurrent HTTP clients, expose a standard API schema (OpenAI-compatible `/v1/chat/completions`), serialize GPU execution safely to prevent CUDA context corruption or OOM races, and emit structured telemetry without slowing down the decode hot path.

### 4.2 Mental Model
Separate the serving stack into four clean layers: **Ingress & Auth** $\to$ **Request Normalization & Validation** $\to$ **Serialized GPU Engine** $\to$ **Lazy Telemetry & Response Egress**.

```mermaid
sequenceDiagram
    participant Client as "HTTP Client / UI"
    participant HTTP as "create_http_server (Host/Auth)"
    participant Engine as "StoikovInferenceEngine"
    participant Lock as "threading.Lock (_gpu_lock)"
    participant Cache as "StoikovKVCache + Model"

    Client->>HTTP: "POST /v1/chat/completions (Bearer Key)"
    HTTP->>HTTP: "is_trusted_host_header & verify_api_key"
    HTTP->>Engine: "handle_request (sanitize & bound params)"
    Engine->>Lock: "Acquire _gpu_lock"
    Lock->>Cache: "Prefill + Decode / Matryoshka Speculative"
    Cache-->>Lock: "Tokens + Lazy Telemetry Snapshot"
    Lock-->>Engine: "Release _gpu_lock"
    Engine-->>HTTP: "OpenAI-Compatible JSON + Memory Stats"
    HTTP-->>Client: "200 OK"
```

### 4.3 Mathematical Formulation
In a single-GPU serialized serving engine with mean request service time $S$ [s] and arrival rate $\lambda$ [req/s]:
- Utilization is $\rho = \lambda S$. Stability requires $\rho < 1$ ($\lambda < 1/S$).
- Under a fixed VRAM budget $M_{\text{VRAM}}$, maximum concurrent batch size $B_{\max}$ is bounded by:

$$B_{\max} = \left\lfloor \frac{M_{\text{VRAM}} - M_{\text{weights}} - M_{\text{workspace}}}{\rho_{\text{KV}} \cdot \text{Bytes}_{\text{KV}}(B=1, T)} \right\rfloor$$

Reducing $\rho_{\text{KV}}$ from `1.0` to `0.20` increases $B_{\max}$ by **`5×`** before hitting `KV_POOL_OOM`.

### 4.4 Computational Mechanics
- **GPU Mutual Exclusion:** PyTorch CUDA streams and stateful KV caches are not thread-safe for concurrent mutations from multiple HTTP worker threads. Guarding inference with `self._gpu_lock = threading.Lock()` prevents overlapping allocations and race conditions on shared decode slabs.
- **Lazy-on-Read Telemetry:** Computing byte totals (`fp16_bytes`, `compressed_bytes`, `per_tier_token_counts`) inside every decode token step wastes Python/CUDA sync time. Marking telemetry dirty on mutation and recomputing only when queried (`_ensure_telemetry_fresh`) yields **`0.00 ms` hot-path monitoring overhead** (`docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 10).
- **Bounded Controller History:** Unbounded telemetry/controller lists leak RAM over long-running server uptime. Enforcing `O(1)` bounded ring buffers / deques keeps host memory constant indefinitely.

### 4.5 Minimal Working Code
```python
import threading
import torch

class SafeInferenceWrapper:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self._gpu_lock = threading.Lock()

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        with self._gpu_lock:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
            return self.tokenizer.decode(out[0], skip_special_tokens=True)
```

### 4.6 Performance Consequences
- Eliminating eager telemetry computation on the decode loop removes CPU-side jitter from per-token latency.
- Enforcing strict upper bounds (`max_new_tokens_limit`, `max_prompt_chars`) prevents a single adversarial or malformed request from exhausting VRAM or monopolizing `_gpu_lock`.

### 4.7 Connection to StoikovKV
- `StoikovInferenceEngine` and `create_http_server` (`src/stoikov_kv/server.py`) implement the OpenAI-compatible serving stack with `self._gpu_lock`, `_format_chat_messages`, bounded generation limits (`max_new_tokens_limit`, `max_prompt_chars`), and lazy telemetry reporting via `StoikovKVCache._ensure_telemetry_fresh` (`src/stoikov_kv/cache.py`).

### 4.8 Concise Revision Summary
- Production inference requires request validation, serialized GPU locking, bounded memory structures (`O(1)` history), and lazy-on-read telemetry (`0.00 ms` hot-path cost).

---

## 5. Safety & Security Boundaries in Local & Production AI Serving

### 5.1 Intuition
AI engineering is systems security engineering. Even a "local" LLM inference server faces real attack vectors: malicious `.pt` checkpoints executing arbitrary code via Python `pickle`, DNS rebinding attacks against `localhost` HTTP servers, path traversal via artifact/mmap paths, symlink attacks on shared `/tmp` Triton caches, and timing side-channels on API key checks. Defense-in-depth eliminates these classes of bugs at the boundary.

### 5.2 Mental Model
Treat every external boundary as **untrusted**:
1. **Network Boundary:** Validate `Host` headers (anti-DNS-rebinding) and compare API keys in constant time.
2. **Serialization Boundary:** Never unpickle untrusted weights or artifacts (`weights_only=True`).
3. **Filesystem Boundary:** Canonicalize paths, reject symlinks (`O_NOFOLLOW`), write atomically with `0600`/`0700` permissions, and isolate Triton/Matplotlib cache directories to UID-verified private directories.
4. **Input Boundary:** Bound integers/floats (reject `NaN`/`Inf`), sanitize control characters, and cap prompt/output sizes.

### 5.3 Mathematical / Formal Invariants
Security boundaries are expressed as hard invariants rather than soft heuristics:
- **Constant-Time Verification:** Execution time $t(\text{verify}(k, k^*))$ must be independent of the prefix match length between candidate key $k$ and secret $k^*$ (enforced via `hmac.compare_digest`).
- **Path Containment:** For resolved canonical path $p = \text{realpath}(x)$ and allowed root $R = \text{realpath}(r)$, require $p \in R$ and zero intermediate symlinks under $R$.
- **Finite Bounded Domain:** Every numeric hyperparameter $v$ satisfies $v \in \mathbb{R} \setminus \{\text{NaN}, \pm\infty\}$ and $v_{\min} \le v \le v_{\max}$.

### 5.4 Computational Mechanics
- **Safe Deserialization (`safe_torch_load`):** Standard `torch.load(path)` invokes Python's `pickle` module, which can execute arbitrary shell commands during `__reduce__`. Enforcing `weights_only=True` restricts deserialization to safe tensor/primitive payloads.
- **TOCTOU-Resistant File I/O:** Checking `os.path.exists()` and then opening a file is vulnerable to Time-of-Check-to-Time-of-Use (TOCTOU) symlink swaps. Opening with `O_NOFOLLOW` (`safe_open_regular_read`) and writing via temp-file + `os.replace` (`secure_atomic_write_bytes`) prevents both symlink redirection and partial-write corruption.
- **Private Triton Cache (`ensure_secure_triton_cache_dir`):** Triton compiles `.cubin` / `.so` binaries into a cache directory. If placed in a world-writable `/tmp` folder, a local attacker could pre-plant a malicious shared object. Verifying directory ownership (`uid == os.getuid()`) and `0700` permissions closes this vector.

### 5.5 Minimal Working Code
```python
import hmac
import math
from pathlib import Path

def verify_bearer_token(provided: str, expected: str) -> bool:
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

def require_finite_in_range(val: float, low: float, high: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or not (low <= f <= high):
        raise ValueError(f"{name} must be finite in [{low}, {high}], got {val!r}")
    return f
```

### 5.6 Performance Consequences
- Every security check executes strictly on the **control plane** (startup, file load, HTTP ingress)—adding `< 0.1 ms` per request and **`0.00 ms`** to the per-token GPU decode loop.

### 5.7 Connection to StoikovKV
`src/stoikov_kv/_security.py` centralizes the entire defense-in-depth surface (verified across `55/55` automated tests):
- **Safe Deserialization & Atomic Writes:** `safe_torch_load`, `secure_torch_save`, `secure_atomic_write_bytes`, `safe_open_regular_read`.
- **Path & Cache Hardening:** `validate_safe_path`, `_check_no_symlinks_under_base`, `secure_makedirs`, `ensure_secure_triton_cache_dir`, `ensure_secure_mpl_cache_dir`.
- **Serving & Input Guards:** `verify_api_key`, `is_trusted_host_header`, `generate_session_id`, `validate_session_id`, `sanitize_chat_content`, `require_finite_float`, `require_bounded_int` (consumed directly by `StoikovInferenceEngine` in `src/stoikov_kv/server.py` and `HiKVPStore` in `src/stoikov_kv/hikvp.py`).

### 5.8 Concise Revision Summary
- Production AI security is non-negotiable and zero-cost on the GPU hot path: enforce `weights_only=True`, symlink-free canonical paths, `0700` private compiler caches, constant-time API auth, Host-header checks, and finite bounded input validation.
