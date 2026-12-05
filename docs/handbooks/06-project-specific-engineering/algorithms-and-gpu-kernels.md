# StoikovKV Algorithms & GPU Kernels — A Textbook Guide to the Mathematics

> **Handbook 06 — Project-Specific Engineering** | Prerequisite: [Architecture & Implementation](./architecture-and-implementation.md) · Related: [04-Triton Kernel Design](../04-triton/kernel-design-and-optimization.md) · [05-Roofline Models](../05-performance-engineering/roofline-and-performance-models.md)

This chapter is written as a **self-contained mathematical textbook** for every core algorithm and GPU kernel in StoikovKV. For each mechanism, we present: (1) the physical/systems intuition, (2) the formal derivation, (3) the meaning behind every symbol and parameter, (4) a worked numerical example, and (5) the exact implementation in the repository.

---

## 1. Closed-Loop Market-Microstructure KV Control (`src/stoikov_kv/controller.py`)

### 1.1 Why Static Eviction Policies Fail
Standard KV-cache eviction schemes (e.g., fixed H2O keep-ratio or constant exponential decay $\beta$) assume that the statistical distribution of token attention is **stationary** over time. Real LLM generation violates stationarity in two ways:
1. **Regime Shifts (Topic Drift):** When a conversation abruptly shifts from CSS flexbox to Raft consensus, historical heavy-hitter tokens become stale inventory occupying scarce VRAM.
2. **Bursty Reasoning Chains:** During dense code or math synthesis, attention concentrates sharply on recent definitions and retrieval anchors; aggressive eviction destroys factual recall.

StoikovKV reframes KV-cache budget allocation as a **high-frequency market-making inventory control problem**: the cache is an inventory of $q_t$ tokens; incoming tokens arrive at rate $\kappa_t$; topic volatility is $\sigma_t^2$; and keeping stale tokens exposes the model to *adverse selection* (perplexity/recall degradation).

### 1.2 Mathematical Derivation: Avellaneda–Stoikov & GLFT Closed-Form Control

#### Step 1 — Inventory Risk & the Reservation Threshold
In Avellaneda–Stoikov (2008), a market maker holding inventory $q$ of a risky asset with variance $\sigma^2$ maximizes expected exponential utility $-\mathbb{E}[e^{-\gamma W_T}]$ via the Hamilton–Jacobi–Bellman (HJB) PDE. Solving the HJB yields the **reservation price** (indifference value shifted by inventory risk):
$$r(s, q, t) = s - q \cdot \gamma \cdot \sigma^2 \cdot (T - t)$$
In StoikovKV (`stoikov_control_step` in [`src/stoikov_kv/controller.py`](../../../src/stoikov_kv/controller.py)), we normalize remaining horizon $(T-t) \to 1$ and define the **normalized inventory pressure**:
$$q_t = \operatorname{clip}\!\left(\frac{N_{\text{resident}} - N_{\text{target}}}{\max(N_{\text{target}}, 1)},\; -1,\; +1\right)$$
The **reservation skew** is therefore:
$$\text{skew}_t = q_t \cdot \gamma \cdot \sigma_t^2$$
- **Why every term is here:**
  - $q_t > 0$ (cache fuller than target) $\implies$ positive skew $\implies$ raises the eviction bar (lowers `keep_ratio_t`).
  - $q_t < 0$ (cache below target) $\implies$ negative skew $\implies$ relaxes eviction to retain more context.
  - $\gamma > 0$ (**risk aversion**) controls how aggressively the controller reacts to overfilling.
  - $\sigma_t^2$ (**key-energy volatility**) scales the penalty: when context is volatile, holding excess stale inventory is riskier, so the skew widens quadratically with $\sigma_t$.

#### Step 2 — Guéant–Lehalle–Fernandez-Tapia (GLFT) Optimal Half-Spread
Under exponential order-arrival intensity $\lambda(\delta) = A e^{-\kappa \delta}$, the stationary HJB solution (Guéant, Lehalle, & Fernandez-Tapia, 2013) gives the exact closed-form optimal half-spread $\delta_t^*$:
$$\delta_t^{*} = \underbrace{\frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa_t}\right)}_{\text{Liquidity / arrival term}} \;+\; \underbrace{\sqrt{\frac{\sigma_t^2 \gamma}{2 \kappa_t}\left(1 + \frac{\gamma}{\kappa_t}\right)^{1 + \kappa_t / \gamma}}}_{\text{Volatility / inventory-risk term}}$$
- **Explanation behind the two terms:**
  1. **First term $\frac{1}{\gamma}\ln(1 + \gamma/\kappa_t)$:** Even if volatility $\sigma_t = 0$, a finite arrival elasticity $\kappa_t$ requires a nonzero safety margin. As $\kappa_t \to \infty$ (dense, redundant token flow), $\ln(1 + \gamma/\kappa_t) \approx \gamma/\kappa_t \to 0$, tightening the spread.
  2. **Second term $\sqrt{\frac{\sigma_t^2 \gamma}{2\kappa_t}(1 + \gamma/\kappa_t)^{1 + \kappa_t/\gamma}}$:** Quantifies uncertainty over the inter-arrival time $1/\kappa_t$. Higher volatility $\sigma_t$ or lower liquidity $\kappa_t$ widens the protection band around the local sliding window.

#### Step 3 — Online Volatility, Hawkes Intensity ($\kappa_t$) & VPIN Toxicity
To run in $O(1)$ per step with zero unbounded history (`deque(maxlen=256)`), `OnlineRegimeChangeController` observes the Layer-0 query-subspace projection energy $e_t$ and updates:
1. **Exponential Moving Centroid & Deviation:**
   $$\mu_t = (1 - \alpha)\mu_{t-1} + \alpha e_t, \qquad d_t = |e_t - \mu_{t-1}|, \qquad \sigma_t = (1 - \alpha)\sigma_{t-1} + \alpha d_t$$
2. **Directional Toxicity (VPIN — Volume-Synchronized Probability of Informed Trading):**
   $$\text{VPIN}_t = \frac{|\text{EMA}(\Delta e_t)|}{\max(\text{EMA}(|\Delta e_t|), \epsilon)} \in [0, 1]$$
   - **Why VPIN works:** Random token-to-token noise has zero mean ($\Delta e_t$ oscillates $+ / -$), so $|\text{EMA}(\Delta e_t)| \ll \text{EMA}(|\Delta e_t|)$ and $\text{VPIN}_t \approx 0$. A genuine topic shift produces **persistent one-sided drift**, driving $\text{VPIN}_t \to 1$.
3. **Hawkes Self-Exciting Arrival Intensity ($\kappa_t$):**
   $$\kappa_t = \kappa_0 + \phi_{\text{decay}}(\kappa_{t-1} - \kappa_0) + \eta \cdot \mathbb{I}(z_t > z_{\text{thresh}})$$
   where $z_t = d_t / \max(\sigma_{t-1}, \epsilon)$. Clustered surprise spikes excite $\kappa_t$ upward.
4. **Regime-Gated Running Importance Update & Bounded Prefill Decay Floor (`StoikovKVCache`, `cache.py:1254–1264`):**
   $$V_i(t) = \beta_t \cdot V_i(t - 1) + I_i(t), \qquad \beta_t = \begin{cases} \beta_{\text{shift}} = 0.65 & \text{if toxic regime shift fires} \\ \beta_{\text{stationary}} = 1.0 & \text{otherwise} \end{cases}$$
   During single-pass long prefills ($n_{\text{over}} > 1$) on pretrained HF models, raw exponential decay $\beta_t^{\text{exps}/16}$ underflows to $4.6 \times 10^{-24}$ at $n_{\text{over}} = 2000$. StoikovKV therefore normalizes the decay scale and clamps a lower floor while shielding sink/rarity anchors ($\text{score}_i \ge 60.0$):
   $$\text{decay\_scale} = \max\!\left(16.0,\; \frac{n_{\text{over}}}{4.0}\right), \qquad d_i = \max\!\left(0.35,\; \beta_t^{\text{exps}_i / \text{decay\_scale}}\right)$$
   This preserves a $2.86\times$ recency boost for topic shifts while lifting `Qwen2.5-7B` `multi_fact_qa` from `43.8%` to **`100.0%`**.

#### Worked Numerical Example
Suppose $q_t = +0.5$ (cache 50% above target), $\gamma = 0.5$, $\sigma_t = 0.4$ ($\sigma_t^2 = 0.16$), $\kappa_t = 1.5$:
- Reservation skew: $\text{skew}_t = 0.5 \times 0.5 \times 0.16 = 0.04$.
- GLFT liquidity term: $\frac{1}{0.5}\ln(1 + 0.5/1.5) = 2 \ln(1.3333) \approx 0.5754$.
- GLFT volatility term: $\sqrt{\frac{0.16 \times 0.5}{3.0} \cdot (1.3333)^{4}} = \sqrt{0.02667 \times 3.1605} \approx 0.2903$.
- Optimal half-spread: $\delta_t^* \approx 0.8657$.

---

## 2. Streaming $O(B \cdot T)$ Query-Subspace Calibration & Write-Time Probe (`calibration.py`, `triton_kernels.py`)

### 2.1 The FlashAttention Observability Problem
Classical H2O computes token importance by summing attention columns $\sum_j A_{j,i}$. Under FlashAttention / PyTorch SDPA, the $T \times T$ matrix $A$ is **never materialized in HBM**, so column sums are unavailable without breaking $O(T)$ memory!

### 2.2 Mathematical Derivation: Low-Rank Query Subspace ($U_Q$)
During offline calibration (`calibrate_model` in [`src/stoikov_kv/calibration.py`](../../../src/stoikov_kv/calibration.py)), for each layer $\ell$ and KV head $h$, we collect streaming query covariance $C_Q = \frac{1}{N} \sum_{t} q_t q_t^{\top} \in \mathbb{R}^{d \times d}$ in $O(B \cdot T)$ memory and extract its top-$r$ right singular vectors $U_Q \in \mathbb{R}^{d \times r}$ (`r = 16`).

By the **Eckart–Young–Mirsky theorem**, $U_Q U_Q^{\top}$ is the unique rank-$r$ orthogonal projector minimizing expected squared query-key dot-product error:
$$\mathbb{E}_{q}\!\left[(q^{\top} k)^2\right] = k^{\top} C_Q k \approx \|U_Q^{\top} k\|_2^2$$
To preserve **sign directionality** (since $\operatorname{softmax}(q^\top k / \sqrt{d})$ amplifies *positive* dot products and suppresses negative ones, whereas $\|U_Q^\top k\|_2^2$ is sign-blind), StoikovKV orients the principal column $u_0$ along the mean query direction $\bar{q}$ and scores each incoming $(K_t, V_t)$ at write time:
$$p_t = K_t U_Q \in \mathbb{R}^{r}, \qquad I_t = \underbrace{\operatorname{softplus}(p_{t,0})}_{\text{smooth positive alignment}} \cdot \underbrace{\left(1 + 0.25 \|\operatorname{ReLU}(p_t)\|_2\right)}_{\text{positive subspace energy}} \cdot \underbrace{\sqrt{\max(\|V_t\|_2, 10^{-6})}}_{\text{sublinear value magnitude}}$$
Attention sinks ($t < \text{sink\_tokens} = 4$) receive $+100.0$ additive protection.

- **Why every factor matters:**
  - $\operatorname{softplus}(z) = \ln(1 + e^z) > 0$ is smooth everywhere (no dead-ReLU zeroing) and grows linearly for strongly aligned keys ($z \gg 0$) while decaying exponentially for anti-aligned keys ($z \ll 0$).
  - $\sqrt{\|V_t\|_2}$ instead of $\|V_t\|_2$ prevents outlier value norms from drowning out directional key alignment.
- **GPU Fusion (`_fused_write_probe_kernel`):** Fuses `einsum("bhtd,hdr->bhtr")`, $L_2$ value norm, softplus/ReLU gating, and sink bonus into 1 Triton launch (`254.04×` speedup on 64-token deferred probe: `15.327 ms → 0.060 ms`).

---

## 3. Sparse Dictionary Coding (`ElasticLexicoCodec`) & Residual-Gated `speculative_encode` (`elastic_lexico.py`)

### 3.1 The Sparse Representation Objective
Diffuse attention heads spread attention broadly across history, so token eviction destroys recall. Instead, `ElasticLexicoCodec` compresses every pre-RoPE key vector (and value vector) $x \in \mathbb{R}^d$ (`d = 128`) as a sparse linear combination of $s$ atoms (`s = 16`) from a learned overcomplete dictionary $D \in \mathbb{R}^{d \times N_{\text{atoms}}}$ (`N_atoms = 256`, unit-norm columns $\|D_{:,j}\|_2 = 1$).

The ElasticNet sparse coding objective is:
$$\hat{y} = \arg\min_{y \in \mathbb{R}^{N_{\text{atoms}}}} \; \frac{1}{2}\|x - D y\|_2^2 \;+\; \frac{\lambda_2}{2}\|y\|_2^2 \;+\; \lambda_1 \|y\|_1$$
- **Why ElasticNet instead of pure LASSO ($\lambda_2 = 0$) or OMP?**
  - Pure LASSO / OMP is unstable when dictionary atoms are correlated (common in LLM KV subspaces) and requires iterative sequential steps on GPU.
  - Adding the Ridge penalty $\frac{\lambda_2}{2}\|y\|_2^2$ makes the quadratic part strictly convex with a **precomputable closed-form linear operator**:
    $$W_{\text{ridge}} = (D^{\top} D + \lambda_2 I)^{-1} D^{\top} \in \mathbb{R}^{N_{\text{atoms}} \times d}$$

### 3.2 Stage 1 — 1-Step Ridge + Soft-Thresholding + Matryoshka Ordering (`encode`)
1. **Single GEMM Projection:** $z = W_{\text{ridge}} x$.
2. **Proximal $\ell_1$ Soft-Thresholding:** $y_j = \operatorname{sign}(z_j)\max(|z_j| - \lambda_1, 0)$.
3. **Top-$s$ Descending Magnitude Sort:** Keep indices $S = \{j_1, \dots, j_s\}$ with $|y_{j_1}| \ge |y_{j_2}| \ge \dots \ge |y_{j_s}|$.
   - **Why descending sort is essential:** It creates a **Matryoshka nested representation**—truncating to the first $m < s$ atoms (`m = 4`) gives the best $m$-atom approximation for speculative drafting with zero re-encoding!
4. **Symmetric Per-Vector INT8 Quantization (`QuantizedInt8Values`):**
   $$\text{scale} = \frac{\max_{k \le s} |y_{j_k}|}{127.0} \in \text{FP16}, \qquad q_k = \operatorname{round}\!\left(\frac{y_{j_k}}{\text{scale}}\right) \in [-127, 127] \text{ (INT8)}$$
   - **Exact Storage Footprint:**
     $$\text{Bytes/vector} = \underbrace{2s}_{\text{int16 indices}} + \underbrace{s}_{\text{int8 values}} + \underbrace{2}_{\text{fp16 scale}} = 3s + 2$$
     At $s = 16, d = 128$: $3(16) + 2 = \mathbf{50\text{ B}}$ vs. $128 \times 2 = 256\text{ B}$ FP16 (**`5.12×` compression**). At draft prefix $m = 4$: $3(4) + 2 = \mathbf{14\text{ B}}$ (**`18.3×` less KV read traffic**).

### 3.3 Stage 2 — Residual-Gated Cholesky Refinement (`speculative_encode`)
1-step Ridge shrinks coefficients toward zero (bias from $\lambda_1, \lambda_2$). Running full least-squares on every vector is expensive, so `speculative_encode` applies a two-stage gate:
1. **Optimal Scalar Rescaling:** Compute $\hat{x}_1 = D_S y_S$ and exact projection scalar $\alpha^* = \frac{\langle x, \hat{x}_1 \rangle}{\|\hat{x}_1\|_2^2}$ (which minimizes $\|x - \alpha \hat{x}_1\|_2^2$ in closed form).
2. **Exact Relative Residual Gate:**
   $$e_i = \frac{\|x_i - \alpha^* \hat{x}_{1,i}\|_2}{\|x_i\|_2}$$
   - If $e_i \le \tau$ (`tau = 0.45`): **Early-exit** immediately (`49.6%–50.0%` of tokens exit here).
   - If $e_i > \tau$: Solve the tiny $s \times s$ normal equations on the active support $D_S \in \mathbb{R}^{d \times s}$ via batched Cholesky factorization:
     $$(D_S^{\top} D_S + \epsilon I)\, c_S = D_S^{\top} x_i$$
     Re-sort $c_S$ by descending $|c_k|$ to preserve Matryoshka ordering and quantize into the exact same `3s + 2` byte format.
- **Measured Result:** Improves cosine similarity by `+0.012` to `+0.050` while staying `1.56×` faster than unconditional least-squares.

---

## 4. Online Softmax, Split-K FlashDecoding & GQA-Group Tiling (`triton_kernels.py`)

### 4.1 Why Online Softmax Eliminates $O(T)$ Attention Memory
Standard attention for a single decode query $q \in \mathbb{R}^d$ over keys $k_1, \dots, k_T$ and values $v_1, \dots, v_T$ computes:
$$s_i = \frac{q^{\top} k_i}{\sqrt{d}}, \qquad m = \max_{1 \le i \le T} s_i, \qquad \ell = \sum_{i=1}^{T} e^{s_i - m}, \qquad o = \frac{1}{\ell} \sum_{i=1}^{T} e^{s_i - m} v_i$$
Naïvely, computing $m$ requires a first pass over all $T$ keys, and normalizing requires a second pass (storing all $s_i$ in HBM).

**Milakov–Gimelshein / FlashAttention Online Softmax** updates $(m, \ell, a)$ in a **single streaming pass** over tiles $B_1, B_2, \dots$:
Given running state $(m_{\text{old}}, \ell_{\text{old}}, a_{\text{old}})$ and a new tile with scores $\{s_j\}_{j \in B}$:
$$m_{\text{blk}} = \max_{j \in B} s_j, \qquad m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}}), \qquad \alpha = e^{m_{\text{old}} - m_{\text{new}}}$$
$$\ell_{\text{new}} = \alpha \ell_{\text{old}} + \sum_{j \in B} e^{s_j - m_{\text{new}}}, \qquad a_{\text{new}} = \alpha a_{\text{old}} + \sum_{j \in B} e^{s_j - m_{\text{new}}} v_j$$
- **Proof of Exactness (by induction):** Assume $a_{\text{old}} = \sum_{i \in \text{prev}} e^{s_i - m_{\text{old}}} v_i$. Multiplying by $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ yields:
  $$\alpha a_{\text{old}} = \sum_{i \in \text{prev}} e^{m_{\text{old}} - m_{\text{new}}} e^{s_i - m_{\text{old}}} v_i = \sum_{i \in \text{prev}} e^{s_i - m_{\text{new}}} v_i$$
  Adding the new tile $\sum_{j \in B} e^{s_j - m_{\text{new}}} v_j$ restores the exact invariant with respect to $m_{\text{new}}$! And because $m_{\text{old}} - m_{\text{new}} \le 0$ and $s_j - m_{\text{new}} \le 0$, every exponential lies in $(0, 1]$ — **overflow is mathematically impossible**.

### 4.2 Algebraic Proof of Split-K FlashDecoding Associativity
In single-token decode ($B = 1$), launching 1 CTA per head serializes the entire $T$-token loop on a handful of SMs. **Split-K FlashDecoding** partitions $\{1, \dots, T\}$ into $P$ disjoint intervals $S_1, \dots, S_P$ executed in parallel across `P` CTAs (`grid = (B * H_kv, P)`).

Each partition $p \in \{1, \dots, P\}$ independently produces unnormalized partial sums $(m_p, \ell_p, a_p)$:
$$m_p = \max_{i \in S_p} s_i, \qquad \ell_p = \sum_{i \in S_p} e^{s_i - m_p}, \qquad a_p = \sum_{i \in S_p} e^{s_i - m_p} v_i$$
Stage 2 (`_fused_lexico_sdpa_reduce_kernel`) combines all $P$ partitions via:
$$M = \max_{1 \le p \le P} m_p, \qquad w_p = e^{m_p - M}, \qquad L = \sum_{p=1}^{P} \ell_p w_p, \qquad O = \frac{1}{L} \sum_{p=1}^{P} a_p w_p$$
- **Proof:**
  $$\sum_{p=1}^{P} a_p w_p = \sum_{p=1}^{P} \left(\sum_{i \in S_p} e^{s_i - m_p} v_i\right) e^{m_p - M} = \sum_{p=1}^{P} \sum_{i \in S_p} e^{s_i - M} v_i = \sum_{i=1}^{T} e^{s_i - M} v_i$$
  and identically $L = \sum_{i=1}^{T} e^{s_i - M}$. Dividing gives the **exact** global attention output! Moreover, storing unnormalized $a_p$ means empty partitions ($S_p = \emptyset \implies m_p = -10^{30}, \ell_p = 0, a_p = 0$) contribute exact zeros with zero `0/0` NaNs.

### 4.3 GQA-Group Query Tiling & Tensor Core MMA (`_fused_lexico_sdpa_kernel`)
In Grouped-Query Attention (GQA), $g = H_q / H_{\text{kv}}$ query heads share a single KV head (`g = 7` on Qwen2.5-7B, `g = 3` on Inkling-2-Mini).
- **Naïve 1-CTA-per-Q-head (`grid = (B * H_q,)`):** Reconstructs every compressed K/V atom $g$ times redundantly from HBM/L2 (`7×` memory amplification!) and uses scalar vector sums.
- **StoikovKV Split-K + GQA-Group Design (`grid = (B * H_kv, P)`):**
  1. Loads all $g$ queries for KV head $h_{\text{kv}}$ into a padded `[GQA_PAD, BLOCK_HALF]` (`16 × 64`) FP16 SRAM tile **once**.
  2. Reconstructs each compressed K/V tile `[BLOCK_N, BLOCK_HALF]` **once per KV head** (cutting sparse atom & dictionary gathers by $g\times$!).
  3. Computes $Q K^{\top}$ and $P V$ via **FP16 Tensor Core `tl.dot(..., out_dtype=tl.float32)`** (FP16 inputs, FP32 accumulation), avoiding 3D register spills while keeping `max_err = 0.000061`!
  - **Verified RTX 4060 Jump (`T=16384`, `H_q=28, H_kv=4, m=16`):**
    - v1 (1-CTA-per-Q-head): `4.616 ms`
    - v2 (Split-K + GQA-Group + Tensor Core MMA): **`0.609 ms`** (**`7.58×` faster**, `0.36 MB` temp scratch vs `33.85 MB` materialized KV = **`94×` less temp VRAM**!).

### 4.4 Hardware-Adaptive 13-Preset Matrix & Complete Kernel Table
`detect_gpu_profile()` + `select_kernel_config()` adapts `BLOCK_N`, `num_warps`, `num_stages`, and L2 eviction hints (`evict_first` for streaming indices/values, `evict_last` for shared dictionary `D`) across 13 hardware profiles (NVIDIA Turing/Ada/Ampere/Hopper/Blackwell, AMD MI300X, Intel XPU, Apple MPS, AVX-512/AVX2/NEON CPUs).

| Kernel / Utility | Purpose | Verified RTX 4060 (`sm_89`) Result |
|---|---|---|
| `_lexico_reconstruct_kernel` (`triton_lexico_reconstruct`) | Sparse atom gather + INT8 dequant + fused half-split RoPE | `26.20×` at 16K decode, `33.5×` less temp VRAM |
| `_fused_kv_materialize_kernel` (`triton_fused_kv_lexico_materialize`) | Single-launch multi-head K+V reconstruction + local FP16 window splice | `16.09×` (`3.230 → 0.201 ms`, `max_err = 0.0`) |
| `_fused_write_probe_kernel` (`triton_fused_write_probe`) | Fused write-time $K U_Q$ projection + $V$ norm + softplus + sink bonus | `254.04×` on 64-tok probe (`15.327 → 0.060 ms`) |
| `_fused_lexico_sdpa_kernel` + `_fused_lexico_sdpa_reduce_kernel` (`triton_fused_lexico_sdpa`) | Split-K + GQA-Group-Shared Tensor Core FlashDecoding over Lexico KV + local FP16 window | `T=16384`: **`0.609 ms`** (**`7.58×`** over v1 `4.616 ms`), `0.36 MB` vs `33.85 MB` temp VRAM (**`94×` saved**), `max_err = 0.000061` |
| `CUDAGraphDecodeRunner` | Static-shape CUDA Graph capture & replay with stream warmup and safe eager fallback | `100%` parity; eliminates per-kernel Python/CUDA host launch overhead |

---

## 5. RMSNorm Scale Invariance & QKVG Weight Packing (`src/stoikov_kv/inkling_engine.py`)

### 5.1 Mathematics of RMSNorm
LayerNorm normalizes activations by subtracting the mean $\mu$ and dividing by the standard deviation $\sigma$. Zhang & Sennrich (2019) showed that re-centering invariance is largely unnecessary in Pre-Norm Transformers—**re-scaling invariance** alone stabilizes deep residual streams. **Root Mean Square Layer Normalization (RMSNorm)** defines:
$$\operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \operatorname{RMSNorm}(x) = \frac{x}{\operatorname{RMS}(x)} \odot w$$
- **Exact Scale Invariance Proof:** For any positive scalar $\alpha > 0$ (ignoring $\epsilon \ll \|x\|^2/d$):
  $$\operatorname{RMS}(\alpha x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} \alpha^2 x_i^2} = \alpha \operatorname{RMS}(x) \implies \operatorname{RMSNorm}(\alpha x) = \frac{\alpha x}{\alpha \operatorname{RMS}(x)} \odot w = \operatorname{RMSNorm}(x)$$
- **Why Fusion Matters:** Executing RMSNorm eagerly in PyTorch (`float()`, `pow(2)`, `mean`, `rsqrt`, multiply, cast) dispatches 5 separate kernels reading/writing HBM each time—`50×` per 48-pass `Inkling-2-Mini` token (`~250` launches/token). Calling PyTorch's native fused `F.rms_norm(x, (d,), w, eps)` computes the entire reduction in warp-shuffle registers in **1 kernel launch**.

### 5.2 Block-Matrix QKVG Weight Packing (Zero Extra VRAM)
In `_InklingLoopedAttention`, four linear projections share the exact same input $h \in \mathbb{R}^{B \times T \times d}$:
$$Q = h W_Q^{\top}, \qquad K = h W_K^{\top}, \qquad V = h W_V^{\top}, \qquad G = h W_G^{\top}$$
By block-matrix multiplication:
$$h \begin{bmatrix} W_Q \\ W_K \\ W_V \\ W_G \end{bmatrix}^{\top} = \begin{bmatrix} h W_Q^{\top} & h W_K^{\top} & h W_V^{\top} & h W_G^{\top} \end{bmatrix}$$
Packing $W_{\text{QKVG}} = [W_Q; W_K; W_V; W_G] \in \mathbb{R}^{8192 \times 2304}$ once at load time into one contiguous GPU buffer and binding `q_proj.weight`, `k_proj.weight`, `v_proj.weight`, `gate_proj.weight` as **zero-copy row slices** over $W_{\text{QKVG}}$ achieves:
1. **Zero extra VRAM** (identical storage pointer).
2. **`4×` fewer GEMV kernel launches** per pass (`192 → 48` launches per 48-pass decode token) and `4×` fewer reads of $h$.
3. **100% forward-hook compatibility:** Whenever calibration or Atlas registers a PyTorch hook on `q_proj`/`k_proj`/`v_proj`, `_InklingLoopedAttention.forward` automatically falls back to the individual linear modules so every hook fires identically.

---

## 6. Revision Summary

- **Stochastic Control (`controller.py`):** Reservation skew $q_t \gamma \sigma_t^2$ + GLFT spread $\delta_t^*$ + VPIN toxicity dynamically adapt `keep_ratio` and $\beta_t \in \{0.65, 1.0\}$.
- **Subspace Calibration & Write Probe (`calibration.py`, `triton_kernels.py`):** Eckart–Young–Mirsky rank-$r$ query subspace $U_Q$ + directional softplus predicts future attention in $O(1)$ per write (`254×` faster fused).
- **Sparse Matryoshka Coding (`elastic_lexico.py`):** Closed-form Ridge + descending sort yields `3s + 2` B/vec (`5.12×` compression at $s=16$, `18.3×` read reduction at $m=4$ draft), upgraded by residual-gated Cholesky `speculative_encode`.
- **Split-K + GQA-Group FlashDecoding (`triton_kernels.py`):** Algebraically exact partition log-sum-exp reduction + GQA query tiling on FP16 Tensor Cores cuts fused SDPA latency by **`7.58×`** (`4.616 → 0.609 ms` at `T=16K`) with **`94×` less temp VRAM**.
- **Looped GQA Fusion (`inkling_engine.py`):** Native `F.rms_norm` + zero-copy block-packed `W_QKVG` collapses `~440` tiny per-token launches into `98` fused launches with zero extra VRAM.
