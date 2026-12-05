# Chapter 1: Write-Time Subspace Probing, Head-Role Routing & Sparse Dictionary Codec

> **Source Modules:** [`calibration.py`](../../../src/stoikov_kv/calibration.py), [`elastic_lexico.py`](../../../src/stoikov_kv/elastic_lexico.py), [`artifacts.py`](../../../src/stoikov_kv/artifacts.py), [`cache.py`](../../../src/stoikov_kv/cache.py)

---

## 1. The Core Problem: Scoring Tokens Without Materializing $O(T^2)$ Attention

Standard attention-based KV eviction methods (H2O, SnapKV) require reading the full attention matrix $A = \text{softmax}(QK^\top / \sqrt{d}) \in \mathbb{R}^{B \times H_q \times T \times T}$, which is **incompatible with FlashAttention / SDPA** (`output_attentions=False`) and incurs $O(T^2)$ HBM memory.

StoikovKV solves this via **offline streaming query-subspace geometry**: because attention scores are inner products $q^\top k$, any key $k_t$ that aligns strongly with the dominant principal subspace of future queries $Q$ and carries large value energy $\|v_t\|_2$ will exert high output influence $\|\sum_j a_{ij} v_j\|_2$—measurable **at write time in $O(B \cdot T \cdot d \cdot r)$** with zero $O(T^2)$ materialization.

---

## 2. Streaming Query Subspace $U_Q$ (`calibration.py:1572–1629`)

For each layer $\ell \in \{0, \dots, L-1\}$ and KV head $h \in \{0, \dots, H_{kv}-1\}$, post-RoPE calibration queries from all $G = H_q / H_{kv}$ grouped query heads are stacked into $Q_{\ell, h} \in \mathbb{R}^{(G \cdot N) \times d}$ in FP32 (sanitized via `nan_to_num`).

### 2.1 Regularized Uncentered Gram Eigendecomposition
To guarantee strict positive-definiteness even on rank-deficient calibration sets, StoikovKV forms the regularized Gram matrix with $\epsilon_{\text{reg}} = 0.1$ (`calibration.py:1615`):

$$G_{\ell, h} = Q_{\ell, h}^\top Q_{\ell, h} + 0.1\, I_d \in \mathbb{R}^{d \times d}$$

Computing the symmetric eigendecomposition $G_{\ell, h} = V \Lambda V^\top$ (`torch.linalg.eigh`, with SVD fallback on `RuntimeError`, `calibration.py:1616–1621`) and selecting the top $r = 16$ eigenvectors in descending eigenvalue order yields an orthonormal basis $U_{Q,\ell,h} \in \mathbb{R}^{d \times r}$ satisfying $U_Q^\top U_Q = I_r$.

### 2.2 Mean-Query Sign Alignment (`calibration.py:1623–1627`)
Eigenvectors are only unique up to $\pm 1$ sign flips, which would randomly invert the sign of the principal directional coordinate $(K_t U_Q)_0$. StoikovKV canonicalizes every column against the empirical mean query $\bar{q}_{\ell, h} = \frac{1}{GN}\sum_i Q_{\ell,h,i}$:

$$s_j = \begin{cases} -1 & \text{if } (\bar{q}_{\ell, h} U_{Q,\ell,h})_j < 0 \\ +1 & \text{otherwise} \end{cases}, \qquad U_{Q,\ell,h} \leftarrow U_{Q,\ell,h} \cdot \text{diag}(s) \implies \bar{q}_{\ell, h} U_{Q,\ell,h} \ge \mathbf{0}$$

**Why this matters:** Because $\bar{q} u_0 \ge 0$, positive values of $p_{t,0} = (K_t U_Q)_0$ correspond directly to keys aligned with the **positive half-space of typical queries** (high pre-softmax logits), while negative values correspond to anti-aligned keys (near-zero post-softmax weight).

---

## 3. Write-Time Importance Functional $I_t$ (`calibration.py:709–773`, `cache.py:1096–1147`)

Given incoming key-value states $(K_t, V_t)$ at position $t$, compute the rank-$r$ projection $P_t = K_t U_Q \in \mathbb{R}^r$ and value norm $\|V_t\|_2$ in FP32.

### 3.1 Dual-Regime Base Importance Score
Pretrained LLMs (e.g., Qwen2.5) exhibit large key/value norms ($\mathbb{E}[\|V_t\|_2] > 4.0$) where a standard sigmoid saturates at $1.0$ and linear $\|V_t\|_2$ over-weights outlier punctuation tokens. StoikovKV therefore branches cleanly on $\mathbb{E}[\|V_t\|_2] > 4.0$ (`calibration.py:759–766`, `cache.py:1112–1142`):

1. **Pretrained / Large-Norm Regime (`_is_hf_model` or $\mathbb{E}[\|V_t\|_2] > 4.0$):**
   $$I_t^{\text{base}} = \underbrace{\text{softplus}(P_{t,0})}_{\phi(P_{t,0})} \cdot \underbrace{\left(1 + 0.25\,\|\text{ReLU}(P_t)\|_2\right)}_{\text{positive subspace energy}} \cdot \underbrace{\mathbb{I}(\|V_t\|_2 > 0)\sqrt{\max(\|V_t\|_2, 10^{-6})}}_{\psi(\|V_t\|_2)}$$
   In Triton (`triton_kernels.py:462–466`), $\text{softplus}(x)$ is evaluated without overflow via piecewise branches: $x$ for $x > 20$, $e^x$ for $x < -20$, and $\ln(1 + e^x)$ otherwise.
2. **Unit-Scale / Small-Norm Regime ($\mathbb{E}[\|V_t\|_2] \le 4.0$):**
   $$I_t^{\text{base}} = \sigma(P_{t,0}) \cdot \|P_t\|_2 \cdot \|V_t\|_2$$

### 3.2 Pre-RoPE Key Rarity Span Probing (`cache.py:1117–1138`)
During long prefills ($q_{\text{len}} \ge 64$) in `hybrid` mode on pretrained HF models, repetitive filler (logs, boilerplate, distractor paragraphs) can still carry moderate $I_t^{\text{base}}$, whereas **unique factual needles and passkeys** appear once in isolation. StoikovKV detects these in **position-invariant pre-RoPE space**:

1. Un-rotate keys: $K_{\text{pre}} = \text{RoPE}^{-1}(K)$, L2-normalize to $\hat{K}_{\text{pre}}$, and compute cosine similarity $S = \hat{K}_{\text{pre}} \hat{K}_{\text{pre}}^\top$.
2. Mask local neighbors $|t - t'| \le 40$ to $-1.0$ so within-phrase coherence is ignored.
3. Compute top-repetition similarity over $k_{\text{rep}} = \min(6, \max(1, \lfloor q_{\text{len}} / 24 \rfloor))$ distant matches:
   $$\text{rarity}_t = \max\!\left(0,\; 1 - \frac{1}{k_{\text{rep}}}\sum_{j=1}^{k_{\text{rep}}} \max(S_{\text{dist}, t, (j)}, 0)\right)$$
4. Smooth over a 15-token span (`avg_pool1d`, $k=15, s=1, p=7$) to protect entire factual phrases (not just isolated digits), select $k_{\text{anchor}} = \max(8, \min(32, \lfloor 0.045\, q_{\text{len}} \rfloor))$ top rarity anchors, and apply:
   $$I_t \leftarrow I_t^{\text{base}} + 80.0 \cdot \mathbb{I}_{\text{anchor}}(t) + 8.0 \cdot \text{rarity\_span}_t$$

### 3.3 Attention Sink Protection Gate (`calibration.py:768–771`, `cache.py:1145–1147`)
Initial sequence tokens (`0..3`, `sink_tokens = 4`) absorb massive softmax probability mass (Xiao et al., 2023). Evicting them destabilizes every downstream attention head. StoikovKV adds an unconditional `+100.0` sink bonus:

$$I_t \leftarrow I_t + 100.0 \cdot \mathbb{I}(t < 4)$$

Note that both sink tokens ($+100.0$) and rarity anchors ($+80.0$) exceed the **`60.0` anchor shield threshold** in `cache.py:1261`, guaranteeing they are immune to regime-shift decay!

---

## 4. Selectivity-Adjusted 3-Tier Head-Role Classification (`calibration.py:1562–1571, 1703–1768`)

Not all KV heads perform the same mathematical function. StoikovKV classifies every KV head $(\ell, h)$ into one of three tiers during offline streaming calibration (using block-wise `query_block_size = 128` attention stats without holding $O(T^2)$ tensors):

1. **Tier 0 — `ROLE_RETRIEVAL_FP16 (0)` (~5% of heads):**
   - Measures selectivity-adjusted needle copy attention across held-in needle prompts (isolated from held-out evaluation prompts):
     $$S_{\text{ret}}(\ell, h) = \max\!\left(0,\; \bar{A}_{\text{needle}}(\ell, h) - 0.5 \cdot \bar{A}_{\text{distractor}}(\ell, h)\right)$$
   - Requires `valid_needle_count >= 4` and $\max S_{\text{ret}} \ge 0.05$. Selects the top $N_{\text{ret}} = \max(1, \text{round}(0.05 \cdot L H_{kv}))$ heads (deterministic tie-breaker `-1e-7 * idx`) and retains them in **exact FP16** (or offloads via lossless `HiKVP`).
2. **Tier 1 — `ROLE_PEAKED_H2O (1)` (~84% of heads):**
   - Among remaining heads, computes the 90th-percentile attention entropy threshold $\tau_H = \text{Quantile}_{0.90}(H_{\text{rem}})$.
   - Heads with $H(\ell, h) < \tau_H$ concentrate attention on a small heavy-hitter set $\implies$ managed by **decayed H2O eviction** ($k_{\text{budget}} = \max(1, \lfloor T \cdot k_{\text{dyn}} \rfloor)$).
3. **Tier 2 — `ROLE_DIFFUSE_LEXICO (2)` (~11% of heads):**
   - Heads with $H(\ell, h) \ge \tau_H$ spread attention smoothly across the full context (where hard token eviction destroys context) $\implies$ compressed via **1-step ElasticNet sparse dictionary coding**.
   - **HF Layer Co-Location (`calibration.py:1743–1768`):** On real pretrained HF models, diffuse Lexico heads are co-located onto layers that already contain a Retrieval head so the remaining ~85% of layers are **pure H2O**—enabling zero-copy unified contiguous GPU slabs (`_bind_unified_slab`) with zero per-head branching overhead!

---

## 5. Pre-RoPE Dictionary Learning & 1-Step ElasticNet Codec (`calibration.py:1040–1173`, `elastic_lexico.py`)

### 5.1 Why Pre-RoPE Frame Is Mathematically Mandatory
RoPE applies a position-dependent orthogonal rotation $R_t \in SO(d)$ to every key $K_t = R_t K_t^{\text{pre}}$. If a dictionary $D$ is trained on **post-RoPE** keys, the same semantic token at positions $t=10$ and $t=10{,}000$ lies at a completely different angle, destroying sparsity and exploding dictionary error.
Because $R_t$ is linear, compressing in the **position-invariant pre-RoPE frame** allows exact reconstruction + RoPE rotation in a single fused Triton kernel:

$$\hat{K}_t^{\text{post}} = R_t \left(\sum_{j=1}^{s} c_{t,j} d_{a_{t,j}}\right)$$

### 5.2 SVD + 75/25 Block-QR Dictionary Initialization & Training (`calibration.py:1092–1148`)
Given up to `4096` unit-L2-normalized pre-RoPE key+value vectors $X_{\text{norm}} \in \mathbb{R}^{N \times d}$ per layer:
- First $r_{\text{svd}} = \min(d, M)$ columns are initialized to the right singular vectors $V_h^\top$ of $X_{\text{norm}}$.
- Remaining $M - r_{\text{svd}}$ columns ($M = 1024$) are initialized by blending `75%` top-32 subspace projection with `25%` random orthogonal QR blocks (`normalize(0.75 * sub_mix + 0.25 * q_orth)`).
- Trained with Adam (`lr = 0.01`, `60–120` steps) using hard top-$s$ ($s = 16$) sparse coding and orthogonality regularization:
  $$\mathcal{L}(D) = \text{MSE}(X_{\text{rec}}, X_{\text{norm}}) + 0.05\,\text{MSE}\!\left(D_{:,:r_{\text{svd}}}^\top D_{:,:r_{\text{svd}}},\; I_{r_{\text{svd}}}\right)$$
  projecting columns back to unit $\ell_2$ norm after every step.

### 5.3 FP64 Preconditioned Ridge Matrix & Woodbury Fallback (`calibration.py:1151–1171`)
Solving LASSO/OMP iteratively at decode time is $12\times$–$37\times$ too slow. Instead, StoikovKV precomputes the exact ridge inverse in **FP64** ($\lambda_2 = 0.1$):

$$\left(D^\top D + \lambda_2 I_M\right) W_{\text{ridge}} = D^\top \implies W_{\text{ridge}} = \left(D^\top D + \lambda_2 I_M\right)^{-1} D^\top \in \mathbb{R}^{M \times d}$$

If the Frobenius solve residual $\|(D^\top D + \lambda_2 I_M) W_{\text{ridge}} - D^\top\|_F / \|D^\top\|_F > 10^{-6}$ (or non-finite), it automatically falls back to the dual **Woodbury** $d \times d$ solve $(D D^\top + \lambda_2 I_d) Y = D \implies W_{\text{ridge}} = Y^\top$, achieving numerical residual $< 1.5 \times 10^{-15}$.

### 5.4 Fast 1-Step Encoder (`elastic_lexico.py:457–541`)
For any incoming vector $x \in \mathbb{R}^d$ (in FP32, with zero-vector guard $\|x\|_2 \le 10^{-8}$):

1. **Frame-Redundancy Scaling:** $x_{\text{scaled}} = \frac{x}{\max(\|x\|_2, 10^{-8})} \cdot \frac{M}{d}$ (compensates for $M/d = 8\times$ overcompleteness).
2. **Single-GEMM Ridge Projection:** $z = x_{\text{scaled}} W_{\text{ridge}}^\top \in \mathbb{R}^M$.
3. **Soft-Thresholding ($\lambda_1 = 0.04$):** $y = \text{sign}(z) \cdot \text{ReLU}(|z| - \lambda_1)$ (falls back to $z$ if $\max |y| \le 10^{-8}$).
4. **Matryoshka Descending Support Selection:** Select top-$s$ indices $a_1, \dots, a_s$ sorted by descending magnitude $|y_{(1)}| \ge |y_{(2)}| \ge \dots \ge |y_{(s)}|$ so any prefix $m < s$ is the optimal $m$-atom approximation!
5. **Exact Norm Preservation (`norm_rescale=True`):** Let $x_{\text{raw}} = \sum_{j=1}^s y_{(j)} d_{a_j}$. Multiply $y_{(j)} \leftarrow y_{(j)} \cdot \frac{\|x\|_2}{\max(\|x_{\text{raw}}\|_2, 10^{-8})}$ so $\|\hat{x}\|_2 = \|x\|_2$ identically.

### 5.5 Speculative Two-Stage Refit (`speculative_encode`, `elastic_lexico.py:544–654`)
When enabled (`use_speculative_encode=True`), Stage 1 computes the optimal scalar least-squares projection $\alpha_{\text{opt}} = \frac{\langle x, x_{\text{raw}} \rangle}{\max(\|x_{\text{raw}}\|_2^2, 10^{-12})}$ and checks the exact relative residual:

$$e_i = \frac{\|x_i - \alpha_{\text{opt}} x_{\text{raw}, i}\|_2}{\max(\|x_i\|_2, 10^{-8})} > 0.45$$

Only hard outlier vectors exceeding $0.45$ trigger an exact support least-squares refit $(D_S^\top D_S + 10^{-4} I_s) c_{\text{ref}} = D_S^\top x_i$ (re-sorted descending by $|c_{\text{ref}}|$).

### 5.6 `3s + 2` Byte Quantized Storage & Break-Even Length $L^*$ (`elastic_lexico.py:102–211`)
- Atom indices $a_j$: `int16` (`2 B` each, max `32,767` atoms).
- Atom values $q_j$: symmetric `int8` (`1 B` each) with per-vector FP16 scale (`2 B`):
  $$\text{scale} = \text{fp16}\!\left(\frac{\max_j |y_j|}{127.0}\right), \qquad q_j = \text{clip}\!\left(\text{round}\!\left(\frac{y_j}{\max(\text{scale}, 10^{-8})}\right), -127, 127\right)_{\text{int8}}$$
- **Total bytes per compressed vector:**
  $$\text{Bytes}_{\text{Lexico}}(s) = 2s + s + 2 = 3s + 2\text{ bytes}$$
  At $s = 16, d = 128$: **`50 bytes` vs. `256 bytes` FP16 (`80.47%` savings, `5.12×` compression)**; at Matryoshka draft $m = 4$: **`14 bytes` (`94.53%` savings, `18.29×` compression)**!
- **Online Domain Adaptation Break-Even Context Length (`compute_break_even_length`):** Adding $M_{\text{adapt}}$ domain-specific atoms costs $2 d M_{\text{adapt}}$ bytes and saves $3(s_{\text{univ}} - s_{\text{adapt}})$ bytes per vector, breaking even at:
  $$L^* = \frac{2\, d\, M_{\text{adapt}}}{3\,(s_{\text{univ}} - s_{\text{adapt}})}$$
