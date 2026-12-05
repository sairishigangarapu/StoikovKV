# Chapter 2: Stochastic Inventory Control, Bounded Prefill Decay & Hierarchical Offloading

> **Source Modules:** [`controller.py`](../../../src/stoikov_kv/controller.py), [`cache.py`](../../../src/stoikov_kv/cache.py), [`hikvp.py`](../../../src/stoikov_kv/hikvp.py), [`atlas_memory.py`](../../../src/stoikov_kv/atlas_memory.py)

---

## 1. Closed-Loop Avellaneda–Stoikov (2008) Inventory Control (`controller.py:25–150`)

Static KV-cache compression policies (fixed `keep_ratio = 0.15` regardless of context length or topic stability) suffer from two opposite failure modes:
- When VRAM headroom is plentiful ($L_t \ll L_{\text{target}}$), they **needlessly discard valuable context** and degrade multi-fact QA.
- When VRAM approaches saturation ($L_t \to L_{\text{target}}$) or topic regimes shift abruptly, they either **OOM** or retain stale tokens from previous turns.

StoikovKV formulates KV-cache retention as a **closed-loop stochastic market-making inventory problem** (Avellaneda & Stoikov, 2008), where VRAM occupancy is inventory $q_t$ and embedding drift is price volatility $\sigma_t^2$.

### 1.1 Exact Avellaneda–Stoikov Equations (`stoikov_control_step`, `controller.py:25–41`)
With risk-aversion $\gamma = \max(\gamma_{\text{risk}}, 10^{-4})$ (default `0.5`), arrival intensity $\kappa = \max(\kappa_{\text{arrival}}, 10^{-4})$ (default `1.5`), and drift variance $\sigma_t^2 = \max(\text{ema\_dev}_t^2, 0)$:

$$\text{skew}_t = q_t \cdot \gamma \cdot \sigma_t^2$$

$$\delta_t^*(\kappa) = \frac{1}{2}\,\gamma\,\sigma_t^2 + \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right)$$

Normalized inventory pressure against target capacity $L_{\text{target}} = \max(128, \text{inventory\_target\_tokens})$ (default `2048`) is:

$$q_t = \text{clip}\!\left(\frac{L_t - L_{\text{target}}}{L_{\text{target}}},\; -1.0,\; +1.0\right)$$

### 1.2 Dynamic Keep-Ratio Control Law (`compute_dynamic_keep_ratio`, `controller.py:111–150`)
Let $\kappa_{\text{eff}} = \max(\kappa_0, \kappa_t)$ and define the Hawkes liquidity rebate $\Delta \delta_t = \max(0, \delta^*(\kappa_0) - \delta^*(\kappa_{\text{eff}}))$:

1. **Under-Target Headroom Regime ($q_t < 0$, `controller.py:140–142`):**
   $$\text{bonus}_t = -0.35\, q_t \tanh\!\left(\delta^*(\kappa_0)\right) - \text{skew}_t + 0.12\,\Delta \delta_t$$
   $$k_{\text{dyn}} = \text{clip}\!\left(k_0 + \text{bonus}_t,\; k_0,\; \min(0.55,\; 3.0\, k_0)\right)$$
   When VRAM is under-utilized, $k_{\text{dyn}}$ relaxes upward (up to $\min(0.55, 3k_0)$), preserving higher recall without risking OOM.
2. **Over-Target Liquidation Regime ($q_t \ge 0$, Almgren–Chriss + GLFT Barrier, `controller.py:143–148`):**
   $$q_{\text{ac}} = \begin{cases} \dfrac{\sinh(2 q_t)}{\sinh(2)} & q_t > 0 \\ 0 & q_t = 0 \end{cases}, \qquad \text{carry\_skew}_t = \text{skew}_t + 0.35\, k_0\, q_{\text{ac}}$$
   $$k_{\text{dyn}} = \text{clip}\!\left(k_0 - \text{carry\_skew}_t + 0.12\,\Delta \delta_t,\; \max(0.08,\; 0.65\, k_0),\; k_0\right)$$
   If a hard **Guéant–Lehalle–Fernandez-Tapia (GLFT)** token ceiling `max_h2o_tokens > 0` is configured:
   $$k_{\text{dyn}} \leftarrow \min\!\left(k_{\text{dyn}},\; \frac{\text{max\_h2o\_tokens}}{L_t}\right)$$
   The hyperbolic sine $\sinh(2 q_t) / \sinh(2)$ provides **convex liquidation acceleration** as $q_t \to +1$, preventing abrupt OOM cliffs.

---

## 2. Microstructure Regime Detection: VPIN Toxicity & Hawkes Intensity (`controller.py:152–204`)

To distinguish **genuine multi-turn topic shifts** (which require flushing stale heavy hitters) from **isolated single-token noise** (which must *not* trigger eviction), StoikovKV tracks three coupled microstructure state variables on Layer-0 position-free value embeddings $f_t = \text{normalize}(v_t) \in \mathbb{S}^{d'-1}$ (`ema_alpha` $\alpha = 0.15$):

1. **Step Innovation & Z-Score (`controller.py:164–166`):**
   $$\Delta v_t = f_t - \mu_{t-1}, \qquad d_t = \|\Delta v_t\|_2, \qquad z_t = \frac{d_t}{\max(\text{ema\_dev}_{t-1},\; 10^{-4})}$$
2. **Directional VPIN Flow Toxicity (`controller.py:169–181`):**
   $$\bar{v}_t = (1 - \alpha)\bar{v}_{t-1} + \alpha\,\Delta v_t, \qquad \bar{d}_t = (1 - \alpha)\bar{d}_{t-1} + \alpha\,d_t$$
   $$\text{VPIN}_t = \min\!\left(1.0,\; \frac{\|\bar{v}_t\|_2}{\max(\bar{d}_t,\; 10^{-6})}\right)$$
   Random noise cancels in the vector EMA $\bar{v}_t$ ($\text{VPIN}_t \approx 0$), whereas a sustained semantic topic shift moves consistently in one direction ($\text{VPIN}_t \to 1$).
3. **Hawkes Self-Exciting Arrival Intensity (`controller.py:183–188`):**
   With $\alpha_{\text{hawkes}} = 0.6$, $\beta_{\text{hawkes}} = 0.25$:
   $$\text{shock}_t = \text{clip}(z_t - 1.0,\; 0.0,\; 3.0) \cdot \max(0.25,\; \text{VPIN}_t)$$
   $$\kappa_t = \kappa_0 + (\kappa_{t-1} - \kappa_0)\,e^{-\beta_{\text{hawkes}}} + \alpha_{\text{hawkes}}\cdot \text{shock}_t$$
4. **Spherical Centroid & Volatility Update (`controller.py:190–196`):**
   $$\mu_t = \text{normalize}\!\left((1-\alpha)\mu_{t-1} + \alpha f_t\right), \qquad \text{ema\_dev}_t = (1-\alpha)\,\text{ema\_dev}_{t-1} + \alpha\max(d_t,\; \text{min\_dev\_floor})$$
   (`min_dev_floor = 0.04` default; `0.01` with `ema_dev = 0.015` during HF prefill chunking `chunk_sz = 64`).
5. **Toxic Regime-Shift Gate (`controller.py:198–204`):**
   $$\text{is\_toxic\_shift}_t = (z_t > 1.4) \;\land\; \left(\text{VPIN}_t \ge 0.42 \;\lor\; z_t > 2.2 \cdot 1.4\right)$$
   Returns $\beta_t = \beta_{\text{shift}} = 0.65$ on a toxic shift (multiplying stale H2O scores by $0.65$), else $\beta_{\text{stationary}} = 1.0$.

---

## 3. The Bounded Prefill Decay Floor (`cache.py:1254–1272`) — Proof of Why 7B `multi_fact_qa` Jumped `43.8% → 100.0%`

During a single-pass long prefill of overflow length $n_{\text{over}}$ (e.g., $n_{\text{over}} = 2000$) when $\beta_t = 0.65$, applying unnormalized exponential decay $\beta_t^{\text{exps}_i / 16}$ yields:

$$0.65^{1999 / 16} \approx 4.6 \times 10^{-24}$$

This underflow suppressed early context facts and questions (`pos 4..150`) by **24 orders of magnitude** relative to repetitive filler at the tail of the prompt, causing H2O to evict the questions themselves (`43.8%` on 7B `multi_fact_qa`).

**The Mathematical Fix (`cache.py:1256–1264`):** Normalize the decay scale proportionally to $n_{\text{over}}$ with a hard lower floor of `0.35`, while shielding sink/rarity anchors ($\text{score}_i \ge 60.0$):

$$\text{decay\_scale} = \max\!\left(16.0,\; \frac{n_{\text{over}}}{4.0}\right), \qquad d_i = \max\!\left(0.35,\; \beta_t^{\text{exps}_i / \text{decay\_scale}}\right)$$

$$\text{score}_i^{\text{decayed}} = \begin{cases} \text{score}_i & \text{if } \text{score}_i \ge 60.0 \;\text{(sink / rarity anchor)} \\ \text{score}_i \cdot d_i & \text{otherwise} \end{cases}$$

- **Recency preservation:** Newest topic tokens ($d = 1.0$) retain a **$2.86\times$ recency boost** over old-topic tokens ($d = 0.35$), preserving multi-turn topic-shift freshness (`67.70%` vs `23.03%` standalone H2O).
- **Multi-fact survival:** High-information early facts/questions (whose write-time subspace scores are $3\times$–$10\times$ higher than repetitive filler) survive H2O eviction (`k_budget = max(1, int(total_seq_len * keep_ratio))`), lifting **`Qwen2.5-7B` `multi_fact_qa` from `43.8% → 100.0%`** and **`Qwen2.5-1.5B` `multi_fact_qa` to `100.0%`** (vs `66.7%` standalone H2O).

---

## 4. Physical == Logical Memory Accounting & O(1) Speculative Rollback (`cache.py:1479–2858`)

### 4.1 Zero-Copy Unified Slabs
For pure-FP16 and pure-H2O layers, `_bind_unified_slab` (`cache.py:1479–1524`) allocates a **single contiguous GPU buffer** of shape `[B, H_kv, hist_kept + cap, D]` where `cap = n_b + _decode_flush_stride` (`64 + 64 = 128`). Historical kept tokens view `[:, :, :hist_kept, :]` and incoming decode tokens write in-place into `[:, :, hist_kept:hist_kept+cap, :]`. Every 1-token decode returns an $O(1)$ slice view verified by `data_ptr()` and `storage_offset()`, eliminating `torch.cat` copies and enforcing:

$$\text{physical\_resident\_bytes} \equiv \text{compressed\_bytes}$$

Exact per-layer byte accounting (`cache.py:2145–2323`, with $B_{\text{fp16}} = 4d$ bytes per K+V token):
- Local sliding window ($n_b = 64$): $B \cdot H_{kv} \cdot n_{\text{win}} \cdot 4d$
- Tier 0 (`ROLE_RETRIEVAL_FP16`) & Tier 1 (`ROLE_PEAKED_H2O`): $B \cdot n_{\text{kept}} \cdot 4d$
- Tier 2 (`ROLE_DIFFUSE_LEXICO`): $B \cdot n_{\text{lex}} \cdot 2(3s + 2)$
- Optional KIVI 2-bit (`ROLE_QUANT_LOWBIT = 3`, 3 channel groups `[0:44, 44:88, 88:128]`): $B \cdot n_{\text{quant}} \cdot 2 \cdot 44$ (`17.19%` of FP16)

### 4.2 O(1) In-Slab Rollback & Ring Buffer (`cache.py:1231–1251, 2705–2858`)
For speculative decoding rollback (`crop(max_length)`):
- **Fast Path (`max_length >= cur_hist_floor`):** Re-slices local slab pointers to `new_w = max_length - cur_hist_floor` in **$O(1)$ time with zero allocations**, leaving `_unified_k/v` and `_layer_lex_pack` untouched.
- **Cross-Boundary Lossless Path (`max_length < cur_hist_floor`):** Restores evicted tokens from the per-layer `_flushed_ring_*` ring buffer (`max_rollback_window = 32` default) and trims all per-head tiers cleanly.

---

## 5. 3-Level Pre-RoPE `HiKVP` Tree & `AtlasKV`/`MeMo` Memory (`hikvp.py`, `atlas_memory.py`)

### 5.1 $O(N^{1/3})$ GPU Root Index & Tree Hierarchy (`hikvp.py:602–867`)
For ultra-long contexts ($16\text{K}$–$1\text{M}$ tokens), `HiKVP` offloads `ROLE_RETRIEVAL_FP16` leaf pages of size $P = 64$ to pinned CPU RAM or `mmap` under a 3-level pre-RoPE balanced tree (fanout $f = 8$):
- **Level 2 (CPU/mmap leaves):** $N_{\text{pages}} = \lfloor N / P \rfloor$. Each page stores pre-RoPE centroid $\mu_p = \frac{1}{L_p}\sum_t k_t$ and min/max envelopes $(k_{\min,p}, k_{\max,p})$ (plus subspace envelopes in $U_Q$).
- **Level 1 (CPU intermediate):** $N_{\text{inter}} = \lceil N_{\text{pages}} / f \rceil$, token-weighted centroids & bounding boxes over $f$ child pages.
- **Level 0 (GPU root index):** $N_{\text{roots}} = \lceil N_{\text{pages}} / f^2 \rceil \approx \frac{N}{P f^2}$ (1 root spans $64 \times 8^2 = 4{,}096$ tokens; $O(N^{1/3})$ when $P \approx f \approx N^{1/3}$). Exact GPU index footprint:
  $$\text{Bytes}_{\text{root}} = N_{\text{roots}} \cdot \left(3 \cdot B \cdot r \cdot 4 + 8\right)\text{ bytes}$$

### 5.2 Quest-Style Upper-Bound + Centroid Blended Scoring (`hikvp.py:181–255`)
Given query $q \in \mathbb{R}^{B \times Q \times D'}$ with $q^+ = \max(q, 0)$ and $q^- = \min(q, 0)$, the exact per-dimension upper bound on any key inside a node's bounding box $[k_{\min,m}, k_{\max,m}]$ is:

$$S_{\text{upper}}[b, m, j] = \langle k_{\max,m,b},\; q^+_{b,j} \rangle + \langle k_{\min,m,b},\; q^-_{b,j} \rangle, \qquad S_{\text{cent}}[b, m, j] = \langle \mu_{m,b},\; q_{b,j} \rangle$$

Standardizing both across $M > 1$ candidate nodes (population std floored at $10^{-6}$):

$$\text{score}(m) = \max_{b, j} \left(0.35\,\tilde{S}_{\text{cent}}[b, m, j] + 0.65\,\tilde{S}_{\text{upper}}[b, m, j]\right)$$

Total 3-level pruning complexity: $O\!\big((N_{\text{roots}} r + (k_r + k_i) f D) B Q\big)$ (`top_k_roots = 4`, `top_k_inter = 8`, `top_k_pages = 4`).

### 5.3 Avellaneda–Stoikov Half-Spread PCIe Fetch Gate (`hikvp.py:987–1007`)
To avoid wasting PCIe bandwidth on low-relevance pages, leaf page candidates with scores $s_{(1)} \ge s_{(2)} \ge \dots$ and standard deviation $s_{\text{std}}$ are gated by the normalized variance $\sigma_{\text{norm}}^2 = \frac{s_{\text{std}}^2}{s_{\text{std}}^2 + 1}$:

$$\delta_0 = \frac{1}{2}g\sigma_{\text{norm}}^2 + \frac{1}{g}\ln\!\left(1 + \frac{g}{1.5}\right), \qquad \delta_\kappa = \frac{1}{2}g\sigma_{\text{norm}}^2 + \frac{1}{g}\ln\!\left(1 + \frac{g}{\kappa}\right)$$

$$\text{cutoff} = s_{(1)} - 2 \cdot \text{eff\_window} \cdot s_{\text{std}}, \qquad \text{keep}_j = \mathbb{I}(s_{(j)} \ge \text{cutoff}) \lor (j = 0)$$

Combined with a fixed-capacity GPU LRU page cache (`max_hot_pages_per_head = 8`, flat `1.14 MB` GPU footprint across `2K → 16K`, `90.0%–94.2%` hit rate on `Qwen2.5-7B`) and **zero-PCIe draft mode** (`draft_zero_pcie=True`, lifting GPU root centroids via $K_{\text{proxy}} = (\mu_r U_Q^\top)^\top, V_{\text{proxy}} = \mathbf{0}$), PCIe stalls are pruned to near zero.

### 5.4 `AtlasKV` / `MeMo` Bidirectional KG2KV & Rectangular Attention (`atlas_memory.py:99–340`)
- **MeMo Zero-SFT Bidirectional Consolidation (`atlas_memory.py:99–137`):** Standard causal attention makes forward-only triples `"(S, r, O)"` invisible when querying `O` for `S` (causal value blindness). `consolidate_kg_triples` appends bounded deduplicated inverse records (`max_inverse_subjects = 16`): `"{O} | inverse_{r}: {s1}, {s2}."` in $O(N)$ CPU time, placing subject tokens causally *after* object tokens.
- **Rectangular Attention (`atlas_memory.py:207–340`):** Retrieved pre-RoPE Atlas chunks are re-indexed at virtual prefix positions `[0, T_atlas - 1]` and concatenated with live KV: $K_{\text{cat}} = [K_{\text{atlas,rope}} \| K_{\text{live,rope}}]$, masked by:
  $$M_{i,j} = \begin{cases} \text{True} & 0 \le j < T_{\text{atlas}} \;\text{(full bidirectional prefix visibility)} \\ \mathbb{I}\!\left[(j - T_{\text{atlas}}) \le (T_{\text{live}} - Q) + i\right] & T_{\text{atlas}} \le j < T_{\text{atlas}} + T_{\text{live}} \;\text{(causal live tail)} \end{cases}$$
