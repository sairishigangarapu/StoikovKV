# 02 — Quantitative Market-Microstructure Algorithms in StoikovKV

> **Navigation:** [Master Index](./README.md) | **Prev:** [01 — System Architecture](./01-system-architecture-and-dataflow.md) | **Next:** [03 — Why StoikovKV Is Fast](./03-why-stoikovkv-is-fast.md)
> **Source Implementation:** [`src/stoikov_kv/controller.py`](../../src/stoikov_kv/controller.py)

StoikovKV's core insight is that **managing a bounded-VRAM KV cache during autoregressive LLM inference is mathematically isomorphic to high-frequency market making under inventory risk and adverse selection**.

| Quantitative Finance Concept | StoikovKV Cache Control Isomorphism |
|---|---|
| **Mid-price $S_t$** | Normalized query-subspace projection centroid $c_t \in \mathbb{S}^{r-1}$ |
| **Price volatility $\sigma_t^2$** | Squared EMA drift deviation $\sigma_t^2 = \text{ema\_dev}_t^2$ |
| **Inventory $q_t$** | Normalized KV occupancy pressure $q_t = \mathrm{clip}\!\left(\frac{L_t - L_{\text{target}}}{L_{\text{target}}}, -1, 1\right)$ |
| **Risk aversion $\gamma$** | VRAM conservatism parameter `gamma_risk` (default `0.5`) |
| **Order arrival intensity $\kappa_t$** | Self-exciting entity/topic burst intensity `last_kappa_t` (baseline `kappa_arrival = 1.5`) |
| **Bid-ask spread $2\delta_t^*$ & skew** | Dynamic H2O retention ratio `keep_ratio_t` |
| **Toxic informed order flow (VPIN)** | Directional semantic regime shift triggering rapid memory decay $\beta_t = 0.65$ |

This chapter derives all five quantitative algorithms from first principles and maps every equation 1-to-1 onto verbatim code in [`src/stoikov_kv/controller.py`](../../src/stoikov_kv/controller.py).

---

## 1. Avellaneda–Stoikov (2008): Optimal Market Making Under Inventory Risk

### 1.1 Stochastic Control Formulation
In Avellaneda & Stoikov (*Quantitative Finance*, 2008), a market maker quotes bid price $p^b = s - \delta^b$ and ask price $p^a = s + \delta^a$ around a mid-price $S_t$ evolving as arithmetic Brownian motion:
$$
dS_t = \sigma \, dW_t
$$
Market orders arrive as Poisson processes $N_t^b, N_t^a$ with exponentially decaying arrival intensities as a function of quote distance $\delta$:
$$
\lambda^b(\delta^b) = A e^{-\kappa \delta^b}, \qquad \lambda^a(\delta^a) = A e^{-\kappa \delta^a}
$$
where $\kappa > 0$ measures order-book liquidity (higher $\kappa$ means tighter fill sensitivity). The agent's cash $X_t$ and inventory $q_t$ evolve as:
$$
dX_t = p^a \, dN_t^a - p^b \, dN_t^b, \qquad dq_t = dN_t^b - dN_t^a
$$
The agent maximizes expected **CARA (Constant Absolute Risk Aversion)** exponential utility of terminal wealth at horizon $T$:
$$
u(x, s, q, t) = \sup_{\delta^b, \delta^a} \mathbb{E}_t \left[ -\exp\!\left(-\gamma (X_T + q_T S_T)\right) \right]
$$

### 1.2 Hamilton–Jacobi–Bellman (HJB) PDE Derivation
Applying Itô's lemma for jump-diffusions to $u(x, s, q, t)$ yields the HJB PDE:
$$
\begin{aligned}
u_t + \frac{1}{2}\sigma^2 u_{ss}
&+ \max_{\delta^b} \lambda^b(\delta^b) \Big[ u(x - s + \delta^b, s, q + 1, t) - u(x, s, q, t) \Big] \\
&+ \max_{\delta^a} \lambda^a(\delta^a) \Big[ u(x + s + \delta^a, s, q - 1, t) - u(x, s, q, t) \Big] = 0
\end{aligned}
$$
with terminal condition $u(x, s, q, T) = -\exp(-\gamma(x + q s))$.

Using the exact CARA ansatz $u(x, s, q, t) = -\exp(-\gamma x)\exp(-\gamma \theta(s, q, t))$, factoring out $u(x, s, q, t) < 0$ (which flips $\max$ to $\min$ and then back on the positive jump ratio) gives the first-order optimality conditions for $\delta^b$ and $\delta^a$:
$$
\frac{\partial}{\partial \delta^b} \left\{ e^{-\kappa \delta^b} \Big[ 1 - e^{-\gamma(\theta(s, q+1, t) - \theta(s, q, t) - s + \delta^b)} \Big] \right\} = 0
$$
Solving this first-order condition yields the exact optimal quotes in terms of the **indifference (reservation) prices** $r^b(s, q, t) = \theta(s, q+1, t) - \theta(s, q, t)$ and $r^a(s, q, t) = \theta(s, q, t) - \theta(s, q-1, t)$:
$$
\delta^{b*} = s - r^b(s, q, t) + \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right), \qquad
\delta^{a*} = r^a(s, q, t) - s + \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right)
$$

### 1.3 Asymptotic Expansion: Reservation Price, Skew & Optimal Half-Spread
Expanding $\theta(s, q, t) = q s - \frac{1}{2} q^2 \gamma \sigma^2 (T - t) + \cdots$ around $q$ yields the **reservation price**:
$$
r(s, q, t) = s - q \gamma \sigma^2 (T - t)
$$
In StoikovKV's single-step online horizon ($T - t = 1$), the **reservation skew** and **optimal half-spread** reduce to:
$$
\text{skew}_t = q_t \gamma \sigma_t^2
$$
$$
\delta_t^* = \frac{1}{2} \gamma \sigma_t^2 + \frac{1}{\gamma} \ln\!\left(1 + \frac{\gamma}{\kappa_t}\right)
$$

### 1.4 Verbatim 1-to-1 Code Mapping (`src/stoikov_kv/controller.py`, lines 25–41)
```python
def stoikov_control_step(
    inventory_q: float,
    sigma_sq: float,
    gamma_risk: float = 0.5,
    kappa_arrival: float = 1.5,
) -> Tuple[float, float]:
    """
    Exact Avellaneda-Stoikov (2008) reservation skew & optimal half-spread:
        skew = q_t * gamma * sigma_t^2
        delta* = 0.5 * gamma * sigma_t^2 + (1 / gamma) * ln(1 + gamma / kappa)
    """
    g = max(float(gamma_risk), 1e-4)
    k = max(float(kappa_arrival), 1e-4)
    s2 = max(float(sigma_sq), 0.0)
    skew = float(inventory_q) * g * s2
    half_spread = 0.5 * g * s2 + (1.0 / g) * math.log(1.0 + g / k)
    return skew, half_spread
```

---

## 2. Guéant–Lehalle–Fernandez-Tapia (GLFT, 2013): Ergodic Spread & Terminal Inventory Barrier

### 2.1 Infinite-Horizon Closed-Form Approximation & Hard Inventory Cap
Avellaneda–Stoikov (2008) assumes a finite horizon $T$ with unbounded inventory $q \in \mathbb{Z}$. In Guéant, Lehalle & Fernandez-Tapia (*SIAM Journal on Financial Mathematics*, 2013), the authors impose a **strict hard inventory barrier** $|q| \le Q_{\max}$: when $q = Q_{\max}$, the bid intensity is forced to zero ($\delta^b = +\infty$) so the agent refuses to accumulate further inventory.

Making the Cole–Hopf transformation $v_q(t) = \exp\!\left(\frac{\kappa}{\gamma} \gamma \theta(q, t)\right) = \exp(\kappa \theta(q, t))$ linearizes the nonlinear HJB ODE system into a tridiagonal linear matrix ODE:
$$
\frac{d\mathbf{v}}{dt} = \mathbf{M} \mathbf{v}, \qquad \mathbf{M} \in \mathbb{R}^{(2Q_{\max}+1) \times (2Q_{\max}+1)}
$$
As $T - t \to \infty$, the solution converges to the Perron–Frobenius eigenvector, giving stationary optimal quotes:
$$
\delta_{\infty}^{b*}(q) \approx \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right) + \frac{2q + 1}{2}\sqrt{\frac{\sigma^2 \gamma}{2 \kappa A}\left(1 + \frac{\gamma}{\kappa}\right)^{1 + \kappa/\gamma}}
$$
Crucially, at the boundary $q \ge Q_{\max}$, admission is hard-capped so physical inventory never breaches the risk limit.

### 2.2 StoikovKV Mapping
In `OnlineRegimeChangeController.compute_dynamic_keep_ratio`, `max_h2o_tokens` acts as the exact GLFT terminal inventory barrier $Q_{\max}$: when `max_h2o_tokens > 0` and $q_t \ge 0$, the dynamic retention fraction is strictly clamped:
$$
k_{\text{dyn}} \leftarrow \min\!\left(k_{\text{dyn}}, \; \frac{Q_{\max}}{L_t}\right)
$$
guaranteeing that H2O KV occupancy can never exceed `max_h2o_tokens` regardless of context length $L_t$.

---

## 3. Almgren–Chriss (2001): Optimal Execution & Convex Overload Urgency

### 3.1 Variational Calculus Derivation
Why is Avellaneda–Stoikov skew $q_t \gamma \sigma_t^2$ alone insufficient for KV-cache control? **When a long prompt is topically calm ($\sigma_t^2 \to 0$), the Avellaneda–Stoikov skew vanishes ($q_t \gamma \sigma_t^2 \to 0$) even when $q_t = +1$ (severe VRAM overload)!**

Almgren & Chriss (*Journal of Risk*, 2001) solve optimal liquidation of an initial inventory $X$ over $[0, T]$ with temporary impact $\eta \dot{x}^2$ and variance penalty $\lambda \sigma^2 x^2$:
$$
\min_{x(t)} \int_0^T \Big( \eta \dot{x}(t)^2 + \lambda \sigma^2 x(t)^2 \Big) \, dt, \qquad x(0) = X, \; x(T) = 0
$$
The Euler–Lagrange equation $\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{x}}\right) - \frac{\partial \mathcal{L}}{\partial x} = 0$ yields the second-order linear ODE:
$$
\ddot{x}(t) - \kappa_{\text{AC}}^2 x(t) = 0, \qquad \kappa_{\text{AC}} = \sqrt{\frac{\lambda \sigma^2}{\eta}}
$$
Solving with boundary conditions $x(0) = X, x(T) = 0$ gives the classic **hyperbolic sine liquidation trajectory**:
$$
x^*(t) = X \frac{\sinh\!\big(\kappa_{\text{AC}}(T - t)\big)}{\sinh(\kappa_{\text{AC}} T)}
$$
Notice that $\frac{\sinh(2 q_t)}{\sinh(2)}$ is strictly convex, passes through $(0, 0)$ and $(1, 1)$, is gentle for mild overload ($q_t = 0.2 \implies 0.113$), and accelerates sharply as VRAM approaches saturation ($q_t = 0.8 \implies 0.655$, $q_t = 1.0 \implies 1.000$).

### 3.2 StoikovKV Mapping
For $q_t > 0$, StoikovKV adds the Almgren–Chriss convex carry-urgency term to the Avellaneda–Stoikov skew:
$$
q_{\text{AC}}(q_t) = \frac{\sinh(2 q_t)}{\sinh(2)}, \qquad \text{carry\_skew}_t = \text{skew}_t + 0.35 \, k_0 \, q_{\text{AC}}(q_t)
$$
Even if $\sigma_t^2 = 0$, $\text{carry\_skew}_t = 0.35 \, k_0 \, q_{\text{AC}}(q_t) > 0$, smoothly tightening `keep_ratio_t` down to its floor $\max(0.08, 0.65 k_0)$.

---

## 4. Hawkes (1971): Self-Exciting Arrival Intensity & Liquidity Rebate

### 4.1 Point Process Derivation
A standard homogeneous Poisson process assumes constant arrival intensity $\kappa_0$. Real order books — and real LLM prompts (e.g., a sudden block of code definitions, JSON keys, or entity passkeys) — exhibit **temporal clustering**. Hawkes (*Biometrika*, 1971) models self-exciting arrivals with an exponentially decaying memory kernel:
$$
\lambda(t) = \mu + \int_0^t \alpha e^{-\beta (t - s)} \, dN(s)
$$
where $\mu = \kappa_0$ is the baseline intensity, $\alpha > 0$ is the excitation jump (`hawkes_alpha = 0.6`), and $\beta > 0$ is the exponential decay rate (`hawkes_beta = 0.25`). Stability (non-explosion) requires the branching ratio $\frac{\alpha}{\beta} < 1$ for unit jumps (or bounded shocks in discrete time).

Discretizing over unit steps $\Delta t = 1$ yields the exact $O(1)$ Markov recursion:
$$
\kappa_t = \kappa_0 + (\kappa_{t-1} - \kappa_0) e^{-\beta} + \alpha \cdot \text{shock}_t
$$
where StoikovKV defines the bounded semantic shock as:
$$
\text{shock}_t = \min\!\big(3.0, \max(0.0, z_t - 1.0)\big) \cdot \max(0.25, \text{VPIN}_t) \ge 0
$$

### 4.2 Monotonicity & Non-Negative Liquidity Rebate
Because $\text{shock}_t \ge 0$, $\kappa_t \ge \kappa_0$ always holds. Since $\delta^*(\kappa) = \frac{1}{2}\gamma\sigma^2 + \frac{1}{\gamma}\ln(1 + \gamma/\kappa)$ is strictly decreasing in $\kappa$, higher self-exciting arrival intensity **narrows the optimal half-spread**, creating a strictly non-negative **liquidity rebate**:
$$
\Delta \delta_t = \max\!\big(0, \; \delta^*(\kappa_0) - \delta^*(\kappa_t)\big) \ge 0
$$
StoikovKV adds $+0.12 \, \Delta \delta_t$ to `keep_ratio_t`, temporarily expanding H2O token admission during dense entity/code bursts so critical new context is not prematurely evicted.

---

## 5. Easley–López de Prado–O'Hara (2012): VPIN Order-Flow Toxicity & Regime-Shift Decay

### 5.1 Classical VPIN Definition
In market microstructure, **VPIN (Volume-Synchronized Probability of Informed Trading)** measures directional order-flow imbalance across $n$ equal-volume buckets of size $V$:
$$
\text{VPIN} = \frac{\sum_{\tau=1}^{n} \left| V_\tau^B - V_\tau^S \right|}{n V} \in [0, 1]
$$
- **Low VPIN ($\approx 0$):** Balanced two-sided noise (buys and sells cancel out).
- **High VPIN ($\to 1$):** Persistent one-sided directional order flow (informed traders moving the market — high adverse selection risk).

### 5.2 Spherical Vector-Drift Generalization in StoikovKV
Let $u_t \in \mathbb{S}^{r-1}$ be the L2-normalized query-subspace projection energy vector (`feat_cpu`), and let $\Delta u_t = u_t - c_{t-1}$ be its deviation from the spherical EMA centroid $c_{t-1}$. StoikovKV tracks two exponentially weighted moving averages ($\alpha_{\text{ema}} = 0.15$):
1. **Signed vector drift** (net directional movement):
   $$
   \mathbf{d}_t = (1 - \alpha_{\text{ema}})\mathbf{d}_{t-1} + \alpha_{\text{ema}} \Delta u_t
   $$
2. **Unsigned step magnitude** (total trading volume):
   $$
   v_t = (1 - \alpha_{\text{ema}}) v_{t-1} + \alpha_{\text{ema}} \|\Delta u_t\|_2
   $$
By the triangle inequality, $\|\mathbf{d}_t\|_2 \le v_t$, yielding the exact directional VPIN ratio:
$$
\text{VPIN}_t = \min\!\left(1.0, \; \frac{\|\mathbf{d}_t\|_2}{\max(v_t, 10^{-6})}\right) \in [0, 1]
$$
- If the prompt oscillates randomly around a single topic, $\Delta u_t$ vectors cancel in $\mathbf{d}_t \implies \text{VPIN}_t \ll 0.42$ (benign noise — no false shift).
- If the conversation abruptly shifts from Python backend logs to CSS glassmorphism, $\Delta u_t$ points consistently in a new semantic direction $\implies \text{VPIN}_t \to 1.0$.

### 5.3 Toxic Regime-Shift Gate ($\beta_t \in \{0.65, 1.0\}$)
With standardized drift $z_t = \|\Delta u_t\|_2 / \max(\text{ema\_dev}_{t-1}, 10^{-4})$, StoikovKV triggers a single-step H2O score decay $\beta_t = \beta_{\text{shift}} = 0.65$ (instead of $\beta_{\text{stationary}} = 1.0$) if and only if:
$$
\text{is\_toxic\_shift} = (z_t > 1.4) \;\land\; \big(\text{VPIN}_t \ge 0.42 \;\lor\; z_t > 2.2 \times 1.4\big)
$$
Multiplying historical H2O heavy-hitter scores by $0.65$ rapidly flushes stale Turn-1 filler tokens so Turn-2 tokens enter the H2O cache immediately (`Turn-2 H2O Freshness = 67.7%–100.0%` in benchmarks) while protected `ROLE_RETRIEVAL_FP16` heads preserve Turn-1 needles untouched.

### 5.4 Bounded Prefill Decay Floor & Anchor Shield (`cache.py:L1256–L1264`)
During long single-turn prefills ($n_{\text{over}} = T_{\text{prefill}} - W_{\text{recent}} \gg 1$), naive step-wise geometric decay $\beta^{n_{\text{over}}}$ underflows early-prompt facts (e.g., $0.99^{1500} \approx 2.8 \times 10^{-7}$), causing early-document entities in `ROLE_PEAKED_H2O` heads to be evicted even when they are high-salience anchors. To preserve both multi-turn agility and long-context multi-fact recall, `StoikovKVCache._compress_peaked_head` bounds prefill decay with a length-adaptive scale and a hard lower floor:
$$
\text{decay\_scale} = \max\!\left(16.0, \; \frac{n_{\text{over}}}{4.0}\right), \qquad
w_{\text{age}}(i) = \max\!\left(0.35, \; \exp\!\left(-\frac{n_{\text{over}} - 1 - i}{\text{decay\_scale}}\right)\right)
$$
combined with a high-salience **Anchor Shield** (`score >= 60.0` protected from recency attenuation). This single mathematical invariant closed `Qwen2.5-7B` `multi_fact_qa` (512–2K) from `43.8%` to **`100.0%`** without degrading multi-turn toxic-shift eviction. For the complete mathematical derivation and ablation proof, see [Handbook 07 — Stochastic Control & Hierarchical Memory](../handbooks/07-mathematical-architecture/02-stochastic-control-and-hierarchical-memory.md) and [Ablation Calculus](../handbooks/07-mathematical-architecture/04-ablation-calculus-and-coupled-failure-modes.md).

---

## 6. Verbatim Implementation in `src/stoikov_kv/controller.py`

### 6.1 `compute_dynamic_keep_ratio` (lines 111–150)
```python
    def compute_dynamic_keep_ratio(self, seq_len: int) -> float:
        if not self.enable_stoikov_control:
            self.last_keep_ratio = self.keep_ratio
            return self.keep_ratio
        target = float(max(128, self.inventory_target_tokens))
        q_t = max(-1.0, min(1.0, (float(seq_len) - target) / target))
        sigma_sq = float(self.ema_dev * self.ema_dev)
        eff_kappa = max(float(self.kappa_arrival), float(self.last_kappa_t))
        skew, half_spread = stoikov_control_step(
            q_t, sigma_sq, gamma_risk=self.gamma_risk, kappa_arrival=eff_kappa
        )
        _, half_spread_0 = stoikov_control_step(
            q_t, sigma_sq, gamma_risk=self.gamma_risk, kappa_arrival=self.kappa_arrival
        )
        liq_rebate = max(0.0, half_spread_0 - half_spread)
        self.last_inventory_q = q_t
        self.last_reservation_skew = skew
        self.last_half_spread = half_spread
        self.last_liquidity_rebate = liq_rebate

        k0 = float(self.keep_ratio)
        if q_t < 0.0:
            bonus = -0.35 * q_t * math.tanh(half_spread_0) - skew + 0.12 * liq_rebate
            k_dyn = max(k0, min(min(0.55, 3.0 * k0), k0 + bonus))
        else:
            q_ac = (math.sinh(2.0 * q_t) / math.sinh(2.0)) if q_t > 0.0 else 0.0
            carry_skew = skew + 0.35 * k0 * q_ac
            k_dyn = max(max(0.08, 0.65 * k0), min(k0, k0 - carry_skew + 0.12 * liq_rebate))
            if self.max_h2o_tokens > 0 and seq_len > 0:
                k_dyn = min(k_dyn, float(self.max_h2o_tokens) / float(seq_len))
        self.last_keep_ratio = float(k_dyn)
        return self.last_keep_ratio
```

### 6.2 `_update_drift_and_microstructure` (lines 152–204)
```python
    def _update_drift_and_microstructure(self, feat: torch.Tensor, min_dev_floor: float = 0.04) -> float:
        feat_cpu = F.normalize(feat.detach().to(device="cpu", dtype=torch.float32).flatten(), p=2.0, dim=0, eps=1e-8)
        if self.ema_centroid is None or self.ema_centroid.shape != feat_cpu.shape or self.ema_centroid.device.type != "cpu":
            self.ema_centroid = feat_cpu.clone()
            self.ema_signed_drift = None
            self.ema_abs_step = 0.0
            self.last_z_score = 0.0
            self.last_vpin = 0.0
            self.last_kappa_t = self.kappa_arrival
            return self.beta_stationary

        delta_vec = feat_cpu - self.ema_centroid
        diff = float(torch.linalg.vector_norm(delta_vec, ord=2).item())
        z_score = diff / max(self.ema_dev, 1e-4)
        self.last_z_score = z_score

        if self.ema_signed_drift is None or self.ema_signed_drift.shape != delta_vec.shape:
            self.ema_signed_drift = delta_vec.clone()
            self.ema_abs_step = max(diff, 1e-6)
        else:
            self.ema_signed_drift = (
                (1.0 - self.ema_alpha) * self.ema_signed_drift + self.ema_alpha * delta_vec
            )
            self.ema_abs_step = (1.0 - self.ema_alpha) * self.ema_abs_step + self.ema_alpha * diff

        vpin_t = float(torch.linalg.vector_norm(self.ema_signed_drift, ord=2).item()) / max(
            self.ema_abs_step, 1e-6
        )
        self.last_vpin = min(1.0, vpin_t)

        shock_t = min(3.0, max(0.0, z_score - 1.0)) * max(0.25, self.last_vpin)
        self.last_kappa_t = (
            self.kappa_arrival
            + (self.last_kappa_t - self.kappa_arrival) * math.exp(-self.hawkes_beta)
            + self.hawkes_alpha * shock_t
        )

        self.ema_centroid = F.normalize(
            (1.0 - self.ema_alpha) * self.ema_centroid + self.ema_alpha * feat_cpu,
            p=2.0,
            dim=0,
            eps=1e-8,
        )
        self.ema_dev = (1.0 - self.ema_alpha) * self.ema_dev + self.ema_alpha * max(diff, min_dev_floor)

        is_toxic_shift = (z_score > self.shift_z_threshold) and (
            self.last_vpin >= self.vpin_threshold or z_score > 2.2 * self.shift_z_threshold
        )
        if is_toxic_shift:
            self.shift_events += 1
            return self.beta_shift
        return self.beta_stationary
```

---

## 7. Worked Numerical Examples (Default Parameters)

Defaults: $k_0 = 0.20$, $\gamma = 0.5$, $\kappa_0 = 1.5$, $L_{\text{target}} = 2048$, $\alpha_{\text{H}} = 0.6$, $\beta_{\text{H}} = 0.25$, `shift_z_threshold = 1.4`, `vpin_threshold = 0.42`.

### Example A — Short Prompt (Underloaded Regime: $L_t = 1024$, $\text{ema\_dev} = 0.05$, $\kappa_t = 1.5$)
1. Inventory pressure: $q_t = (1024 - 2048)/2048 = -0.50$.
2. Volatility: $\sigma_t^2 = 0.05^2 = 0.0025$.
3. Avellaneda–Stoikov step:
   - $\text{skew}_t = (-0.50)(0.5)(0.0025) = -0.000625$
   - $\delta_0^* = 0.5(0.5)(0.0025) + 2\ln(1 + 0.5/1.5) = 0.000625 + 2\ln(4/3) = 0.5760$
   - Liquidity rebate $\Delta \delta_t = 0$.
4. Expansion bonus:
   - $\text{bonus} = -0.35(-0.50)\tanh(0.5760) - (-0.000625) = 0.175(0.5197) + 0.000625 = +0.0916$
   - $k_{\text{dyn}} = 0.20 + 0.0916 = \mathbf{0.2916}$ (expands retention from `20.0%` to `29.2%` while VRAM is plentiful!).

### Example B — Long Calm Prompt (Overloaded + Low Volatility: $L_t = 3686$, $\text{ema\_dev} = 0.04$, $\kappa_t = 1.5$)
1. Inventory pressure: $q_t = (3686 - 2048)/2048 = +0.80$.
2. Volatility: $\sigma_t^2 = 0.04^2 = 0.0016 \implies \text{skew}_t = (0.80)(0.5)(0.0016) = 0.00064$ (tiny!).
3. Almgren–Chriss convex urgency:
   - $q_{\text{AC}} = \frac{\sinh(1.6)}{\sinh(2.0)} = \frac{2.3756}{3.6269} = 0.6550$
   - $\text{carry\_skew}_t = 0.00064 + 0.35(0.20)(0.6550) = 0.04649$.
4. Dynamic tightening:
   - $k_{\text{dyn}} = \max(0.13, \; 0.20 - 0.04649) = \mathbf{0.1535}$ (tightens retention to `15.35%` despite calm $\sigma_t^2 \approx 0$).
5. If GLFT barrier `max_h2o_tokens = 512` is active:
   - $k_{\text{dyn}} = \min(0.1535, 512/3686) = \min(0.1535, 0.1389) = \mathbf{0.1389}$.

### Example C — Abrupt Topic Shift with Hawkes Burst ($z_t = 2.5$, $\text{VPIN}_t = 0.74$, $L_t = 2048$)
1. Toxic shift gate: $z_t = 2.5 > 1.4$ AND $\text{VPIN}_t = 0.74 \ge 0.42 \implies \textbf{TRUE} \implies \beta_t = \mathbf{0.65}$ (stale H2O scores decayed by `35%`).
2. Hawkes excitation:
   - $\text{shock}_t = \min(3.0, 2.5 - 1.0) \times \max(0.25, 0.74) = 1.5 \times 0.74 = 1.11$
   - $\kappa_t = 1.5 + 0 + 0.6(1.11) = \mathbf{2.166}$
3. Liquidity rebate:
   - $\delta^*(\kappa_0 = 1.5) = 0.5760$, $\delta^*(\kappa_t = 2.166) \approx 2\ln(1 + 0.5/2.166) = 0.4156$
   - $\Delta \delta_t = 0.5760 - 0.4156 = \mathbf{0.1604}$, granting $+0.12(0.1604) = +0.0192$ admission rebate so new-topic tokens rapidly populate the H2O tier.
