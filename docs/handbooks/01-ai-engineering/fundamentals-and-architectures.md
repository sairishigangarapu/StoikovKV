# Chapter 1 — Fundamentals & Modern Transformer Architectures

> **Navigation:** [Handbook 01 Index](./README.md) | **Next:** [Chapter 2 — Training, Evaluation & Production](./training-evaluation-and-production.md)

This chapter builds a first-principles foundation of deep learning execution mechanics and modern Large Language Model (LLM) architectures. Rather than treating neural network blocks as opaque library calls, we derive the exact tensor dimensions, mathematical operators, memory layouts, and hardware consequences that govern KV-cache engineering in StoikovKV.

---

## 1. Deep Learning Mechanics: Computational Graphs, Autograd & Inference Execution

### 1.1 Intuition
A neural network is a composition of differentiable tensor transformations. During **training**, the engine must remember intermediate activations so it can reverse-differentiate a scalar loss with respect to every weight. During **inference**, we never differentiate; keeping a dynamic autograd tape alive wastes both VRAM and CPU dispatch overhead. Understanding the divergence between the **training graph** and the **inference graph** is the first step in systems-level AI engineering.

### 1.2 Mental Model
Think of a computational graph as a Directed Acyclic Graph (DAG) where nodes are tensor operations (GEMM, softmax, elementwise nonlinearity) and edges are tensors.
- In **Training Mode**, every forward edge spawns a hidden "tape" reference (saved tensor) needed by the backward pass (reverse-mode automatic differentiation).
- In **Inference Mode** (`torch.no_grad()` / `torch.inference_mode()`), intermediate activations are ephemeral—they are consumed by the next kernel and immediately freed—*except* for the **Key-Value (KV) Cache**, which becomes the dominant persistent state across autoregressive decoding steps.

```mermaid
flowchart LR
    subgraph "Training Graph (Autograd Enabled)"
        X1["Input x"] --> L1["Linear W1"]
        L1 -->|"Save Activation h1"| A1["Activation f(h1)"]
        A1 -->|"Save Activation a1"| L2["Linear W2"]
        L2 --> Loss["Scalar Loss L"]
        Loss -.->|"Reverse-Mode VJP (dL/dW2, dL/dW1)"| L1
    end
    subgraph "Inference Graph (torch.no_grad)"
        X2["Token x_t"] --> M1["Linear W1"]
        M1 -->|"Ephemeral"| M2["Attention + KV Cache"]
        M2 -->|"Append K_t, V_t"| KV["Persistent KV Cache"]
        M2 --> Out["Logits z_t"]
    end
```

### 1.3 Mathematical Formulation
Let a $K$-layer network compute $h_k = f_k(h_{k-1}; \theta_k)$ for $k \in \{1, \dots, K\}$ with input $h_0 = x$ and scalar loss $\mathcal{L}(h_K, y) \in \mathbb{R}$.
Reverse-mode automatic differentiation computes parameter gradients via Vector-Jacobian Products (VJPs):

$$g_k \triangleq \frac{\partial \mathcal{L}}{\partial h_k} = \left(\frac{\partial f_{k+1}}{\partial h_k}\right)^{\top} g_{k+1}, \qquad \frac{\partial \mathcal{L}}{\partial \theta_k} = \left(\frac{\partial f_k}{\partial \theta_k}\right)^{\top} g_k$$

where:
- $h_k \in \mathbb{R}^{B \times T \times d}$ is the activation tensor at layer $k$ (batch size $B$, sequence length $T$, hidden dimension $d$).
- $\theta_k$ are the learnable parameters of layer $k$ (dimensionless real scalars stored in FP32/BF16/FP16).
- $g_k \in \mathbb{R}^{B \times T \times d}$ is the upstream adjoint (gradient of loss with respect to $h_k$).
- $\frac{\partial f_{k+1}}{\partial h_k}$ is the local Jacobian matrix.

For a linear layer $Y = X W^{\top}$ with $X \in \mathbb{R}^{M \times K_{\text{in}}}$ and $W \in \mathbb{R}^{N \times K_{\text{in}}}$:
- **Forward:** $Y = X W^{\top}$ requires $2 M N K_{\text{in}}$ floating-point operations (FLOPs).
- **Backward (Input Gradient):** $\nabla_X \mathcal{L} = (\nabla_Y \mathcal{L}) W$ requires $2 M N K_{\text{in}}$ FLOPs.
- **Backward (Weight Gradient):** $\nabla_W \mathcal{L} = (\nabla_Y \mathcal{L})^{\top} X$ requires $2 M N K_{\text{in}}$ FLOPs (and requires $X$ to remain resident in memory from the forward pass).

Thus, training requires $\approx 3\times$ the FLOPs of inference ($6 M N K_{\text{in}}$ vs. $2 M N K_{\text{in}}$) plus memory for saved activations, gradients, and optimizer states.

### 1.4 Computational Mechanics
- **Autograd Tape Overhead:** Each PyTorch operation with `requires_grad=True` allocates a C++ `Node` (`grad_fn`) on the CPU heap and increments reference counts on saved input tensors, preventing the CUDA caching allocator from recycling their VRAM until `.backward()` completes.
- **Inference Execution:** Wrapping forward passes in `@torch.no_grad()` or `torch.inference_mode()` disables `grad_fn` construction and version-counter tracking. On latency-sensitive single-token decode steps (which execute in microseconds per kernel), eliminating CPU autograd bookkeeping directly lowers Python dispatch overhead.
- **Static Graph Capture:** Because inference shapes during single-token decode can be fixed (when backed by pre-allocated memory slabs), the entire sequence of GPU kernels can be captured into a **CUDA Graph** (`torch.cuda.CUDAGraph`), replacing hundreds of CPU-to-GPU kernel launches with a single replay call.

### 1.5 Minimal Working Code
```python
import torch
import torch.nn as nn

layer = nn.Linear(2304, 2304, bias=False, device="cuda", dtype=torch.float16)
x = torch.randn(1, 1, 2304, device="cuda", dtype=torch.float16)

# Training-style pass: retains autograd graph and saved activation `x`
y_train = layer(x)
assert y_train.requires_grad and y_train.grad_fn is not None

# Inference pass: zero autograd tape, ephemeral activation lifecycle
with torch.inference_mode():
    y_infer = layer(x)
    assert not y_infer.requires_grad and y_infer.grad_fn is None
```

### 1.6 Performance Consequences
- **Memory Multiplier:** Forgetting `@torch.no_grad()` during evaluation or calibration causes VRAM to grow linearly with sequence length and layer depth, rapidly triggering Out-Of-Memory (OOM) on an `8,188 MiB` RTX 4060 Laptop GPU.
- **CPU Launch Latency:** Autograd dispatch adds microsecond-level host overhead per op; at 28–48 layers $\times$ ~10 ops/layer, this becomes a measurable fraction of a 10–25 ms decode step.

### 1.7 Connection to StoikovKV
- All inference, calibration, and speculative decoding entry points strictly enforce `@torch.no_grad()` (e.g., `matryoshka_speculative_generate` in `src/stoikov_kv/matryoshka_spec.py`, `StoikovInferenceEngine.generate_text` in `src/stoikov_kv/server.py`, and `Inkling2LoopForCausalLM` setting `requires_grad=False` on all loaded parameters in `src/stoikov_kv/inkling_engine.py`).
- Static-shape decode replay is encapsulated in `CUDAGraphDecodeRunner` (`src/stoikov_kv/triton_kernels.py`), which captures fixed-address GPU operations into a reusable CUDA graph.

### 1.8 Concise Revision Summary
- Training computes $3\times$ the GEMM FLOPs of inference ($2MNK$ forward + $4MNK$ backward) and must retain activations for VJPs.
- Inference is strictly forward-only (`torch.no_grad()` / `torch.inference_mode()`); ephemeral activations vanish immediately, leaving **weights** and the **KV cache** as the sole VRAM residents.

---

## 2. The Modern Decoder-Only Transformer: Pre-Norm, RMSNorm & SwiGLU

### 2.1 Intuition
Early Transformers (Vaswani et al., 2017) used Post-LayerNorm and ReLU feed-forward networks, which suffered from gradient instability at large depth and wasted compute on mean-centering activations that already have near-zero mean. Modern LLMs (`Qwen2.5`, `Llama-3`, `Inkling-2-Mini`) standardize on a **Pre-Norm Residual Stream** with **RMSNorm** (Root Mean Square Normalization) and **SwiGLU** (Swish-Gated Linear Unit) feed-forward blocks.

### 2.2 Mental Model
View the Transformer as an additive **residual highway** $x \in \mathbb{R}^{B \times T \times d_{\text{model}}}$. Every sub-layer (Attention or MLP) reads a normalized copy of the highway, computes a residual update $\Delta x$, and adds it back without obstructing the identity path.

```mermaid
flowchart TD
    In["Hidden State x_l (B, T, d_model)"] --> RN1["RMSNorm"]
    RN1 --> Attn["Grouped-Query Attention (with RoPE + KV Cache)"]
    In --> Add1["Residual Add (+)"]
    Attn --> Add1
    Add1 --> H["Intermediate State h_l"]
    H --> RN2["RMSNorm"]
    RN2 --> Gate["Linear W_gate -> SiLU"]
    RN2 --> Up["Linear W_up"]
    Gate --> Mul["Elementwise Multiply (*)"]
    Up --> Mul
    Mul --> Down["Linear W_down"]
    H --> Add2["Residual Add (+)"]
    Down --> Add2
    Add2 --> Out["Hidden State x_(l+1) (B, T, d_model)"]
```

### 2.3 Mathematical Formulation

#### Pre-Norm Residual Block
For layer $\ell \in \{0, \dots, L-1\}$:

$$h_\ell = x_\ell + \text{Attn}_\ell(\text{RMSNorm}_\ell^{(1)}(x_\ell)), \qquad x_{\ell+1} = h_\ell + \text{FFN}_\ell(\text{RMSNorm}_\ell^{(2)}(h_\ell))$$

#### RMSNorm & Exact Scale-Invariance Proof
Given vector $x \in \mathbb{R}^{d}$, learnable scale $\gamma \in \mathbb{R}^{d}$, and numerical stabilizer $\epsilon > 0$ (typically $\epsilon = 10^{-6}$):

$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma$$

where $\odot$ denotes elementwise (Hadamard) multiplication. Unlike LayerNorm, RMSNorm drops the mean-subtraction $\mu = \frac{1}{d}\sum_i x_i$ and bias $\beta$, saving one full reduction pass over $d$ elements.

**Proof of Exact Scale Invariance (as $\epsilon \to 0$):**
Let $c > 0$ be any positive scalar rescaling of the incoming activation vector $x \mapsto c x$. Then:

$$\text{RMS}(c x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} (c x_i)^2} = \sqrt{c^2 \cdot \frac{1}{d} \sum_{i=1}^{d} x_i^2} = c \cdot \text{RMS}(x)$$

Substituting into the RMSNorm operator:

$$\text{RMSNorm}(c x) = \frac{c x}{c \cdot \text{RMS}(x)} \odot \gamma = \frac{x}{\text{RMS}(x)} \odot \gamma = \text{RMSNorm}(x) \qquad \blacksquare$$

*Intuition behind the proof:* Re-scaling invariance alone (without mean-centering) is what stabilizes deep Transformer gradients and prevents residual-stream magnitude explosion across 28–48+ layers.

**Worked Numerical Example (RMSNorm):**
Take $d = 2$, $x = [3.0,\; 4.0]$, $\gamma = [1.0,\; 1.0]$, $\epsilon \approx 0$:
1. $\text{RMS}(x) = \sqrt{\frac{3^2 + 4^2}{2}} = \sqrt{12.5} \approx 3.5355$.
2. $\text{RMSNorm}(x) = [3.0 / 3.5355,\; 4.0 / 3.5355] \approx [0.8485,\; 1.1314]$.
3. Now rescale $x$ by $c = 2.0 \implies 2x = [6.0,\; 8.0]$. Then $\text{RMS}(2x) = \sqrt{\frac{36 + 64}{2}} = \sqrt{50} \approx 7.0711 = 2 \cdot \text{RMS}(x)$, so $\text{RMSNorm}(2x) = [6.0 / 7.0711,\; 8.0 / 7.0711] \approx [0.8485,\; 1.1314] = \text{RMSNorm}(x)$.

#### SwiGLU Feed-Forward Network
Given hidden state $u \in \mathbb{R}^{d_{\text{model}}}$, gate projection $W_{\text{gate}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, up projection $W_{\text{up}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, and down projection $W_{\text{down}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$:

$$\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}, \qquad \text{SwiGLU}(u) = W_{\text{down}} \big(\text{SiLU}(W_{\text{gate}} u) \odot (W_{\text{up}} u)\big)$$

**Parameter Parity Derivation:** A classic 2-matrix Transformer MLP ($W_1 \in \mathbb{R}^{4 d_{\text{model}} \times d_{\text{model}}}$, $W_2 \in \mathbb{R}^{d_{\text{model}} \times 4 d_{\text{model}}}$) has $2 \times 4 d_{\text{model}}^2 = 8 d_{\text{model}}^2$ parameters. SwiGLU uses 3 matrices of size $d_{\text{model}} \times d_{\text{ff}}$, totaling $3 d_{\text{model}} d_{\text{ff}}$ parameters. Setting $3 d_{\text{model}} d_{\text{ff}} = 8 d_{\text{model}}^2$ yields:

$$d_{\text{ff}} = \frac{8}{3} d_{\text{model}} \quad (\text{rounded to a hardware-friendly multiple of } 128 \text{ or } 256)$$

*Worked Numerical Example (SiLU Gate):* Suppose for one channel, $z_{\text{gate}} = (W_{\text{gate}} u)_i = 2.0$ and $z_{\text{up}} = (W_{\text{up}} u)_i = -1.5$. Since $\sigma(2.0) = \frac{1}{1 + e^{-2}} \approx 0.8808$, $\text{SiLU}(2.0) = 2.0 \times 0.8808 = 1.7616$, and the gated activation is $1.7616 \times (-1.5) = -2.6424$. For a negative gate $z_{\text{gate}} = -2.0$, $\sigma(-2.0) \approx 0.1192 \implies \text{SiLU}(-2.0) = -0.2384$ (smooth non-zero gradient, avoiding ReLU's "dead neuron" zero-gradient trap).

### 2.4 Computational Mechanics
- **Precision in RMSNorm:** Squaring FP16 activations ($x_i^2$) can overflow the FP16 maximum (`65,504`) or lose precision in the sum. Therefore, RMSNorm upcasts `x` to **FP32** before squaring and computing `torch.rsqrt(...)`, then casts the normalized output back to FP16/BF16.
- **Memory Bandwidth of Elementwise Ops:** RMSNorm and SiLU-multiply are strictly memory-bandwidth-bound ($I < 2\text{ FLOPs/Byte}$). Fusing RMSNorm or gating into adjacent kernels avoids round-tripping $(B, T, d)$ tensors through HBM/GDDR6.
- **SwiGLU Weight Footprint:** In dense Transformers like `Qwen2.5-7B-Instruct`, the SwiGLU MLP matrices account for roughly two-thirds of total model weights, making weight bandwidth the primary bottleneck during single-batch decode.

### 2.5 Minimal Working Code
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

### 2.6 Performance Consequences
- **RMSNorm vs. LayerNorm & Kernel Fusion (`6.86×` Benchmark):** Dropping mean subtraction saves one reduction pass, and fusing the entire normalization into a single warp-shuffle CUDA kernel (`F.rms_norm`) eliminates 4 intermediate HBM round-trips per layer. On `Inkling-2-Mini` (`B=1, T=1, D=2304`, 48 passes on RTX 4060 `sm_89`, `2026-12-02` benchmark), replacing eager 5-op PyTorch RMSNorm (`float`, `pow(2)`, `mean`, `rsqrt`, `mul/cast` = `~240` launches/token) with native `F.rms_norm` cuts 48-pass normalization latency from **`2.024 ms` down to `0.295 ms` (`6.86×` speedup, `−1.73 ms/token`)**.
- **SwiGLU** delivers stronger perplexity per FLOP than ReLU/GELU MLPs, at the cost of three linear projections instead of two (often fused as a single `[W_gate; W_up]` GEMM of output width $2 d_{\text{ff}}$).

### 2.7 Connection to StoikovKV
- In [`src/stoikov_kv/inkling_engine.py`](file:///mnt/storage/Projects/HashCode/src/stoikov_kv/inkling_engine.py), `_InklingRMSNorm` uses PyTorch's native fused `F.rms_norm` (falling back to FP32-accumulated `torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)` if unavailable) for `Inkling-2-Mini`'s `embed_norm`, per-layer `attn_norm`, and `final_norm` (`eps = 1e-6`), achieving the **`6.86×`** (`2.024 → 0.295 ms`) decode normalization win.
- `_InklingLoopedAttention` additionally applies a learned sigmoid attention output gate `flat = flat * torch.sigmoid(self.gate_proj(hidden_states))` before `o_proj` when `attn.gate_attn.weight` is present in the checkpoint, and packs `[W_Q; W_K; W_V; W_G]` into a single fused `W_QKVG` projection (`2304 → 8192`) for a **`1.21×`** speedup (`7.750 → 6.388 ms`, `−1.36 ms/token`).

### 2.8 Concise Revision Summary
- Pre-Norm preserves an unobstructed identity gradient/activation highway; RMSNorm normalizes solely by root-mean-square in FP32 for numerical safety.
- SwiGLU uses three bias-free linear projections with $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$, trading one extra elementwise gate for superior representational quality.

---

## 3. Attention Variants: MHA vs. MQA vs. GQA & KV Cache Geometry

### 3.1 Intuition
Autoregressive decoding generates one token at a time, and each new token must attend to every previous token's Key ($K$) and Value ($V$) vectors. Recomputing $K$ and $V$ for all prior tokens at every step would cost $O(T^2)$ per token ($O(T^3)$ total). Caching $K$ and $V$ reduces compute to $O(T)$ per step—but introduces a massive **KV-cache memory and bandwidth bottleneck**. Multi-Query Attention (MQA) and Grouped-Query Attention (GQA) shrink this bottleneck directly in the architecture by sharing KV heads across multiple Query heads.

### 3.2 Mental Model
Compare how $H_q$ Query heads map onto $H_{kv}$ Key/Value heads:
- **MHA ($H_{kv} = H_q$):** Every Query head owns a private K/V head. Maximum expressivity, maximum KV cache size.
- **MQA ($H_{kv} = 1$):** All Query heads share a single K/V head. Minimum KV cache ($H_q\times$ smaller), but can degrade retrieval/reasoning quality.
- **GQA ($1 < H_{kv} < H_q$, group size $G = H_q / H_{kv}$):** Query heads are partitioned into $H_{kv}$ groups; each group shares one K/V head. Achieves near-MHA quality with $G\times$ smaller KV cache.

```mermaid
flowchart TB
    subgraph "MHA (G = 1)"
        Q1["Q0..Q7"] --> KV1["K0..K7, V0..V7 (8 KV Heads)"]
    end
    subgraph "GQA (e.g. Qwen2.5-1.5B: 12Q / 2KV, G = 6)"
        QG1["Q0..Q5"] --> KVG1["KV0"]
        QG2["Q6..Q11"] --> KVG2["KV1"]
    end
    subgraph "MQA (G = H_q)"
        QM["Q0..Q7"] --> KVM["Single Shared KV0"]
    end
```

### 3.3 Mathematical Formulation
For a single layer with $H_q$ query heads, $H_{kv}$ KV heads ($G = H_q / H_{kv} \in \mathbb{Z}^+$), head dimension $d_h$, and context length $T$:
For query head $h \in \{0, \dots, H_q - 1\}$, let its shared KV head index be $g(h) = \lfloor h / G \rfloor \in \{0, \dots, H_{kv} - 1\}$.

$$\text{Attn}_h(Q_h, K_{g(h)}, V_{g(h)}) = \text{softmax}\!\left(\frac{Q_h K_{g(h)}^{\top}}{\sqrt{d_h}} + M_{\text{causal}}\right) V_{g(h)}$$

where:
- $Q_h \in \mathbb{R}^{T_q \times d_h}$ is the query matrix ($T_q = T$ in prefill, $T_q = 1$ in single-token decode).
- $K_{g(h)}, V_{g(h)} \in \mathbb{R}^{T_{kv} \times d_h}$ are the cached Key and Value matrices for KV head $g(h)$.
- $M_{\text{causal}} \in \{0, -\infty\}^{T_q \times T_{kv}}$ masks future positions ($j > t_{\text{past}} + i$).

#### First-Principles Derivation of the $1/\sqrt{d_h}$ Scaling Factor
Why do we divide the dot product $q^{\top} k$ by $\sqrt{d_h}$ instead of $d_h$ or $1$?
Suppose the coordinates of $q, k \in \mathbb{R}^{d_h}$ are independent random variables with mean $0$ and variance $1$: $\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$, $\text{Var}(q_i) = \text{Var}(k_i) = 1$. Then for each term $q_i k_i$:

$$\mathbb{E}[q_i k_i] = 0, \qquad \text{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = 1 \cdot 1 = 1$$

Summing across $d_h$ independent coordinates:

$$\text{Var}(q^{\top} k) = \sum_{i=1}^{d_h} \text{Var}(q_i k_i) = d_h \implies \text{Std}(q^{\top} k) = \sqrt{d_h}$$

For $d_h = 128$, raw dot products have standard deviation $\sqrt{128} \approx 11.31$. Feeding logits of magnitude $\pm 20$ into $\text{softmax}$ drives probabilities to $0$ or $1$ (one-hot saturation), where the softmax Jacobian $\text{diag}(p) - p p^{\top} \to 0$ kills gradients! Dividing by $\sqrt{d_h}$ restores exact unit variance:

$$\text{Var}\!\left(\frac{q^{\top} k}{\sqrt{d_h}}\right) = \frac{1}{d_h} \cdot d_h = 1 \qquad \forall d_h \ge 1$$

**Worked Numerical Example (2-Token Causal Attention, $d_h = 4$):**
Let $q_1 = [1, 0, 1, 0]$ attend to keys $k_0 = [1, 1, 0, 0]$ and $k_1 = [1, 0, 1, 0]$ with values $v_0 = [2, 0]$ and $v_1 = [0, 4]$:
1. Raw dot products: $q_1^\top k_0 = 1$, $q_1^\top k_1 = 2$.
2. Scale by $1/\sqrt{4} = 0.5$: $s = [0.5,\; 1.0]$.
3. Softmax: $p = \frac{[e^{0.5},\; e^{1.0}]}{e^{0.5} + e^{1.0}} = \frac{[1.6487,\; 2.7183]}{4.3670} \approx [0.3775,\; 0.6225]$.
4. Output: $o_1 = 0.3775 \cdot [2, 0] + 0.6225 \cdot [0, 4] = [0.7550,\; 2.4900]$.

#### Exact KV Cache Memory Equation
Across $L$ logical layers, batch size $B$, sequence length $T$, and element width $b_{\text{dtype}}$ bytes (e.g., $b_{\text{dtype}} = 2\text{ B}$ for FP16/BF16):

$$\text{Bytes}_{\text{KV}} = 2 \cdot L \cdot B \cdot H_{kv} \cdot T \cdot d_h \cdot b_{\text{dtype}}$$

where the factor of $2$ accounts for storing both $K$ and $V$.

Let's verify this formula on our exact StoikovKV baseline models (FP16, $B=1, b_{\text{dtype}}=2\text{ B}$):

| Model | $L$ | $H_q$ | $H_{kv}$ | $G = H_q/H_{kv}$ | $d_h$ | Bytes / Token (FP16) | KV @ $T = 2{,}048$ | KV @ $T = 4{,}096$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen2.5-1.5B-Instruct`** | 28 | 12 | 2 | 6 | 128 | `28,672 B` (`28 KiB`) | `56.00 MiB` | `112.00 MiB` |
| **`Qwen/Qwen2.5-7B-Instruct`** | 28 | 28 | 4 | 7 | 128 | `57,344 B` (`56 KiB`) | `112.00 MiB` | `224.00 MiB` |
| **`Inkling-2-Mini` (48L Looped)** | 48 | 24 | 8 | 3 | 128 | `196,608 B` (`192 KiB`) | `384.00 MiB` | `768.00 MiB` |

*(Notice how `Inkling-2-Mini` has only `0.87 GB` of GPU weights yet requires `384 MiB` of FP16 KV cache at just `2K` tokens—`395.81 MB` at `2,048+64` tokens as measured in `docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 9.3—making KV compression existential!)*

### 3.4 Computational Mechanics
- **Native GQA SDPA:** Naively expanding `K` and `V` from `(B, H_kv, T, d_h)` to `(B, H_q, T, d_h)` via `repeat_interleave` allocates $G\times$ redundant HBM traffic. PyTorch `2.12`'s `F.scaled_dot_product_attention(..., enable_gqa=True)` indexes the shared KV heads directly inside FlashAttention/SDPA SRAM tiles without materializing expanded copies.
- **Per-Head Specialization:** Empirical calibration across GQA models reveals strong functional specialization across `(layer, kv_head)` pairs:
  - A small fraction (~5%) act as **needle retrieval heads** requiring lossless FP16 retention.
  - The majority (~84–89%) exhibit **peaked/heavy-hitter** attention distributions amenable to eviction (H2O).
  - The remaining (~5–11%) exhibit **diffuse/uniform** attention across context, where token eviction destroys information but sparse dictionary compression (Lexico) excels.

### 3.5 Minimal Working Code
```python
import torch
import torch.nn.functional as F

def gqa_attention(
    q: torch.Tensor,  # (B, H_q, T_q, d_h)
    k: torch.Tensor,  # (B, H_kv, T_kv, d_h)
    v: torch.Tensor,  # (B, H_kv, T_kv, d_h)
    is_causal: bool = False,
) -> torch.Tensor:
    # Native GQA avoids materializing Gx expanded K/V tensors in HBM
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, enable_gqa=True
    )
```

### 3.6 Performance Consequences
- GQA shrinks both KV VRAM footprint and per-step KV HBM read traffic by $G\times$ (`6×` on `Qwen2.5-1.5B`, `7×` on `Qwen2.5-7B`, `3×` on `Inkling-2-Mini`).
- Even with GQA, long contexts and multi-batch serving quickly exhaust `8,188 MiB` VRAM: on `Qwen2.5-1.5B-Instruct` with a `128 MB` KV pool at $L = 1{,}024$, Full FP16 hits `KV_POOL_OOM` at $B = 8$ (`227.50 MB`), whereas StoikovKV Hybrid fits $B = 12$ in `72.33 MB` (`4.56×` smaller), raising system throughput from `70.8 tok/s` to `149.1 tok/s` (`2.11×`).

### 3.7 Connection to StoikovKV
- `StoikovKVCache` (`src/stoikov_kv/cache.py`) operates natively at the **KV-head granularity** `(layer_idx, kv_head_idx)`, routing each KV head to one of three tiers determined by `calibrate_model` (`src/stoikov_kv/calibration.py`):
  - `ROLE_RETRIEVAL_FP16 (0)` — 100% uncompressed FP16 (e.g., `6/112` heads on `Qwen2.5-7B-Instruct`, `3/56` on `Qwen2.5-1.5B-Instruct`).
  - `ROLE_PEAKED_H2O (1)` — heavy-hitter eviction driven by write-time probe scores and `OnlineRegimeChangeController` (`src/stoikov_kv/controller.py`).
  - `ROLE_DIFFUSE_LEXICO (2)` — sparse dictionary compression via `ElasticLexicoCodec` (`src/stoikov_kv/elastic_lexico.py`).
- `reduce_attention_to_kv_heads` (`src/stoikov_kv/calibration.py`) aggregates query-head attention statistics across each GQA group of size $G$ during calibration.

### 3.8 Concise Revision Summary
- KV cache scales as $2 L B H_{kv} T d_h b_{\text{dtype}}$; GQA reduces it by $G = H_q / H_{kv}$ without sacrificing MHA-level quality.
- Native `enable_gqa=True` SDPA eliminates redundant KV expansion in HBM, and per-KV-head role heterogeneity unlocks hybrid compression.

---

## 4. Positional Encoding: Rotary Position Embeddings (RoPE) & Pre-RoPE Caching

### 4.1 Intuition
Self-attention is permutation-equivariant: without positional encoding, "dog bites man" and "man bites dog" produce identical attention scores. **Rotary Position Embeddings (RoPE)** encode absolute position $m$ by rotating each 2D pair of coordinates in $Q$ and $K$ by an angle $m \theta_j$. Because the dot product of two rotated vectors depends only on the *difference* of their angles $(m - n)\theta_j$, RoPE injects **exact relative positional information** directly into the attention dot product without adding any learnable parameters.

### 4.2 Mental Model
Imagine splitting each $d_h$-dimensional Query or Key vector into $d_h / 2$ 2D planes (or equivalently, half-split pairs $(x_j, x_{j + d_h/2})$ as used in HuggingFace `Qwen2` and `Llama`). Each plane rotates at a different angular frequency $\theta_j$—like the hands of a multi-dial clock, where fast dials distinguish adjacent tokens and slow dials track long-range document structure.

### 4.3 Mathematical Formulation
For head dimension $d_h$ (even) and base frequency $\Theta$ (`rope_theta`, e.g., $\Theta = 10^6$ in `Qwen2.5` and `Inkling-2-Mini`), define the inverse frequencies for $j \in \{0, 1, \dots, d_h/2 - 1\}$:

$$\theta_j = \Theta^{-2j / d_h} \quad [\text{rad/token}]$$

For a vector $x \in \mathbb{R}^{d_h}$ at integer token position $m \in \mathbb{Z}_{\ge 0}$, the half-split RoPE operator $R_m \in \mathbb{R}^{d_h \times d_h}$ applies a 2D rotation to each pair $(x_j, x_{j + d_h/2})$:

$$\begin{bmatrix} (R_m x)_j \\ (R_m x)_{j + d_h/2} \end{bmatrix} = \begin{bmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{bmatrix} \begin{bmatrix} x_j \\ x_{j + d_h/2} \end{bmatrix}$$

In vectorized half-split form, defining $\text{rotate\_half}(x) = [-x_{d_h/2 : d_h},\; x_{0 : d_h/2}]$:

$$R_m x = x \odot \cos(m\theta) + \text{rotate\_half}(x) \odot \sin(m\theta)$$

#### Explicit 2D Rotation Matrix Proof of Relative Position
For a single 2D frequency plane with angle $\theta$, define the $2 \times 2$ rotation matrix at position $m$:

$$R(m\theta) = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}$$

Now multiply $R(m\theta)^{\top} R(n\theta)$ explicitly entry-by-entry:

$$
\begin{aligned}
R(m\theta)^{\top} R(n\theta)
&= \begin{bmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{bmatrix}
   \begin{bmatrix} \cos(n\theta) & -\sin(n\theta) \\ \sin(n\theta) & \cos(n\theta) \end{bmatrix} \\
&= \begin{bmatrix}
   \cos(m\theta)\cos(n\theta) + \sin(m\theta)\sin(n\theta) & -\cos(m\theta)\sin(n\theta) + \sin(m\theta)\cos(n\theta) \\
   -\sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) & \sin(m\theta)\sin(n\theta) + \cos(m\theta)\cos(n\theta)
   \end{bmatrix} \\
&= \begin{bmatrix} \cos((n-m)\theta) & -\sin((n-m)\theta) \\ \sin((n-m)\theta) & \cos((n-m)\theta) \end{bmatrix} = R((n-m)\theta) \qquad \blacksquare
\end{aligned}
$$

Summing across all $d_h / 2$ planes yields the exact relative-position inner product:

$$\langle R_m q,\; R_n k \rangle = q^{\top} R_m^{\top} R_n k = q^{\top} R_{n-m} k$$

**Worked Numerical Example (Shift Invariance):**
Take a 2D plane with $\theta = \pi / 6$ ($30^\circ$), $q = [1, 0]^{\top}$, $k = [1, 0]^{\top}$:
- At $(m=1, n=4)$ (distance $n - m = 3$): $R_1 q = [\cos 30^\circ, \sin 30^\circ]^{\top} = [0.866, 0.5]^{\top}$, $R_4 k = [\cos 120^\circ, \sin 120^\circ]^{\top} = [-0.5, 0.866]^{\top}$. Dot product: $0.866(-0.5) + 0.5(0.866) = \mathbf{0.000} = \cos(90^\circ)$.
- Shift both tokens by $+10$ to $(m=11, n=14)$ (same distance $n - m = 3$): $R_{11} q = [\cos 330^\circ, \sin 330^\circ]^{\top} = [0.866, -0.5]^{\top}$, $R_{14} k = [\cos 420^\circ, \sin 420^\circ]^{\top} = [0.5, 0.866]^{\top}$. Dot product: $0.866(0.5) + (-0.5)(0.866) = \mathbf{0.000}$ — **identically invariant!**

#### Why Pre-RoPE Caching Is Mandatory for Dictionary Compression & KG2KV
1. **Dictionary Compression (`ElasticLexicoCodec`):** Post-RoPE keys $K_n^{\text{rope}} = R_n K_n^{\text{pre}}$ smear a stationary semantic key distribution across rapidly rotating high-frequency circles $n\theta_j$. Two identical tokens at $n=5$ and $n=500$ point in completely different directions, destroying low-rank / sparse dictionary structure! Storing **pre-RoPE keys** $K_n^{\text{pre}} = R_{-n} K_n^{\text{rope}}$ keeps the key manifold **position-invariant**, allowing a single compact dictionary $D \in \mathbb{R}^{d_h \times M}$ to compress keys at *any* position $n$ and re-apply $R_n$ on the fly inside GPU registers.
2. **External Knowledge-Graph / Document KV Injection (`AtlasMemoryBank` `KG2KV` / `Doc2KV`):** Knowledge triples encoded offline at dummy positions $0 \dots L_{\text{triple}}-1$ must be injected into arbitrary runtime prompts at *different* virtual prefix offsets $p'$. If stored post-RoPE, their angles would be permanently frozen to the offline encoding positions. Storing them **pre-RoPE** lets `apply_rope_to_atlas_keys` rotate any retrieved chunk cleanly to its exact runtime offset $R_{p'} K^{\text{pre}}$ with zero re-prefill!

### 4.4 Computational Mechanics
- **Half-Split vs. Interleaved Layout:** HuggingFace `Qwen2` and `Inkling-2-Mini` use **half-split** pairing `(j, j + d_h/2)` rather than interleaved `(2j, 2j+1)`. Mixing the two silently corrupts attention scores.
- **Fused Decompression + RoPE:** If you decompress pre-RoPE keys to HBM and then launch a second PyTorch kernel to apply `cos`/`sin` rotation, you pay an extra full HBM read+write of `(N, d_h)`. Fusing half-split RoPE directly into the register-level sparse dictionary decode kernel (`triton_lexico_reconstruct` / `triton_fused_kv_lexico_materialize`) makes RoPE effectively **free** (zero extra HBM traffic).
- **Inverse RoPE on Cache Ingress:** Because HuggingFace's `Qwen2Attention` passes *already-rotated* `k_rope` into `past_key_value.update(k_rope, v, layer_idx)`, a pre-RoPE cache must apply the exact inverse rotation $R_{-n}$ (`cos(nθ), -sin(nθ)`) on write, and re-apply $R_{+n}$ on read.

### 4.5 Minimal Working Code
```python
import torch

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rope(
    x: torch.Tensor,   # (B, H, T, d_h)
    cos: torch.Tensor, # (1, 1, T, d_h)
    sin: torch.Tensor, # (1, 1, T, d_h)
    inverse: bool = False,
) -> torch.Tensor:
    s = -sin if inverse else sin
    return (x * cos) + (rotate_half(x) * s)
```

### 4.6 Performance Consequences
- **Compression Fidelity:** Compressing pre-RoPE keys instead of post-RoPE keys dramatically lowers dictionary reconstruction MSE (`0.001545` on real `Qwen2.5-1.5B`, `0.001797` on `Qwen2.5-7B`) and preserves write-time subspace probe correlation (`Spearman ρ = 0.5733` on `1.5B`, `0.5655` on `3B`, `0.4838` on `7B`).
- **Position Re-indexing:** Pre-RoPE storage also allows **Atlas Memory** (`src/stoikov_kv/atlas_memory.py`) to retrieve pre-encoded knowledge-graph KV chunks and dynamically rotate them to match any runtime context offset via `apply_rope_to_atlas_keys`.

### 4.7 Connection to StoikovKV
- `_rotate_half` and `_apply_rotary_pos_emb` in `src/stoikov_kv/calibration.py` and `StoikovKVCache._rope_rotate` in `src/stoikov_kv/cache.py` handle forward and inverse half-split RoPE.
- `triton_lexico_reconstruct` and `triton_fused_kv_lexico_materialize` (`src/stoikov_kv/triton_kernels.py`) fuse sparse dictionary decoding with half-split RoPE rotation inside GPU registers, achieving `1.0000000` cosine parity (within 1 ULP FP16) against eager PyTorch while eliminating `33.5×` temporary VRAM allocations.

### 4.8 Concise Revision Summary
- RoPE encodes relative distance $(n - m)$ via orthogonal 2D rotations $R_m^{\top} R_n = R_{n-m}$.
- Storing keys **pre-RoPE** preserves manifold stationarity for sparse dictionary coding and write-time probing, while fusing $R_n$ into the Triton decode kernel eliminates extra HBM passes.

---

## 5. Sparse & Depth-Recurrent Scaling: Mixture of Experts (MoE) & Looped Transformers

### 5.1 Intuition
Scaling a dense Transformer increases both **parameter count** (knowledge capacity) and **FLOPs per token** (inference cost) in lockstep. Two modern architectural paradigms decouple these axes:
1. **Mixture of Experts (MoE):** Increases *total parameters* while keeping *active FLOPs/token* small by routing each token to only $k \ll E$ expert FFNs.
2. **Looped (Depth-Recurrent) Transformers:** Increases *effective depth and reasoning FLOPs* while keeping *physical weights* small by iterating a shared core of Transformer layers multiple times (e.g., `Inkling-2-Mini`: `24` physical layers unrolled into `48` logical passes).

### 5.2 Mental Model
- **MoE** is a *wide, sparsely activated* library: huge total shelf space (VRAM), small per-token read if batch size is 1 (though at large batch sizes all experts activate).
- **Looped Transformers** are *deep, weight-tied* iterative refiners: tiny physical weight footprint (`0.87 GB` VRAM for `Inkling-2-Mini`), but every loop pass generates its *own* distinct KV cache state—multiplying the KV cache footprint relative to model weights!

```mermaid
flowchart LR
    subgraph "Inkling-2-Mini 24 -> 48L Looped Schedule"
        E["Embed + RMSNorm"] --> P["Prelude: Phys Layers 0..5 (6 passes)"]
        P -->|"Pass 1 (Logical 6..17)"| C1["Core: Phys 6..17"]
        C1 -->|"Pass 2 (Logical 18..29)"| C2["Core: Phys 6..17 (Shared Weights)"]
        C2 -->|"Pass 3 (Logical 30..41)"| C3["Core: Phys 6..17 (Shared Weights)"]
        C3 --> D["Coda: Phys Layers 18..23 (6 passes)"]
        D --> Head["Final RMSNorm + Readout"]
        P -.->|"Pre-Loop Draft Shortcut (6L, 8x Lighter)"| DraftHead["Draft Readout"]
    end
```

### 5.3 Mathematical Formulation

#### Sparse Mixture of Experts (Top-$k$ Gated MoE)
For token representation $u \in \mathbb{R}^{d_{\text{model}}}$, router matrix $W_r \in \mathbb{R}^{E \times d_{\text{model}}}$, and $E$ SwiGLU experts $\{F_1, \dots, F_E\}$:

$$p(u) = \text{softmax}(W_r u) \in \Delta^{E-1}, \qquad \mathcal{T}_k(u) = \text{TopK}(p(u), k)$$

$$\text{MoE}(u) = \sum_{e \in \mathcal{T}_k(u)} \frac{p_e(u)}{\sum_{j \in \mathcal{T}_k(u)} p_j(u)} F_e(u)$$

where $k$ is the active expert count (e.g., $k = 2$ or $k = 8$ out of $E = 64$ or $128$).

#### Looped Transformer Recurrence (`Inkling-2-Mini` `24 -> 48L`)
Let $\{\mathcal{B}_0, \dots, \mathcal{B}_{23}\}$ be $P = 24$ physical decoder blocks. Define the unrolled loop schedule $\pi: \{0, \dots, 47\} \to \{0, \dots, 23\}$:

$$\pi = \underbrace{(0, \dots, 5)}_{\text{Prelude (6)}} \;\|\; \underbrace{(6, \dots, 17) \times 3}_{\text{3-Iteration Core (36)}} \;\|\; \underbrace{(18, \dots, 23)}_{\text{Coda (6)}}$$

For logical pass $\ell \in \{0, \dots, 47\}$:

$$x_{\ell+1} = \mathcal{B}_{\pi(\ell)}\!\big(x_\ell,\; \text{KV}_{\ell}\big)$$

Crucially, while weights are shared across $\pi(\ell_1) = \pi(\ell_2)$, **each logical pass $\ell$ maintains an independent KV cache slot $\text{KV}_\ell$** because the hidden state $x_\ell$ evolves across iterations.

### 5.4 Computational Mechanics
- **MoE Memory vs. Compute:** At $B = 1$, MoE reads only $k/E$ of FFN weights, improving decode speed—provided all $E$ experts fit in GPU VRAM. If experts spill to CPU/NVMe, PCIe latency dominates.
- **Looped Transformer KV Amplification:** On `Inkling-2-Mini` (`24` physical layers $\to$ `48` logical passes, `24 Q / 8 KV` heads, `head_dim = 128`, `hidden_size = 2304`), there are $48 \times 8 = 384$ logical KV heads per token (`192 KiB/token` in FP16). While the physical weights occupy only `0.87 GB` VRAM, the KV cache balloons to `395.81 MB` at just $T = 2{,}048$ tokens—nearly half the size of the entire model!
- **Pre-Loop Draft Shortcut:** Because the first 6 prelude layers (`DRAFT_LAYER_INDICES = (0, 1, 2, 3, 4, 5)`) share the exact same KV prefix as the full 48-pass model, a draft model using only those 6 layers runs **`8×` lighter per draft step** with zero hidden-space mismatch on the prelude KV cache, and is verified losslessly in a single parallel 48-pass forward evaluation.

### 5.5 Minimal Working Code
```python
# Unrolling 24 physical blocks into 48 logical passes with shared parameter storage
schedule = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
assert len(schedule) == 48

def forward_looped(x, phys_blocks, kv_cache, draft_only=False):
    passes = range(6) if draft_only else range(len(schedule))
    for logical_idx in passes:
        phys_idx = schedule[logical_idx]
        # Same physical weights, distinct logical KV cache slot `logical_idx`
        x = phys_blocks[phys_idx](x, past_key_value=kv_cache, layer_idx=logical_idx)
    return x
```

### 5.6 Performance Consequences
- **MoE:** Excels on high-VRAM datacenter GPUs (e.g., H100/B200), but on an 8 GB consumer GPU, full MoE expert weights cannot reside in VRAM simultaneously (which is why `Inkling-2-Mini`'s `8 GB` ridge-bridge readout hits `10.99%` acceptance on OOD unseen filler vs. `100.0%` on in-domain code generation, as documented in `docs/benchmarks/01_BENCHMARK_NUMBERS.md` Section 10.2B).
- **Looped Transformers + StoikovKV:**
  - *Worked Numerical KV-vs-Weights Ratio:* `Inkling-2-Mini`'s 24 physical layers occupy only **`0.87 GB`** VRAM, yet its 48 logical passes store $2 \times 48 \times 8 \times 128 \times 2 = \mathbf{196{,}608\text{ B/token}}$ (`192 KiB/token`). At $T = 2{,}048$ tokens, the FP16 KV cache reaches `384 MiB` (`395.81 MB` measured with framing) — **45% of the entire model weight size** — and surpasses the model weights at just $T^* \approx 4{,}420$ tokens!
  - Compressing the `384` KV heads/token on `Inkling-2-Mini` reduces 2K KV cache from `395.81 MB` to **`88.82 MB`** (`77.6%` savings, `4.46×` smaller) at `0.9837` next-token logit cosine.
  - Pre-Loop Matryoshka self-speculative decoding ($\gamma = 6$, 6L draft = `8×` lighter) boosts code generation from `38.53 -> 92.41 tok/s` (`2.40×`) on `13.9 W` battery and `71.68 -> 180.99 tok/s` (`2.53×` CLI) / `72.89 -> 240.36 tok/s` (`3.30×` Next.js UI) on AC TDP.
  - Adding `2026-12-02` decode-loop kernel fusion (`48× F.rms_norm`: `6.86×` faster, `−1.73 ms/tok`; `48× W_QKVG`: `1.21×` faster, `−1.36 ms/tok`) removes `3.09 ms/token` of pure host-launch and memory overhead with zero extra VRAM.

### 5.7 Connection to StoikovKV
- `Inkling2LoopForCausalLM` (`src/stoikov_kv/inkling_engine.py`) loads `24` physical GQA weight sets once onto GPU, unrolls `schedule = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))` sharing the underlying `nn.Parameter` storage, and exposes `DRAFT_LAYER_INDICES = (0, 1, 2, 3, 4, 5)` for the 6-layer pre-loop draft shortcut.
- `build_or_load_inkling_artifacts` (`src/stoikov_kv/inkling_engine.py`) calibrates per-pass role assignments and dictionaries across all `48` logical passes (`384` KV heads).

### 5.8 Concise Revision Summary
- **MoE** decouples parameter capacity from per-token FLOPs via top-$k$ expert routing, trading higher VRAM footprint for faster compute.
- **Looped Transformers** decouple effective depth from physical weight footprint via weight tying (`24 -> 48L`), amplifying KV-cache pressure (`384` KV heads/token) and creating a natural early-exit draft prefix (`6L`) for self-speculative decoding.
