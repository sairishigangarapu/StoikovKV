# Chapter 2: Kernel Design, Tensor Cores, Online Softmax, Split-K FlashDecoding, and StoikovKV's Four Production Kernels

> **`tl.dot` Tensor Core Constraints, Software Pipelining (`num_stages`), Warp Allocation (`num_warps`), Register Pressure, 13-Preset Hardware-Adaptive Tuning, Milakov–Gimelshein Online Softmax Proof, Split-K Partition Associativity Proof, GQA-Group Query Tiling, and Line-by-Line Walkthroughs of All 4 Production StoikovKV Kernels**

---

## 1. Intuition

Writing a *correct* Triton kernel takes 20 lines of Python; writing a *fast* Triton kernel that runs near hardware roofline across both an 8 GB RTX 4060 Laptop GPU (`sm_89`, 24 SMs, 101,376 B SMEM) and a 192 GB B200 (`sm_100`, 148 SMs, 232,448 B SMEM + TMEM) requires balancing four coupled physical mechanisms:

1. **Tensor Core Matrix Multiplication (`tl.dot`):** Scalar FMA units on Ada Lovelace (`sm_89`) deliver `~15 TFLOPS` FP32, whereas FP16 Tensor Cores with FP32 accumulation deliver `~120+ TFLOPS`—nearly an order of magnitude higher. Unlocking `tl.dot` requires every matrix dimension $(M, N, K)$ to be a power of two $\ge 16$, which directly shapes how we tile GQA query groups (`GQA_PAD = max(16, _next_pow2(gqa_group))`) and decode write-probes (`DECODE_PATH` when `t_len < 16`).
2. **Register File Pressure vs. Tile Size:** Keeping FP32 accumulators (`[BLOCK_N, BLOCK_HALF]`) in registers eliminates HBM round-trips, but exceeding the `255` registers/thread hardware ceiling causes **register spilling** into slow local memory, collapsing throughput.
3. **Software Pipelining (`num_stages`) & Warp Allocation (`num_warps`):** Overlapping `400`-cycle HBM loads with Tensor Core / ALU compute via `cp.async` ring buffers hides memory latency—but each extra pipeline stage multiplies shared memory usage, which can cap active CTAs per SM (**occupancy**).
4. **Parallelism-Preserving Fusion (GQA Tiling + Split-K):** Fusing multiple PyTorch ops into one CTA eliminates transient HBM allocations and `15–30 µs` host dispatch overhead (`16×` to `254×` speedups). However, naive single-CTA fusion over a 16K KV cache under 7:1 GQA suffers `7×` redundant atom reconstruction and SM wave-quantization tails (`4.616 ms`). Upgrading to **GQA-group-shared + Split-K + Tensor Core `tl.dot`** flips that from `1.8×` slower than `mat+SDPA` to **`7.58×` faster (`4.616 → 0.609 ms`)** and **`4.20×` faster than `mat+SDPA` (`2.555 ms`)** while using **`94×` less temporary VRAM**!

---

## 2. Mental Model

### 2.1 The Three-Way SM Resource Balance

Every CTA launched by Triton claims a slice of three finite SM resources: **Registers**, **Shared Memory (SRAM)**, and **Warp Slots**. The tightest resource caps concurrent CTAs per SM:

```mermaid
flowchart LR
    Cfg["Launch Config\n(BLOCK_N, num_warps, num_stages)"] --> Reg["Register Pressure\n(FP32 acc tiles + ptrs)"]
    Cfg --> Smem["Shared Memory Footprint\n(fixed_sram + num_stages * tile_bytes)"]
    Cfg --> Warps["Warp Slots\n(num_warps * warp_size)"]
    Reg --> Occ["Active CTAs / SM\n(Occupancy)"]
    Smem --> Occ
    Warps --> Occ
    Occ --> Perf["Achieved Memory BW\n& Latency Hiding"]
```

### 2.2 `tl.dot` Tensor Core Constraints

When you call `tl.dot(a, b, out_dtype=tl.float32)` in Triton 3.7.0, the compiler lowers the operation to hardware matrix-multiply-accumulate instructions (`mma.sync.aligned.m16n8k16` on `sm_80`/`sm_89`, `wgmma` on `sm_90`, `tcgen05` on `sm_100`). Three strict rules govern `tl.dot`:

1. **Minimum Tile Dimensions (`M, N, K >= 16`):** For `a: [M, K]` and `b: [K, N]`, all three dimensions must be compile-time powers of two and at least `16`. If a logical dimension is smaller (e.g., Qwen2.5-7B has `gqa_group = 7` query heads per KV head), you **pad the tile to `16`** (`GQA_PAD = max(16, _next_pow2(gqa_group))`) and mask unused rows with `mask_g = offs_g < gqa_group` and `other=0.0`. When padding would waste too much work on single-token decode (e.g., `t_len = 1` in `_fused_write_probe_kernel`), branch at compile time (`if DECODE_PATH:`) to a scalar/vector reduction (`tl.sum(k_vec[:, None] * u_mat, axis=0)`).
2. **Mixed-Precision Inputs + FP32 Accumulator (`out_dtype=tl.float32`):** Passing `tl.float16` (or `tl.bfloat16`) inputs with `out_dtype=tl.float32` dispatches directly to FP16 Tensor Cores while accumulating inner products in full IEEE FP32—preventing FP16 overflow/underflow in long-context dot products (`max_err = 0.000061`).
3. **Strict FP32 Precision (`input_precision="ieee"`):** When both inputs are `tl.float32`, Triton defaults to `tf32` Tensor Cores on `sm_80+` (10-bit mantissa, `~1e-3` rounding error). Passing `input_precision="ieee"` (as in `_fused_write_probe_kernel`, line [456](../../../src/stoikov_kv/triton_kernels.py#L456)) forces exact 23-bit IEEE FP32 FMA accumulation for bit-tight parity with PyTorch FP32 `einsum`.

### 2.3 Deterministic Hardware-Adaptive Config Selection vs. `@triton.autotune`

`@triton.autotune` benchmarks dozens of `(BLOCK_N, num_warps, num_stages)` candidates on the *first* call for every new shape—causing multi-second cold-start stalls during variable-length LLM serving (`T = 512, 1024, 4096, 16384`). StoikovKV instead uses a deterministic two-layer engine in [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py):
1. **[`detect_gpu_profile`](../../../src/stoikov_kv/triton_kernels.py#L124-L191) → [`GPUHardwareProfile`](../../../src/stoikov_kv/triton_kernels.py#L60-L76):** Introspects the live GPU once (SM count, `warp_size`, `max_shared_mem`, `l2_cache_bytes`, `has_tma`, `has_tmem_tcgen05`, `supports_eviction_hints`) and caches the frozen dataclass in `_PROFILE_CACHE`.
2. **[`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284) + [`_cached_live_config`](../../../src/stoikov_kv/triton_kernels.py#L287-L294):** Analytically computes `(BLOCK_N, num_warps, num_stages, evict_shared, evict_stream)` subject to an `80%` SMEM safety cap, bucketing `n_vecs` to the next power of two (capped at `16384`) so each `(device, op, n_bucket, head_dim, aligned)` compiles **at most once**.

---

## 3. Mathematical Formulation

### 3.1 Register Footprint Per Thread & Shared Memory Budget

For a CTA holding $K_{\text{acc}}$ FP32 accumulator tiles of shape $[B_N, B_H]$ across $W_{\text{cta}} = \text{num\_warps} \times W_{\text{hw}}$ threads ($W_{\text{hw}} = 32$ on NVIDIA, $64$ on AMD):

$$
R_{\text{acc}} = \frac{K_{\text{acc}} \cdot B_N \cdot B_H}{\text{num\_warps} \cdot W_{\text{hw}}}
$$

For `_lexico_reconstruct_kernel` (`K_acc = 2` for `acc_lo`/`acc_hi`, `BLOCK_N = 64`, `BLOCK_HALF = 64`, `num_warps = 4`):

$$
R_{\text{acc}} = \frac{2 \times 64 \times 64}{4 \times 32} = 64 \text{ registers/thread}
$$

Including pointers and temporaries, total usage is `~96–112` registers/thread—safely below the `255` registers/thread spill cliff.

For software pipelining with `num_stages` ($N_{\text{stages}}$), StoikovKV enforces an `80%` SMEM occupancy budget:

$$
S_{\text{budget}} = \lfloor 0.80 \cdot S_{\max} \rfloor, \qquad
S_{\text{est}}(B_N, N_{\text{stages}}) = S_{\text{fixed}} + N_{\text{stages}} \cdot B_N \cdot D_{\text{eff}} \cdot 2 \le S_{\text{budget}}
$$

where $S_{\text{fixed}}$ is `d_eff * 16 * 4` bytes for `fused_write_probe` and `4096` bytes otherwise. `select_kernel_config` first halves $B_N$ (down to `16`) if 1 stage exceeds $S_{\text{budget}}$, then decrements $N_{\text{stages}}$ (down to `1`) until $S_{\text{est}} \le S_{\text{budget}}$.

### 3.2 Proof 1: Milakov–Gimelshein Online Softmax (Single-Pass Attention)

Standard numerically stable attention over keys $K \in \mathbb{R}^{T \times D}$ and values $V \in \mathbb{R}^{T \times D}$ for query $q \in \mathbb{R}^D$ with logits $s_j = \frac{q^\top k_j}{\sqrt{D}}$ requires **two passes** over $T$: first to find $m = \max_{1 \le j \le T} s_j$, then to compute $l = \sum_j e^{s_j - m}$ and $O = \frac{1}{l} \sum_j e^{s_j - m} v_j$. Storing all $T$ logits in HBM costs $O(T)$ memory traffic.

**Theorem (Milakov & Gimelshein, 2018; FlashAttention):** Partition $\{1, \dots, T\}$ into sequential blocks $\mathcal{B}_1, \mathcal{B}_2, \dots, \mathcal{B}_B$ of size `BLOCK_N`. Initialize $m^{(0)} = -\infty$, $l^{(0)} = 0$, $\tilde{O}^{(0)} = \mathbf{0} \in \mathbb{R}^D$. For each block $b = 1, \dots, B$ with local logits $\{s_j\}_{j \in \mathcal{B}_b}$:

$$
m_{\text{blk}} = \max_{j \in \mathcal{B}_b} s_j, \qquad
m^{(b)} = \max\!\left(m^{(b-1)},\; m_{\text{blk}}\right), \qquad
\alpha^{(b)} = \exp\!\left(m^{(b-1)} - m^{(b)}\right)
$$

$$
p_j^{(b)} = \exp\!\left(s_j - m^{(b)}\right), \qquad
l^{(b)} = l^{(b-1)} \cdot \alpha^{(b)} + \sum_{j \in \mathcal{B}_b} p_j^{(b)}, \qquad
\tilde{O}^{(b)} = \tilde{O}^{(b-1)} \cdot \alpha^{(b)} + \sum_{j \in \mathcal{B}_b} p_j^{(b)} v_j
$$

Then at $b = B$, $\frac{\tilde{O}^{(B)}}{l^{(B)}} = \text{Attention}(q, K, V)$ **identically**.

**Proof by Induction:** Assume after block $b - 1$ that $m^{(b-1)} = \max_{j \in \mathcal{U}_{b-1}} s_j$, $l^{(b-1)} = \sum_{j \in \mathcal{U}_{b-1}} e^{s_j - m^{(b-1)}}$, and $\tilde{O}^{(b-1)} = \sum_{j \in \mathcal{U}_{b-1}} e^{s_j - m^{(b-1)}} v_j$, where $\mathcal{U}_{b-1} = \bigcup_{r=1}^{b-1} \mathcal{B}_r$. Multiplying $l^{(b-1)}$ by $\alpha^{(b)} = e^{m^{(b-1)} - m^{(b)}}$ re-centers every prior exponential from $m^{(b-1)}$ to $m^{(b)}$:

$$
l^{(b-1)} \cdot \alpha^{(b)} = \sum_{j \in \mathcal{U}_{b-1}} e^{s_j - m^{(b-1)}} \cdot e^{m^{(b-1)} - m^{(b)}} = \sum_{j \in \mathcal{U}_{b-1}} e^{s_j - m^{(b)}}
$$

Adding $\sum_{j \in \mathcal{B}_b} e^{s_j - m^{(b)}}$ gives $l^{(b)} = \sum_{j \in \mathcal{U}_b} e^{s_j - m^{(b)}}$. By identical algebra on $\tilde{O}^{(b-1)} \cdot \alpha^{(b)}$, $\tilde{O}^{(b)} = \sum_{j \in \mathcal{U}_b} e^{s_j - m^{(b)}} v_j$. Because $m^{(b)} \ge m^{(b-1)}$ and $m^{(b)} \ge s_j$, every exponent is $\le 0$, guaranteeing **zero overflow**. Dividing $\tilde{O}^{(B)} / l^{(B)}$ at the end yields exact attention in **one streaming pass** using $O(D)$ SRAM. $\blacksquare$

### 3.3 Proof 2: Split-K FlashDecoding Log-Sum-Exp Partition Associativity

In single-token decode ($B = 1$), a single CTA looping serially over $T = 16{,}384$ tokens leaves most SMs idle. **Split-K FlashDecoding** partitions $\{1, \dots, T\}$ into $S$ disjoint intervals $\mathcal{P}_1, \dots, \mathcal{P}_S$ executed in **parallel** across $S$ CTAs.

**Theorem (Log-Sum-Exp Partition Associativity):** Let each split $s \in \{1, \dots, S\}$ run online softmax independently over $\mathcal{P}_s$ to emit its unnormalized triplet $(m_s, l_s, \tilde{O}_s)$ where:

$$
m_s = \max_{j \in \mathcal{P}_s} s_j, \qquad
l_s = \sum_{j \in \mathcal{P}_s} e^{s_j - m_s}, \qquad
\tilde{O}_s = \sum_{j \in \mathcal{P}_s} e^{s_j - m_s} v_j
$$

In Stage 2 (`_fused_lexico_sdpa_reduce_kernel`), compute the global maximum and per-split rescale factors:

$$
m_{\text{global}} = \max_{1 \le s \le S} m_s, \qquad
\gamma_s = \mathbb{I}(l_s > 0) \cdot \exp(m_s - m_{\text{global}})
$$

$$
l_{\text{global}} = \sum_{s=1}^{S} l_s \cdot \gamma_s, \qquad
O_{\text{global}} = \frac{1}{l_{\text{global}}} \sum_{s=1}^{S} \tilde{O}_s \cdot \gamma_s
$$

**Proof:** Substituting the definitions of $l_s$ and $\tilde{O}_s$:

$$
\sum_{s=1}^{S} \tilde{O}_s \cdot \gamma_s
= \sum_{s=1}^{S} \left(\sum_{j \in \mathcal{P}_s} e^{s_j - m_s} v_j\right) e^{m_s - m_{\text{global}}}
= \sum_{s=1}^{S} \sum_{j \in \mathcal{P}_s} e^{s_j - m_{\text{global}}} v_j
= \sum_{j=1}^{T} e^{s_j - m_{\text{global}}} v_j
$$

Similarly $l_{\text{global}} = \sum_{j=1}^{T} e^{s_j - m_{\text{global}}}$. Therefore $O_{\text{global}} = \text{Attention}(q, K, V)$ identically (up to FP32 associativity rounding, measured `max_err = 0.000061`), while scaling grid parallelism by **$S\times$** and writing only $S \cdot B \cdot H_q \cdot (D + 2) \cdot 4\text{ B}$ of temporary partial buffers! $\blacksquare$

### 3.4 GQA-Group Query Tiling

In Grouped-Query Attention with ratio $G = H_q / H_{kv}$ (e.g., Qwen2.5-7B: $H_q = 28, H_{kv} = 4 \implies G = 7$):
- Launching 1 CTA per **query head** (`grid = (B * H_q,)`) reconstructs every KV head's Lexico atoms **$G = 7\times$ redundantly** and computes `q @ K.T` as a memory-bound vector-matrix product (no Tensor Cores).
- Launching 1 CTA per **(KV head, Split-K partition)** (`grid = (B * H_kv, num_splits)`) loads all $G$ queries sharing that KV head into a single `[GQA_PAD, BLOCK_HALF]` register tile (`GQA_PAD = max(16, _next_pow2(G)) = 16`). Each CTA reconstructs `K_tile` and `V_tile` **once**, cutting dictionary gather traffic by **$7\times$**, and executes both `QK^T` (`[16, 64] @ [64, 32]`) and `PV` (`[16, 32] @ [32, 64]`) directly on **FP16 Tensor Cores** with FP32 accumulation!

---

## 4. Computational Mechanics

### 4.1 Dynamic Hardware-Adaptive Config Selection Across 13 Presets

[`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208) defines 13 canonical hardware targets mirroring `detect_gpu_profile` on live silicon:

| Preset Key | Backend / Arch | Tier | SMs / Cores | Warp | Max SMEM | L2 Cache | TMA | TMEM | Evict Hints | Triton? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `turing_rtx2060` | `cuda` / `sm_75` | commercial | 30 | 32 | 64 KiB | 3 MiB | No | No | No | Yes |
| `rtx4060_ada` | `cuda` / `sm_89` | commercial | 24 | 32 | 99 KiB (101,376 B) | 32 MiB | No | No | Yes | Yes |
| `a100_ampere` | `cuda` / `sm_80` | datacenter | 108 | 32 | 164 KiB (167,936 B) | 40 MiB | No | No | Yes | Yes |
| `h100_hopper` | `cuda` / `sm_90` | datacenter | 132 | 32 | 227 KiB (232,448 B) | 50 MiB | **Yes** | No | Yes | Yes |
| `b200_blackwell` | `cuda` / `sm_100` | datacenter | 148 | 32 | 227 KiB (232,448 B) | 128 MiB | **Yes** | **Yes** | Yes | Yes |
| `rtx5090_blackwell` | `cuda` / `sm_120` | commercial | 170 | 32 | 128 KiB (131,072 B) | 96 MiB | **Yes** | No | Yes | Yes |
| `mi300x_rocm` | `hip` / `gfx942` | datacenter | 304 | **64** | 64 KiB (65,536 B) | 256 MiB | No | No | Yes | Yes |
| `intel_xpu` | `xpu` / `xpu_xe` | datacenter | 128 | 32 | 128 KiB (131,072 B) | 64 MiB | No | No | No | Yes |
| `apple_m3_mps` | `mps` / `apple_metal` | commercial | 16 | 32 | 32 KiB | 16 MiB | No | No | No | No (PyTorch) |
| `laptop_x86_avx2` | `cpu` / `x86_avx2` | fallback | 8 | 8 | 32 KiB | 8 MiB | No | No | No | No (PyTorch) |
| `server_x86_avx512` | `cpu` / `x86_avx512` | datacenter | 64 | 16 | 32 KiB | 128 MiB | No | No | No | No (PyTorch) |
| `arm64_neon` | `cpu` / `arm64_neon` | fallback | 12 | 4 | 32 KiB | 12 MiB | No | No | No | No (PyTorch) |
| `cpu_fallback` | `cpu` / `x86_avx2` | fallback | 1 | 8 | 0 B | 0 B | No | No | No | No (PyTorch) |

How [`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284) adapts launch parameters per target:
- **Pipeline Depth (`max_stages`, line [241](../../../src/stoikov_kv/triton_kernels.py#L241)):** `2` when `smem <= 110_000` (Turing, Ada RTX 4060, MI300X), `3` when `smem <= 190_000` (A100, RTX 5090, Intel XPU), and `4` on `228 KiB` flagships (H100, B200).
- **Target Tile Size (`target_bn`, lines [246–255](../../../src/stoikov_kv/triton_kernels.py#L246-L255)):** `128` on B200 (`n_eff >= 256`); `32` on MI300X (`waves_per_eu = 4 if block_n <= 16 else 2`); `128` on H100 for large write-probes (`n_eff >= 4096`); `16` on Ada/Turing for `fused_kv_materialize` (`n_eff <= 8192`) to maximize CTA count across 24 SMs.
- **Warp Allocation (`num_warps`, line [265](../../../src/stoikov_kv/triton_kernels.py#L265)):** `4` on AMD `warp_size == 64` (256 threads/CTA); `8` on NVIDIA when `block_n >= 128` or `fused_kv_materialize` with `n_eff >= 512`; `4` otherwise. Tiny decode write-probes (`n_eff < 16`) use `BLOCK_N=1, num_warps=2, num_stages=1`.

---

## 5. Line-by-Line Annotated Walkthroughs of All 4 Production StoikovKV Kernels

### 5.1 Kernel 1: [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337)

**Measured Performance (RTX 4060 `sm_89`):** **`26.20×` speedup** at 16K decode · **`33.5×` less temporary VRAM** vs. PyTorch `F.embedding` + multiply + sum + RoPE.  
**Host Wrapper:** [`triton_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L737-L789) · **Grid:** 1D `(triton.cdiv(n_vecs, block_n),)`.

```python
# src/stoikov_kv/triton_kernels.py lines 300-337
@triton.jit
def _lexico_reconstruct_kernel(
    idx_ptr, val_ptr, scale_ptr, dict_ptr, cos_ptr, sin_ptr, out_ptr, n_vecs, seq_len, m_atoms, n_atoms, half_dim,
    stride_in, stride_is, stride_vn, stride_vs, stride_sn, stride_da, stride_dd, stride_ct, stride_cd, stride_on, stride_od,
    HAS_SCALE: tl.constexpr, APPLY_ROPE: tl.constexpr, CONTIG_DICT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_HALF: tl.constexpr, EVICT_SHARED: tl.constexpr, EVICT_STREAM: tl.constexpr,
):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)             # L306: 1D vector indices
    mask_n = offs_n < n_vecs                                                 # L307: row bounds guard
    offs_h = tl.arange(0, BLOCK_HALF)                                        # L308: half-head_dim offsets
    if CONTIG_DICT:                                                          # L309: compile-time specialization
        offs_h = tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)  # L310: unlock LDG.E.128
    mask_nh = mask_n[:, None] & (offs_h < half_dim)[None, :]                 # L311: 2D tile predicate
    acc_lo = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)               # L312: lower half FP32 regs
    acc_hi = tl.zeros([BLOCK_N, BLOCK_HALF], dtype=tl.float32)               # L313: upper half FP32 regs
    d_rs, d_cs = ((2 * BLOCK_HALF) if CONTIG_DICT else stride_da), (1 if CONTIG_DICT else stride_dd)  # L314

    for k in range(m_atoms):                                                 # L316: sparse atom reduction
        atom_idx = tl.load(idx_ptr + offs_n * stride_in + k * stride_is, mask=mask_n, other=0, eviction_policy=EVICT_STREAM).to(tl.int32)  # L317
        coeff = tl.load(val_ptr + offs_n * stride_vn + k * stride_vs, mask=mask_n, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32) # L318
        valid_atom = (atom_idx >= 0) & (atom_idx < n_atoms)                  # L319: sentinel guard (-1)
        safe_idx = tl.where(valid_atom, atom_idx, 0)                         # L320: branchless clamp
        coeff = tl.where(valid_atom, coeff, 0.0)                             # L321: zero invalid weight
        base_d = dict_ptr + safe_idx[:, None] * d_rs                         # L322: indirect dict row ptrs
        acc_lo += tl.load(base_d + offs_h[None, :] * d_cs, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None]              # L323
        acc_hi += tl.load(base_d + (offs_h[None, :] + half_dim) * d_cs, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32) * coeff[:, None] # L324

    if HAS_SCALE:                                                            # L326: optional quantized scale
        sc = tl.load(scale_ptr + offs_n * stride_sn, mask=mask_n, other=0.0, eviction_policy=EVICT_STREAM).to(tl.float32)
        acc_lo, acc_hi = acc_lo * sc[:, None], acc_hi * sc[:, None]          # L328
    if APPLY_ROPE:                                                           # L329: fused zero-shuffle RoPE
        pos_idx = offs_n % seq_len                                           # L330: token position within seq
        c_val = tl.load(cos_ptr + pos_idx[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_nh, other=1.0, eviction_policy=EVICT_SHARED).to(tl.float32)
        s_val = tl.load(sin_ptr + pos_idx[:, None] * stride_ct + offs_h[None, :] * stride_cd, mask=mask_nh, other=0.0, eviction_policy=EVICT_SHARED).to(tl.float32)
        acc_lo, acc_hi = acc_lo * c_val - acc_hi * s_val, acc_hi * c_val + acc_lo * s_val  # L333

    base_o = out_ptr + offs_n[:, None] * stride_on                           # L335
    tl.store(base_o + offs_h[None, :] * stride_od, acc_lo, mask=mask_nh)     # L336: FP32 -> out dtype
    tl.store(base_o + (offs_h[None, :] + half_dim) * stride_od, acc_hi, mask=mask_nh)      # L337
```

**Why `33.5×` less temp VRAM?** PyTorch's [`_pytorch_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L711-L734) materializes a 5D FP32 intermediate `[B, H, T, m_atoms, D]` via `F.embedding(safe_idx, d_layer_t)` before summing over `m_atoms`. Triton reduces all `m_atoms` purely inside `acc_lo` and `acc_hi` registers and fuses dequantization scaling + half-split RoPE before a single coalesced write.

---

### 5.2 Kernel 2: [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412)

**Measured Performance (RTX 4060 `sm_89`):** **`16.09×` speedup** (`3.230 ms → 0.201 ms`) · **`max_err = 0.0`** (bit-exact parity).  
**Host Wrapper:** [`triton_fused_kv_lexico_materialize`](../../../src/stoikov_kv/triton_kernels.py#L792-L859) · **Grid:** 3D `(triton.cdiv(t_total, block_n), bsz * h_lex, 2)`.

**Line-by-Line Walkthrough:**
- **Lines 350–357 (3D Dual-Plane Grid Dispatch):**
  - `pid_t = tl.program_id(0)` indexes time tiles across `t_total = t_hist + t_local`.
  - `pid_bh = tl.program_id(1)` decodes `b_idx = pid_bh // h_lex` and `h_idx = pid_bh % h_lex`.
  - `is_k = (tl.program_id(2) == 0)` dispatches **both K and V planes in a single kernel launch** (`0` reconstructs K with optional RoPE, `1` reconstructs V without RoPE).
- **Lines 359–400 (Compressed Lexico History Path, `if block_start < t_hist:`):**
  - Masks `mask_t = offs_t < t_hist` and selects either `(k_idx_ptr, k_val_ptr)` or `(v_idx_ptr, v_val_ptr)` base pointers.
  - Executes the identical register-resident `m_atoms` accumulation loop (`evict_first` on indices/coeffs, `evict_last` on `dict_ptr`).
  - Applies `HAS_K_SCALE` + `APPLY_ROPE` on the K plane (lines 384–392) or `HAS_V_SCALE` on the V plane (lines 394–397), then writes `acc_lo` and `acc_hi` to `out_k_ptr` or `out_v_ptr`.
- **Lines 402–412 (Seamless Local FP16 Sliding Window Copy, `if HAS_LOCAL and (block_start + BLOCK_N > t_hist):`):**
  - Computes `loc_t = offs_t - t_hist` and guards with `mask_lh = ((offs_t >= t_hist) & (offs_t < t_total))[:, None] & mask_h[None, :]`.
  - Handles **both** boundary-straddling tiles (where `offs_t` crosses `t_hist`) and purely local tiles in the same CTA—completely eliminating `torch.cat([k_hist, local_k], dim=-2)` and `torch.cat([v_hist, local_v], dim=-2)`!

---

### 5.3 Kernel 3: [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476)

**Measured Performance (RTX 4060 `sm_89`):** **`254.04×` speedup** on 64-token deferred write probe (`15.327 ms → 0.060 ms`).  
**Host Wrapper:** [`triton_fused_write_probe`](../../../src/stoikov_kv/triton_kernels.py#L880-L910) · **Grid:** 2D `(t_len if decode_path else triton.cdiv(t_len, block_t), bsz * h_kv)`.

**Line-by-Line Walkthrough:**
- **Lines 422–427:** Decodes `(b_idx, h_idx)` from `pid_bh`, sets up subspace rank offsets `offs_r = tl.arange(0, BLOCK_R)`, and sets `d_limit = BLOCK_D if SINGLE_D_TILE else head_dim` (allowing the compiler to unroll single-iteration `D <= 128` loops completely).
- **Lines 429–442 (`DECODE_PATH=True`, `t_len < 16`):**
  - Because `tl.dot` requires `M >= 16`, single-token decode uses 1 CTA per token (`pid_t`) with `num_warps=2, num_stages=1`.
  - Computes `proj_acc += tl.sum(k_vec[:, None] * u_mat, axis=0)` and `v_sq_acc += tl.sum(v_vec * v_vec, axis=0)` in a single pass over `d0`.
  - Extracts `proj_0` (first principal direction) via `tl.sum(tl.where(offs_r == 0, proj_acc, 0.0), axis=0)`.
- **Lines 443–459 (`DECODE_PATH=False`, Prefill / Deferred-Batch Path, `BLOCK_T >= 16`):**
  - Tiles `[BLOCK_T, BLOCK_D]` of `K` and `V` (`evict_first`) against `[BLOCK_D, BLOCK_R]` of `u_mat` (`evict_last`).
  - Accumulates `proj_acc += tl.dot(k_tile, u_mat, input_precision="ieee")` (exact FP32 IEEE precision) and `v_sq_acc += tl.sum(v_tile * v_tile, axis=1)` simultaneously.
- **Lines 461–476 (Fused Nonlinearity & Attention-Sink Bonus):**
  - Evaluates a numerically stable piecewise `softplus(proj_0)` (`> 20.0 → proj_0`, `< -20.0 → exp(proj_0)`, else `log(1 + exp(proj_0))`) multiplied by `(1.0 + 0.25 * ||ReLU(proj)||_2) * sqrt(max(v_norm, 1e-6))` (or `sigmoid(proj_0) * ||proj||_2 * v_norm` when `SOFTPLUS_MODE=False`).
  - Adds `sink_bonus` branchlessly when `(start_pos + offs_t) < sink_tokens` and stores the `[B, H_kv, T]` float32 importance score—replacing `~12` eager PyTorch kernels and eliminating the `[B, H, T, R]` intermediate tensor entirely.

---

### 5.4 Kernel 4: Upgraded Split-K + GQA + Tensor Core [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L663) + [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L703)

**Measured Evolution on RTX 4060 (`sm_89`, Qwen2.5-7B GQA 28:4, `T = 16384`):**

| Strategy | Latency (`T=16K`) | Speedup vs. v1 | Speedup vs. `mat+SDPA` | Temp VRAM (`T=16K`) | `max_err` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `mat + SDPA` (`_fused_kv_materialize_kernel` + PyTorch SDPA) | `2.555 ms` | `1.81×` | `1.00×` | `224.92 MB` | baseline |
| v1: Single-CTA per Q head (no Split-K, no GQA sharing) | `4.616 ms` | `1.00×` | `0.55×` (slower) | `0.0000 MB` | `0.00003` |
| **v2 (Production): Split-K + GQA-Group + Tensor Core `tl.dot`** | **`0.609 ms`** | **`7.58×`** | **`4.20×` faster** | **`~2.4 MB` (`94×` less)** | **`0.000061`** |

```mermaid
flowchart LR
    Grid["Stage-1 Grid: (B * H_kv, num_splits)\n1 CTA per (KV Head, Split-K Partition)"] --> LoadQ["Load all G=7 Q heads ONCE\nq_lo, q_hi: [GQA_PAD=16, BLOCK_HALF=64] fp16"]
    LoadQ --> Recon["Reconstruct K, V atoms ONCE per KV head\n(eliminates 7x redundant dict gathers)"]
    Recon --> TC["FP16 Tensor Core tl.dot (FP32 accum)\nqk = q @ K.T [16, 32], acc += p @ V [16, 64]"]
    TC --> Part["Write tiny FP32 partials\npart_o, part_m, part_l (~2.4 MB vs 225 MB)"]
    Part --> Red["Stage-2 _fused_lexico_sdpa_reduce_kernel\nGrid: (B * H_q,) -> Exact Log-Sum-Exp Reduction"]
```

**Host Launcher ([`triton_fused_lexico_sdpa`](../../../src/stoikov_kv/triton_kernels.py#L913-L1053)):**
- **Lines 989–992:** Caps `block_n = min(32, max(16, cfg["BLOCK_N"]))` to keep register pressure low, sets `gqa_pad = max(16, _next_pow2(gqa_group))` (satisfies `tl.dot` `M >= 16`), and checks `contig_dict`.
- **Lines 995–1008 (Adaptive Split-K Partitioning):** Queries `sm_count` (24 on RTX 4060), targets `target_ctas = max(sm_count * 4, 64)` (`96` CTAs = 4 waves across 24 SMs), caps `max_useful_splits = max(1, t_total // (block_n * 4))`, aligns `split_size` to a multiple of `block_n`, and sets `use_split_k = eff_splits > 1`.
- **Lines 1010–1022:** When `use_split_k=True`, allocates tiny FP32 partial buffers `part_o: [B, H_q, eff_splits, D]`, `part_m: [B, H_q, eff_splits]`, `part_l: [B, H_q, eff_splits]` (`94×` smaller than materialized KV). When `eff_splits == 1`, writes directly to `out_3d.unsqueeze(2)` with zero partial allocation.

**Stage-1 Kernel ([`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L663)) Line-by-Line:**
- **Lines 512–529 (GQA Group Query Load):**
  - `pid_bhkv = tl.program_id(0)` selects `(b_idx, hkv_idx)`; `pid_split = tl.program_id(1)` selects the Split-K partition.
  - `hq_indices = hkv_idx * gqa_group + offs_g` loads all `gqa_group` queries sharing `hkv_idx` into `q_lo`, `q_hi` of shape `[GQA_PAD, BLOCK_HALF]` cast to `tl.float16` (ready for Tensor Core `tl.dot`).
- **Lines 531–546 (Online Softmax State & Split-K Bounds):**
  - Initializes per-Q-head running statistics `m_i = -1.0e30`, `l_i = 0.0`, `acc_lo = 0`, `acc_hi = 0` in FP32.
  - Computes `split_start = pid_split * split_size`, `split_end = tl.minimum(split_start + split_size, t_total)`, and clamps Pass-1 compressed history range `[hist_start, hist_end)`.
- **Lines 557–618 (Pass 1 — Compressed Lexico History + Tensor Core Online Softmax):**
  - Reconstructs `k_lo`, `k_hi` (`[BLOCK_N, BLOCK_HALF]`) **once** for the entire GQA group (lines 562–583), applying `HAS_K_SCALE` and fused half-split `APPLY_ROPE`.
  - **Lines 586–590 (FP16 Tensor Core `QK^T`):**
    ```python
    qk = (
        tl.dot(q_lo, tl.trans(k_lo.to(tl.float16)), out_dtype=tl.float32)
        + tl.dot(q_hi, tl.trans(k_hi.to(tl.float16)), out_dtype=tl.float32)
    ) * sm_scale
    qk = tl.where(mask_t[None, :], qk, -1.0e30)
    ```
  - **Lines 592–596 (Milakov–Gimelshein Update across all `GQA_PAD` heads simultaneously):**
    `m_blk = tl.max(qk, axis=1)` → `m_new = tl.maximum(m_i, m_blk)` → `alpha = tl.exp(m_i - m_new)` → `p = tl.where(mask_t[None, :], tl.exp(qk - m_new[:, None]), 0.0)` → `l_i = l_i * alpha + tl.sum(p, axis=1)`.
  - **Lines 598–618 (V Reconstruction + Tensor Core `PV`):** Reconstructs `v_lo`, `v_hi` **once**, casts `p_f16 = p.to(tl.float16)`, and updates `acc_lo = acc_lo * alpha[:, None] + tl.dot(p_f16, v_lo.to(tl.float16), out_dtype=tl.float32)` (and `acc_hi`).
- **Lines 621–651 (Pass 2 — Local FP16 Sliding Window):** Continues the exact same `(m_i, l_i, acc_lo, acc_hi)` recurrence over `[loc_start, loc_end)` in `loc_k_ptr`/`loc_v_ptr` using Tensor Core `tl.dot`.
- **Lines 653–663 (Dual Epilogue):** If `SPLIT_K=True`, stores unnormalized `(acc_lo, acc_hi, m_i, l_i)` for Stage 2; if `SPLIT_K=False`, normalizes by `inv_l = 1.0 / l_i` and writes final output directly.

**Stage-2 Reduction Kernel ([`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L703)) Line-by-Line:**
- **Grid:** `(bsz * h_q,)` — one lightweight CTA per `(batch, query_head)` (`num_warps=4`).
- **Lines 679–692:** Loads `m_s` (`other=-1.0e30`) and `l_s` (`other=0.0`) across `offs_s = tl.arange(0, SPLITS_PAD)`, computes `m_global = tl.max(m_s, axis=0)`, `scale_s = tl.where(mask_s & (l_s > 0.0), tl.exp(m_s - m_global), 0.0)`, `l_global = tl.sum(l_s * scale_s, axis=0)`, and `inv_l`.
- **Lines 694–703:** Loads `po_lo`, `po_hi` (`[SPLITS_PAD, BLOCK_HALF]`), computes `out_lo = tl.sum(po_lo * scale_s[:, None], axis=0) * inv_l` (and `out_hi`), and stores the exact normalized attention output to `out_ptr`.

---

## 6. Performance Consequences

- **Why v2 beats both v1 (`7.58×`) AND `mat+SDPA` (`4.20×`):** Eliminating `7×` redundant GQA reconstruction, switching `QK^T`/`PV` onto FP16 Tensor Cores, saturating all 24 SMs via Split-K (`~96` CTAs, zero wave-quantization tail), and avoiding `224.92 MB` of HBM write+read round-trips lets `_fused_lexico_sdpa_kernel` outperform even PyTorch's native FlashAttention + fused materialization!
- **Over-allocating `num_stages` on 100 KiB SMEM GPUs:** Setting `num_stages=4` on RTX 4060 (`101,376 B` max SMEM) exceeds SMEM capacity for `BLOCK_N=64, D=128`, dropping occupancy to 1 CTA/SM or failing launch. `select_kernel_config`'s `80%` `sram_budget` clamp prevents this automatically across all 13 presets.
- **Wave Quantization Cliffs:** Launching `28` CTAs on `24` SMs wastes `~42%` of SM cycles on the trailing 4-CTA wave. Targeting `target_ctas = max(sm_count * 4, 64)` ensures full SM saturation across consumer and datacenter GPUs alike.

---

## 7. Connection to StoikovKV

- **Hardware Introspection & 13-Preset Registry:** [`GPUHardwareProfile`](../../../src/stoikov_kv/triton_kernels.py#L60-L76), [`detect_gpu_profile`](../../../src/stoikov_kv/triton_kernels.py#L124-L191), and [`_SIMULATED_PRESETS`](../../../src/stoikov_kv/triton_kernels.py#L194-L208).
- **Analytical Tile/Stage/Warp/Eviction Selector:** [`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L219-L284) and power-of-two bucketed cache [`_cached_live_config`](../../../src/stoikov_kv/triton_kernels.py#L287-L294).
- **Four Production Kernels & Host Wrappers:**
  1. [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L300-L337) / [`triton_lexico_reconstruct`](../../../src/stoikov_kv/triton_kernels.py#L737-L789)
  2. [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L340-L412) / [`triton_fused_kv_lexico_materialize`](../../../src/stoikov_kv/triton_kernels.py#L792-L859)
  3. [`_fused_write_probe_kernel`](../../../src/stoikov_kv/triton_kernels.py#L415-L476) / [`triton_fused_write_probe`](../../../src/stoikov_kv/triton_kernels.py#L880-L910)
  4. [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L479-L663) + [`_fused_lexico_sdpa_reduce_kernel`](../../../src/stoikov_kv/triton_kernels.py#L666-L703) / [`triton_fused_lexico_sdpa`](../../../src/stoikov_kv/triton_kernels.py#L913-L1053)
- **Zero-Overhead Decode Replay:** [`CUDAGraphDecodeRunner`](../../../src/stoikov_kv/triton_kernels.py#L1056-L1108) captures static-shape decode graphs to eliminate the remaining `15–30 µs` host dispatch latency per kernel.

---

## 8. Revision Summary

- **`tl.dot` Tensor Cores:** Require power-of-two `M, N, K >= 16`. Pad small GQA groups (`GQA_PAD = max(16, _next_pow2(G))`) with FP16 inputs + `out_dtype=tl.float32`, or use a compile-time `DECODE_PATH` when `t_len < 16`.
- **Online Softmax & Split-K Associativity:** Milakov–Gimelshein re-centering (`alpha = exp(m_i - m_new)`) computes exact single-pass attention in $O(D)$ SRAM; Stage-2 log-sum-exp reduction (`scale_s = exp(m_s - m_global)`) parallelizes $T$ across SMs with exact mathematical equivalence.
- **Analytical Hardware-Adaptive Tuning:** `GPUHardwareProfile` + `select_kernel_config` covers 13 presets with zero `@triton.autotune` cold-start stalls and an `80%` SMEM budget guard.
- **Production Results (RTX 4060 `sm_89`):** `_lexico_reconstruct_kernel` (`26.20×`, `33.5×` less VRAM), `_fused_kv_materialize_kernel` (`16.09×`, `max_err=0.0`), `_fused_write_probe_kernel` (`254.04×`), and Split-K + GQA + Tensor Core `_fused_lexico_sdpa_kernel` (`4.616 → 0.609 ms` = **`7.58×` faster** at `T=16K`, **`94×` less temp VRAM**, `max_err = 0.000061`).
