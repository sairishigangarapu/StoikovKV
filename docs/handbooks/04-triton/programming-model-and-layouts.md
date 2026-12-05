# Chapter 1: Triton Programming Model and Tensor Layouts

> **Triton from Absolute Scratch: Why Block-Level SPMD Beats Scalar CUDA Threads, `@triton.jit`, `tl.program_id`, `tl.arange`, `tl.constexpr`, 1D & 2D Strided Pointer Arithmetic, Boundary Masking, Alignment Hints, TTGIR Layouts, L2 Eviction Policies, and Three Complete Runnable Kernels**

---

## 1. Intuition

To understand why **OpenAI Triton** exists, consider the everyday task of loading a `64 × 64` tile of FP16 elements from GPU global memory (HBM/GDDR6), applying a transformation, and writing it back.

In **CUDA C++**, you program at the granularity of a **single scalar thread** (`threadIdx.x`). To make that `64 × 64` tile fast, you must personally solve five low-level hardware puzzles:
1. **Thread-to-element partitioning:** Decide how `128` or `256` threads map onto `4,096` elements.
2. **Memory coalescing & vectorization:** Ensure adjacent threads (`lane 0, 1, ..., 31`) access adjacent 16-byte aligned addresses (`float4` / `uint4`) so the hardware emits `LDG.E.128` instead of `8×` scalar loads.
3. **Shared-memory bank swizzling:** Pad or XOR-permute `__shared__` rows so 32-bank SRAM reads don't serialize into 32-way bank conflicts.
4. **Synchronization & warp primitives:** Insert `__syncthreads()` barriers and `__shfl_xor_sync()` butterfly reductions manually.
5. **Architecture re-tuning:** Rewrite fragments and async pipelines (`cp.async` vs. Hopper `TMA` vs. Blackwell `tcgen05`) whenever the GPU generation changes.

**Triton inverts this abstraction boundary.** Instead of writing scalar code for one thread, you write **block-level SPMD (Single Program, Multiple Data)** code for one **program instance** (equivalent to one CUDA thread block / Cooperative Thread Array, CTA) operating directly on **contiguous power-of-two tiles** (`tl.tensor` objects such as `[BLOCK_M, BLOCK_N]`). You declare *which tile of memory addresses* the CTA needs, *which elements are in bounds*, *which axes are contiguous*, and *which cache lines should stay in L2*. The Triton MLIR compiler automatically synthesizes thread-to-element layouts, 128-bit vector loads, shared-memory XOR swizzling, warp reductions, and Tensor Core MMA fragments.

---

## 2. Mental Model

### 2.1 Scalar CUDA SIMT vs. Triton Block-Level SPMD

Both CUDA and Triton launch a **grid** of independent CTAs distributed across the GPU's Streaming Multiprocessors (SMs). The difference is entirely *inside* a single CTA:

```mermaid
flowchart TB
    subgraph CUDA["CUDA C++ (Thread-Level SIMT)"]
        CGrid["Grid of CTAs (blockIdx.x, y, z)"] --> CCTA["Single CTA (num_warps * 32 threads)"]
        CCTA --> CT["Scalar Thread Code (threadIdx.x)"]
        CT --> CManual["Programmer Manually Manages:\n- Coalescing & float4 vectorization\n- __shared__ swizzling & __syncthreads()\n- Warp shuffles & MMA fragments"]
    end

    subgraph TRITON["Triton (Block-Level SPMD)"]
        TGrid["Grid of Program Instances (tl.program_id(0, 1, 2))"] --> TCTA["Single Program Instance (1 CTA)"]
        TCTA --> TTile["Tile Operations (tl.arange, tl.load, tl.dot)"]
        TTile --> TAuto["Triton MLIR Compiler Automatically Manages:\n- Thread-to-element BlockedLayout\n- 128-bit LDG/STG vectorization\n- Shared memory XOR swizzling & cp.async"]
    end
```

### 2.2 The Five Core Building Blocks of Every Triton Kernel

Before writing a single line of code, internalize these five primitives:

1. **`@triton.jit` (Just-In-Time Kernel Decorator):** Marks a Python function for compilation by the Triton MLIR compiler rather than execution by the CPython interpreter. Inside a `@triton.jit` function, you can only use Triton language (`tl.*`) operations, integer/float scalars, and compile-time Python control flow (`if CONSTEXPR:`).
2. **`tl.program_id(axis)` (Where Am I in the Grid?):** Returns the 0-based integer coordinate of the current CTA along grid axis `0`, `1`, or `2` (analogous to `blockIdx.x`, `blockIdx.y`, `blockIdx.z` in CUDA). There is **no `threadIdx`** in Triton.
3. **`tl.arange(start, end)` (Constructing a Tile of Offsets):** Produces a 1D block-scoped `tl.tensor` of contiguous integers `[start, start + 1, ..., end - 1]`. **Hard compiler rule:** `end - start` MUST be a **power of two** (`16, 32, 64, 128, ...`) and known at compile time (`tl.constexpr`). This lets the compiler map thread-ID bitfields to tile coordinates using single-cycle bit-shifts instead of integer division.
4. **`tl.constexpr` (Compile-Time Specialization):** Annotates a kernel parameter (e.g., `BLOCK_N: tl.constexpr`, `APPLY_ROPE: tl.constexpr`) as a compile-time constant. Changing a `tl.constexpr` value triggers a specialized machine-code binary with dead branches (`if APPLY_ROPE:`) completely eliminated and tile shapes baked into instruction operands.
5. **Grid Launch Syntax (`kernel[grid](*args, **kwargs)`):** Launches the kernel across `grid` program instances. `grid` can be a tuple of ints `(triton.cdiv(N, BLOCK_N),)` or a lambda `lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)`. All `torch.Tensor` arguments are automatically converted to raw base device pointers (`ptr`); you pass explicit strides (`tensor.stride(0)`, `tensor.stride(1)`) alongside them.

---

## 3. Mathematical Formulation

### 3.1 1D Pointer Arithmetic

For a 1D contiguous array $x \in \mathbb{R}^N$ with base pointer $p_x$ and tile size $B$ (a power of two), we launch $G = \lceil N / B \rceil = \texttt{triton.cdiv}(N, B)$ program instances. Program instance $g = \texttt{tl.program\_id}(0) \in \{0, \dots, G - 1\}$ computes the vector of element offsets and pointers:

$$
\mathbf{i} = g \cdot B + [0, 1, \dots, B - 1] \in \mathbb{Z}^B, \qquad
\mathbf{p} = p_x + \mathbf{i} \in \mathbb{Z}^B
$$

Because $p_x$ is a typed pointer (e.g., `fp16*`), adding integer offset $\mathbf{i}$ automatically scales by `sizeof(dtype)` bytes—just like C pointer arithmetic.

### 3.2 2D Strided Pointer Arithmetic via Outer Broadcasting

Unlike PyTorch, Triton does not pass opaque tensor-view structs. To address any 2D tensor $A \in \mathbb{R}^{M \times N}$ (whether row-major, column-major, transposed, or a non-contiguous slice) with base pointer $p_A$ and element strides $(s_m, s_n)$, you construct a **2D matrix of pointers** $P \in \mathbb{Z}^{B_M \times B_N}$ using NumPy-style singleton-axis broadcasting (`[:, None]` and `[None, :]`):

$$
\mathbf{i} = g_m \cdot B_M + [0, \dots, B_M - 1]^\top \in \mathbb{Z}^{B_M \times 1}, \qquad
\mathbf{j} = g_n \cdot B_N + [0, \dots, B_N - 1] \in \mathbb{Z}^{1 \times B_N}
$$

$$
P_{r, c} = p_A + \mathbf{i}_r \cdot s_m + \mathbf{j}_c \cdot s_n, \qquad 0 \le r < B_M,\; 0 \le c < B_N
$$

In Triton Python syntax, this is literally one line:

```python
ptrs = a_ptr + offs_m[:, None] * stride_m + offs_n[None, :] * stride_n
```

Visually, for $B_M = 2, B_N = 3$ with `stride_m = 10, stride_n = 1`:

```text
offs_m[:, None] * 10        offs_n[None, :] * 1        ptrs (relative to a_ptr)
  [  0 ]                      [ 0, 1, 2 ]                [  0,  1,  2 ]
  [ 10 ]                 +                               [ 10, 11, 12 ]
```

### 3.3 Boundary Predication (`mask=` and `other=`)

Because problem dimensions $M, N$ rarely divide $B_M, B_N$ evenly, the final tile along each axis overhangs the true array bounds. Every `tl.load` and `tl.store` accepts a boolean predicate tensor $M \in \{0, 1\}^{B_M \times B_N}$:

$$
M_{r, c} = \mathbb{I}(\mathbf{i}_r < M) \land \mathbb{I}(\mathbf{j}_c < N)
$$

A masked load returns:

$$
X_{r, c} = \begin{cases}
\text{Memory}[P_{r, c}] & \text{if } M_{r, c} = 1 \\
v_{\text{other}} & \text{if } M_{r, c} = 0
\end{cases}
$$

When $M_{r, c} = 0$, the GPU issues **no memory transaction** at $P_{r, c}$ (preventing `CUDA_ERROR_ILLEGAL_ADDRESS`), and substitutes $v_{\text{other}}$ into the register. Always pick $v_{\text{other}}$ as the **algebraic identity** of the downstream reduction:
- **`other=0.0`** for additions, sums, and dot products (`acc += x * w`).
- **`other=1.0`** for multiplicative factors (e.g., `cos` in RoPE).
- **`other=-float("inf")`** or **`other=-1.0e30`** for `tl.max` (so padded lanes never win the softmax maximum and produce $\exp(-\infty) = 0$).

### 3.4 Compiler Alignment & Contiguity Invariants (`tl.multiple_of`, `tl.max_contiguous`)

Modern NVIDIA GPUs achieve peak memory bandwidth using **128-bit vectorized loads (`LDG.E.128`)**—fetching 16 bytes (8 FP16 or 4 FP32 elements) per thread in a single instruction. Triton's static **AxisInfo** dataflow pass can only emit `LDG.E.128` if it can statically prove two invariants along the fastest-varying pointer axis:

1. **Divisibility — `tl.multiple_of(x, M)`:** Promises the compiler that every element (or base offset) of `x` is divisible by $M$ ($x \equiv 0 \pmod{M}$), guaranteeing 16-byte base alignment.
2. **Contiguity — `tl.max_contiguous(x, C)`:** Promises that $C$ consecutive lanes along that axis differ by $+1$:

$$
\forall k \in \{0, \dots, C - 2\}, \quad x_{k+1} - x_k = 1
$$

With both hints on an FP16 tensor (`2 B/elem`) and a compile-time unit column stride (`1`), AxisInfo proves that 8 adjacent elements occupy 16 aligned bytes and lowers `tl.load` directly to `LDG.E.128`.

### 3.5 Blocked Layout Mapping in TTGIR

Inside the Triton GPU IR (`TTGIR`), a 2D tile $[B_M, B_N]$ is distributed across threads via a **BlockedLayout**:
- `sizePerThread = [s_0, s_1]`: contiguous elements owned by one thread (determines vector load width).
- `threadsPerWarp = [t_0, t_1]` with $t_0 \cdot t_1 = W$ ($W = 32$ on NVIDIA, $64$ on AMD ROCm).
- `warpsPerCTA = [w_0, w_1]` with $w_0 \cdot w_1 = \text{num\_warps}$.
- `order = [1, 0]`: fastest-varying dimension (`1` for row-major coalescing).

One CTA iteration covers:

$$
\text{Tile}_0 = s_0 \cdot t_0 \cdot w_0, \qquad \text{Tile}_1 = s_1 \cdot t_1 \cdot w_1
$$

If $B_M > \text{Tile}_0$ or $B_N > \text{Tile}_1$, each thread simply holds $\lceil B_M / \text{Tile}_0 \rceil \times \lceil B_N / \text{Tile}_1 \rceil$ register repetitions of the pattern.

---

## 4. Computational Mechanics

### 4.1 Automatic Layout Transitions Across Memory & Compute

A single Triton kernel seamlessly transitions tiles across three physical layouts without you writing a single shuffle or swizzle:

1. **Blocked Layout (`#triton_gpu.blocked`):** Used for elementwise math (`+`, `*`, `tl.where`, `tl.exp`) and coalesced global memory `tl.load`/`tl.store`. Adjacent threads hold adjacent elements along `order = [1, 0]`, coalescing into 128-byte cache lines.
2. **Shared Layout (`#triton_gpu.shared`):** Used when staging tiles in SMEM for `tl.dot` or multi-stage software pipelining (`num_stages >= 2`). Triton automatically synthesizes an XOR bank-swizzle (`vec`, `perPhase`, `maxPhase`) so both row-major `cp.async` stores and column-major `ldmatrix` loads incur **zero 32-bank conflicts**.
3. **Dot-Operand / MMA Layout (`#triton_gpu.nvidia_mma` & `#triton_gpu.dot_op`):** When `tl.dot(a, b)` executes, Triton converts tiles into the exact per-thread register fragments required by `mma.sync.aligned.m16n8k16` (Ampere/Ada) or `wgmma` (Hopper).

### 4.2 L2 Cache Eviction Policies (`evict_first` vs. `evict_last`)

On NVIDIA Ampere (`sm_80+`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), and AMD ROCm (`gfx942`), `tl.load` and `tl.store` accept an `eviction_policy` string that emits hardware cache residency modifiers (e.g., PTX `ld.global.L2::evict_last` / `L2::evict_first`):

| Policy | Hardware Behavior | Ideal Access Pattern | StoikovKV Usage |
| :--- | :--- | :--- | :--- |
| `"evict_last"` | Marks cache lines as **high-priority / persistent** in L2; hardware retains them preferentially. | Small, heavily reused lookup tables shared across all CTAs. | `EVICT_SHARED`: Shared Lexico dictionary `dict_ptr` (`[N_atoms, D]`), RoPE tables `cos_ptr`/`sin_ptr`, write-probe subspace basis `u_ptr`. |
| `"evict_first"` | Marks cache lines as **streaming / single-use**; hardware evicts them first under L2 pressure. | Large sequential buffers read once per CTA and never reused. | `EVICT_STREAM`: Streaming KV atom indices (`k_idx_ptr`/`v_idx_ptr`), coefficients (`k_val_ptr`/`v_val_ptr`), scales, and streaming `k_ptr`/`v_ptr`. |
| `""` (empty) | Default hardware LRU/RRIP policy (no eviction modifier emitted). | Architectures without PTX eviction modifiers (Turing `sm_75`, Intel XPU). | Automatically selected by `select_kernel_config` when `profile.supports_eviction_hints == False`. |

On the **RTX 4060 Laptop GPU (`sm_89`)**, L2 is `32 MiB`—easily large enough to hold the entire Lexico dictionary (`N_atoms × D × 2 B`, typically `< 1 MiB`) and RoPE tables simultaneously. Without `evict_first` on the streaming KV arrays, scanning a 16K context thrashes L2 and evicts hot dictionary atoms back to `256 GB/s` GDDR6. Pairing `evict_last` on `D` with `evict_first` on streaming KV indices turns random indirect gathers (`dict_ptr[safe_idx]`) into near-100% L2 cache hits.

---

## 5. Minimal Working Code: Three Complete Runnable Triton Kernels

Every kernel below is self-contained, runnable on any Triton-supported GPU (or CPU with `TRITON_INTERPRET=1`), and verified against PyTorch.

### 5.1 Kernel A: 1D Vector Add (Hello World of Triton)

Demonstrates `@triton.jit`, `tl.program_id(0)`, `tl.arange`, `tl.constexpr`, `triton.cdiv`, and 1D boundary masking:

```python
import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr, y_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # 1. Identify which tile this program instance (CTA) owns
    pid = tl.program_id(axis=0)
    # 2. Construct a 1D vector of BLOCK_SIZE element offsets
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # 3. Guard against out-of-bounds tail elements when n_elements % BLOCK_SIZE != 0
    mask = offsets < n_elements
    # 4. Masked coalesced loads (128-bit LDG.E.128 synthesized automatically)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    # 5. Elementwise compute in registers & masked store
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)  # ceil(n / BLOCK_SIZE) CTAs
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


# Quick verification:
# a, b = torch.randn(98432, device="cuda"), torch.randn(98432, device="cuda")
# assert torch.allclose(triton_vector_add(a, b), a + b)
```

### 5.2 Kernel B: Fused Row-Wise Softmax (2D Strides, Reductions & SRAM Fusion)

In eager PyTorch, `x_max = x.max(dim=-1)` → `num = exp(x - x_max)` → `out = num / num.sum(dim=-1)` reads and writes the entire `[M, N]` matrix to HBM **three times** (`3×` memory traffic). Fusing it into one Triton CTA loads each row **once** into registers/SRAM, computes the exact numerically stable softmax, and writes it back **once**:

```python
@triton.jit
def fused_softmax_kernel(
    x_ptr, out_ptr,
    stride_xm, stride_xn,
    stride_om, stride_on,
    n_cols,
    BLOCK_N: tl.constexpr,  # next_pow2(n_cols)
):
    # One program instance per row
    row_idx = tl.program_id(axis=0)
    col_offs = tl.arange(0, BLOCK_N)
    mask = col_offs < n_cols

    # 2D strided pointer arithmetic for row `row_idx`
    row_ptrs = x_ptr + row_idx * stride_xm + col_offs * stride_xn
    # CRITICAL: use other=-float("inf") so padded lanes never win tl.max and exp(-inf) == 0.0
    row = tl.load(row_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    # Numerically stable softmax purely in registers (zero HBM round-trips!)
    row_max = tl.max(row, axis=0)
    numerator = tl.exp(row - row_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_out = numerator / denominator

    out_ptrs = out_ptr + row_idx * stride_om + col_offs * stride_on
    tl.store(out_ptrs, softmax_out, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_N = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    fused_softmax_kernel[(n_rows,)](
        x, out,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        n_cols,
        BLOCK_N=BLOCK_N,
        num_warps=4 if BLOCK_N < 2048 else 8,
    )
    return out
```

### 5.3 Kernel C: Tiled Matrix Multiplication (2D Grid, Outer Broadcasting & `tl.dot`)

Demonstrates 2D program grids (`tl.program_id(0)` and `tl.program_id(1)`), 2D strided pointer broadcasting (`[:, None]` + `[None, :]`), `tl.multiple_of` / `tl.max_contiguous` hints, `K`-dimension accumulation in FP32, and FP16 Tensor Core `tl.dot`:

```python
@triton.jit
def tiled_matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 1. 2D grid -> output tile (pid_m, pid_n)
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Alignment & contiguity hints along the inner contiguous dimensions
    offs_m_hint = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
    offs_n_hint = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)

    # 2. Initial 2D pointer tiles for A [BLOCK_M, BLOCK_K] and B [BLOCK_K, BLOCK_N]
    a_ptrs = a_ptr + offs_m_hint[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n_hint[None, :] * stride_bn

    # 3. FP32 accumulator tile in registers
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # 4. Stream along K in chunks of BLOCK_K (Triton pipelines this loop via num_stages)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        # Tensor Core MMA: FP16 x FP16 -> FP32 accumulation
        acc += tl.dot(a, b, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 5. Coalesced 2D store (casts FP32 -> output dtype automatically)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    tiled_matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
        num_warps=4, num_stages=2,
    )
    return c
```

---

## 6. Performance Consequences

| Pitfall | Underlying Mechanism | Measured Impact / Symptom | Fix |
| :--- | :--- | :--- | :--- |
| **Missing `tl.max_contiguous` on indirect gathers** | When `base_d = dict_ptr + safe_idx[:, None] * stride_da` uses a runtime stride, AxisInfo cannot prove column adjacency along `offs_h`. | Compiler falls back from `LDG.E.128` (16 B) to scalar `LDG.E.16` (2 B), multiplying memory instruction issue by `8×`. | Specialize `CONTIG_DICT: tl.constexpr` with `d_cs = 1` and apply `tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)`. |
| **Non-power-of-two `BLOCK_N` / `BLOCK_D`** | Triton requires `tl.arange(0, B)` to have power-of-two `B`. | Compile-time `AssertionError` / MLIR lowering failure. | Round up via `_next_pow2(dim)` and guard with `mask = offs < dim`. |
| **Wrong `other` value in masked loads** | Padding lanes carry `other` into subsequent reductions (`tl.sum`, `tl.max`). | NaN propagation or corrupted softmax denominators when `t_hist % BLOCK_N != 0`. | Always match `other` to the algebraic identity (`0.0` for sum, `1.0` for cos, `-1.0e30` / `-inf` for max). |
| **Using `evict_first`/`evict_last` on `sm_75` (Turing)** | PTX cache-eviction modifiers require `sm_80+` (Ampere or newer). | PTXAS compilation error on RTX 2060 / T4. | Gate eviction strings behind `profile.supports_eviction_hints` (`sm >= 80`), passing `""` on older GPUs. |
| **L2 cache thrashing under long-context streaming** | Default LRU policy lets streaming KV indices evict the small shared dictionary from L2. | Indirect dictionary gathers spill to GDDR6/HBM, stalling warps on 400+ cycle latency. | Tag shared tables with `eviction_policy="evict_last"` and streaming buffers with `eviction_policy="evict_first"`. |

---

## 7. Connection to StoikovKV

Every mechanism in this chapter appears verbatim in [`src/stoikov_kv/triton_kernels.py`](../../../src/stoikov_kv/triton_kernels.py):

1. **Compiler Alignment & Contiguity Hints (`CONTIG_DICT`):**
   In [`_lexico_reconstruct_kernel`](../../../src/stoikov_kv/triton_kernels.py#L308-L314), [`_fused_kv_materialize_kernel`](../../../src/stoikov_kv/triton_kernels.py#L354-L356), and [`_fused_lexico_sdpa_kernel`](../../../src/stoikov_kv/triton_kernels.py#L521-L523):
   ```python
   offs_h = tl.arange(0, BLOCK_HALF)
   if CONTIG_DICT:
       offs_h = tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)
   ```
   The host wrappers compute `contig_dict = (d_layer_t.stride(1) == 1) and (d_layer_t.stride(0) == head_dim) and (half_dim == block_half)` (lines [780](../../../src/stoikov_kv/triton_kernels.py#L780), [849](../../../src/stoikov_kv/triton_kernels.py#L849), [992](../../../src/stoikov_kv/triton_kernels.py#L992)), letting the compiler replace runtime strides with compile-time constants `d_rs = 2 * BLOCK_HALF` and `d_cs = 1`.
2. **Half-Split Vector Layout for Zero-Shuffle RoPE:**
   Instead of loading a single `[BLOCK_N, BLOCK_D]` tile and slicing `[:half_dim]` and `[half_dim:]` inside Triton (which forces layout reshuffles), StoikovKV maintains **two register tiles** `acc_lo` and `acc_hi` of shape `[BLOCK_N, BLOCK_HALF]`. Applying rotary position embeddings then becomes pure elementwise register math (`acc_lo * c_val - acc_hi * s_val`, line [333](../../../src/stoikov_kv/triton_kernels.py#L333)) with zero shared-memory traffic.
3. **Branchless Safe Indirect Indexing:**
   Before dereferencing `dict_ptr`, all Lexico kernels sanitize sentinel indices (`-1` or `>= n_atoms`) without divergent branches:
   ```python
   valid_atom = (atom_idx >= 0) & (atom_idx < n_atoms)
   safe_idx = tl.where(valid_atom, atom_idx, 0)
   coeff = tl.where(valid_atom, coeff, 0.0)
   ```
   This guarantees padded or sparse-empty slots never fault on `dict_ptr + safe_idx[:, None] * d_rs` and contribute exact `0.0` to the accumulator.
4. **Hardware-Gated L2 Eviction Policies:**
   In [`select_kernel_config`](../../../src/stoikov_kv/triton_kernels.py#L272-L273), `evict_shared = "evict_last"` and `evict_stream = "evict_first"` are enabled iff `profile.supports_eviction_hints` is `True` (`sm >= 80` on NVIDIA or ROCm/HIP on AMD), falling back to `""` on Turing (`sm_75`) and Intel XPU.

---

## 8. Revision Summary

- **SPMD vs. SIMT:** Triton programs execute per-CTA on power-of-two tiles (`@triton.jit`, `tl.program_id`, `tl.arange`, `tl.constexpr`), delegating thread-level coalescing, register tiling, and shared-memory swizzling to the MLIR compiler.
- **Strided Pointer Arithmetic:** 2D tiles are constructed via outer broadcasting (`base + offs_m[:, None] * stride_m + offs_n[None, :] * stride_n`) and protected by boolean `mask=` predicates with algebraically neutral `other=` values (`0.0`, `1.0`, `-inf`).
- **Vectorization Hints:** Combining `CONTIG_DICT: tl.constexpr` with `tl.max_contiguous(tl.multiple_of(offs_h, BLOCK_HALF), BLOCK_HALF)` unlocks 128-bit `LDG.E.128` vector loads even across indirect dictionary gathers.
- **Half-Split Register Tiling:** Splitting `head_dim` into `acc_lo` and `acc_hi` (`[BLOCK_N, BLOCK_HALF]`) makes fused half-split RoPE a zero-cost register operation.
- **L2 Cache Pinning:** Pairing `eviction_policy="evict_last"` on shared dictionaries/RoPE tables with `"evict_first"` on streaming KV buffers protects the 32 MiB L2 cache on RTX 4060 (`sm_89`) from long-context thrashing.
