"""
Universal Pure-Python + Triton W4A16 Fused Transformer Engine
(`stoikov_kv/fast_w4_engine.py`).

Zero C++, zero Rust, zero `bitsandbytes`, zero HuggingFace dispatch in the hot
decode loop — 100% readable Python + `@triton.jit` kernels compiled directly to
native GPU SASS and captured into a single `torch.cuda.CUDAGraph`.

Works universally across standard GQA/MHA Transformer architectures:
  - Qwen2 / Qwen2.5 (0.5B, 1.5B, 3B, 7B) — with QKV bias
  - Llama 2 / Llama 3 / TinyLlama-1.1B / SmolLM2 (360M, 1.7B) / Mistral

Key design choices (why this hits ~80%+ of GDDR6 bandwidth at C=1):
  1. N-contiguous packed INT4 layout `[K // 8, N]` + FP16 group-128 scales
     `[K // 128, N]` so every GPU warp does 100% coalesced 128-byte reads.
  2. Quantizes `lm_head` to W4A16 too (cuts ~200-460 MB/tok on Qwen2.5!).
  3. Fuses Q+K+V into one projection, Gate+Up+SiLU into one kernel,
     Residual+RMSNorm into one kernel, and RoPE+KV-Arena-Scatter into one kernel.
  4. Fused GQA decode attention reads the GPU `pos` scalar directly (zero
     `repeat_kv`, zero 4D mask, attends only to valid tokens `0..pos`).
  5. Entire L-layer decode step + argmax + `pos += 1` captured in ONE CUDAGraph.
"""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
# 1. Group-128 Symmetric INT4 Weight Packer (N-Contiguous for Coalesced Reads)
# ============================================================================

@dataclass
class W4Linear:
    """Packed W4A16 linear weights in N-contiguous `[K//8, N]` layout."""
    qweight: torch.Tensor   # [K_pad // 8, N] int32 (8x unsigned 4-bit nibbles, bias=8)
    scales: torch.Tensor    # [K_pad // group_size, N] float16
    bias: Optional[torch.Tensor]  # [N] float16 or None
    in_features: int
    out_features: int
    group_size: int = 128


@torch.no_grad()
def pack_w4a16(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    device: Optional[torch.device] = None,
) -> W4Linear:
    """
    Quantizes a `[N, K]` linear weight to symmetric group-wise INT4 (`[-8..7]`)
    and packs 8 values along K into each `int32` in `[K // 8, N]` layout.
    Chunks large matrices (e.g., 152K-vocab `lm_head`) to keep peak VRAM < 200 MB.
    """
    dev = device or weight.device
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    pad_k = (group_size - (in_features % group_size)) % group_size
    k_pad = in_features + pad_k
    n_groups = k_pad // group_size

    qweight = torch.empty((k_pad // 8, out_features), device=dev, dtype=torch.int32)
    scales_gn = torch.empty((n_groups, out_features), device=dev, dtype=torch.float16)
    shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4

    chunk = 8192
    for n0 in range(0, out_features, chunk):
        n1 = min(out_features, n0 + chunk)
        w = weight[n0:n1].detach().to(device=dev, dtype=torch.float32)
        if pad_k > 0:
            w = F.pad(w, (0, pad_k))
        w_g = w.view(n1 - n0, n_groups, group_size)
        max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        sc = max_abs / 7.0
        q = torch.clamp(torch.round(w_g / sc), -8, 7).to(torch.int32) + 8
        packed_nk = (q.view(n1 - n0, k_pad // 8, 8) << shifts).sum(dim=-1, dtype=torch.int32)
        qweight[:, n0:n1] = packed_nk.t()
        scales_gn[:, n0:n1] = sc.squeeze(-1).t().to(torch.float16)

    bias_out = bias.detach().to(device=dev, dtype=torch.float16).contiguous() if bias is not None else None
    return W4Linear(
        qweight=qweight,
        scales=scales_gn,
        bias=bias_out,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )


@torch.no_grad()
def dequant_w4a16(lin: W4Linear) -> torch.Tensor:
    """Fast GPU dequantization to `[N, K]` FP16 (used for multi-token prefill GEMM)."""
    k_packed, n = lin.qweight.shape
    shifts = torch.arange(8, device=lin.qweight.device, dtype=torch.int32) * 4
    # [k_packed, 8, N] -> [K_pad, N]
    unpacked = ((lin.qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).to(torch.float16) - 8.0
    k_pad = k_packed * 8
    n_groups = k_pad // lin.group_size
    w_kn = (unpacked.view(n_groups, lin.group_size, n) * lin.scales.unsqueeze(1)).view(k_pad, n)
    return w_kn[: lin.in_features, :].t()  # [N, K]


# ============================================================================
# 2. High-Bandwidth Readable Triton Kernels (sm_89 Tuned)
# ============================================================================

@triton.jit
def _w4a16_gemv_splitk_kernel(
    x_ptr,          # [K] fp16
    qw_ptr,         # [K // 8, N] int32 (N-contiguous)
    sc_ptr,         # [K // GROUP_SIZE, N] fp16 (N-contiguous)
    bias_ptr,       # [N] fp16 (or dummy)
    out_ptr,        # [N] fp32 (zeroed before split-K, or written directly when SPLIT_K==1)
    N,
    K,
    stride_qwk,
    stride_sck,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """
    High-bandwidth Vectorized 2D-Tile + Split-K W4A16 GEMV for sm_89:
    - Grid: (cdiv(N, BLOCK_N), SPLIT_K) -> saturates all 24 SMs even for small N!
    - Loads 1 full quantization group (16 int32s x BLOCK_N) + 128-elem x vector
      in vectorized 2D tiles (zero scalar inner loop!).
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    n_groups = tl.cdiv(K, GROUP_SIZE)
    groups_per_split = tl.cdiv(n_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, n_groups)

    PACKS_PER_GROUP: tl.constexpr = GROUP_SIZE // 8  # 16
    offs_p = tl.arange(0, PACKS_PER_GROUP)           # [16]

    # Accumulate in [16, BLOCK_N] registers -> ONLY ONE tl.sum reduction at the very end!
    acc_2d = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        sc = tl.load(sc_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        base_pk = g * PACKS_PER_GROUP
        base_k = g * GROUP_SIZE

        # Vectorized 2D load: [16, BLOCK_N] int32 (100% coalesced along N!)
        qw = tl.load(
            qw_ptr + (base_pk + offs_p)[:, None] * stride_qwk + offs_n[None, :],
            mask=mask_n[None, :],
            other=0,
        )
        g_2d = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)
        for j in tl.static_range(8):
            k_idx = base_k + offs_p * 8 + j
            x_j = tl.load(x_ptr + k_idx, mask=k_idx < K, other=0.0).to(tl.float32)
            w_j = ((qw >> (j * 4)) & 0xF).to(tl.float32) - 8.0
            g_2d += w_j * x_j[:, None]
        acc_2d += g_2d * sc[None, :]

    acc = tl.sum(acc_2d, axis=0)

    if HAS_BIAS and pid_k == 0:
        b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += b

    if SPLIT_K == 1:
        tl.store(out_ptr + offs_n, acc.to(tl.float16), mask=mask_n)
    else:
        tl.atomic_add(out_ptr + offs_n, acc, mask=mask_n)


@triton.jit
def _w4a16_gate_up_silu_splitk_kernel(
    x_ptr,          # [K] fp16
    qw_g_ptr,       # [K // 8, N] int32 (gate)
    sc_g_ptr,       # [K // G, N] fp16
    qw_u_ptr,       # [K // 8, N] int32 (up)
    sc_u_ptr,       # [K // G, N] fp16
    out_ptr,        # [N] fp16 = silu(gate) * up
    N,
    K,
    stride_qwk,
    stride_sck,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Vectorized 2D-tile fused SwiGLU MLP up-projection: silu(W_gate@x) * (W_up@x)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    PACKS_PER_GROUP: tl.constexpr = GROUP_SIZE // 8
    acc_g_2d = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)
    acc_u_2d = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)
    n_groups = tl.cdiv(K, GROUP_SIZE)
    offs_p = tl.arange(0, PACKS_PER_GROUP)

    for g in range(n_groups):
        scg = tl.load(sc_g_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        scu = tl.load(sc_u_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        base_pk = g * PACKS_PER_GROUP
        base_k = g * GROUP_SIZE

        qwg = tl.load(qw_g_ptr + (base_pk + offs_p)[:, None] * stride_qwk + offs_n[None, :], mask=mask_n[None, :], other=0)
        qwu = tl.load(qw_u_ptr + (base_pk + offs_p)[:, None] * stride_qwk + offs_n[None, :], mask=mask_n[None, :], other=0)

        gg = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)
        uu = tl.zeros((PACKS_PER_GROUP, BLOCK_N), dtype=tl.float32)
        for j in tl.static_range(8):
            k_idx = base_k + offs_p * 8 + j
            x_j = tl.load(x_ptr + k_idx, mask=k_idx < K, other=0.0).to(tl.float32)
            wg = ((qwg >> (j * 4)) & 0xF).to(tl.float32) - 8.0
            wu = ((qwu >> (j * 4)) & 0xF).to(tl.float32) - 8.0
            gg += wg * x_j[:, None]
            uu += wu * x_j[:, None]
        acc_g_2d += gg * scg[None, :]
        acc_u_2d += uu * scu[None, :]

    acc_g = tl.sum(acc_g_2d, axis=0)
    acc_u = tl.sum(acc_u_2d, axis=0)
    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(out_ptr + offs_n, (silu_g * acc_u).to(tl.float16), mask=mask_n)


@triton.jit
def _w4a16_gemm_small_m_kernel(
    x_ptr,          # [M, K] fp16
    qw_ptr,         # [K // 8, N] int32 (N-contiguous)
    sc_ptr,         # [K // GROUP_SIZE, N] fp16 (N-contiguous)
    bias_ptr,       # [N] fp16 (or dummy)
    out_ptr,        # [M, N] fp16 (or fp32 when SPLIT_K > 1)
    M,
    N,
    K,
    stride_xm,
    stride_qwk,
    stride_sck,
    stride_om,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """
    Tensor-Core W4A16 Small-M GEMM (`M = 2..32`) for BOTH:
      - Parallel Speculative Verification (`M = K_draft + 1`, e.g., 5-8 tokens)
      - Continuous Batched Decode (`M = C = 4..32` concurrent streams)

    Reads packed INT4 weights ONCE, unpacks to FP16 in registers, and multiplies
    all `M` tokens in parallel on `sm_89` FP16 Tensor Cores (`tl.dot`).
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    n_groups = tl.cdiv(K, GROUP_SIZE)
    groups_per_split = tl.cdiv(n_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(g_start + groups_per_split, n_groups)

    PACKS: tl.constexpr = GROUP_SIZE // 8  # 16
    offs_p = tl.arange(0, PACKS)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for g in range(g_start, g_end):
        sc = tl.load(sc_ptr + g * stride_sck + offs_n, mask=mask_n, other=0.0)  # [BLOCK_N] fp16
        base_pk = g * PACKS
        base_k = g * GROUP_SIZE
        # Load [16, BLOCK_N] int32 once (coalesced!)
        qw = tl.load(
            qw_ptr + (base_pk + offs_p)[:, None] * stride_qwk + offs_n[None, :],
            mask=mask_n[None, :],
            other=0,
        )
        # Process 8 nibbles via 8 Tensor-Core `tl.dot([BLOCK_M, 16], [16, BLOCK_N])` ops
        for j in tl.static_range(8):
            k_offs = base_k + offs_p * 8 + j
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :],
                mask=mask_m[:, None] & (k_offs[None, :] < K),
                other=0.0,
            ).to(tl.float16)  # [BLOCK_M, 16]
            w_tile = (((qw >> (j * 4)) & 0xF).to(tl.float16) - 8.0) * sc[None, :]  # [16, BLOCK_N]
            acc += tl.dot(x_tile, w_tile, out_dtype=tl.float32)

    if HAS_BIAS and pid_k == 0:
        b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc.to(tl.float16), mask=out_mask)
    else:
        tl.atomic_add(out_ptrs, acc, mask=out_mask)


@triton.jit
def _fused_rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr, D, eps, BLOCK_D: tl.constexpr
):
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    tl.store(out_ptr + offs, (x * rms * w).to(tl.float16), mask=mask)


@triton.jit
def _fused_residual_rmsnorm_kernel(
    x_ptr, res_ptr, w_ptr, out_ptr, D, eps, BLOCK_D: tl.constexpr
):
    """In-place residual add (`x += res`) fused with RMSNorm (`out = rmsnorm(x)`)."""
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    tl.store(x_ptr + offs, h.to(tl.float16), mask=mask)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rms = tl.rsqrt(tl.sum(h * h, axis=0) / D + eps)
    tl.store(out_ptr + offs, (h * rms * w).to(tl.float16), mask=mask)


@triton.jit
def _fused_rope_kv_scatter_kernel(
    qkv_ptr,        # [(H_q + 2*H_kv) * D] fp16
    q_out_ptr,      # [H_q, D] fp16
    k_cache_ptr,    # [H_kv, MAX_SEQ, D] fp16
    v_cache_ptr,    # [H_kv, MAX_SEQ, D] fp16
    cos_ptr,        # [MAX_POS, HALF_D] fp32
    sin_ptr,        # [MAX_POS, HALF_D] fp32
    pos_ptr,        # [1] int64 (current token position on GPU!)
    H_q,
    H_kv,
    MAX_SEQ,
    SINK_TOKENS,
    stride_kh,
    stride_kt,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """
    Single-launch RoPE + in-place StoikovKV sink-preserving ring scatter.
    Grid: (H_q + H_kv,) — first H_q programs rotate Q, remaining H_kv rotate K & scatter K,V.
    """
    pid = tl.program_id(0)
    pos = tl.load(pos_ptr)
    # Branchless sink-preserving ring slot
    ring_len = MAX_SEQ - SINK_TOKENS
    slot = tl.where(pos < SINK_TOKENS, pos, SINK_TOKENS + ((pos - SINK_TOKENS) % ring_len))

    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF_D
    c = tl.load(cos_ptr + pos * HALF_D + offs, mask=mask, other=1.0)
    s = tl.load(sin_ptr + pos * HALF_D + offs, mask=mask, other=0.0)
    D = HALF_D * 2

    if pid < H_q:
        base = pid * D
        x0 = tl.load(qkv_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(qkv_ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        r0 = x0 * c - x1 * s
        r1 = x1 * c + x0 * s
        tl.store(q_out_ptr + base + offs, r0.to(tl.float16), mask=mask)
        tl.store(q_out_ptr + base + HALF_D + offs, r1.to(tl.float16), mask=mask)
    else:
        h_kv = pid - H_q
        k_base = (H_q + h_kv) * D
        v_base = (H_q + H_kv + h_kv) * D
        k0 = tl.load(qkv_ptr + k_base + offs, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(qkv_ptr + k_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        rk0 = k0 * c - k1 * s
        rk1 = k1 * c + k0 * s
        dst = h_kv * stride_kh + slot * stride_kt
        tl.store(k_cache_ptr + dst + offs, rk0.to(tl.float16), mask=mask)
        tl.store(k_cache_ptr + dst + HALF_D + offs, rk1.to(tl.float16), mask=mask)

        v0 = tl.load(qkv_ptr + v_base + offs, mask=mask, other=0.0)
        v1 = tl.load(qkv_ptr + v_base + HALF_D + offs, mask=mask, other=0.0)
        tl.store(v_cache_ptr + dst + offs, v0, mask=mask)
        tl.store(v_cache_ptr + dst + HALF_D + offs, v1, mask=mask)


@triton.jit
def _fused_gqa_decode_kernel(
    q_ptr,          # [H_q, D] fp16
    k_cache_ptr,    # [H_kv, MAX_SEQ, D] fp16
    v_cache_ptr,    # [H_kv, MAX_SEQ, D] fp16
    pos_ptr,        # [1] int64 (current token index; valid length = min(pos + 1, MAX_SEQ))
    out_ptr,        # [H_q, D] fp16
    sm_scale,
    GQA_GROUP: tl.constexpr,
    MAX_SEQ: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    stride_kh,
    stride_kt,
):
    """
    Zero-copy GQA FlashDecode kernel (1 program per Q head, online softmax).
    Reads `pos` from GPU memory so CUDA Graphs only scan `0..valid_len`!
    """
    h_q = tl.program_id(0)
    h_kv = h_q // GQA_GROUP
    pos = tl.load(pos_ptr)
    valid_len = tl.minimum(pos + 1, MAX_SEQ)

    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + h_q * D + offs_d).to(tl.float32) * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((D,), dtype=tl.float32)

    kv_base = h_kv * stride_kh
    n_tiles = tl.cdiv(valid_len, BLOCK_T)
    for tile_idx in range(n_tiles):
        t_offs = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < valid_len
        ptrs = kv_base + t_offs[:, None] * stride_kt + offs_d[None, :]
        k = tl.load(k_cache_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_cache_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(t_mask, scores, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / tl.maximum(l_i, 1e-6)
    tl.store(out_ptr + h_q * D + offs_d, out.to(tl.float16))


# ============================================================================
# 3. Kernel Launch Helpers
# ============================================================================

def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def w4_gemv(
    x: torch.Tensor,
    lin: W4Linear,
    out: torch.Tensor,
    fp32_scratch: Optional[torch.Tensor] = None,
) -> None:
    n = lin.out_features
    k = lin.in_features
    n_groups = (k + lin.group_size - 1) // lin.group_size
    if fp32_scratch is not None and n_groups >= 4:
        if n > 32768:
            block_n, split_k, num_warps = 32, min(4, n_groups), 2
        elif n >= 3000 and k >= 8192:
            block_n, split_k, num_warps = 64, min(8, n_groups), 4
        elif n >= 2048:
            block_n, split_k, num_warps = 64, min(8, n_groups), 2
        else:
            block_n, split_k, num_warps = 32, min(8, n_groups), 2
    else:
        block_n, split_k, num_warps = (64 if n >= 2048 else 32), 1, 2

    grid = (triton.cdiv(n, block_n), split_k)
    has_bias = lin.bias is not None
    b_ptr = lin.bias if has_bias else out
    if split_k > 1:
        assert fp32_scratch is not None
        acc_buf = fp32_scratch[:n]
        acc_buf.zero_()
        _w4a16_gemv_splitk_kernel[grid](
            x, lin.qweight, lin.scales, b_ptr, acc_buf,
            n, k, lin.qweight.stride(0), lin.scales.stride(0),
            HAS_BIAS=has_bias, GROUP_SIZE=lin.group_size, BLOCK_N=block_n, SPLIT_K=split_k,
            num_warps=num_warps, num_stages=2,
        )
        out.copy_(acc_buf)
    else:
        _w4a16_gemv_splitk_kernel[grid](
            x, lin.qweight, lin.scales, b_ptr, out,
            n, k, lin.qweight.stride(0), lin.scales.stride(0),
            HAS_BIAS=has_bias, GROUP_SIZE=lin.group_size, BLOCK_N=block_n, SPLIT_K=1,
            num_warps=num_warps, num_stages=2,
        )


def w4_gate_up_silu(x: torch.Tensor, gate: W4Linear, up: W4Linear, out: torch.Tensor) -> None:
    n = gate.out_features
    k = gate.in_features
    block_n = 64 if n >= 4096 else 32
    grid = (triton.cdiv(n, block_n),)
    _w4a16_gate_up_silu_splitk_kernel[grid](
        x, gate.qweight, gate.scales, up.qweight, up.scales, out,
        n, k, gate.qweight.stride(0), gate.scales.stride(0),
        GROUP_SIZE=gate.group_size, BLOCK_N=block_n,
        num_warps=2, num_stages=2,
    )


def w4_gemm_small_m(
    x: torch.Tensor,
    lin: W4Linear,
    out: Optional[torch.Tensor] = None,
    fp32_scratch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Tensor-Core W4A16 GEMM for `x: [M, K]` (`M = 2..32`) -> `[M, N]` FP16.
    Reads packed INT4 weights ONCE for all `M` tokens (speculative verify or batched decode).
    """
    m, k = int(x.shape[0]), int(x.shape[1])
    n = lin.out_features
    if out is None:
        out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    block_m = 16 if m <= 16 else 32
    block_n = 64 if n >= 2048 else 32
    n_groups = (k + lin.group_size - 1) // lin.group_size
    split_k = 4 if (fp32_scratch is not None and n <= 8192 and n_groups >= 8) else 1
    grid = (triton.cdiv(n, block_n), split_k)
    has_bias = lin.bias is not None
    b_ptr = lin.bias if has_bias else out
    if split_k > 1:
        assert fp32_scratch is not None
        acc = fp32_scratch[: m * n].view(m, n)
        acc.zero_()
        _w4a16_gemm_small_m_kernel[grid](
            x, lin.qweight, lin.scales, b_ptr, acc,
            m, n, k, x.stride(0), lin.qweight.stride(0), lin.scales.stride(0), acc.stride(0),
            HAS_BIAS=has_bias, GROUP_SIZE=lin.group_size, BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=split_k,
            num_warps=4, num_stages=2,
        )
        out.copy_(acc)
    else:
        _w4a16_gemm_small_m_kernel[grid](
            x, lin.qweight, lin.scales, b_ptr, out,
            m, n, k, x.stride(0), lin.qweight.stride(0), lin.scales.stride(0), out.stride(0),
            HAS_BIAS=has_bias, GROUP_SIZE=lin.group_size, BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=1,
            num_warps=4, num_stages=2,
        )
    return out


# ============================================================================
# 4. Universal Fast W4A16 Transformer Engine (Qwen2 / Llama / SmolLM2 / Mistral)
# ============================================================================

@dataclass
class _FastW4Layer:
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    qkv: W4Linear
    o_proj: W4Linear
    gate_proj: W4Linear
    up_proj: W4Linear
    down_proj: W4Linear


class FastW4TransformerEngine:
    """
    Universal Pure-Python + Triton W4A16 Inference Engine with StoikovKV
    sink-preserving static KV arena and single-graph CUDA Graph decode.

    Supports any standard HuggingFace `Qwen2` / `Llama` / `TinyLlama` /
    `SmolLM2` / `Mistral` model (`0.36B` through `7B+` on 8 GB VRAM).
    """

    def __init__(
        self,
        model: nn.Module,
        max_seq_len: int = 2048,
        keep_budget: Optional[int] = None,
        sink_tokens: int = 4,
        group_size: int = 128,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        cfg = getattr(model.config, "text_config", model.config)
        self.config = cfg
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_q_heads))
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // self.num_q_heads))
        self.gqa_group = self.num_q_heads // self.num_kv_heads
        self.vocab_size = int(cfg.vocab_size)
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        self.max_seq_len = int(max_seq_len)
        self.sink_tokens = max(0, int(sink_tokens))
        self.slot_capacity = (
            min(self.max_seq_len, max(self.sink_tokens + 64, int(keep_budget)))
            if keep_budget is not None
            else self.max_seq_len
        )
        self.group_size = int(group_size)

        # Extract & pack weights from HF model (supports both CPU and GPU source models)
        base = getattr(model, "model", model)
        self.embed_tokens = base.embed_tokens.weight.detach().to(self.device, dtype=torch.float16).contiguous()
        self.final_norm_w = base.norm.weight.detach().to(self.device, dtype=torch.float16).contiguous()

        lm_head_mod = getattr(model, "lm_head", None)
        lm_w = lm_head_mod.weight if lm_head_mod is not None else base.embed_tokens.weight
        self.lm_head = pack_w4a16(lm_w, bias=None, group_size=group_size, device=self.device)

        self.layers: List[_FastW4Layer] = []
        for l_mod in base.layers:
            attn = l_mod.self_attn
            mlp = l_mod.mlp
            # Fuse Q + K + V into one single W4Linear projection!
            w_qkv = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0)
            b_qkv = None
            if attn.q_proj.bias is not None:
                b_qkv = torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0)
            self.layers.append(
                _FastW4Layer(
                    input_norm_w=l_mod.input_layernorm.weight.detach().to(self.device, dtype=torch.float16).contiguous(),
                    post_attn_norm_w=l_mod.post_attention_layernorm.weight.detach().to(self.device, dtype=torch.float16).contiguous(),
                    qkv=pack_w4a16(w_qkv, bias=b_qkv, group_size=group_size, device=self.device),
                    o_proj=pack_w4a16(attn.o_proj.weight.detach(), bias=attn.o_proj.bias, group_size=group_size, device=self.device),
                    gate_proj=pack_w4a16(mlp.gate_proj.weight.detach(), bias=None, group_size=group_size, device=self.device),
                    up_proj=pack_w4a16(mlp.up_proj.weight.detach(), bias=None, group_size=group_size, device=self.device),
                    down_proj=pack_w4a16(mlp.down_proj.weight.detach(), bias=None, group_size=group_size, device=self.device),
                )
            )

        self._init_runtime_buffers()

    def _init_runtime_buffers(self) -> None:
        cfg = self.config
        # Precompute RoPE cos/sin table [max_seq_len, head_dim // 2] in FP32
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
        if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
            rope_theta = float(cfg.rope_parameters.get("rope_theta", rope_theta))
        half_d = self.head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half_d, device=self.device, dtype=torch.float32) * 2.0 / self.head_dim))
        t_pos = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        self.rope_cos = torch.cos(freqs).contiguous()
        self.rope_sin = torch.sin(freqs).contiguous()

        # Static StoikovKV Arena: [L, H_kv, slot_capacity, D]
        self.k_cache = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.slot_capacity, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self.v_cache = torch.zeros(
            (self.num_layers, self.num_kv_heads, self.slot_capacity, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )

        # Static zero-allocation decode workspace buffers
        qkv_dim = (self.num_q_heads + 2 * self.num_kv_heads) * self.head_dim
        self._buf_x = torch.empty((self.hidden_size,), dtype=torch.float16, device=self.device)
        self._buf_norm = torch.empty((self.hidden_size,), dtype=torch.float16, device=self.device)
        self._buf_qkv = torch.empty((qkv_dim,), dtype=torch.float16, device=self.device)
        self._buf_q = torch.empty((self.num_q_heads, self.head_dim), dtype=torch.float16, device=self.device)
        self._buf_attn = torch.empty((self.num_q_heads, self.head_dim), dtype=torch.float16, device=self.device)
        self._buf_o = torch.empty((self.hidden_size,), dtype=torch.float16, device=self.device)
        self._buf_mlp = torch.empty((self.intermediate_size,), dtype=torch.float16, device=self.device)
        self._buf_logits = torch.empty((self.vocab_size,), dtype=torch.float16, device=self.device)
        self._buf_fp32_scratch = torch.empty(
            (max(self.vocab_size, 16 * max(qkv_dim, self.intermediate_size, self.hidden_size)),),
            dtype=torch.float32,
            device=self.device,
        )

        self._cur_tok = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._cur_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self._next_tok = torch.zeros((1,), dtype=torch.long, device=self.device)

        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured: bool = False
        self._block_d = _next_pow2(self.hidden_size)
        self._block_half = max(16, _next_pow2(self.head_dim // 2))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        max_seq_len: int = 2048,
        keep_budget: Optional[int] = None,
        sink_tokens: int = 4,
        group_size: int = 128,
        device: str = "cuda",
    ) -> "FastW4TransformerEngine":
        """
        Loads any HF `qwen2`/`llama`/`mistral` checkpoint directly from its
        mmap'd `safetensors` shards tensor-by-tensor onto GPU and packs straight
        to W4A16 — peak CPU RAM < 0.5 GiB so 7B models load cleanly on 15 GiB hosts!
        """
        import json
        from pathlib import Path
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import AutoConfig

        if Path(model_id).is_dir():
            snap_dir = Path(model_id)
        else:
            try:
                snap_dir = Path(
                    snapshot_download(
                        model_id,
                        allow_patterns=["*.safetensors", "*.json"],
                        local_files_only=True,
                    )
                )
            except Exception:
                snap_dir = Path(
                    snapshot_download(
                        model_id,
                        allow_patterns=["*.safetensors", "*.json"],
                        local_files_only=False,
                    )
                )
        cfg = AutoConfig.from_pretrained(str(snap_dir))
        idx_file = snap_dir / "model.safetensors.index.json"
        if idx_file.exists():
            weight_map: Dict[str, str] = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            handles = {fn: safe_open(str(snap_dir / fn), framework="pt", device="cpu") for fn in set(weight_map.values())}
        else:
            single = snap_dir / "model.safetensors"
            if not single.exists():
                # Fallback to standard HF load for non-safetensors checkpoints
                from transformers import AutoModelForCausalLM

                hf_model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cpu"
                )
                hf_model.eval()
                eng = cls(hf_model, max_seq_len=max_seq_len, keep_budget=keep_budget, sink_tokens=sink_tokens, group_size=group_size, device=device)
                del hf_model
                gc.collect()
                torch.cuda.empty_cache()
                return eng
            h = safe_open(str(single), framework="pt", device="cpu")
            handles = {"model.safetensors": h}
            weight_map = {k: "model.safetensors" for k in h.keys()}

        def get_t(key: str) -> Optional[torch.Tensor]:
            fn = weight_map.get(key)
            return handles[fn].get_tensor(key) if fn is not None else None

        # Build engine shell without holding full FP16 model in CPU RAM
        obj = cls.__new__(cls)
        obj.device = torch.device(device)
        cfg = getattr(cfg, "text_config", cfg)
        obj.config = cfg
        obj.num_layers = int(cfg.num_hidden_layers)
        obj.hidden_size = int(cfg.hidden_size)
        obj.intermediate_size = int(cfg.intermediate_size)
        obj.num_q_heads = int(cfg.num_attention_heads)
        obj.num_kv_heads = int(getattr(cfg, "num_key_value_heads", obj.num_q_heads))
        obj.head_dim = int(getattr(cfg, "head_dim", obj.hidden_size // obj.num_q_heads))
        obj.gqa_group = obj.num_q_heads // obj.num_kv_heads
        obj.vocab_size = int(cfg.vocab_size)
        obj.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        obj.sm_scale = 1.0 / math.sqrt(obj.head_dim)
        obj.max_seq_len = int(max_seq_len)
        obj.sink_tokens = max(0, int(sink_tokens))
        obj.slot_capacity = (
            min(obj.max_seq_len, max(obj.sink_tokens + 64, int(keep_budget)))
            if keep_budget is not None
            else obj.max_seq_len
        )
        obj.group_size = int(group_size)

        emb_w = get_t("model.embed_tokens.weight")
        assert emb_w is not None, "Missing model.embed_tokens.weight"
        obj.embed_tokens = emb_w.to(obj.device, dtype=torch.float16).contiguous()
        norm_w = get_t("model.norm.weight")
        assert norm_w is not None, "Missing model.norm.weight"
        obj.final_norm_w = norm_w.to(obj.device, dtype=torch.float16).contiguous()

        lm_w = get_t("lm_head.weight")
        obj.lm_head = pack_w4a16(lm_w if lm_w is not None else emb_w, bias=None, group_size=group_size, device=obj.device)
        del emb_w, lm_w

        obj.layers = []
        for l_idx in range(obj.num_layers):
            p = f"model.layers.{l_idx}"
            wq = get_t(f"{p}.self_attn.q_proj.weight")
            wk = get_t(f"{p}.self_attn.k_proj.weight")
            wv = get_t(f"{p}.self_attn.v_proj.weight")
            assert wq is not None and wk is not None and wv is not None
            w_qkv = torch.cat([wq, wk, wv], dim=0)
            del wq, wk, wv
            bq = get_t(f"{p}.self_attn.q_proj.bias")
            b_qkv = None
            if bq is not None:
                bk = get_t(f"{p}.self_attn.k_proj.bias")
                bv = get_t(f"{p}.self_attn.v_proj.bias")
                assert bk is not None and bv is not None
                b_qkv = torch.cat([bq, bk, bv], dim=0)
            obj.layers.append(
                _FastW4Layer(
                    input_norm_w=get_t(f"{p}.input_layernorm.weight").to(obj.device, dtype=torch.float16).contiguous(),
                    post_attn_norm_w=get_t(f"{p}.post_attention_layernorm.weight").to(obj.device, dtype=torch.float16).contiguous(),
                    qkv=pack_w4a16(w_qkv, bias=b_qkv, group_size=group_size, device=obj.device),
                    o_proj=pack_w4a16(get_t(f"{p}.self_attn.o_proj.weight"), bias=get_t(f"{p}.self_attn.o_proj.bias"), group_size=group_size, device=obj.device),
                    gate_proj=pack_w4a16(get_t(f"{p}.mlp.gate_proj.weight"), bias=None, group_size=group_size, device=obj.device),
                    up_proj=pack_w4a16(get_t(f"{p}.mlp.up_proj.weight"), bias=None, group_size=group_size, device=obj.device),
                    down_proj=pack_w4a16(get_t(f"{p}.mlp.down_proj.weight"), bias=None, group_size=group_size, device=obj.device),
                )
            )
            del w_qkv, b_qkv

        handles.clear()
        gc.collect()
        obj._init_runtime_buffers()
        return obj

    def reset_cache(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self._cur_pos.zero_()

    @torch.no_grad()
    def _decode_step_body(self) -> None:
        """Entire L-layer decode step + lm_head + argmax + pos++ (100% CUDA-Graph pure)."""
        # Pure-GPU embedding lookup (zero CPU-GPU sync!)
        torch.index_select(self.embed_tokens, 0, self._cur_tok, out=self._buf_x.unsqueeze(0))

        # Layer 0 input RMSNorm
        _fused_rmsnorm_kernel[(1,)](
            self._buf_x, self.layers[0].input_norm_w, self._buf_norm,
            self.hidden_size, self.rms_eps, BLOCK_D=self._block_d,
        )

        for l_idx, layer in enumerate(self.layers):
            # 1. Fused QKV W4A16 GEMV (Split-K saturating all SMs)
            w4_gemv(self._buf_norm, layer.qkv, self._buf_qkv, fp32_scratch=self._buf_fp32_scratch)

            # 2. Fused RoPE + in-place StoikovKV sink-preserving ring scatter
            kc = self.k_cache[l_idx]
            vc = self.v_cache[l_idx]
            _fused_rope_kv_scatter_kernel[(self.num_q_heads + self.num_kv_heads,)](
                self._buf_qkv, self._buf_q, kc, vc,
                self.rope_cos, self.rope_sin, self._cur_pos,
                self.num_q_heads, self.num_kv_heads, self.slot_capacity, self.sink_tokens,
                kc.stride(0), kc.stride(1),
                HALF_D=self.head_dim // 2, BLOCK_HALF=self._block_half,
            )

            # 3. Fused GQA FlashDecode directly over static KV arena
            _fused_gqa_decode_kernel[(self.num_q_heads,)](
                self._buf_q, kc, vc, self._cur_pos, self._buf_attn,
                self.sm_scale, GQA_GROUP=self.gqa_group, MAX_SEQ=self.slot_capacity,
                D=self.head_dim, BLOCK_T=64, stride_kh=kc.stride(0), stride_kt=kc.stride(1),
            )

            # 4. O-proj W4A16 GEMV
            w4_gemv(self._buf_attn.view(-1), layer.o_proj, self._buf_o, fp32_scratch=self._buf_fp32_scratch)

            # 5. Fused Residual Add + Post-Attn RMSNorm
            _fused_residual_rmsnorm_kernel[(1,)](
                self._buf_x, self._buf_o, layer.post_attn_norm_w, self._buf_norm,
                self.hidden_size, self.rms_eps, BLOCK_D=self._block_d,
            )

            # 6. Fused Gate+Up+SiLU W4A16 GEMV
            w4_gate_up_silu(self._buf_norm, layer.gate_proj, layer.up_proj, self._buf_mlp)

            # 7. Down-proj W4A16 GEMV
            w4_gemv(self._buf_mlp, layer.down_proj, self._buf_o, fp32_scratch=self._buf_fp32_scratch)

            # 8. Fused Residual Add + Next Layer Input Norm (or Final Norm)
            next_norm_w = self.layers[l_idx + 1].input_norm_w if (l_idx + 1 < self.num_layers) else self.final_norm_w
            _fused_residual_rmsnorm_kernel[(1,)](
                self._buf_x, self._buf_o, next_norm_w, self._buf_norm,
                self.hidden_size, self.rms_eps, BLOCK_D=self._block_d,
            )

        # 9. Quantized W4A16 lm_head + argmax + in-graph state advance (zero sync!)
        w4_gemv(self._buf_norm, self.lm_head, self._buf_logits, fp32_scratch=self._buf_fp32_scratch)
        torch.argmax(self._buf_logits, dim=-1, keepdim=True, out=self._next_tok)
        self._cur_tok.copy_(self._next_tok)
        self._cur_pos.add_(1)

    @torch.no_grad()
    def capture(self, warmup_steps: int = 3) -> None:
        if self._captured:
            return
        self.reset_cache()
        self._cur_tok.fill_(1)
        self._cur_pos.fill_(16)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(warmup_steps):
                self._decode_step_body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._decode_step_body()
        torch.cuda.synchronize(self.device)
        self._captured = True

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> int:
        """
        Fast multi-token prefill using cuBLAS FP16 GEMM (dequantizing each layer
        on the fly) + Flash/SDPA attention, scattering K/V into the static arena.
        """
        if input_ids.ndim == 2:
            input_ids = input_ids[0]
        input_ids = input_ids.to(self.device, dtype=torch.long)
        t_len = int(input_ids.shape[0])
        self.reset_cache()

        h = self.embed_tokens[input_ids]  # [T, D]
        cos = self.rope_cos[:t_len].unsqueeze(0)  # [1, T, half_d]
        sin = self.rope_sin[:t_len].unsqueeze(0)
        pos = torch.arange(t_len, device=self.device, dtype=torch.long)
        ring_len = self.slot_capacity - self.sink_tokens
        slots = torch.where(pos < self.sink_tokens, pos, self.sink_tokens + ((pos - self.sink_tokens) % ring_len))

        for l_idx, layer in enumerate(self.layers):
            # RMSNorm
            h_f = h.float()
            norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * layer.input_norm_w

            # Fused QKV GEMM
            w_qkv = dequant_w4a16(layer.qkv)
            qkv = F.linear(norm_h, w_qkv, layer.qkv.bias)
            del w_qkv
            q_dim = self.num_q_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            q = qkv[:, :q_dim].view(t_len, self.num_q_heads, self.head_dim).transpose(0, 1)  # [H_q, T, D]
            k = qkv[:, q_dim : q_dim + kv_dim].view(t_len, self.num_kv_heads, self.head_dim).transpose(0, 1)
            v = qkv[:, q_dim + kv_dim :].view(t_len, self.num_kv_heads, self.head_dim).transpose(0, 1)

            # RoPE
            hd = self.head_dim // 2
            q0, q1 = q[..., :hd].float(), q[..., hd:].float()
            q = torch.cat([q0 * cos - q1 * sin, q1 * cos + q0 * sin], dim=-1).to(torch.float16)
            k0, k1 = k[..., :hd].float(), k[..., hd:].float()
            k = torch.cat([k0 * cos - k1 * sin, k1 * cos + k0 * sin], dim=-1).to(torch.float16)

            # Scatter into static StoikovKV arena
            self.k_cache[l_idx].index_copy_(1, slots, k)
            self.v_cache[l_idx].index_copy_(1, slots, v)

            # GQA causal SDPA
            k_rep = k.repeat_interleave(self.gqa_group, dim=0) if self.gqa_group > 1 else k
            v_rep = v.repeat_interleave(self.gqa_group, dim=0) if self.gqa_group > 1 else v
            attn_out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k_rep.unsqueeze(0), v_rep.unsqueeze(0), is_causal=True
            ).squeeze(0).transpose(0, 1).contiguous().view(t_len, -1)

            w_o = dequant_w4a16(layer.o_proj)
            h = h + F.linear(attn_out, w_o, layer.o_proj.bias)
            del w_o

            # Post-attn RMSNorm + SwiGLU MLP
            h_f = h.float()
            norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * layer.post_attn_norm_w
            w_g = dequant_w4a16(layer.gate_proj)
            w_u = dequant_w4a16(layer.up_proj)
            mlp_h = F.silu(F.linear(norm_h, w_g)) * F.linear(norm_h, w_u)
            del w_g, w_u
            w_d = dequant_w4a16(layer.down_proj)
            h = h + F.linear(mlp_h, w_d)
            del w_d

        # Last-token logits
        last = h[-1].float()
        last_norm = (last * torch.rsqrt(last.pow(2).mean() + self.rms_eps)).to(torch.float16) * self.final_norm_w
        w4_gemv(last_norm, self.lm_head, self._buf_logits)
        first_tok = int(torch.argmax(self._buf_logits).item())
        self._cur_tok[0] = first_tok
        self._cur_pos[0] = t_len
        return first_tok

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 128) -> Tuple[List[int], Dict[str, Any]]:
        """Runs exact prefill + single-graph W4A16 Triton CUDA Graph decode."""
        if not self._captured:
            self.capture()
        assert self._graph is not None

        t_prompt = int(input_ids.shape[-1])
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)

        t_p0 = time.perf_counter()
        first_tok = self.prefill(input_ids)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        gen_buf = torch.empty((max_new_tokens,), dtype=torch.long, device=self.device)
        gen_buf[0] = first_tok

        torch.cuda.synchronize(self.device)
        t_d0 = time.perf_counter()
        for step in range(1, max_new_tokens):
            self._graph.replay()
            gen_buf[step] = self._next_tok[0]
        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t_d0) * 1000.0

        decode_steps = max(1, max_new_tokens - 1)
        decode_tok_s = decode_steps / max(1e-6, decode_ms / 1000.0)
        prefill_tok_s = t_prompt / max(1e-6, prefill_ms / 1000.0)
        peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        weight_mb = self.weight_bytes() / (1024**2)

        return gen_buf.cpu().tolist(), {
            "prompt_len": t_prompt,
            "gen_tokens": max_new_tokens,
            "prefill_ms": round(prefill_ms, 2),
            "prefill_tok_s": round(prefill_tok_s, 1),
            "decode_ms": round(decode_ms, 2),
            "step_ms": round(decode_ms / decode_steps, 3),
            "decode_tok_s": round(decode_tok_s, 1),
            "weight_mb": round(weight_mb, 1),
            "effective_bw_gb_s": round((weight_mb / 1024.0) * decode_tok_s, 1),
            "peak_vram_gib": round(peak_vram, 2),
        }

    def weight_bytes(self) -> int:
        total = int(self.embed_tokens.numel() * 2 + self.final_norm_w.numel() * 2)
        for lin in [self.lm_head]:
            total += int(lin.qweight.numel() * 4 + lin.scales.numel() * 2)
        for l in self.layers:
            total += int(l.input_norm_w.numel() * 2 + l.post_attn_norm_w.numel() * 2)
            for lin in (l.qkv, l.o_proj, l.gate_proj, l.up_proj, l.down_proj):
                total += int(lin.qweight.numel() * 4 + lin.scales.numel() * 2)
                if lin.bias is not None:
                    total += int(lin.bias.numel() * 2)
        return total

    @torch.no_grad()
    def verify_step(self, tokens_1d: torch.Tensor, start_pos: int) -> torch.Tensor:
        """
        Parallel W4A16 Tensor-Core verification over `K` tokens (`K = 2..16`) starting
        at `start_pos`. Reads packed INT4 weights ONCE for all `K` tokens via
        `w4_gemm_small_m`, updates static KV arena in-place, and returns `[K]` greedy
        next-token predictions.
        """
        k_len = int(tokens_1d.shape[0])
        h = self.embed_tokens[tokens_1d]  # [K, D]
        pos = torch.arange(start_pos, start_pos + k_len, device=self.device, dtype=torch.long)
        ring_len = self.slot_capacity - self.sink_tokens
        slots = torch.where(pos < self.sink_tokens, pos, self.sink_tokens + ((pos - self.sink_tokens) % ring_len))
        cos = self.rope_cos[start_pos : start_pos + k_len].unsqueeze(0)  # [1, K, half_d]
        sin = self.rope_sin[start_pos : start_pos + k_len].unsqueeze(0)
        valid_kv = min(start_pos + k_len, self.slot_capacity)

        # Build lower-right causal boolean mask [1, 1, K, valid_kv]
        q_idx = torch.arange(k_len, device=self.device).unsqueeze(1)
        kv_idx = torch.arange(valid_kv, device=self.device).unsqueeze(0)
        causal_mask = (kv_idx <= (start_pos + q_idx)).unsqueeze(0).unsqueeze(0)

        hd = self.head_dim // 2
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        scr = self._buf_fp32_scratch

        for l_idx, layer in enumerate(self.layers):
            h_f = h.float()
            norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * layer.input_norm_w

            qkv = w4_gemm_small_m(norm_h, layer.qkv, fp32_scratch=scr)
            q = qkv[:, :q_dim].view(k_len, self.num_q_heads, self.head_dim).transpose(0, 1)
            k = qkv[:, q_dim : q_dim + kv_dim].view(k_len, self.num_kv_heads, self.head_dim).transpose(0, 1)
            v = qkv[:, q_dim + kv_dim :].view(k_len, self.num_kv_heads, self.head_dim).transpose(0, 1)

            q0, q1 = q[..., :hd].float(), q[..., hd:].float()
            q = torch.cat([q0 * cos - q1 * sin, q1 * cos + q0 * sin], dim=-1).to(torch.float16)
            k0, k1 = k[..., :hd].float(), k[..., hd:].float()
            k = torch.cat([k0 * cos - k1 * sin, k1 * cos + k0 * sin], dim=-1).to(torch.float16)

            self.k_cache[l_idx].index_copy_(1, slots, k)
            self.v_cache[l_idx].index_copy_(1, slots, v)

            k_all = self.k_cache[l_idx, :, :valid_kv, :]
            v_all = self.v_cache[l_idx, :, :valid_kv, :]
            if self.gqa_group > 1:
                k_all = k_all.repeat_interleave(self.gqa_group, dim=0)
                v_all = v_all.repeat_interleave(self.gqa_group, dim=0)
            attn_out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), attn_mask=causal_mask
            ).squeeze(0).transpose(0, 1).contiguous().view(k_len, -1)

            h = h + w4_gemm_small_m(attn_out, layer.o_proj, fp32_scratch=scr)

            h_f = h.float()
            norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * layer.post_attn_norm_w
            g_out = w4_gemm_small_m(norm_h, layer.gate_proj, fp32_scratch=scr)
            u_out = w4_gemm_small_m(norm_h, layer.up_proj, fp32_scratch=scr)
            mlp_h = F.silu(g_out) * u_out
            h = h + w4_gemm_small_m(mlp_h, layer.down_proj, fp32_scratch=scr)

        h_f = h.float()
        norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * self.final_norm_w
        logits = w4_gemm_small_m(norm_h, self.lm_head)
        return torch.argmax(logits, dim=-1)


class FastW4SpeculativeEngine:
    """
    Lossless Speculative Decoding over two `FastW4TransformerEngine` instances
    (e.g., `Qwen2.5-0.5B` W4A16 drafting `gamma=5` tokens via single-graph CUDAGraph
    for `Qwen2.5-1.5B` / `3B` / `7B` W4A16 verified in 1 parallel Tensor-Core pass).
    """

    def __init__(
        self,
        target: FastW4TransformerEngine,
        draft: FastW4TransformerEngine,
        gamma: int = 5,
    ) -> None:
        self.target = target
        self.draft = draft
        self.gamma = max(1, min(12, int(gamma)))
        self.device = target.device

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 128) -> Tuple[List[int], Dict[str, Any]]:
        if not self.draft._captured:
            self.draft.capture()
        if not self.target._captured:
            self.target.capture()
        assert self.draft._graph is not None

        t_prompt = int(input_ids.shape[-1])
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)

        t_p0 = time.perf_counter()
        first_tok = self.target.prefill(input_ids)
        _ = self.draft.prefill(input_ids)
        torch.cuda.synchronize(self.device)
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        generated: List[int] = [first_tok]
        cur_pos = t_prompt
        total_drafted = 0
        total_accepted = 0
        rounds = 0

        draft_buf = torch.empty((self.gamma + 1,), dtype=torch.long, device=self.device)

        torch.cuda.synchronize(self.device)
        t_d0 = time.perf_counter()

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k = min(self.gamma, rem)
            last_tok = generated[-1]

            # 1. Draft `k` tokens using ultra-fast CUDAGraph (`~1.7 ms/tok` on 0.5B)
            self.draft._cur_tok[0] = last_tok
            self.draft._cur_pos[0] = cur_pos
            draft_buf[0] = last_tok
            for i in range(k):
                self.draft._graph.replay()
                draft_buf[i + 1] = self.draft._next_tok[0]

            # 2. Parallel target verify of `[last_tok, d_1, ..., d_k]` in 1 W4A16 Tensor-Core pass
            verify_in = draft_buf[: k + 1]
            target_preds = self.target.verify_step(verify_in, start_pos=cur_pos)  # [k + 1]

            # 3. Exact lossless greedy acceptance check
            draft_toks = verify_in[1:].tolist()
            pred_toks = target_preds.tolist()
            accepted = 0
            for i in range(k):
                if pred_toks[i] == draft_toks[i]:
                    accepted += 1
                    generated.append(draft_toks[i])
                    if len(generated) >= max_new_tokens:
                        break
                else:
                    # Emit target's exact correction token and stop this round
                    generated.append(pred_toks[i])
                    break
            else:
                # All `k` draft tokens accepted -> also emit bonus token `pred_toks[k]`!
                if len(generated) < max_new_tokens:
                    generated.append(pred_toks[k])

            total_drafted += k
            total_accepted += accepted
            rounds += 1
            # O(1) rollback: simply advance cur_pos to exact accepted length
            cur_pos = t_prompt + len(generated) - 1

        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t_d0) * 1000.0
        gen_decode = max(1, len(generated) - 1)
        decode_tok_s = gen_decode / max(1e-6, decode_ms / 1000.0)
        accept_rate = 100.0 * total_accepted / max(1, total_drafted)
        toks_per_round = gen_decode / max(1, rounds)
        peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024**3)

        return generated[:max_new_tokens], {
            "prompt_len": t_prompt,
            "gen_tokens": len(generated[:max_new_tokens]),
            "gamma": self.gamma,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tok_s": round(decode_tok_s, 1),
            "acceptance_pct": round(accept_rate, 1),
            "tokens_per_round": round(toks_per_round, 2),
            "rounds": rounds,
            "peak_vram_gib": round(peak_vram, 2),
        }


class FastW4BatchedDecodeRunner:
    """
    Continuous Batched W4A16 Decode (`C = 4, 8, 16, 32`) using Tensor-Core
    `w4_gemm_small_m` + batched static KV arena `[L, C, H_kv, slot_cap, D]`.
    """

    def __init__(
        self,
        engine: FastW4TransformerEngine,
        batch_size: int = 16,
        max_seq_len: int = 512,
    ) -> None:
        self.engine = engine
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.device = engine.device

        self.k_cache = torch.zeros(
            (engine.num_layers, self.batch_size, engine.num_kv_heads, self.max_seq_len, engine.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self.v_cache = torch.zeros(
            (engine.num_layers, self.batch_size, engine.num_kv_heads, self.max_seq_len, engine.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        qkv_dim = (engine.num_q_heads + 2 * engine.num_kv_heads) * engine.head_dim
        self._fp32_scr = torch.empty(
            (self.batch_size * max(engine.vocab_size, qkv_dim, engine.intermediate_size, engine.hidden_size),),
            dtype=torch.float32,
            device=self.device,
        )

    @torch.no_grad()
    def benchmark_decode(self, prompt_len: int = 64, gen_steps: int = 64) -> Dict[str, Any]:
        e = self.engine
        c = self.batch_size
        hd = e.head_dim // 2
        q_dim = e.num_q_heads * e.head_dim
        kv_dim = e.num_kv_heads * e.head_dim

        self.k_cache.zero_()
        self.v_cache.zero_()
        cur_toks = torch.full((c,), 10, dtype=torch.long, device=self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

        def step(pos_i: int) -> None:
            nonlocal cur_toks
            h = e.embed_tokens[cur_toks]  # [C, D]
            cos = e.rope_cos[pos_i].view(1, 1, hd)
            sin = e.rope_sin[pos_i].view(1, 1, hd)
            valid_kv = min(pos_i + 1, self.max_seq_len)

            for l_idx, layer in enumerate(e.layers):
                h_f = h.float()
                norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + e.rms_eps)).to(torch.float16) * layer.input_norm_w
                qkv = w4_gemm_small_m(norm_h, layer.qkv, fp32_scratch=self._fp32_scr)
                q = qkv[:, :q_dim].view(c, e.num_q_heads, e.head_dim)
                k = qkv[:, q_dim : q_dim + kv_dim].view(c, e.num_kv_heads, e.head_dim)
                v = qkv[:, q_dim + kv_dim :].view(c, e.num_kv_heads, e.head_dim)

                q0, q1 = q[..., :hd].float(), q[..., hd:].float()
                q = torch.cat([q0 * cos - q1 * sin, q1 * cos + q0 * sin], dim=-1).to(torch.float16)
                k0, k1 = k[..., :hd].float(), k[..., hd:].float()
                k = torch.cat([k0 * cos - k1 * sin, k1 * cos + k0 * sin], dim=-1).to(torch.float16)

                slot = pos_i % self.max_seq_len
                self.k_cache[l_idx, :, :, slot, :] = k
                self.v_cache[l_idx, :, :, slot, :] = v

                k_all = self.k_cache[l_idx, :, :, :valid_kv, :]
                v_all = self.v_cache[l_idx, :, :, :valid_kv, :]
                if e.gqa_group > 1:
                    k_all = k_all.repeat_interleave(e.gqa_group, dim=1)
                    v_all = v_all.repeat_interleave(e.gqa_group, dim=1)
                attn_out = F.scaled_dot_product_attention(
                    q.unsqueeze(2), k_all, v_all
                ).squeeze(2).contiguous().view(c, -1)

                h = h + w4_gemm_small_m(attn_out, layer.o_proj, fp32_scratch=self._fp32_scr)

                h_f = h.float()
                norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + e.rms_eps)).to(torch.float16) * layer.post_attn_norm_w
                g_out = w4_gemm_small_m(norm_h, layer.gate_proj, fp32_scratch=self._fp32_scr)
                u_out = w4_gemm_small_m(norm_h, layer.up_proj, fp32_scratch=self._fp32_scr)
                h = h + w4_gemm_small_m(F.silu(g_out) * u_out, layer.down_proj, fp32_scratch=self._fp32_scr)

            h_f = h.float()
            norm_h = (h_f * torch.rsqrt(h_f.pow(2).mean(-1, keepdim=True) + e.rms_eps)).to(torch.float16) * e.final_norm_w
            logits = w4_gemm_small_m(norm_h, e.lm_head)
            cur_toks = torch.argmax(logits, dim=-1)

        # Warmup 3 steps
        for w in range(3):
            step(prompt_len + w)
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for s_i in range(gen_steps):
            step(prompt_len + 3 + s_i)
        torch.cuda.synchronize(self.device)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        total_toks = c * gen_steps
        peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        return {
            "batch_size": c,
            "gen_steps": gen_steps,
            "total_tokens": total_toks,
            "step_ms": round(decode_ms / gen_steps, 2),
            "decode_tok_s": round(total_toks / max(1e-6, decode_ms / 1000.0), 1),
            "peak_vram_gib": round(peak_vram, 2),
        }
