"""Option A (v4): Fused Triton Ragged GQA FlashDecoding + CUDA Graph Qwen2.5 Engine.

Eliminates ALL remaining decode bottlenecks identified against vLLM:
1. Fused Triton KV Slab Write kernel (``_triton_slab_kv_write_kernel``): writes both K and V
   in a single vectorized kernel (zero PyTorch scatter overhead).
2. Fused Triton Ragged-Length GQA FlashDecoding kernel (``_triton_ragged_gqa_flash_decode_kernel``):
   - Reads ``kv_lens[b]`` directly on GPU (zero 4D boolean ``attn_mask``, zero ``.item()`` CPU sync).
   - Shares each K/V tile in SRAM across all ``G = H_q // H_kv`` query heads (6x less KV HBM traffic!).
   - Online FlashAttention softmax in registers (zero HBM score matrix materialization).
3. Bucketed CUDA Graph capture (``B in {1, 2, 4, 8, 12, 16, 24}``): replays the entire 28-layer
   decode + RMSNorm + fused QKV/SwiGLU + Triton FlashDecoding + lm_head + argmax in ONE GPU launch!
4. Pre-allocated unified GPU KV slab with O(1) swap-and-pop slot compaction + StoikovKV
   compressed prefix bank (~85% KV savings).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


# ---------------------------------------------------------------------------
# Fused Triton Kernels (100% CUDA-Graph Safe, Zero CPU Syncs)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_slab_kv_write_kernel(
        k_new_ptr,
        v_new_ptr,
        k_slab_ptr,
        v_slab_ptr,
        write_pos_ptr,
        stride_kn_b,
        stride_kn_h,
        stride_slab_b,
        stride_slab_h,
        stride_slab_t,
        MAX_CAP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Write K and V for (b, h_kv) directly into slab[b, h_kv, write_pos[b], :]."""
        b = tl.program_id(0)
        h = tl.program_id(1)
        pos = tl.load(write_pos_ptr + b)
        pos = tl.minimum(pos, MAX_CAP - 1)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM

        src_off = b * stride_kn_b + h * stride_kn_h + offs_d
        dst_off = b * stride_slab_b + h * stride_slab_h + pos * stride_slab_t + offs_d

        k_val = tl.load(k_new_ptr + src_off, mask=d_mask, other=0.0)
        v_val = tl.load(v_new_ptr + src_off, mask=d_mask, other=0.0)
        tl.store(k_slab_ptr + dst_off, k_val, mask=d_mask)
        tl.store(v_slab_ptr + dst_off, v_val, mask=d_mask)

    @triton.jit
    def _triton_ragged_gqa_flash_decode_kernel(
        q_ptr,
        k_slab_ptr,
        v_slab_ptr,
        kv_lens_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_slab_b,
        stride_slab_h,
        stride_slab_t,
        stride_ob,
        stride_oh,
        sm_scale,
        softcap,
        window_size,
        G_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
    ):
        """Ragged-length GQA FlashDecoding in SRAM with zero boolean mask & zero HBM scores.

        Supports arbitrary (including non-power-of-2) ``HEAD_DIM`` via ``BLOCK_D`` masking,
        optional Gemma-2/3 ``logit_softcap`` (``HAS_SOFTCAP``), and optional Mistral/Gemma
        sliding-window attention (``HAS_WINDOW``).
        """
        b = tl.program_id(0)
        h_kv = tl.program_id(1)
        seq_len = tl.load(kv_lens_ptr + b)

        offs_g = tl.arange(0, BLOCK_G)
        offs_d = tl.arange(0, BLOCK_D)
        g_mask = offs_g < G_SIZE
        d_mask = offs_d < HEAD_DIM
        gd_mask = g_mask[:, None] & d_mask[None, :]

        h_q_base = h_kv * G_SIZE
        q_ptrs = q_ptr + b * stride_qb + (h_q_base + offs_g[:, None]) * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=gd_mask, other=0.0).to(tl.float32)  # [BLOCK_G, BLOCK_D]

        m_i = tl.full([BLOCK_G], -1.0e9, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

        k_base = k_slab_ptr + b * stride_slab_b + h_kv * stride_slab_h
        v_base = v_slab_ptr + b * stride_slab_b + h_kv * stride_slab_h

        win_start = tl.maximum(0, seq_len - window_size) if HAS_WINDOW else 0
        t_start = win_start
        while t_start < seq_len:
            offs_t = t_start + tl.arange(0, BLOCK_T)
            t_mask = offs_t < seq_len
            td_mask = t_mask[:, None] & d_mask[None, :]

            k_tile = tl.load(
                k_base + offs_t[:, None] * stride_slab_t + offs_d[None, :],
                mask=td_mask,
                other=0.0,
            ).to(tl.float32)  # [BLOCK_T, BLOCK_D]
            v_tile = tl.load(
                v_base + offs_t[:, None] * stride_slab_t + offs_d[None, :],
                mask=td_mask,
                other=0.0,
            ).to(tl.float32)  # [BLOCK_T, BLOCK_D]

            # [BLOCK_G, BLOCK_T] dot product in registers
            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False) * sm_scale
            if HAS_SOFTCAP:
                x_cap = tl.minimum(tl.maximum(qk / softcap, -20.0), 20.0)
                e2x = tl.exp(2.0 * x_cap)
                qk = softcap * ((e2x - 1.0) / (e2x + 1.0))
            qk = tl.where(t_mask[None, :], qk, -1.0e9)

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(t_mask[None, :], p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v_tile, allow_tf32=False)
            m_i = m_new
            t_start += BLOCK_T

        out = acc / tl.maximum(l_i[:, None], 1e-6)
        out_ptrs = out_ptr + b * stride_ob + (h_q_base + offs_g[:, None]) * stride_oh + offs_d[None, :]
        tl.store(out_ptrs, out.to(tl.float16), mask=gd_mask)


def triton_slab_kv_write_and_gqa_decode(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_slab_layer: torch.Tensor,
    v_slab_layer: torch.Tensor,
    write_pos: torch.Tensor,
    kv_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    logit_softcap: float = 0.0,
    window_size: int = 0,
) -> torch.Tensor:
    """Fused Triton KV slab write + ragged GQA FlashDecoding.

    Args:
        q: ``[B, H_q, D]`` fp16
        k_new, v_new: ``[B, H_kv, D]`` fp16
        k_slab_layer, v_slab_layer: ``[max_slots, H_kv, cap, D]`` fp16
        write_pos: ``[B]`` int64/int32
        kv_lens: ``[B]`` int64/int32 (= write_pos + 1)
        sm_scale: Optional attention scale (defaults to ``1 / sqrt(D)``).
        logit_softcap: Optional Gemma-2/3 logit soft-capping threshold (``0.0`` disables).
        window_size: Optional sliding-window attention span (``0`` disables).
    Returns:
        ``out``: ``[B, H_q, D]`` fp16
    """
    B, H_q, D = q.shape
    H_kv = k_new.shape[1]
    G = H_q // H_kv
    cap = k_slab_layer.shape[2]
    scale_f = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    has_softcap = float(logit_softcap) > 0.0
    has_window = int(window_size) > 0
    out = torch.empty_like(q)

    if _TRITON_AVAILABLE and q.is_cuda:
        block_d = max(16, 1 << (D - 1).bit_length())
        _triton_slab_kv_write_kernel[(B, H_kv)](
            k_new,
            v_new,
            k_slab_layer,
            v_slab_layer,
            write_pos,
            k_new.stride(0),
            k_new.stride(1),
            k_slab_layer.stride(0),
            k_slab_layer.stride(1),
            k_slab_layer.stride(2),
            MAX_CAP=cap,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            num_warps=4,
        )
        block_g = max(16, 1 << (G - 1).bit_length())  # Triton tl.dot requires M >= 16
        block_t = 32 if block_d >= 256 else 64  # Keep SRAM <= 64 KB on Ada/Ampere (99 KB limit)
        _triton_ragged_gqa_flash_decode_kernel[(B, H_kv)](
            q,
            k_slab_layer,
            v_slab_layer,
            kv_lens,
            out,
            q.stride(0),
            q.stride(1),
            k_slab_layer.stride(0),
            k_slab_layer.stride(1),
            k_slab_layer.stride(2),
            out.stride(0),
            out.stride(1),
            scale_f,
            float(logit_softcap),
            int(window_size),
            G_SIZE=G,
            BLOCK_G=block_g,
            BLOCK_T=block_t,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            HAS_SOFTCAP=has_softcap,
            HAS_WINDOW=has_window,
            num_warps=4,
            num_stages=2,
        )
        return out

    # PyTorch fallback (CPU / non-Triton)
    ar_b = torch.arange(B, device=q.device)
    k_slab_layer[ar_b, :, write_pos, :] = k_new
    v_slab_layer[ar_b, :, write_pos, :] = v_new
    max_len = int(kv_lens.max().item())
    k_ctx = k_slab_layer[:B, :, :max_len, :]
    v_ctx = v_slab_layer[:B, :, :max_len, :]
    pos_idx = torch.arange(max_len, device=q.device).unsqueeze(0)
    valid = pos_idx < kv_lens.unsqueeze(1)
    if has_window:
        valid = valid & (pos_idx >= (kv_lens.unsqueeze(1) - int(window_size)).clamp(min=0))
    if has_softcap:
        k_rep = k_ctx.repeat_interleave(G, dim=1) if G > 1 else k_ctx
        v_rep = v_ctx.repeat_interleave(G, dim=1) if G > 1 else v_ctx
        scores = torch.matmul(q.unsqueeze(2).float(), k_rep.transpose(-1, -2).float()) * scale_f
        scores = float(logit_softcap) * torch.tanh(scores / float(logit_softcap))
        scores = scores.masked_fill(~valid.view(B, 1, 1, max_len), -1.0e9)
        probs = F.softmax(scores, dim=-1).to(q.dtype)
        return torch.matmul(probs, v_rep).squeeze(2)
    mask = valid.view(B, 1, 1, max_len)
    res = F.scaled_dot_product_attention(
        q.unsqueeze(2), k_ctx, v_ctx, attn_mask=mask, is_causal=False, scale=scale_f, enable_gqa=(G > 1)
    )
    return res.squeeze(2)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE rotation on [B, H, T, D] or [B, H, D]."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class FusedQwen2Layer(nn.Module):
    """Single Qwen2.5 decoder layer with fused QKV, fused Gate+Up, native F.rms_norm & Triton decode."""

    def __init__(
        self,
        hf_layer: nn.Module,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_heads // num_kv_heads
        self.rms_eps = rms_eps

        attn = hf_layer.self_attn
        mlp = hf_layer.mlp

        w_qkv = torch.cat(
            [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0
        ).contiguous()
        b_qkv = torch.cat(
            [attn.q_proj.bias.data, attn.k_proj.bias.data, attn.v_proj.bias.data], dim=0
        ).contiguous()
        self.register_buffer("w_qkv", w_qkv)
        self.register_buffer("b_qkv", b_qkv)
        self.register_buffer("w_o", attn.o_proj.weight.data.contiguous())

        w_gu = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0).contiguous()
        self.register_buffer("w_gate_up", w_gu)
        self.register_buffer("w_down", mlp.down_proj.weight.data.contiguous())

        self.register_buffer("norm1_w", hf_layer.input_layernorm.weight.data.contiguous())
        self.register_buffer("norm2_w", hf_layer.post_attention_layernorm.weight.data.contiguous())

        self.q_dim = num_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim

    @torch.inference_mode()
    def forward_prefill(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = F.rms_norm(x, (x.shape[-1],), self.norm1_w, self.rms_eps)
        qkv = F.linear(h, self.w_qkv, self.b_qkv)
        q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.num_kv_groups > 1)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        x = x + F.linear(attn_out, self.w_o)

        h2 = F.rms_norm(x, (x.shape[-1],), self.norm2_w, self.rms_eps)
        gu = F.linear(h2, self.w_gate_up)
        gate, up = gu.chunk(2, dim=-1)
        x = x + F.linear(F.silu(gate) * up, self.w_down)
        return x, k.contiguous(), v.contiguous()

    @torch.inference_mode()
    def forward_decode_triton(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_slab_layer: torch.Tensor,
        v_slab_layer: torch.Tensor,
        write_pos: torch.Tensor,
        kv_lens: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe fused Triton slab write + ragged GQA FlashDecoding for [B, H_dim]."""
        B = x.shape[0]
        h = F.rms_norm(x, (x.shape[-1],), self.norm1_w, self.rms_eps)
        qkv = F.linear(h, self.w_qkv, self.b_qkv)
        q, k, v = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        q = _apply_rope(q.view(B, self.num_heads, self.head_dim), cos, sin).contiguous()
        k = _apply_rope(k.view(B, self.num_kv_heads, self.head_dim), cos, sin).contiguous()
        v = v.view(B, self.num_kv_heads, self.head_dim).contiguous()

        attn_out = triton_slab_kv_write_and_gqa_decode(
            q, k, v, k_slab_layer, v_slab_layer, write_pos, kv_lens
        ).view(B, self.q_dim)
        x = x + F.linear(attn_out, self.w_o)

        h2 = F.rms_norm(x, (x.shape[-1],), self.norm2_w, self.rms_eps)
        gu = F.linear(h2, self.w_gate_up)
        gate, up = gu.chunk(2, dim=-1)
        x = x + F.linear(F.silu(gate) * up, self.w_down)
        return x


@dataclass
class CompressedPrefixEntry:
    prompt_len: int
    kept_len: int
    first_token_id: int
    k_fp8: torch.Tensor  # [L, H_kv, kept_len, D]
    v_fp8: torch.Tensor
    k_scale: torch.Tensor  # [L, 1, 1, 1]
    v_scale: torch.Tensor
    fp16_bytes: int
    compressed_bytes: int


@dataclass
class ActiveRequestSlot:
    request_id: str
    slot_id: int
    arrival_wall_s: float
    prompt_len: int
    max_new_tokens: int
    first_tok_ts: float
    last_tok_ts: float
    next_token_id: int
    cur_pos: int
    kv_len: int
    kv_savings_pct: float
    generated_tokens: int = 1
    itl_ms_list: List[float] = field(default_factory=list)


class _BucketCUDAGraph:
    """Captured CUDA Graph for fixed batch bucket size B_cap."""

    def __init__(self, engine: "StoikovNativeQwenEngine", bucket_b: int) -> None:
        self.bucket_b = bucket_b
        dev = engine.device
        self.tok_ids = torch.zeros((bucket_b,), dtype=torch.long, device=dev)
        self.pos_ids = torch.zeros((bucket_b,), dtype=torch.long, device=dev)
        self.write_pos = torch.zeros((bucket_b,), dtype=torch.long, device=dev)
        self.kv_lens = torch.ones((bucket_b,), dtype=torch.long, device=dev)
        self.out_toks = torch.zeros((bucket_b,), dtype=torch.long, device=dev)

        # Warmup on side stream before capture (populates Triton JIT & cuBLAS workspaces)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._run_eager(engine)
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._run_eager(engine)
        torch.cuda.synchronize(dev)

    def _run_eager(self, engine: "StoikovNativeQwenEngine") -> None:
        cos = engine.cos_table.index_select(0, self.pos_ids).unsqueeze(1)  # [B, 1, D/2]
        sin = engine.sin_table.index_select(0, self.pos_ids).unsqueeze(1)
        x = F.embedding(self.tok_ids, engine.embed_tokens)  # [B, H_dim]
        for li, layer in enumerate(engine.layers):
            x = layer.forward_decode_triton(
                x, cos, sin, engine.k_slab[li], engine.v_slab[li], self.write_pos, self.kv_lens
            )
        h_out = F.rms_norm(x, (x.shape[-1],), engine.final_norm_w, engine.rms_eps)
        logits = F.linear(h_out, engine.lm_head_w)
        self.out_toks.copy_(logits.argmax(dim=-1))

    def replay(
        self,
        tok_ids: List[int],
        pos_ids: List[int],
        write_pos: List[int],
        kv_lens: List[int],
    ) -> List[int]:
        B = len(tok_ids)
        pad = self.bucket_b - B
        if pad > 0:
            # Pad dummy slots pointing to safe scratch position 0 with kv_len=1
            t_in = tok_ids + [0] * pad
            p_in = pos_ids + [0] * pad
            w_in = write_pos + [0] * pad
            l_in = kv_lens + [1] * pad
        else:
            t_in, p_in, w_in, l_in = tok_ids, pos_ids, write_pos, kv_lens
        self.tok_ids.copy_(torch.tensor(t_in, dtype=torch.long), non_blocking=True)
        self.pos_ids.copy_(torch.tensor(p_in, dtype=torch.long), non_blocking=True)
        self.write_pos.copy_(torch.tensor(w_in, dtype=torch.long), non_blocking=True)
        self.kv_lens.copy_(torch.tensor(l_in, dtype=torch.long), non_blocking=True)
        self.graph.replay()
        return self.out_toks[:B].tolist()


class StoikovNativeQwenEngine:
    """HF-free continuous-batching Qwen2.5 engine with Triton GQA FlashDecoding + CUDA Graphs."""

    _GRAPH_BUCKETS = (1, 2, 4, 8, 12, 16, 24)

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cuda",
        keep_ratio: float = 0.25,
        local_window: int = 64,
        sink_tokens: int = 4,
        max_seq_len: int = 2048,
        max_slots: int = 24,
        max_compressed_kv_len: int = 512,
        enable_cuda_graphs: bool = True,
    ) -> None:
        from stoikov_kv.calibration import load_model_and_tokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.keep_ratio = float(keep_ratio)
        self.local_window = int(local_window)
        self.sink_tokens = int(sink_tokens)
        self.max_seq_len = int(max_seq_len)
        self.max_slots = int(max_slots)
        self.max_compressed_kv_len = int(max_compressed_kv_len)
        self.enable_cuda_graphs = bool(enable_cuda_graphs and self.device.type == "cuda")

        hf_model, self.tokenizer = load_model_and_tokenizer(
            model_id, device=device, use_real_model=True, load_in_4bit=False
        )
        assert not type(hf_model).__name__.startswith("Fallback"), "Refusing fallback model"
        cfg = hf_model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))

        self.embed_tokens = hf_model.model.embed_tokens.weight.data.contiguous().to(self.device)
        self.final_norm_w = hf_model.model.norm.weight.data.contiguous().to(self.device)
        self.lm_head_w = hf_model.lm_head.weight.data.contiguous().to(self.device)

        self.layers = nn.ModuleList(
            [
                FusedQwen2Layer(
                    hf_model.model.layers[i],
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rms_eps,
                ).to(self.device)
                for i in range(self.num_layers)
            ]
        )

        del hf_model
        torch.cuda.empty_cache()

        # Pre-allocate unified GPU KV slab: [L, max_slots, H_kv, max_compressed_kv_len, D]
        self.k_slab = torch.zeros(
            (self.num_layers, self.max_slots, self.num_kv_heads, self.max_compressed_kv_len, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self.v_slab = torch.zeros_like(self.k_slab)

        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.cos_table = freqs.cos().to(torch.float16)
        self.sin_table = freqs.sin().to(torch.float16)

        self.prefix_cache: Dict[str, CompressedPrefixEntry] = {}
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0
        self._graphs: Dict[int, _BucketCUDAGraph] = {}

    def warmup_cuda_graphs(self, buckets: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24)) -> None:
        """Pre-capture CUDA graphs for decode buckets so runtime has zero capture spikes."""
        if not self.enable_cuda_graphs:
            return
        for b in buckets:
            if b <= self.max_slots and b not in self._graphs:
                self._graphs[b] = _BucketCUDAGraph(self, b)

    def swap_slots(self, dst_slot: int, src_slot: int, kv_len: int) -> None:
        if dst_slot == src_slot:
            return
        self.k_slab[:, dst_slot, :, :kv_len, :].copy_(self.k_slab[:, src_slot, :, :kv_len, :])
        self.v_slab[:, dst_slot, :, :kv_len, :].copy_(self.v_slab[:, src_slot, :, :kv_len, :])

    def _compress_layer_kv(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = k.shape[2]
        if T <= self.local_window + self.sink_tokens + 16:
            k_sel, v_sel = k, v
        else:
            mid_start = self.sink_tokens
            mid_end = T - self.local_window
            k_mid = k[:, :, mid_start:mid_end, :]
            v_mid = v[:, :, mid_start:mid_end, :]
            scores = (k_mid.float().norm(dim=-1) * v_mid.float().norm(dim=-1)).mean(dim=(0, 1))
            n_keep = max(1, int((mid_end - mid_start) * self.keep_ratio))
            topk_idx = scores.topk(n_keep, largest=True).indices.sort().values + mid_start
            sink_idx = torch.arange(0, self.sink_tokens, device=k.device)
            local_idx = torch.arange(mid_end, T, device=k.device)
            keep_idx = torch.cat([sink_idx, topk_idx, local_idx], dim=0)
            k_sel = k.index_select(2, keep_idx)
            v_sel = v.index_select(2, keep_idx)

        k_s = k_sel.abs().amax().clamp(min=1e-6) / 448.0
        v_s = v_sel.abs().amax().clamp(min=1e-6) / 448.0
        return (
            (k_sel / k_s).to(torch.float8_e4m3fn).squeeze(0),
            (v_sel / v_s).to(torch.float8_e4m3fn).squeeze(0),
            k_s.to(torch.float16),
            v_s.to(torch.float16),
        )

    @torch.inference_mode()
    def admit_into_slot(self, input_ids: torch.Tensor, slot_id: int) -> Tuple[int, int, float]:
        key = hashlib.blake2b(input_ids.cpu().numpy().tobytes(), digest_size=16).hexdigest()
        entry = self.prefix_cache.get(key)
        if entry is not None:
            self.prefix_hits += 1
            L_k = entry.kept_len
            self.k_slab[:, slot_id, :, :L_k, :].copy_(entry.k_fp8.to(torch.float16) * entry.k_scale)
            self.v_slab[:, slot_id, :, :L_k, :].copy_(entry.v_fp8.to(torch.float16) * entry.v_scale)
            sav = 100.0 * (1.0 - entry.compressed_bytes / max(entry.fp16_bytes, 1))
            return entry.first_token_id, L_k, sav

        self.prefix_misses += 1
        ids = input_ids.to(self.device)
        T = ids.shape[1]
        cos = self.cos_table[:T].view(1, 1, T, -1)
        sin = self.sin_table[:T].view(1, 1, T, -1)

        x = F.embedding(ids, self.embed_tokens)
        k_fp8_list, v_fp8_list, k_sc_list, v_sc_list = [], [], [], []
        fp16_bytes = 0
        comp_bytes = 0

        for li, layer in enumerate(self.layers):
            x, k, v = layer.forward_prefill(x, cos, sin)
            fp16_bytes += (k.numel() + v.numel()) * 2
            kf, vf, ks, vs = self._compress_layer_kv(k, v)
            comp_bytes += kf.numel() + vf.numel() + 4
            k_fp8_list.append(kf)
            v_fp8_list.append(vf)
            k_sc_list.append(ks)
            v_sc_list.append(vs)
            L_k = int(kf.shape[1])
            self.k_slab[li, slot_id, :, :L_k, :].copy_(kf.to(torch.float16) * ks)
            self.v_slab[li, slot_id, :, :L_k, :].copy_(vf.to(torch.float16) * vs)

        last_h = F.rms_norm(x[:, -1:, :], (x.shape[-1],), self.final_norm_w, self.rms_eps)
        logits = F.linear(last_h, self.lm_head_w)
        first_tok = int(logits[:, -1, :].argmax(dim=-1).item())

        k_fp8_t = torch.stack(k_fp8_list, dim=0)
        v_fp8_t = torch.stack(v_fp8_list, dim=0)
        k_sc_t = torch.stack(k_sc_list, dim=0).view(self.num_layers, 1, 1, 1)
        v_sc_t = torch.stack(v_sc_list, dim=0).view(self.num_layers, 1, 1, 1)
        kept_len = int(k_fp8_t.shape[2])

        self.prefix_cache[key] = CompressedPrefixEntry(
            prompt_len=T,
            kept_len=kept_len,
            first_token_id=first_tok,
            k_fp8=k_fp8_t,
            v_fp8=v_fp8_t,
            k_scale=k_sc_t,
            v_scale=v_sc_t,
            fp16_bytes=fp16_bytes,
            compressed_bytes=comp_bytes,
        )
        sav = 100.0 * (1.0 - comp_bytes / max(fp16_bytes, 1))
        return first_tok, kept_len, sav

    def _select_bucket(self, b: int) -> Optional[int]:
        for cap in self._GRAPH_BUCKETS:
            if cap >= b and cap <= self.max_slots:
                return cap
        return None

    @torch.inference_mode()
    def step_decode_batch(self, active: List[ActiveRequestSlot]) -> None:
        """Execute 1 continuous-batching decode step via Triton GQA FlashDecoding + CUDA Graph."""
        B = len(active)
        if B == 0:
            return

        tok_list = [s.next_token_id for s in active]
        pos_list = [min(s.cur_pos, self.max_seq_len - 1) for s in active]
        wpos_list = [min(s.kv_len, self.max_compressed_kv_len - 1) for s in active]
        klen_list = [w + 1 for w in wpos_list]

        bucket = self._select_bucket(B) if self.enable_cuda_graphs else None
        if bucket is not None and bucket in self._graphs:
            next_toks = self._graphs[bucket].replay(tok_list, pos_list, wpos_list, klen_list)
        else:
            tok_ids = torch.tensor(tok_list, device=self.device, dtype=torch.long)
            pos_ids = torch.tensor(pos_list, device=self.device, dtype=torch.long)
            write_pos = torch.tensor(wpos_list, device=self.device, dtype=torch.long)
            kv_lens = torch.tensor(klen_list, device=self.device, dtype=torch.long)
            cos = self.cos_table.index_select(0, pos_ids).unsqueeze(1)
            sin = self.sin_table.index_select(0, pos_ids).unsqueeze(1)
            x = F.embedding(tok_ids, self.embed_tokens)
            for li, layer in enumerate(self.layers):
                x = layer.forward_decode_triton(
                    x, cos, sin, self.k_slab[li], self.v_slab[li], write_pos, kv_lens
                )
            h_out = F.rms_norm(x, (x.shape[-1],), self.final_norm_w, self.rms_eps)
            logits = F.linear(h_out, self.lm_head_w)
            next_toks = logits.argmax(dim=-1).tolist()

        torch.cuda.synchronize()
        now = time.perf_counter()

        for bi, s in enumerate(active):
            s.itl_ms_list.append(round((now - s.last_tok_ts) * 1000.0, 3))
            s.last_tok_ts = now
            s.next_token_id = int(next_toks[bi])
            s.cur_pos += 1
            s.kv_len = min(s.kv_len + 1, self.max_compressed_kv_len - 1)
            s.generated_tokens += 1
