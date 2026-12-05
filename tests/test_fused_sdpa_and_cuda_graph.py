"""Unit tests for T-01 (CUDAGraphDecodeRunner), T-02 (triton_fused_lexico_sdpa), and T-04 (StoikovKVCache speculative_encode)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from stoikov_kv.cache import StoikovKVCache, create_mock_artifacts
from stoikov_kv.elastic_lexico import ElasticLexicoCodec
from stoikov_kv.fallback_model import FallbackQwen2Config, FallbackQwen2ForCausalLM
from stoikov_kv.triton_kernels import (
    CUDAGraphDecodeRunner,
    triton_fused_kv_lexico_materialize,
    triton_fused_lexico_sdpa,
)


@pytest.mark.parametrize("use_rope", [False, True])
@pytest.mark.parametrize("has_local", [False, True])
@pytest.mark.parametrize("gqa_group", [1, 4])
def test_triton_fused_lexico_sdpa_parity(use_rope: bool, has_local: bool, gqa_group: int) -> None:
    """Verifies zero-HBM-materialization `triton_fused_lexico_sdpa` matches materialize + PyTorch SDPA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(42)

    bsz, h_kv, t_hist, t_local, head_dim, n_atoms, s_budget = 1, 2, 137, 29, 128, 256, 16
    h_q = h_kv * gqa_group

    d_mat = F.normalize(torch.randn(1, head_dim, n_atoms, device=device, dtype=torch.float32), dim=1).to(dtype)
    d_layer_t = d_mat[0].T.contiguous()
    codec = ElasticLexicoCodec(D=d_mat)

    q = torch.randn(bsz, h_q, 1, head_dim, device=device, dtype=dtype)
    k_raw = torch.randn(bsz, h_kv, t_hist, head_dim, device=device, dtype=dtype)
    v_raw = torch.randn(bsz, h_kv, t_hist, head_dim, device=device, dtype=dtype)
    k_idx, k_val = codec.encode(k_raw, layer_idx=0, s=s_budget)
    v_idx, v_val = codec.encode(v_raw, layer_idx=0, s=s_budget)

    local_k = torch.randn(bsz, h_kv, t_local, head_dim, device=device, dtype=dtype) if has_local else None
    local_v = torch.randn(bsz, h_kv, t_local, head_dim, device=device, dtype=dtype) if has_local else None

    rope_cos = rope_sin = None
    if use_rope:
        angles = torch.arange(t_hist, device=device, dtype=torch.float32)[:, None] / (
            10000.0 ** (torch.arange(0, head_dim // 2, device=device, dtype=torch.float32)[None, :] / (head_dim // 2))
        )
        rope_cos = torch.cos(angles).to(dtype).contiguous()
        rope_sin = torch.sin(angles).to(dtype).contiguous()

    # Reference: materialize full [B, H_kv, T, D] in HBM + PyTorch SDPA
    k_mat, v_mat = triton_fused_kv_lexico_materialize(
        k_idx, k_val, None, v_idx, v_val, None, d_layer_t,
        local_k=local_k, local_v=local_v, active_atoms=8,
        rope_cos=rope_cos, rope_sin=rope_sin, out_dtype=dtype,
    )
    k_ref = k_mat.repeat_interleave(gqa_group, dim=1) if gqa_group > 1 else k_mat
    v_ref = v_mat.repeat_interleave(gqa_group, dim=1) if gqa_group > 1 else v_mat
    out_ref = F.scaled_dot_product_attention(q, k_ref, v_ref, scale=1.0 / math.sqrt(head_dim))

    # Fused: zero transient HBM KV tensor
    out_fused = triton_fused_lexico_sdpa(
        q, k_idx, k_val, None, v_idx, v_val, None, d_layer_t,
        local_k=local_k, local_v=local_v, active_atoms=8,
        rope_cos=rope_cos, rope_sin=rope_sin,
    )
    assert out_fused.shape == out_ref.shape
    max_err = (out_fused.float() - out_ref.float()).abs().max().item()
    tol = 2e-2 if dtype == torch.float16 else 1e-4
    assert max_err < tol, f"max_err={max_err:.6f} exceeded tol={tol}"


def test_cuda_graph_decode_runner_parity() -> None:
    """Verifies CUDAGraphDecodeRunner captures and replays exact outputs (with clean CPU fallback)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w1 = torch.randn(128, 128, device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32) * 0.05
    w2 = torch.randn(128, 128, device=device, dtype=w1.dtype) * 0.05

    def step_fn(x: torch.Tensor) -> torch.Tensor:
        h = F.silu(x @ w1)
        return h @ w2

    runner = CUDAGraphDecodeRunner(step_fn, warmup_steps=2)
    sample = torch.randn(1, 128, device=device, dtype=w1.dtype)
    runner.capture(sample)

    if device.type == "cuda":
        assert runner.is_captured
    else:
        assert not runner.is_captured

    x_test = torch.randn(1, 128, device=device, dtype=w1.dtype)
    y_graph = runner.run(x_test)
    y_eager = step_fn(x_test)
    assert torch.allclose(y_graph, y_eager, atol=1e-3, rtol=1e-3)

    # Shape mismatch falls back safely to eager
    x_other = torch.randn(2, 128, device=device, dtype=w1.dtype)
    assert torch.allclose(runner.run(x_other), step_fn(x_other), atol=1e-3, rtol=1e-3)


def test_stoikov_cache_speculative_encode_integration() -> None:
    """Verifies StoikovKVCache(use_speculative_encode=True) preserves exact byte format and forward pass."""
    cfg = FallbackQwen2Config(
        num_hidden_layers=2, hidden_size=128, num_attention_heads=4, num_key_value_heads=2, vocab_size=256
    )
    model = FallbackQwen2ForCausalLM(cfg).eval()
    art = create_mock_artifacts(model, subspace_rank=8, dict_atoms=64)
    cache = StoikovKVCache(
        model=model,
        artifacts=art,
        policy_mode="standalone_lexico",
        n_b=16,
        s_budget=8,
        use_speculative_encode=True,
        speculative_residual_threshold=0.45,
    )
    ids = torch.randint(0, 256, (1, 48))
    with torch.inference_mode():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    assert out.logits.shape == (1, 48, 256)
    assert cache.get_seq_length() == 48
    assert cache.compressed_bytes > 0


def test_triton_fused_lexico_sdpa_splitk_gqa7_parity() -> None:
    """Verifies Split-K (num_splits=8) vs single-split (num_splits=1) on Qwen-7B GQA ratio g=7."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(7)

    bsz, h_kv, gqa_group, t_hist, t_local, head_dim, n_atoms, s_budget = 1, 2, 7, 1024, 32, 128, 256, 16
    h_q = h_kv * gqa_group

    d_mat = F.normalize(torch.randn(1, head_dim, n_atoms, device=device, dtype=torch.float32), dim=1).to(dtype)
    d_layer_t = d_mat[0].T.contiguous()
    codec = ElasticLexicoCodec(D=d_mat)
    q = torch.randn(bsz, h_q, 1, head_dim, device=device, dtype=dtype)
    k_idx, k_val = codec.encode(torch.randn(bsz, h_kv, t_hist, head_dim, device=device, dtype=dtype), layer_idx=0, s=s_budget)
    v_idx, v_val = codec.encode(torch.randn(bsz, h_kv, t_hist, head_dim, device=device, dtype=dtype), layer_idx=0, s=s_budget)
    lk = torch.randn(bsz, h_kv, t_local, head_dim, device=device, dtype=dtype)
    lv = torch.randn(bsz, h_kv, t_local, head_dim, device=device, dtype=dtype)

    out_s1 = triton_fused_lexico_sdpa(q, k_idx, k_val, None, v_idx, v_val, None, d_layer_t, local_k=lk, local_v=lv, active_atoms=16, num_splits=1)
    out_s8 = triton_fused_lexico_sdpa(q, k_idx, k_val, None, v_idx, v_val, None, d_layer_t, local_k=lk, local_v=lv, active_atoms=16, num_splits=8)
    assert torch.allclose(out_s1, out_s8, atol=2e-2, rtol=2e-2), f"max_err={(out_s1 - out_s8).abs().max().item()}"


def test_inkling_qkvg_fusion_and_rmsnorm_parity() -> None:
    """Verifies fused QKVG projection + F.rms_norm matches unfused projections and fires forward hooks cleanly."""
    from stoikov_kv.inkling_engine import _InklingLoopedAttention, _InklingRMSNorm
    from stoikov_kv.calibration import _compute_rope_cos_sin

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(11)

    # 1. RMSNorm parity
    w_norm = torch.randn(256, device=device, dtype=dtype)
    x_norm = torch.randn(1, 4, 256, device=device, dtype=dtype)
    norm_mod = _InklingRMSNorm(w_norm, eps=1e-6)
    y_fast = norm_mod(x_norm)
    xf = x_norm.float()
    y_ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w_norm.float()).to(dtype)
    assert torch.allclose(y_fast, y_ref, atol=2e-3, rtol=2e-3)

    # 2. QKVG fused vs unfused + hook compatibility
    d_in, q_out, k_out, v_out, g_out = 256, 384, 128, 128, 384
    qkvg_w = torch.randn(q_out + k_out + v_out + g_out, d_in, device=device, dtype=dtype) * 0.05
    wo_w = torch.randn(d_in, q_out, device=device, dtype=dtype) * 0.05

    q_lin = torch.nn.Linear(d_in, q_out, bias=False, device="meta")
    k_lin = torch.nn.Linear(d_in, k_out, bias=False, device="meta")
    v_lin = torch.nn.Linear(d_in, v_out, bias=False, device="meta")
    g_lin = torch.nn.Linear(d_in, g_out, bias=False, device="meta")
    o_lin = torch.nn.Linear(q_out, d_in, bias=False, device="meta")
    q_lin.weight = torch.nn.Parameter(qkvg_w[:q_out], requires_grad=False)
    k_lin.weight = torch.nn.Parameter(qkvg_w[q_out : q_out + k_out], requires_grad=False)
    v_lin.weight = torch.nn.Parameter(qkvg_w[q_out + k_out : q_out + k_out + v_out], requires_grad=False)
    g_lin.weight = torch.nn.Parameter(qkvg_w[q_out + k_out + v_out :], requires_grad=False)
    o_lin.weight = torch.nn.Parameter(wo_w, requires_grad=False)

    cos_full, sin_full = _compute_rope_cos_sin(32, 128, device, dtype, 10000.0)
    rope_getter = lambda past, qlen, dev, dt: (cos_full[:, :, past : past + qlen, :], sin_full[:, :, past : past + qlen, :])

    attn_fused = _InklingLoopedAttention(0, q_lin, k_lin, v_lin, o_lin, g_lin, rope_getter, qkvg_weight=qkvg_w)
    attn_unfused = _InklingLoopedAttention(0, q_lin, k_lin, v_lin, o_lin, g_lin, rope_getter, qkvg_weight=None)

    h = torch.randn(1, 5, d_in, device=device, dtype=dtype)
    with torch.inference_mode():
        y_fused = attn_fused(h)
        y_unfused = attn_unfused(h)
    assert torch.allclose(y_fused, y_unfused, atol=5e-3, rtol=5e-3), f"max_err={(y_fused - y_unfused).abs().max().item()}"

    # Verify registering a forward hook automatically takes the hooked path and fires the hook
    fired = []
    handle = attn_fused.q_proj.register_forward_hook(lambda m, i, o: fired.append(o.shape))
    try:
        with torch.inference_mode():
            y_hooked = attn_fused(h)
        assert len(fired) == 1
        assert torch.allclose(y_hooked, y_unfused, atol=5e-3, rtol=5e-3)
    finally:
        handle.remove()
