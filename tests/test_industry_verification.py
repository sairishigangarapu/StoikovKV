"""
Industry-Standard Verification Suite for StoikovKV:
  1. GPU Canary-Guard OOB Memory Safety (sentinel NaN guard bands around every HBM tensor)
  2. Non-Tile-Aligned Boundary Shapes (T in {1, 2, 15, 16, 17, 63, 64, 65, 129})
  3. Adversarial / Malformed Atom Indices (negative & >= N_atoms) + Non-Contiguous Strides
  4. Hypothesis Property-Based Fuzzing for OnlineRegimeChangeController & StoikovKVCache
  5. Dedicated Unit Tests for v0.3.x Modules (eka_engine.py & qwen_engine.py)
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from stoikov_kv.cache import StoikovKVCache
from stoikov_kv.calibration import ROLE_DIFFUSE_LEXICO, ROLE_PEAKED_H2O, ROLE_RETRIEVAL_FP16
from stoikov_kv.controller import OnlineRegimeChangeController
from stoikov_kv.eka_engine import (
    Eka1Mamba2Block,
    Eka1YarnRoPE,
    Int8Embedding,
    Int8RowLinear,
)
from stoikov_kv.qwen_engine import triton_slab_kv_write_and_gqa_decode
from stoikov_kv.triton_kernels import (
    triton_fused_kv_lexico_materialize,
    triton_fused_lexico_sdpa,
    triton_fused_write_probe,
)


def _make_mock_artifacts(L: int = 2, H: int = 4, D: int = 64, R: int = 8, N: int = 64):
    torch.manual_seed(1234)
    U_Q = F.normalize(torch.randn(L, H, D, R), dim=-2).to(torch.float16)
    D_dict = F.normalize(torch.randn(L, D, N), dim=-2).to(torch.float16)
    W_ridge = torch.zeros(L, N, D, dtype=torch.float16)
    for li in range(L):
        D64 = D_dict[li].double()
        W_ridge[li] = torch.linalg.solve(D64.T @ D64 + 0.1 * torch.eye(N, dtype=torch.float64), D64.T).to(torch.float16)
    roles = torch.tensor([[ROLE_RETRIEVAL_FP16, ROLE_PEAKED_H2O, ROLE_PEAKED_H2O, ROLE_DIFFUSE_LEXICO]] * L, dtype=torch.long)
    return {
        "U_Q": U_Q,
        "D": D_dict,
        "W_ridge": W_ridge,
        "head_roles": roles,
        "head_entropy": torch.full((L, H), 0.5),
        "dict_key_frame": "post_rope",
    }


# ---------------------------------------------------------------------------
# 1. GPU Canary-Guard OOB Memory Safety & Boundary Shapes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1, 2, 15, 16, 17, 63, 64, 65, 129])
def test_triton_boundary_shapes_and_canary_guards(T: int):
    """Places NaN sentinel guard bands around HBM buffers and verifies zero OOB writes/reads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU canary-guard test")
    dev = torch.device("cuda")
    torch.manual_seed(100 + T)

    B, H_q, H_kv, D, S, N_atoms = 1, 8, 2, 128, 8, 128
    d_t = F.normalize(torch.randn(N_atoms, D, device=dev, dtype=torch.float32), dim=-1).to(torch.float16)

    # Canary-padded index & value buffers (NaN outside [guard : guard + T])
    guard = 16
    k_idx_pad = torch.full((B, H_kv, T + 2 * guard, S), 9999, device=dev, dtype=torch.int16)
    k_val_pad = torch.full((B, H_kv, T + 2 * guard, S), 127, device=dev, dtype=torch.int8)
    k_sc_pad = torch.full((B, H_kv, T + 2 * guard), float("nan"), device=dev, dtype=torch.float16)
    v_idx_pad = torch.full((B, H_kv, T + 2 * guard, S), 9999, device=dev, dtype=torch.int16)
    v_val_pad = torch.full((B, H_kv, T + 2 * guard, S), 127, device=dev, dtype=torch.int8)
    v_sc_pad = torch.full((B, H_kv, T + 2 * guard), float("nan"), device=dev, dtype=torch.float16)

    k_idx = k_idx_pad[:, :, guard : guard + T, :]
    k_val = k_val_pad[:, :, guard : guard + T, :]
    k_sc = k_sc_pad[:, :, guard : guard + T]
    v_idx = v_idx_pad[:, :, guard : guard + T, :]
    v_val = v_val_pad[:, :, guard : guard + T, :]
    v_sc = v_sc_pad[:, :, guard : guard + T]

    k_idx.copy_(torch.randint(0, N_atoms, (B, H_kv, T, S), device=dev, dtype=torch.int16))
    k_val.copy_(torch.randint(-127, 127, (B, H_kv, T, S), device=dev, dtype=torch.int8))
    k_sc.copy_(torch.rand(B, H_kv, T, device=dev, dtype=torch.float16) * 0.05)
    v_idx.copy_(torch.randint(0, N_atoms, (B, H_kv, T, S), device=dev, dtype=torch.int16))
    v_val.copy_(torch.randint(-127, 127, (B, H_kv, T, S), device=dev, dtype=torch.int8))
    v_sc.copy_(torch.rand(B, H_kv, T, device=dev, dtype=torch.float16) * 0.05)

    # Inject adversarial out-of-range atom indices on slot 0 to prove in-kernel clamping
    k_idx[:, :, 0, 0] = -42
    k_idx[:, :, 0, 1] = N_atoms + 77

    q = torch.randn(B, H_q, 1, D, device=dev, dtype=torch.float16) * 0.2
    out_sdpa = triton_fused_lexico_sdpa(q, k_idx, k_val, k_sc, v_idx, v_val, v_sc, d_t)
    assert torch.isfinite(out_sdpa).all(), f"NaN/Inf in fused_lexico_sdpa at T={T}"

    # Verify materialize parity (handles non-contiguous slices cleanly!)
    k_mat, v_mat = triton_fused_kv_lexico_materialize(k_idx, k_val, k_sc, v_idx, v_val, v_sc, d_t)
    assert torch.isfinite(k_mat).all() and torch.isfinite(v_mat).all()

    g = H_q // H_kv
    ref = F.scaled_dot_product_attention(
        q, k_mat.repeat_interleave(g, dim=1), v_mat.repeat_interleave(g, dim=1)
    )
    max_err = (out_sdpa - ref).abs().max().item()
    assert max_err < 3e-3, f"Boundary T={T} parity failed: max_err={max_err}"

    # Verify canary guard bands remained untouched (still NaN / 9999)
    assert torch.isnan(k_sc_pad[:, :, :guard]).all() and torch.isnan(k_sc_pad[:, :, guard + T :]).all()
    assert (k_idx_pad[:, :, :guard, :] == 9999).all()

    # Write-probe boundary test
    u_q = F.normalize(torch.randn(H_kv, D, 16, device=dev, dtype=torch.float32), dim=-2).to(torch.float16)
    sc = triton_fused_write_probe(k_mat, v_mat, u_q, start_pos=0)
    assert sc.shape == (B, H_kv, T) and torch.isfinite(sc).all()


def test_triton_ragged_gqa_canary_and_multi_head_dim():
    """Verifies ragged GQA FlashDecode across D in {64, 96, 128, 256} with NaN guard bands in slab."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda")
    for D in (64, 96, 128, 256):
        torch.manual_seed(D)
        B, H_q, H_kv, cap = 3, 8, 2, 160
        k_slab = torch.full((B, H_kv, cap, D), float("nan"), device=dev, dtype=torch.float16)
        v_slab = torch.full((B, H_kv, cap, D), float("nan"), device=dev, dtype=torch.float16)
        write_pos = torch.tensor([0, 15, 65], device=dev, dtype=torch.int64)
        kv_lens = write_pos + 1
        for b in range(B):
            L = int(write_pos[b].item())
            if L > 0:
                k_slab[b, :, :L, :] = torch.randn(H_kv, L, D, device=dev, dtype=torch.float16) * 0.2
                v_slab[b, :, :L, :] = torch.randn(H_kv, L, D, device=dev, dtype=torch.float16) * 0.2

        q = torch.randn(B, H_q, D, device=dev, dtype=torch.float16) * 0.2
        kn = torch.randn(B, H_kv, D, device=dev, dtype=torch.float16) * 0.2
        vn = torch.randn(B, H_kv, D, device=dev, dtype=torch.float16) * 0.2

        out = triton_slab_kv_write_and_gqa_decode(q, kn, vn, k_slab, v_slab, write_pos, kv_lens)
        assert torch.isfinite(out).all(), f"NaN/Inf leaked from slab guard band for D={D}"
        # Sentinel beyond kv_lens[b] must still be NaN (proving zero OOB writes!)
        for b in range(B):
            L = int(kv_lens[b].item())
            assert torch.isnan(k_slab[b, :, L:, :]).all(), f"OOB write detected for b={b}, D={D}"


# ---------------------------------------------------------------------------
# 2. Hypothesis Property-Based Fuzzing
# ---------------------------------------------------------------------------
@settings(max_examples=40, deadline=None)
@given(
    seq_lens=st.lists(st.integers(min_value=64, max_value=16384), min_size=5, max_size=25),
    gamma_risk=st.floats(min_value=0.05, max_value=2.0),
    kappa_arrival=st.floats(min_value=0.2, max_value=5.0),
    keep_ratio=st.floats(min_value=0.1, max_value=0.5),
)
def test_controller_invariants_property_fuzzed(seq_lens, gamma_risk, kappa_arrival, keep_ratio):
    """Proves Avellaneda-Stoikov + Hawkes + GLFT + VPIN controller mathematical invariants."""
    ctrl = OnlineRegimeChangeController(
        keep_ratio=keep_ratio,
        gamma_risk=gamma_risk,
        kappa_arrival=kappa_arrival,
        inventory_target_tokens=2048,
        enable_hmm_decay=True,
        enable_stoikov_control=True,
    )
    rng = torch.Generator().manual_seed(len(seq_lens))
    for sl in seq_lens:
        feat = torch.randn(16, generator=rng)
        beta_t, kr, s_b = ctrl.observe_and_query(feat, seq_len=sl)
        assert math.isfinite(beta_t) and 0.0 < beta_t <= 1.0
        assert math.isfinite(kr) and 0.05 <= kr <= 1.0
        assert 0.0 <= ctrl.last_vpin <= 1.0 + 1e-6
        assert ctrl.last_liquidity_rebate >= -1e-9
        assert -1.0 <= ctrl.last_inventory_q <= 1.0
        assert s_b > 0


@settings(max_examples=20, deadline=None)
@given(
    prefill_len=st.integers(min_value=80, max_value=180),
    decode_steps=st.integers(min_value=1, max_value=12),
    crop_back=st.integers(min_value=1, max_value=8),
)
def test_stoikov_cache_crop_and_physical_compaction_fuzzed(prefill_len, decode_steps, crop_back):
    """Fuzzes StoikovKVCache prefill -> decode -> crop rollback invariants."""
    arts = _make_mock_artifacts(L=2, H=4, D=64, R=8, N=64)
    cache = StoikovKVCache(artifacts=arts, n_b=32, keep_ratio=0.25, s_budget=8, policy_mode="hybrid")
    torch.manual_seed(prefill_len)
    k0 = torch.randn(1, 4, prefill_len, 64, dtype=torch.float16)
    v0 = torch.randn(1, 4, prefill_len, 64, dtype=torch.float16)
    for li in range(2):
        cache.update(k0, v0, li)
    for _ in range(decode_steps):
        kd = torch.randn(1, 4, 1, 64, dtype=torch.float16)
        vd = torch.randn(1, 4, 1, 64, dtype=torch.float16)
        for li in range(2):
            cache.update(kd, vd, li)
    cur_len = cache.get_seq_length()
    assert cur_len == prefill_len + decode_steps

    target_len = max(prefill_len, cur_len - crop_back)
    cache.crop(target_len)
    assert cache.get_seq_length() == target_len
    tel = cache.get_telemetry_summary()
    assert tel["physical_resident_bytes"] == tel["compressed_bytes"]
    assert tel["compressed_bytes"] < tel["fp16_bytes"]


def test_bounded_prefill_decay_floor_preserves_early_anchors():
    """Directly verifies the v0.3.0 bounded prefill decay floor (min=0.35) under beta_t < 1.0."""
    arts = _make_mock_artifacts(L=1, H=4, D=64, R=8, N=64)
    ctrl = OnlineRegimeChangeController(
        beta_stationary=0.90,
        keep_ratio=0.15,
        enable_hmm_decay=True,
        enable_stoikov_control=False,
    )
    cache = StoikovKVCache(
        artifacts=arts,
        n_b=32,
        keep_ratio=0.15,
        s_budget=8,
        policy_mode="standalone_h2o",
        controller=ctrl,
        enable_hmm_decay=True,
    )
    cache._is_hf_model = True
    T = 512
    torch.manual_seed(7)
    k = torch.randn(1, 4, T, 64, dtype=torch.float16) * 0.25
    v = torch.randn(1, 4, T, 64, dtype=torch.float16) * 0.25
    # Inject a moderately strong early-document fact at pos 20 (score ~12, below Anchor Shield 60.0)
    # Under bounded floor min=0.35, decayed score (~4.2) beats noise (~0.4) and survives.
    # Without the floor (raw 0.5**460 -> 0.0), it underflows to 0.0 and gets evicted!
    k[:, :, 20, :] = arts["U_Q"][0, :, :, 0] * 1.8
    v[:, :, 20, :] = 0.5
    target_vec = k[0, 1, 20].clone()
    _ = cache.update(k, v, 0)
    # Query 1 decode step so cache returns the ACTUAL compressed H2O history + local window
    k_dec, _ = cache.update(
        torch.randn(1, 4, 1, 64, dtype=torch.float16) * 0.1,
        torch.randn(1, 4, 1, 64, dtype=torch.float16) * 0.1,
        0,
    )
    assert k_dec.shape[-2] < 200, f"Expected compressed cache, got {k_dec.shape}"
    hist_k = k_dec[0, 1, :-33]
    min_dist = float((hist_k - target_vec.unsqueeze(0)).abs().max(dim=-1).values.min().item())
    assert min_dist < 1e-2, f"Early fact underflowed and was evicted during prefill (min_dist={min_dist})!"


# ---------------------------------------------------------------------------
# 3. Dedicated Unit Tests for EKA-1 Engine Components (eka_engine.py)
# ---------------------------------------------------------------------------
def test_eka1_int8_layers_and_yarn_rope_shift_invariance():
    """Verifies Int8RowLinear (chunked + unchunked), Int8Embedding, and YaRN RoPE relative invariance."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(99)

    w = torch.randn(128, 64, dtype=torch.bfloat16)
    lin = Int8RowLinear(128, 64, chunk_rows=48)
    lin.load_from_fp(w, dev)
    x = torch.randn(2, 5, 64, device=dev, dtype=torch.float16)
    y_q = lin(x)
    y_ref = F.linear(x, w.to(dev, torch.float16))
    cos = F.cosine_similarity(y_q.reshape(-1).float(), y_ref.reshape(-1).float(), dim=0).item()
    assert cos > 0.999, f"Int8RowLinear cosine too low: {cos}"

    emb = Int8Embedding(128, 64)
    emb.load_from_fp(w, dev)
    ids = torch.tensor([[0, 17, 127]], device=dev)
    e_q = emb(ids, dtype=torch.float16)
    e_ref = F.embedding(ids, w.to(dev, torch.float16))
    assert F.cosine_similarity(e_q.reshape(-1).float(), e_ref.reshape(-1).float(), dim=0).item() > 0.999

    # YaRN RoPE shift invariance: <R_m q, R_n k> == <R_{m+s} q, R_{n+s} k>
    rope = Eka1YarnRoPE(dim=64).to(dev)
    q = torch.randn(1, 4, 1, 64, device=dev, dtype=torch.float16)
    k = torch.randn(1, 4, 1, 64, device=dev, dtype=torch.float16)
    p1 = torch.tensor([10], device=dev)
    p2 = torch.tensor([35], device=dev)
    shift = 123
    dot_a = (rope.apply(q, p1).float() * rope.apply(k, p2).float()).sum(dim=-1)
    dot_b = (rope.apply(q, p1 + shift).float() * rope.apply(k, p2 + shift).float()).sum(dim=-1)
    assert torch.allclose(dot_a, dot_b, atol=2e-2, rtol=2e-2), f"YaRN shift err: {(dot_a - dot_b).abs().max().item()}"


def test_eka1_mamba2_prefill_decode_equivalence():
    """Proves Eka1Mamba2Block chunked prefill matches token-by-token O(1) decode."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(77)
    blk = Eka1Mamba2Block(layer_idx=0, hidden_size=128, nheads=4, headdim=16, d_state=16, n_groups=2, d_conv=4)
    blk.in_ln_weight.data = torch.ones(128, device=dev, dtype=torch.float16)
    blk.in_proj.load_from_fp(torch.randn(blk.d_inner + blk.d_ssm + blk.nheads, 128) * 0.05, dev)
    blk.out_proj.load_from_fp(torch.randn(128, blk.d_inner) * 0.05, dev)
    blk.conv_weight = (torch.randn(blk.d_ssm, 4, device=dev) * 0.1).to(torch.float16)
    blk.conv_bias = torch.zeros(blk.d_ssm, device=dev, dtype=torch.float16)
    blk.A_neg = -torch.ones(blk.nheads, device=dev, dtype=torch.float32) * 0.5
    blk.D = torch.ones(blk.nheads, device=dev, dtype=torch.float32)
    blk.dt_bias = torch.zeros(blk.nheads, device=dev, dtype=torch.float32)
    blk.norm_weight = torch.ones(blk.d_inner, device=dev, dtype=torch.float16)

    x = torch.randn(1, 6, 128, device=dev, dtype=torch.float16) * 0.2
    c1 = torch.zeros(1, blk.d_ssm, 4, device=dev, dtype=torch.float16)
    s1 = torch.zeros(1, blk.nheads, blk.headdim, blk.d_state, device=dev, dtype=torch.float32)
    y_prefill = blk(x, c1, s1)

    c2 = torch.zeros_like(c1)
    s2 = torch.zeros_like(s1)
    outs = [blk(x[:, t : t + 1, :], c2, s2) for t in range(6)]
    y_decode = torch.cat(outs, dim=1)

    assert torch.allclose(y_prefill, y_decode, atol=1e-2, rtol=1e-2), f"Mamba2 diff={(y_prefill - y_decode).abs().max().item()}"
    assert torch.allclose(s1, s2, atol=1e-3, rtol=1e-3)
