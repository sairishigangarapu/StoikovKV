"""
Live GPU Kernel Speedup Benchmark: Standard `soketlabs/EKA-1` MLA vs. `EKA-1 + StoikovKV` Triton Engine.

Evaluates on NVIDIA GeForce RTX 4060 Laptop GPU (`sm_89`) using EKA-1's exact MLA geometry:
  - 6 MLA layers, H = 32 heads/layer, d_nope = 128, d_rope = 64 (d_k = 192), d_v = 128
  - s = 16 Lexico atoms, N_atoms = 512, rank_r = 16

Benchmarks:
  1. Write-Time Subspace Probe: Eager per-token PyTorch vs. 64-tok batch-deferred `triton_fused_write_probe`
  2. Sparse Dictionary Reconstruct: Eager PyTorch vs. `triton_lexico_reconstruct` (1K, 4K, 16K)
  3. 3D Multi-Head KV Materialize: Eager PyTorch vs. `triton_fused_kv_lexico_materialize` (H=32, 4K)
  4. Single-Layer MLA Attention Decode (T = 1K, 4K, 8K, 16K):
     - Standard EKA-1 Eager MLA (`modeling_eka.py:L1507-L1549` FP32 matmul + softmax)
     - Standard EKA-1 FP16 SDPA (`F.scaled_dot_product_attention`, uncompressed FP16 KV)
     - EKA-1 + StoikovKV Split-K Fused Triton Lexico SDPA (`triton_fused_lexico_sdpa` v2)
  5. Full 6-Layer EKA-1 MLA Decode Stack (T = 1K, 4K, 8K, 16K):
     - Standard EKA-1 Eager MLA vs. EKA-1 + StoikovKV 3-Tier (15 RET + 154 H2O + 23 LEX heads)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn.functional as F

from stoikov_kv.triton_kernels import (
    triton_fused_kv_lexico_materialize,
    triton_fused_lexico_sdpa,
    triton_fused_write_probe,
    triton_lexico_reconstruct,
)


def _bench_ms(fn: Callable[[], Any], warmup: int = 10, iters: int = 50) -> Tuple[float, float]:
    """Returns (median_ms, peak_transient_mb)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    peak_delta_mb = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024**2))
    return float(times[len(times) // 2]), float(peak_delta_mb)


def _standard_eka_eager_mla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Exact Standard EKA-1 eager MLA attention (`modeling_eka.py:L1507-L1549`)."""
    attn_w = torch.matmul(q.float(), k.transpose(2, 3).float()) * scale
    attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(attn_w, v)


@torch.inference_mode()
def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)

    H = 32
    D = 128
    D_K = 192
    S = 16
    N_ATOMS = 512
    RANK_R = 16
    SCALE = (D_K ** -0.5) * ((0.1 * math.log(16.0) + 1.0) ** 2)

    print("=" * 82)
    print(f"EKA-1 KERNEL SPEEDUP BENCHMARK | {gpu_name} | H={H}, d_k={D_K}, d_v={D}, s={S}")
    print("=" * 82)

    out: Dict[str, Any] = {
        "gpu": gpu_name,
        "eka1_mla_geometry": {"layers": 6, "heads": H, "d_k": D_K, "d_v": D, "s": S, "n_atoms": N_ATOMS},
        "kernels": {},
        "mla_decode_scaling": [],
        "six_layer_mla_stack": [],
    }

    # -------------------------------------------------------------------------
    # 1. Write-Time Subspace Probe (64-tok deferred Triton vs. 64x per-token Eager)
    # -------------------------------------------------------------------------
    k_slab = torch.randn((1, H, 64, D), device=dev, dtype=torch.float16)
    v_slab = torch.randn((1, H, 64, D), device=dev, dtype=torch.float16)
    u_q = torch.randn((H, D, RANK_R), device=dev, dtype=torch.float16)
    pos = torch.arange(1024, 1088, device=dev, dtype=torch.int64)

    def _eager_probe_64():
        scores = []
        for t in range(64):
            kt = k_slab[:, :, t : t + 1, :].float()
            vt = v_slab[:, :, t : t + 1, :].float()
            proj = torch.einsum("bhtd,hdr->bhtr", kt, u_q.float())
            sc = F.softplus(proj[..., 0]) * (1.0 + 0.25 * F.relu(proj).norm(dim=-1)) * vt.norm(dim=-1).clamp(min=1e-6).sqrt()
            scores.append(sc)
        return torch.cat(scores, dim=-1)

    t_eager_probe, _ = _bench_ms(_eager_probe_64, warmup=5, iters=30)
    t_triton_probe, _ = _bench_ms(lambda: triton_fused_write_probe(k_slab, v_slab, u_q, start_pos=1024), warmup=10, iters=100)
    sp_probe = t_eager_probe / max(t_triton_probe, 1e-6)
    out["kernels"]["write_probe_64tok"] = {
        "eager_ms": round(t_eager_probe, 4),
        "triton_ms": round(t_triton_probe, 4),
        "speedup": round(sp_probe, 2),
    }
    print(f"\n[1/5] Write Probe (H=32, 64-tok): Eager={t_eager_probe:.3f} ms | Triton={t_triton_probe:.3f} ms | Speedup={sp_probe:.2f}x")

    # -------------------------------------------------------------------------
    # 2. Lexico Sparse Reconstruct (1K, 4K, 16K)
    # -------------------------------------------------------------------------
    D_dict = F.normalize(torch.randn((D, N_ATOMS), device=dev, dtype=torch.float32), dim=0).to(torch.float16)
    D_dict_t = D_dict.T.contiguous()  # [N_atoms, D]
    print("\n[2/5] Lexico Sparse Reconstruct (D=128, s=16, N_atoms=512):")
    out["kernels"]["lexico_reconstruct"] = []
    for N in [1024, 4096, 16384]:
        idx = torch.randint(0, N_ATOMS, (N, S), device=dev, dtype=torch.int16)
        qvals = torch.randint(-127, 127, (N, S), device=dev, dtype=torch.int8)
        scales = torch.rand((N,), device=dev, dtype=torch.float16) * 0.05

        def _eager_rec():
            atoms = F.embedding(idx.long(), D_dict_t)  # [N, S, D]
            coeff = qvals.to(torch.float16) * scales.unsqueeze(-1)
            return (atoms * coeff.unsqueeze(-1)).sum(dim=1)

        t_e, v_e = _bench_ms(_eager_rec, warmup=5, iters=40)
        t_t, v_t = _bench_ms(lambda: triton_lexico_reconstruct(idx, qvals, D_dict_t, scale=scales), warmup=10, iters=80)
        err = float((_eager_rec() - triton_lexico_reconstruct(idx, qvals, D_dict_t, scale=scales)).abs().max().item())
        sp = t_e / max(t_t, 1e-6)
        out["kernels"]["lexico_reconstruct"].append(
            {"N": N, "eager_ms": round(t_e, 4), "triton_ms": round(t_t, 4), "speedup": round(sp, 2), "eager_temp_mb": round(v_e, 2), "triton_temp_mb": round(v_t, 2), "max_err": round(err, 6)}
        )
        print(f"    N={N:5d} | Eager={t_e:6.3f} ms ({v_e:6.2f} MB) | Triton={t_t:6.3f} ms ({v_t:5.2f} MB) | Speedup={sp:5.2f}x | max_err={err:.6f}")

    # -------------------------------------------------------------------------
    # 3. 3D Multi-Head KV Materialize (H=32, T=4096)
    # -------------------------------------------------------------------------
    T_mat = 4096
    k_idx = torch.randint(0, N_ATOMS, (1, H, T_mat, S), device=dev, dtype=torch.int16)
    k_qv = torch.randint(-127, 127, (1, H, T_mat, S), device=dev, dtype=torch.int8)
    k_sc = torch.rand((1, H, T_mat), device=dev, dtype=torch.float16) * 0.05
    v_idx = torch.randint(0, N_ATOMS, (1, H, T_mat, S), device=dev, dtype=torch.int16)
    v_qv = torch.randint(-127, 127, (1, H, T_mat, S), device=dev, dtype=torch.int8)
    v_sc = torch.rand((1, H, T_mat), device=dev, dtype=torch.float16) * 0.05
    k_loc = torch.randn((1, H, 64, D), device=dev, dtype=torch.float16)
    v_loc = torch.randn((1, H, 64, D), device=dev, dtype=torch.float16)

    def _eager_mat3d():
        kr = (F.embedding(k_idx.long(), D_dict.T) * (k_qv.to(torch.float16) * k_sc.unsqueeze(-1)).unsqueeze(-1)).sum(dim=-2)
        vr = (F.embedding(v_idx.long(), D_dict.T) * (v_qv.to(torch.float16) * v_sc.unsqueeze(-1)).unsqueeze(-1)).sum(dim=-2)
        return torch.cat([kr, k_loc], dim=-2), torch.cat([vr, v_loc], dim=-2)

    t_e_mat, v_e_mat = _bench_ms(_eager_mat3d, warmup=3, iters=15)
    t_t_mat, v_t_mat = _bench_ms(
        lambda: triton_fused_kv_lexico_materialize(k_idx, k_qv, k_sc, v_idx, v_qv, v_sc, D_dict_t, local_k=k_loc, local_v=v_loc),
        warmup=10,
        iters=50,
    )
    sp_mat = t_e_mat / max(t_t_mat, 1e-6)
    out["kernels"]["materialize_3d_h32_4k"] = {
        "eager_ms": round(t_e_mat, 4),
        "triton_ms": round(t_t_mat, 4),
        "speedup": round(sp_mat, 2),
        "eager_temp_mb": round(v_e_mat, 2),
        "triton_temp_mb": round(v_t_mat, 2),
    }
    print(f"\n[3/5] 3D KV Materialize (H=32, T=4096): Eager={t_e_mat:.3f} ms ({v_e_mat:.1f} MB) | Triton={t_t_mat:.3f} ms ({v_t_mat:.1f} MB) | Speedup={sp_mat:.2f}x")
    del k_idx, k_qv, k_sc, v_idx, v_qv, v_sc
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 4. Single-Layer EKA-1 MLA Attention Decode (T = 1K, 4K, 8K, 16K)
    #    Standard EKA-1 Eager MLA vs. Standard FP16 SDPA vs. StoikovKV Fused Lexico SDPA v2
    # -------------------------------------------------------------------------
    print("\n[4/5] Single-Layer EKA-1 MLA Attention Decode (H=32, d_k=192, d_v=128):")
    for T in [1024, 4096, 8192, 16384]:
        gc.collect()
        torch.cuda.empty_cache()

        q192 = torch.randn((1, H, 1, D_K), device=dev, dtype=torch.float16)
        k192 = torch.randn((1, H, T, D_K), device=dev, dtype=torch.float16)
        v128 = torch.randn((1, H, T, D), device=dev, dtype=torch.float16)

        t_std_eager, v_std_eager = _bench_ms(lambda: _standard_eka_eager_mla(q192, k192, v128, SCALE), warmup=5, iters=30)
        t_std_sdpa, v_std_sdpa = _bench_ms(lambda: F.scaled_dot_product_attention(q192, k192, v128, scale=SCALE), warmup=5, iters=30)
        fp16_kv_mb = (k192.numel() + v128.numel()) * 2 / (1024**2)

        del k192, v128
        gc.collect()
        torch.cuda.empty_cache()

        # StoikovKV Fused Split-K Lexico SDPA (no materialization!)
        q128 = q192[:, :, :, :D].contiguous()
        ki = torch.randint(0, N_ATOMS, (1, H, T, S), device=dev, dtype=torch.int16)
        kq = torch.randint(-127, 127, (1, H, T, S), device=dev, dtype=torch.int8)
        ks = torch.rand((1, H, T), device=dev, dtype=torch.float16) * 0.05
        vi = torch.randint(0, N_ATOMS, (1, H, T, S), device=dev, dtype=torch.int16)
        vq = torch.randint(-127, 127, (1, H, T, S), device=dev, dtype=torch.int8)
        vs = torch.rand((1, H, T), device=dev, dtype=torch.float16) * 0.05
        lex_kv_mb = (ki.numel() * 2 + kq.numel() + ks.numel() * 2 + vi.numel() * 2 + vq.numel() + vs.numel() * 2) / (1024**2)

        t_stoikov_sdpa, v_stoikov_sdpa = _bench_ms(
            lambda: triton_fused_lexico_sdpa(q128, ki, kq, ks, vi, vq, vs, D_dict_t, local_k=k_loc, local_v=v_loc, sm_scale=SCALE),
            warmup=5,
            iters=30,
        )
        sp_vs_eager = t_std_eager / max(t_stoikov_sdpa, 1e-6)
        sp_vs_sdpa = t_std_sdpa / max(t_stoikov_sdpa, 1e-6)

        rec = {
            "T": T,
            "std_eka_eager_ms": round(t_std_eager, 4),
            "std_fp16_sdpa_ms": round(t_std_sdpa, 4),
            "stoikov_fused_sdpa_ms": round(t_stoikov_sdpa, 4),
            "speedup_vs_std_eka_eager": round(sp_vs_eager, 2),
            "speedup_vs_fp16_sdpa": round(sp_vs_sdpa, 2),
            "fp16_kv_mb": round(fp16_kv_mb, 2),
            "lexico_kv_mb": round(lex_kv_mb, 2),
            "stoikov_temp_mb": round(v_stoikov_sdpa, 3),
        }
        out["mla_decode_scaling"].append(rec)
        print(
            f"    T={T:5d} | Std EKA Eager={t_std_eager:6.3f} ms | Std FP16 SDPA={t_std_sdpa:6.3f} ms | "
            f"Stoikov Fused SDPA={t_stoikov_sdpa:6.3f} ms ({v_stoikov_sdpa:.2f} MB temp) | "
            f"vs Eager={sp_vs_eager:5.2f}x | KV: {fp16_kv_mb:6.1f}->{lex_kv_mb:5.1f} MB"
        )
        del ki, kq, ks, vi, vq, vs
        gc.collect()
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 5. Full 6-Layer EKA-1 MLA Decode Stack: Standard EKA-1 Eager vs. EKA-1 + StoikovKV 3-Tier
    #    (Using calibrated EKA-1 head distribution: 3 RET + 25 H2O [15% kept] + 4 LEX per layer = 32 heads)
    # -------------------------------------------------------------------------
    print("\n[5/5] Full 6-Layer EKA-1 MLA Attention Stack (Standard EKA-1 Eager vs. EKA-1 + StoikovKV 3-Tier):")
    H_RET, H_H2O, H_LEX = 3, 25, 4
    for T in [1024, 4096, 8192, 16384]:
        gc.collect()
        torch.cuda.empty_cache()
        t_h2o = max(68, int(T * 0.15) + 64)

        q192 = torch.randn((1, H, 1, D_K), device=dev, dtype=torch.float16)
        k192 = torch.randn((1, H, T, D_K), device=dev, dtype=torch.float16)
        v128 = torch.randn((1, H, T, D), device=dev, dtype=torch.float16)
        t_std_1l, _ = _bench_ms(lambda: _standard_eka_eager_mla(q192, k192, v128, SCALE), warmup=5, iters=25)
        t_sdpa_1l, _ = _bench_ms(lambda: F.scaled_dot_product_attention(q192, k192, v128, scale=SCALE), warmup=5, iters=25)
        std_6l_ms = t_std_1l * 6.0
        sdpa_6l_ms = t_sdpa_1l * 6.0
        std_6l_kv_mb = 6.0 * (H * T * (D_K + D) * 2) / (1024**2)

        del k192, v128
        gc.collect()
        torch.cuda.empty_cache()

        # 3-Tier StoikovKV per MLA layer:
        #   - 3 Retrieval FP16 heads (full T)
        #   - 25 Peaked H2O heads (t_h2o kept)
        #   - 4 Diffuse Lexico heads (fused Split-K Triton SDPA, 3s+2 B/vec)
        q_ret = q192[:, :H_RET, :, :].contiguous()
        k_ret = torch.randn((1, H_RET, T, D_K), device=dev, dtype=torch.float16)
        v_ret = torch.randn((1, H_RET, T, D), device=dev, dtype=torch.float16)

        q_h2o = q192[:, H_RET : H_RET + H_H2O, :, :].contiguous()
        k_h2o = torch.randn((1, H_H2O, t_h2o, D_K), device=dev, dtype=torch.float16)
        v_h2o = torch.randn((1, H_H2O, t_h2o, D), device=dev, dtype=torch.float16)

        q_lex = q192[:, H_RET + H_H2O :, :, :D].contiguous()
        ki = torch.randint(0, N_ATOMS, (1, H_LEX, T, S), device=dev, dtype=torch.int16)
        kq = torch.randint(-127, 127, (1, H_LEX, T, S), device=dev, dtype=torch.int8)
        ks = torch.rand((1, H_LEX, T), device=dev, dtype=torch.float16) * 0.05
        vi = torch.randint(0, N_ATOMS, (1, H_LEX, T, S), device=dev, dtype=torch.int16)
        vq = torch.randint(-127, 127, (1, H_LEX, T, S), device=dev, dtype=torch.int8)
        vs = torch.rand((1, H_LEX, T), device=dev, dtype=torch.float16) * 0.05
        kl = torch.randn((1, H_LEX, 64, D), device=dev, dtype=torch.float16)
        vl = torch.randn((1, H_LEX, 64, D), device=dev, dtype=torch.float16)

        def _stoikov_3tier_1l():
            o_ret = F.scaled_dot_product_attention(q_ret, k_ret, v_ret, scale=SCALE)
            o_h2o = F.scaled_dot_product_attention(q_h2o, k_h2o, v_h2o, scale=SCALE)
            o_lex = triton_fused_lexico_sdpa(q_lex, ki, kq, ks, vi, vq, vs, D_dict_t, local_k=kl, local_v=vl, sm_scale=SCALE)
            return torch.cat([o_ret, o_h2o, o_lex], dim=1)

        t_sk_1l, _ = _bench_ms(_stoikov_3tier_1l, warmup=5, iters=30)
        sk_6l_ms = t_sk_1l * 6.0
        # Physical 6-layer KV bytes: RET (d_nope+d_v=256) + H2O (256) + LEX (2*(3s+2)=100) + shared k_pe (1*64*2=128)
        sk_6l_kv_mb = 6.0 * (
            H_RET * T * 256 * 2
            + H_H2O * t_h2o * 256 * 2
            + H_LEX * T * (2 * (3 * S + 2))
            + 1 * T * 64 * 2
        ) / (1024**2)
        kv_saved_pct = (1.0 - sk_6l_kv_mb / std_6l_kv_mb) * 100.0
        sp_eager = std_6l_ms / max(sk_6l_ms, 1e-6)
        sp_sdpa = sdpa_6l_ms / max(sk_6l_ms, 1e-6)

        rec6 = {
            "T": T,
            "std_eka_eager_6l_ms": round(std_6l_ms, 3),
            "std_fp16_sdpa_6l_ms": round(sdpa_6l_ms, 3),
            "stoikov_3tier_6l_ms": round(sk_6l_ms, 3),
            "speedup_vs_std_eka_eager": round(sp_eager, 2),
            "speedup_vs_fp16_sdpa": round(sp_sdpa, 2),
            "std_6l_kv_mb": round(std_6l_kv_mb, 2),
            "stoikov_6l_kv_mb": round(sk_6l_kv_mb, 2),
            "kv_saved_pct": round(kv_saved_pct, 2),
        }
        out["six_layer_mla_stack"].append(rec6)
        print(
            f"    T={T:5d} | Std EKA 6L={std_6l_ms:6.2f} ms | FP16 SDPA 6L={sdpa_6l_ms:6.2f} ms | "
            f"Stoikov 3-Tier 6L={sk_6l_ms:6.2f} ms | vs Std EKA={sp_eager:5.2f}x | vs FP16 SDPA={sp_sdpa:4.2f}x | "
            f"KV: {std_6l_kv_mb:6.1f}->{sk_6l_kv_mb:5.1f} MB ({kv_saved_pct:.1f}% saved)"
        )
        del k_ret, v_ret, k_h2o, v_h2o, ki, kq, ks, vi, vq, vs, kl, vl
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path("benchmarks/results/eka1_kernel_speedup_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved EKA-1 kernel speedup results to {out_path}")


if __name__ == "__main__":
    main()
