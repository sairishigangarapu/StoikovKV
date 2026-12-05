"""
Full Real-Weights Benchmark & Verification Suite for `soketlabs/EKA-1` (52L Hybrid Mamba-2 + MLA + Latent-MoE).

Runs on an 8 GB RTX 4060 Laptop GPU with ZERO OOM:
  1. Streaming byte-offset load of all 52 real layers + 256K embed/lm_head (~3.3 GiB VRAM)
  2. Real-weights streaming calibration (FP64 U_Q, 3-tier roles across 192 MLA heads, FP64 Ridge dict)
  3. Policy Matrix across contexts (512, 1024, 2048, 4096):
     - Full FP16 Baseline
     - Standalone H2O
     - Standalone Lexico
     - StoikovKV Hybrid (3-tier + Avellaneda-Stoikov + Bounded Prefill Decay Floor min=0.35 + Triton)
     Measuring: MLA KV VRAM (MB), KV Savings (%), Logit Cosine, Top-1/Top-5 Agreement, Decode tok/s, Peak VRAM
  4. Multi-Depth Passkey NIAH & Multi-Turn Regime-Shift VPIN Freshness Audit (4 depths @ 2048 tokens)
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

from stoikov_kv.cache import StoikovKVCache
from stoikov_kv.calibration import ROLE_DIFFUSE_LEXICO, ROLE_PEAKED_H2O, ROLE_RETRIEVAL_FP16
from stoikov_kv.controller import OnlineRegimeChangeController
from stoikov_kv.eka_engine import DEFAULT_EKA1_DIR, Eka1HybridForCausalLM, Eka1HybridState


def _build_cache(policy: str, artifacts: Dict[str, Any], max_ctx: int) -> StoikovKVCache | None:
    if policy == "full_fp16":
        return None
    if policy == "standalone_h2o":
        ctrl = OnlineRegimeChangeController(
            keep_ratio=0.15, s_budget=16, enable_hmm_decay=False, enable_stoikov_control=False
        )
        return StoikovKVCache(
            artifacts=artifacts,
            policy_mode="standalone_h2o",
            keep_ratio=0.15,
            n_b=64,
            s_budget=16,
            controller=ctrl,
            enable_hmm_decay=False,
        )
    if policy == "standalone_lexico":
        ctrl = OnlineRegimeChangeController(
            keep_ratio=0.15, s_budget=16, enable_hmm_decay=False, enable_stoikov_control=False
        )
        return StoikovKVCache(
            artifacts=artifacts,
            policy_mode="standalone_lexico",
            keep_ratio=0.15,
            n_b=64,
            s_budget=16,
            controller=ctrl,
            enable_hmm_decay=False,
        )
    if policy == "stoikov_hybrid":
        ctrl = OnlineRegimeChangeController(
            keep_ratio=0.15,
            s_budget=16,
            enable_hmm_decay=True,
            enable_stoikov_control=True,
            inventory_target_tokens=max(512, max_ctx // 2),
        )
        return StoikovKVCache(
            artifacts=artifacts,
            policy_mode="hybrid",
            keep_ratio=0.15,
            n_b=64,
            s_budget=16,
            controller=ctrl,
            enable_hmm_decay=True,
            cache_lexico_reconstructions=True,
        )
    raise ValueError(f"Unknown policy: {policy}")


def _make_prompt_ids(tokenizer: Any, target_len: int, needle_text: str | None = None, depth: float = 0.5) -> torch.Tensor:
    filler = (
        "Distributed systems achieve low tail latency by overlapping memory transfers with compute "
        "and bounding queue depth through closed-loop stochastic control. "
        "In modern transformer inference, key-value cache bandwidth dominates autoregressive decoding. "
    )
    toks = tokenizer.encode(filler, add_special_tokens=False)
    bos = [1]
    if needle_text is None:
        rep = (target_len // len(toks)) + 2
        ids = (bos + toks * rep)[:target_len]
    else:
        n_toks = tokenizer.encode(needle_text, add_special_tokens=False)
        q_toks = tokenizer.encode("\nQuestion: What is the secret vault passkey? Answer: The secret vault passkey is ", add_special_tokens=False)
        rem = max(32, target_len - len(bos) - len(n_toks) - len(q_toks))
        pre_len = int(rem * depth)
        post_len = rem - pre_len
        rep_pre = (pre_len // len(toks)) + 2
        rep_post = (post_len // len(toks)) + 2
        ids = bos + (toks * rep_pre)[:pre_len] + n_toks + (toks * rep_post)[:post_len] + q_toks
        ids = ids[:target_len]
    return torch.tensor([ids], dtype=torch.long)


@torch.inference_mode()
def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)

    print("=" * 78)
    print("STOIKOVKV x SOKETLABS/EKA-1 (52L HYBRID MAMBA-2 + MLA + MOE) FULL BENCHMARK")
    print("=" * 78)

    t0 = time.perf_counter()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(DEFAULT_EKA1_DIR) / "tokenizer.json"),
    )
    model = Eka1HybridForCausalLM.from_safetensors(DEFAULT_EKA1_DIR, device="cuda")
    load_s = time.perf_counter() - t0
    base_vram_gb = torch.cuda.memory_allocated(dev) / (1024**3)
    print(f"[1/4] Loaded 52L EKA-1 real weights in {load_s:.2f}s | Resident VRAM: {base_vram_gb:.2f} GiB")

    # 2. Calibration
    t1 = time.perf_counter()
    calib_ids = _make_prompt_ids(tokenizer, 512)
    artifacts = model.calibrate_stoikov_artifacts(calib_ids, rank_r=16, n_atoms=512)
    calib_s = time.perf_counter() - t1
    roles = artifacts["head_roles"]
    n_ret = int((roles == ROLE_RETRIEVAL_FP16).sum().item())
    n_h2o = int((roles == ROLE_PEAKED_H2O).sum().item())
    n_lex = int((roles == ROLE_DIFFUSE_LEXICO).sum().item())
    print(
        f"[2/4] Calibrated 6x32=192 MLA heads in {calib_s:.2f}s | "
        f"Roles: RET={n_ret}, H2O={n_h2o}, LEX={n_lex} | "
        f"FP64 Ridge Max Res: {artifacts['ridge_max_residual']:.2e}"
    )

    results: Dict[str, Any] = {
        "model": "soketlabs/EKA-1",
        "architecture": "52L Hybrid (23 Mamba-2 + 6 MLA [32H, d_k=192, d_v=128] + 23 MoE Shared Experts)",
        "gpu": torch.cuda.get_device_name(dev),
        "load_time_s": round(load_s, 3),
        "resident_vram_gib": round(base_vram_gb, 3),
        "calibration_time_s": round(calib_s, 3),
        "head_roles": {"retrieval_fp16": n_ret, "peaked_h2o": n_h2o, "diffuse_lexico": n_lex},
        "ridge_max_residual": artifacts["ridge_max_residual"],
        "context_matrix": [],
        "niah_depths": [],
        "regime_shift": {},
    }

    # 3. Context Matrix: 512, 1024, 2048, 4096
    print("\n[3/4] Running Policy Matrix across Contexts [512, 1024, 2048, 4096]...")
    gen_steps = 24
    policies = ["full_fp16", "standalone_h2o", "standalone_lexico", "stoikov_hybrid"]

    for ctx in [512, 1024, 2048, 4096]:
        prompt_ids = _make_prompt_ids(tokenizer, ctx).to(dev)
        ref_logits = None
        ref_kv_bytes = None
        print(f"\n  --- Context T = {ctx} (+ {gen_steps} decode tokens) ---")
        for pol in policies:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

            scache = _build_cache(pol, artifacts, ctx)
            state = Eka1HybridState(
                bsz=1, max_seq_len=ctx + gen_steps + 32, device=dev, stoikov_cache=scache
            )

            # Prefill
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            logits = model.forward(prompt_ids, state, logits_to_keep=1, chunk_size=512)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - tp0) * 1000.0

            prefill_logits = logits[0, -1, :].float().detach().clone()
            if pol == "full_fp16":
                ref_logits = prefill_logits
                cos_sim = 1.0
                top1_match = True
                top5_overlap = 1.0
            else:
                cos_sim = float(F.cosine_similarity(prefill_logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
                top1_match = bool(int(prefill_logits.argmax()) == int(ref_logits.argmax()))
                t5_ref = set(ref_logits.topk(5).indices.tolist())
                t5_pol = set(prefill_logits.topk(5).indices.tolist())
                top5_overlap = len(t5_ref & t5_pol) / 5.0

            # Decode gen_steps tokens
            next_tok = prefill_logits.argmax().view(1, 1)
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            for _ in range(gen_steps):
                out_l = model.forward(next_tok, state, logits_to_keep=1)
                next_tok = out_l[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - td0
            tok_s = gen_steps / max(decode_s, 1e-6)

            kv_bytes = state.mla_kv_bytes()
            if pol == "full_fp16":
                ref_kv_bytes = kv_bytes
            kv_mb = kv_bytes / (1024**2)
            savings_pct = (1.0 - kv_bytes / max(1, ref_kv_bytes)) * 100.0
            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)

            row = {
                "context": ctx,
                "policy": pol,
                "mla_kv_mb": round(kv_mb, 2),
                "kv_savings_pct": round(savings_pct, 2),
                "logit_cosine": round(cos_sim, 5),
                "top1_match": top1_match,
                "top5_overlap": round(top5_overlap, 2),
                "prefill_ms": round(prefill_ms, 1),
                "decode_tok_s": round(tok_s, 2),
                "peak_vram_gib": round(peak_gb, 2),
            }
            results["context_matrix"].append(row)
            print(
                f"    {pol:18s} | KV: {kv_mb:6.2f} MB ({savings_pct:5.1f}% saved) | "
                f"Cos: {cos_sim:.4f} | Top1: {str(top1_match):5s} | Top5: {top5_overlap:.2f} | "
                f"Decode: {tok_s:5.2f} tok/s | Peak: {peak_gb:.2f} GiB"
            )
            del state, scache, logits, prefill_logits
            gc.collect()
            torch.cuda.empty_cache()

    # 4. Multi-Depth Passkey NIAH Fidelity (2048 tokens, 4 depths) + Multi-Turn Regime Shift
    print("\n[4/4] Running 4-Depth Passkey NIAH Fidelity (T=2048) & Multi-Turn VPIN Regime-Shift Audit...")
    depths = [0.10, 0.35, 0.65, 0.90]
    needle = " IMPORTANT RECORD: The secret vault passkey is 73918. Remember 73918 carefully. "
    for d in depths:
        p_ids = _make_prompt_ids(tokenizer, 2048, needle_text=needle, depth=d).to(dev)
        ref_l = None
        depth_rec: Dict[str, Any] = {"depth": d}
        for pol in ["full_fp16", "standalone_h2o", "stoikov_hybrid"]:
            gc.collect()
            torch.cuda.empty_cache()
            scache = _build_cache(pol, artifacts, 2048)
            state = Eka1HybridState(bsz=1, max_seq_len=2112, device=dev, stoikov_cache=scache)
            logits = model.forward(p_ids, state, logits_to_keep=1, chunk_size=512)[0, -1, :].float().detach()
            if pol == "full_fp16":
                ref_l = logits
            else:
                cos_d = float(F.cosine_similarity(logits.unsqueeze(0), ref_l.unsqueeze(0)).item())
                t1_d = bool(int(logits.argmax()) == int(ref_l.argmax()))
                kv_mb = state.mla_kv_bytes() / (1024**2)
                depth_rec[pol] = {"logit_cosine": round(cos_d, 5), "top1_match": t1_d, "mla_kv_mb": round(kv_mb, 2)}
            del state, scache, logits
        results["niah_depths"].append(depth_rec)
        print(
            f"    Depth {int(d*100):2d}% | H2O cos={depth_rec['standalone_h2o']['logit_cosine']:.4f} "
            f"(top1={depth_rec['standalone_h2o']['top1_match']}) | "
            f"StoikovKV cos={depth_rec['stoikov_hybrid']['logit_cosine']:.4f} "
            f"(top1={depth_rec['stoikov_hybrid']['top1_match']}, KV={depth_rec['stoikov_hybrid']['mla_kv_mb']:.2f} MB)"
        )

    # Multi-turn abrupt topic shift test (Python -> CSS)
    turn1 = "def quicksort(arr): return arr if len(arr)<=1 else quicksort([x for x in arr[1:] if x<arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x>=arr[0]])\n" * 40
    turn2 = ".glass-card { backdrop-filter: blur(20px); background: rgba(255,255,255,0.12); border-radius: 16px; box-shadow: 0 8px 32px rgba(0,0,0,0.2); }\n" * 40
    ids_t1 = torch.tensor([tokenizer.encode(turn1, add_special_tokens=True)[:768]], dtype=torch.long, device=dev)
    ids_t2 = torch.tensor([tokenizer.encode(turn2, add_special_tokens=False)[:768]], dtype=torch.long, device=dev)
    scache = _build_cache("stoikov_hybrid", artifacts, 1536)
    state = Eka1HybridState(bsz=1, max_seq_len=1600, device=dev, stoikov_cache=scache)
    _ = model.forward(ids_t1, state, logits_to_keep=1, chunk_size=256)
    shifts_before = int(scache.controller.shift_events)
    _ = model.forward(ids_t2, state, logits_to_keep=1, chunk_size=256)
    shifts_after = int(scache.controller.shift_events)
    tel = scache.get_telemetry_summary()
    comp_ratio = float(tel.get("compressed_bytes", 0)) / max(1.0, float(tel.get("fp16_bytes", 1)))
    results["regime_shift"] = {
        "shifts_turn1": shifts_before,
        "shifts_after_turn2": shifts_after,
        "vpin": round(float(scache.controller.last_vpin), 4),
        "keep_ratio_final": round(float(scache.controller.last_keep_ratio), 4),
        "mla_kv_mb": round(state.mla_kv_bytes() / (1024**2), 2),
        "memory_ratio": round(comp_ratio, 4),
    }
    print(f"    Multi-Turn Topic Shift (Python -> CSS): shifts={shifts_before} -> {shifts_after}, "
          f"VPIN={results['regime_shift']['vpin']}, keep_ratio={results['regime_shift']['keep_ratio_final']}")

    out_path = Path("benchmarks/results/eka1_full_suite_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full EKA-1 results to {out_path}")


if __name__ == "__main__":
    main()
