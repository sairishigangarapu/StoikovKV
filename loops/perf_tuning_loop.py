#!/usr/bin/env python3
"""
Fast Performance Tuning & Non-Regression Loop (`loops/perf_tuning_loop.py`).

Runs deterministic kernel, codec, and optional live Inkling-2-Mini microbenchmarks,
comparing against `loops/perf_baseline.json` (or updating it with `--save-baseline`).

Usage:
  .venv/bin/python loops/perf_tuning_loop.py
  .venv/bin/python loops/perf_tuning_loop.py --inkling
  .venv/bin/python loops/perf_tuning_loop.py --save-baseline
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

from stoikov_kv.elastic_lexico import ElasticLexicoCodec
from stoikov_kv.triton_kernels import (
    can_use_triton,
    detect_gpu_profile,
    triton_fused_kv_lexico_materialize,
    triton_fused_write_probe,
)

BASELINE_PATH = REPO_ROOT / "loops" / "perf_baseline.json"


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_kernels() -> Dict[str, Any]:
    prof = detect_gpu_profile()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res: Dict[str, Any] = {"device": prof.device_name, "backend": prof.backend, "arch": prof.arch}

    # 1. Speculative two-stage sparse encoding (512 mixed vectors, d=128, N=1024, s=16)
    torch.manual_seed(42)
    D = torch.nn.functional.normalize(torch.randn(1, 128, 1024, device=dev), p=2.0, dim=1)
    codec = ElasticLexicoCodec(D=D)
    easy_idx = torch.randint(0, 1024, (256, 2), device=dev)
    easy_c = torch.randn(256, 2, device=dev)
    easy_x = torch.stack([(D[0, :, easy_idx[i]] @ easy_c[i]) for i in range(256)], dim=0)
    X = torch.cat([easy_x, torch.randn(256, 128, device=dev)], dim=0)

    # Warmup + time
    _ = codec.encode(X, 0, s=16)
    _ = codec.speculative_encode(X, 0, s=16, residual_threshold=0.45)
    _sync(dev)
    t0 = time.perf_counter()
    i1, q1 = codec.encode(X, 0, s=16)
    _sync(dev)
    t_1step = (time.perf_counter() - t0) * 1e3
    c1 = torch.nn.functional.cosine_similarity(X, codec.decode(i1, q1, 0, active_atoms=16), dim=-1).mean().item()

    _sync(dev)
    t0 = time.perf_counter()
    is_, qs, st = codec.speculative_encode(X, 0, s=16, residual_threshold=0.45)
    _sync(dev)
    t_spec = (time.perf_counter() - t0) * 1e3
    c2 = torch.nn.functional.cosine_similarity(X, codec.decode(is_, qs, 0, active_atoms=16), dim=-1).mean().item()

    res["encode_1step_ms"] = round(t_1step, 3)
    res["encode_1step_cos"] = round(c1, 4)
    res["spec_encode_ms"] = round(t_spec, 3)
    res["spec_encode_cos"] = round(c2, 4)
    res["spec_encode_accept_rate"] = round(st["speculative_accept_rate"], 4)

    # 2. Live Triton Fused Write Probe & Materialize (when Triton GPU available)
    if dev.type == "cuda" and can_use_triton(X):
        B, H, T, d, r = 1, 8, 64, 128, 16
        k = torch.randn((B, H, T, d), device=dev, dtype=torch.float16)
        v = torch.randn((B, H, T, d), device=dev, dtype=torch.float16)
        u_q = torch.nn.functional.normalize(torch.randn((H, d, r), device=dev, dtype=torch.float16), p=2.0, dim=1)
        _ = triton_fused_write_probe(k, v, u_q, start_pos=64)
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = triton_fused_write_probe(k, v, u_q, start_pos=64)
        _sync(dev)
        res["triton_probe_64tok_ms"] = round(((time.perf_counter() - t0) / 50.0) * 1e3, 4)

        T_lex, T_loc, s = 2048, 64, 16
        idx_k = torch.randint(0, 1024, (B, H, T_lex, s), device=dev, dtype=torch.int16)
        idx_v = torch.randint(0, 1024, (B, H, T_lex, s), device=dev, dtype=torch.int16)
        val_k = torch.randint(-127, 127, (B, H, T_lex, s), device=dev, dtype=torch.int8)
        val_v = torch.randint(-127, 127, (B, H, T_lex, s), device=dev, dtype=torch.int8)
        sc_k = torch.rand((B, H, T_lex), device=dev, dtype=torch.float16) * 0.1 + 0.01
        sc_v = torch.rand((B, H, T_lex), device=dev, dtype=torch.float16) * 0.1 + 0.01
        D_fp16 = D[0].to(torch.float16).contiguous()
        loc_k = torch.randn((B, H, T_loc, d), device=dev, dtype=torch.float16)
        loc_v = torch.randn((B, H, T_loc, d), device=dev, dtype=torch.float16)
        _ = triton_fused_kv_lexico_materialize(idx_k, val_k, sc_k, idx_v, val_v, sc_v, D_fp16, loc_k, loc_v, active_atoms=s)
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(30):
            _ = triton_fused_kv_lexico_materialize(idx_k, val_k, sc_k, idx_v, val_v, sc_v, D_fp16, loc_k, loc_v, active_atoms=s)
        _sync(dev)
        res["triton_materialize_2k_ms"] = round(((time.perf_counter() - t0) / 30.0) * 1e3, 4)

    return res


def bench_inkling() -> Dict[str, Any]:
    from stoikov_kv.inkling_engine import DEFAULT_INKLING_PATH
    from stoikov_kv.server import StoikovInferenceEngine

    engine = StoikovInferenceEngine.from_pretrained(
        model_name=DEFAULT_INKLING_PATH, use_real_model=True, gamma_spec=6, speculative=True
    )
    prompt = (
        "Prompt: Write a comprehensive high-performance Python class implementing a "
        "multi-producer multi-consumer ring buffer with atomic sequence numbers.\nAnswer:\n"
    )
    _ = engine.generate_text(prompt=prompt, max_new_tokens=8, temperature=0.0, speculative=False, policy_mode="full_fp16")
    _ = engine.generate_text(prompt=prompt, max_new_tokens=10, temperature=0.0, speculative=True, policy_mode="hybrid")
    b = engine.generate_text(prompt=prompt, max_new_tokens=96, temperature=0.0, speculative=False, policy_mode="full_fp16")
    s = engine.generate_text(prompt=prompt, max_new_tokens=96, temperature=0.0, speculative=True, policy_mode="hybrid")
    b_tps = float(b["telemetry"]["tokens_per_sec"])
    s_tps = float(s["telemetry"]["tokens_per_sec"])
    return {
        "inkling_fp16_tok_s": round(b_tps, 2),
        "inkling_stoikov_tok_s": round(s_tps, 2),
        "inkling_speedup_x": round(s_tps / max(b_tps, 1e-6), 2),
        "inkling_accept_rate": round(float(s["telemetry"]["acceptance_rate"]), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inkling", action="store_true", help="Also run live Inkling-2-Mini 96-token GPU race")
    ap.add_argument("--save-baseline", action="store_true", help="Save measured metrics to loops/perf_baseline.json")
    args = ap.parse_args()

    metrics = bench_kernels()
    if args.inkling:
        metrics.update(bench_inkling())

    print(json.dumps(metrics, indent=2))
    if args.save_baseline:
        BASELINE_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"[perf_tuning_loop] Saved baseline to {BASELINE_PATH}")
    elif BASELINE_PATH.is_file():
        base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        print("\n--- Delta vs loops/perf_baseline.json ---")
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and isinstance(base.get(k), (int, float)):
                diff = v - base[k]
                print(f"  {k:28s}: {base[k]} -> {v} ({diff:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
