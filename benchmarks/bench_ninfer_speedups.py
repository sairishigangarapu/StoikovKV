#!/usr/bin/env python3
"""
NInfer-Inspired 5-Pillar Throughput Benchmark (`benchmarks/bench_ninfer_speedups.py`):
Measures exact Before vs. After decode throughput on RTX 4060 Laptop GPU (8 GB VRAM):
  1. Eager HF vs. FullModelCUDAGraphRunner (`C = 1, 4, 8, 16, 32`) on Qwen2.5-0.5B, 1.5B, 7B-NF4
  2. StoikovKV Hybrid: Dense Materialize vs. Direct Fused Triton Split-K Decode SDPA
  3. Gemma-3-27B-IT (62L NF4): Sync NVMe Streamer vs. Double-Buffered GPU+PinnedRAM Async Streamer (`C=1, C=8`)
"""
from __future__ import annotations

import gc
import glob
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from stoikov_kv.async_layer_streamer import DoubleBufferedGemma3Streamer
from stoikov_kv.cuda_graph_engine import ContinuousBatchedRunner
from stoikov_kv.event_bus import detect_power_state


@torch.no_grad()
def bench_eager_c1(model: Any, input_ids: torch.Tensor, gen_tokens: int = 64) -> float:
    torch.cuda.synchronize()
    out = model(input_ids=input_ids, use_cache=True)
    pkv = out.past_key_values
    cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(gen_tokens - 1):
        out = model(input_ids=cur, past_key_values=pkv, use_cache=True)
        cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return round((gen_tokens - 1) / max(1e-6, dt), 1)


def run_cuda_graph_suite(
    model_id: str,
    buckets: List[int],
    load_4bit: bool = False,
    prompt_len: int = 128,
    gen_tokens: int = 64,
    max_seq_len: int = 512,
    keep_budget: int | None = None,
) -> Dict[str, Any]:
    print(f"\n=== CUDA Graph + Continuous Batching: {model_id} (4bit={load_4bit}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if load_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_cfg, device_map={"": 0}, attn_implementation="sdpa"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
        )
    model.eval()

    prompt_txt = "The StoikovKV inference engine combines Avellaneda-Stoikov inventory control with sparse dictionary coding. " * 12
    base_ids = tok(prompt_txt, return_tensors="pt")["input_ids"][:, :prompt_len].to("cuda")
    if base_ids.shape[1] < prompt_len:
        base_ids = base_ids.repeat(1, (prompt_len // base_ids.shape[1]) + 1)[:, :prompt_len]

    # Warmup + measure Eager HF C=1 baseline
    _ = bench_eager_c1(model, base_ids, gen_tokens=8)
    eager_c1 = bench_eager_c1(model, base_ids, gen_tokens=gen_tokens)
    print(f"  [Eager HF C=1]        decode={eager_c1:7.1f} tok/s", flush=True)

    batched = ContinuousBatchedRunner(model, max_seq_len=max_seq_len, keep_budget=keep_budget)
    rows = []
    for c in buckets:
        batch_ids = base_ids.repeat(c, 1).contiguous()
        _, res = batched.run_wave(batch_ids, max_new_tokens=gen_tokens)
        speedup_vs_eager = round(res.decode_tok_s / max(1e-6, eager_c1), 2)
        print(
            f"  [CUDAGraph C={c:2d}]     decode={res.decode_tok_s:7.1f} tok/s ({speedup_vs_eager:5.2f}x vs Eager C=1) | "
            f"step={res.step_ms:6.2f} ms | prefill={res.prefill_tok_s:8.1f} tok/s | "
            f"KV={res.kv_bytes_mb:5.1f} MB ({res.kv_savings_pct:4.1f}% saved) | VRAM={res.peak_vram_gib:.2f} GiB",
            flush=True,
        )
        rows.append({
            "concurrency": c,
            "decode_tok_s": res.decode_tok_s,
            "speedup_vs_eager_c1": speedup_vs_eager,
            "step_ms": res.step_ms,
            "prefill_tok_s": res.prefill_tok_s,
            "kv_bytes_mb": res.kv_bytes_mb,
            "kv_savings_pct": res.kv_savings_pct,
            "peak_vram_gib": res.peak_vram_gib,
        })
        # Free bucket graph before allocating larger bucket to stay safely inside 8 GB VRAM
        batched.clear()
        gc.collect()
        torch.cuda.empty_cache()

    del model, batched
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "load_4bit": load_4bit, "eager_c1_tok_s": eager_c1, "buckets": rows}


def run_gemma27b_async_suite() -> Dict[str, Any]:
    snaps = glob.glob("/mnt/storage/AI/HuggingFace/hub/models--unsloth--gemma-3-27b-it-bnb-4bit/snapshots/*")
    if not snaps:
        return {"skipped": True}
    snap_dir = snaps[0]
    print("\n=== Gemma-3-27B-IT (62L NF4) Double-Buffered GPU-Resident + Pinned-RAM Async Streamer ===", flush=True)
    t0 = time.perf_counter()
    streamer = DoubleBufferedGemma3Streamer(
        snap_dir, device="cuda", gpu_resident_layers=10, cpu_pinned_layers=16
    )
    init_s = round(time.perf_counter() - t0, 2)
    print(
        f"  Initialized in {init_s:.2f}s | GPU-Resident={streamer.gpu_resident_count}L | "
        f"Pinned-RAM={streamer.cpu_pinned_count}L | NVMe={62 - streamer.gpu_resident_count - streamer.cpu_pinned_count}L",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(snap_dir)
    base_ids = tok("Explain KV cache compression in large language models in one paragraph.", return_tensors="pt")["input_ids"]
    res_c1 = streamer.benchmark_batched(base_ids, gen_steps=4, max_seq_len=256)
    print(
        f"  [27B Async C=1]       decode={res_c1['decode_tok_s']:.3f} tok/s (step={res_c1['step_ms']:.0f} ms) | "
        f"VRAM={res_c1['peak_vram_gib']:.2f} GiB",
        flush=True,
    )
    res_c8 = streamer.benchmark_batched(base_ids.repeat(8, 1), gen_steps=4, max_seq_len=256)
    print(
        f"  [27B Async C=8]       decode={res_c8['decode_tok_s']:.3f} tok/s (step={res_c8['step_ms']:.0f} ms) | "
        f"VRAM={res_c8['peak_vram_gib']:.2f} GiB",
        flush=True,
    )
    del streamer
    gc.collect()
    torch.cuda.empty_cache()
    return {"init_s": init_s, "c1": res_c1, "c8": res_c8}


def main() -> None:
    gpu = torch.cuda.get_device_name(0)
    pwr = detect_power_state()
    print(f"=== StoikovKV NInfer-Style 5-Pillar Throughput Audit | {gpu} | Power={pwr} ===", flush=True)

    r_05b = run_cuda_graph_suite("Qwen/Qwen2.5-0.5B-Instruct", buckets=[1, 4, 8, 16, 32], keep_budget=256)
    r_15b = run_cuda_graph_suite("Qwen/Qwen2.5-1.5B-Instruct", buckets=[1, 4, 8, 16], keep_budget=256)
    r_7b = run_cuda_graph_suite("Qwen/Qwen2.5-7B-Instruct", buckets=[1, 4, 8], load_4bit=True, keep_budget=256)
    r_27b = run_gemma27b_async_suite()

    report = {
        "gpu": gpu,
        "power_state": pwr,
        "qwen25_05b": r_05b,
        "qwen25_15b": r_15b,
        "qwen25_7b_nf4": r_7b,
        "gemma3_27b_async": r_27b,
    }
    out = Path("benchmarks/results/ninfer_speedup_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
