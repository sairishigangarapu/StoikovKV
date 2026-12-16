#!/usr/bin/env python3
"""
Live All-Model Benchmark for `FastW4TransformerEngine` (Pure Python + Triton W4A16 + CUDAGraph).
Tests coherent generation + C=1 decode throughput across 7 real pretrained models
spanning Llama (SmolLM2, TinyLlama) and Qwen2.5 (0.5B -> 7B) on RTX 4060 Laptop (8 GB VRAM).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoTokenizer

from stoikov_kv.event_bus import detect_power_state
from stoikov_kv.fast_w4_engine import FastW4TransformerEngine

MODELS = [
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]


def main() -> None:
    gpu = torch.cuda.get_device_name(0)
    pwr = detect_power_state()
    print(f"=== FastW4TransformerEngine (Pure Python + Triton W4A16 + CUDAGraph) | {gpu} | Power={pwr} ===", flush=True)

    prompt = "The capital of France is Paris. The capital of Japan is Tokyo. Explain in one clear sentence what a GPU memory bandwidth bottleneck is:\n"
    results: List[Dict[str, Any]] = []

    for model_id in MODELS:
        print(f"\n--- Loading & packing {model_id} to W4A16 ---", flush=True)
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(model_id)
        engine = FastW4TransformerEngine.from_pretrained(model_id, max_seq_len=1024, device="cuda")
        engine.capture(warmup_steps=3)
        pack_s = round(time.perf_counter() - t0, 2)

        ids = tok(prompt, return_tensors="pt")["input_ids"]
        # Warmup generate + timed generate (128 tokens)
        _, _ = engine.generate(ids, max_new_tokens=16)
        gen_ids, stats = engine.generate(ids, max_new_tokens=128)
        sample_txt = tok.decode(gen_ids[:24], skip_special_tokens=True).replace("\n", " ")

        print(
            f"  [W4A16 C=1] {model_id:38s} | {stats['decode_tok_s']:7.1f} tok/s ({stats['step_ms']:5.2f} ms/tok) | "
            f"BW={stats['effective_bw_gb_s']:5.1f} GB/s | Wt={stats['weight_mb']:6.1f} MB | "
            f"VRAM={stats['peak_vram_gib']:.2f} GiB | pack={pack_s:.1f}s",
            flush=True,
        )
        print(f"    sample: {sample_txt!r}", flush=True)
        results.append({
            "model_id": model_id,
            "pack_s": pack_s,
            "sample_prefix": sample_txt,
            **stats,
        })

        del engine, tok
        gc.collect()
        torch.cuda.empty_cache()

    out = Path("benchmarks/results/fast_w4_all_models.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gpu": gpu, "power_state": pwr, "models": results}, indent=2), encoding="utf-8")
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
