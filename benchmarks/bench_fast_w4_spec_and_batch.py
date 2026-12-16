#!/usr/bin/env python3
"""
Live Speculative Decoding (C=1) + Batched Tensor-Core W4A16 (C=4..32) Benchmark
(`benchmarks/bench_fast_w4_spec_and_batch.py`) on RTX 4060 Laptop GPU (8 GB VRAM).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoTokenizer

from stoikov_kv.event_bus import detect_power_state
from stoikov_kv.fast_w4_engine import (
    FastW4BatchedDecodeRunner,
    FastW4SpeculativeEngine,
    FastW4TransformerEngine,
)


def main() -> None:
    gpu = torch.cuda.get_device_name(0)
    pwr = detect_power_state()
    print(f"=== FastW4 Speculative (C=1) + Batched Tensor-Core (C=4..32) | {gpu} | Power={pwr} ===", flush=True)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    prompt = (
        "Write a concise, clear Python function to compute the Fibonacci sequence iteratively "
        "and explain its time and space complexity step by step:\n```python\n"
    )
    ids = tok(prompt, return_tensors="pt")["input_ids"]

    # 1. Load Qwen2.5-0.5B W4A16 (shared draft model + batched benchmark)
    print("\n--- Loading Draft Model: Qwen/Qwen2.5-0.5B-Instruct (W4A16) ---", flush=True)
    draft = FastW4TransformerEngine.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", max_seq_len=1024, device="cuda")
    draft.capture()
    _, d_raw = draft.generate(ids, max_new_tokens=64)
    print(f"  [Draft 0.5B C=1] {d_raw['decode_tok_s']:.1f} tok/s ({d_raw['step_ms']:.2f} ms/tok) | VRAM={d_raw['peak_vram_gib']:.2f} GiB", flush=True)

    # Batched Tensor-Core W4A16 on 0.5B (C=8, 16, 32)
    batch_results: Dict[str, List[Dict[str, Any]]] = {"Qwen2.5-0.5B": []}
    for c in [8, 16, 32]:
        br = FastW4BatchedDecodeRunner(draft, batch_size=c, max_seq_len=256)
        r = br.benchmark_decode(prompt_len=64, gen_steps=64)
        print(f"  [0.5B W4 Batched C={c:2d}] {r['decode_tok_s']:7.1f} tok/s (step={r['step_ms']:5.2f} ms) | VRAM={r['peak_vram_gib']:.2f} GiB", flush=True)
        batch_results["Qwen2.5-0.5B"].append(r)
        del br
        torch.cuda.empty_cache()

    # 2. Speculative Decoding (0.5B draft -> 1.5B, 3B, 7B targets) + Batched W4A16 on each target
    spec_results: List[Dict[str, Any]] = []
    for target_id, batch_cs in [
        ("Qwen/Qwen2.5-1.5B-Instruct", [8, 16, 32]),
        ("Qwen/Qwen2.5-3B-Instruct", [8, 16]),
        ("Qwen/Qwen2.5-7B-Instruct", [4, 8, 16]),
    ]:
        print(f"\n--- Target: {target_id} (W4A16) + 0.5B Speculative Draft (gamma=5) ---", flush=True)
        target = FastW4TransformerEngine.from_pretrained(target_id, max_seq_len=1024, device="cuda")
        target.capture()

        # Raw C=1 baseline
        _, _ = target.generate(ids, max_new_tokens=16)
        raw_ids, raw_st = target.generate(ids, max_new_tokens=128)
        print(
            f"  [Target Raw  C=1] {raw_st['decode_tok_s']:6.1f} tok/s ({raw_st['step_ms']:5.2f} ms/tok) | VRAM={raw_st['peak_vram_gib']:.2f} GiB",
            flush=True,
        )

        # Lossless Speculative C=1 (gamma=5)
        spec = FastW4SpeculativeEngine(target=target, draft=draft, gamma=5)
        _, _ = spec.generate(ids, max_new_tokens=16)
        spec_ids, spec_st = spec.generate(ids, max_new_tokens=128)
        exact_match = (raw_ids[:64] == spec_ids[:64])
        speedup = round(spec_st["decode_tok_s"] / max(1e-6, raw_st["decode_tok_s"]), 2)
        print(
            f"  [Speculative C=1] {spec_st['decode_tok_s']:6.1f} tok/s ({speedup:4.2f}x vs Raw C=1) | "
            f"accept={spec_st['acceptance_pct']:4.1f}% ({spec_st['tokens_per_round']:.2f} tok/round) | "
            f"exact_greedy_match={exact_match} | VRAM={spec_st['peak_vram_gib']:.2f} GiB",
            flush=True,
        )
        spec_results.append({
            "target_id": target_id,
            "draft_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "raw_c1_tok_s": raw_st["decode_tok_s"],
            "spec_c1_tok_s": spec_st["decode_tok_s"],
            "speedup": speedup,
            "exact_greedy_match": exact_match,
            **spec_st,
        })

        # Batched Tensor-Core W4A16 on Target
        short_name = target_id.split("/")[-1]
        batch_results[short_name] = []
        for c in batch_cs:
            br = FastW4BatchedDecodeRunner(target, batch_size=c, max_seq_len=256)
            r = br.benchmark_decode(prompt_len=64, gen_steps=48)
            print(f"  [{short_name} W4 Batched C={c:2d}] {r['decode_tok_s']:7.1f} tok/s (step={r['step_ms']:5.2f} ms) | VRAM={r['peak_vram_gib']:.2f} GiB", flush=True)
            batch_results[short_name].append(r)
            del br
            torch.cuda.empty_cache()

        del spec, target
        gc.collect()
        torch.cuda.empty_cache()

    out = Path("benchmarks/results/fast_w4_spec_and_batch.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"gpu": gpu, "power_state": pwr, "speculative_c1": spec_results, "batched_w4": batch_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved {out}", flush=True)


if __name__ == "__main__":
    main()
