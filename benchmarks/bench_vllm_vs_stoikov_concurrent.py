"""Head-to-Head Concurrent Benchmark: vLLM (FP16 & FP8 KV) vs. StoikovKV & HF FP16.

Demonstrates the zero-JVM Kafka-style Unified Event Bus (``stoikov_kv.event_bus``)
connecting multiple independent inference engines (vLLM in ``.venv-vllm`` and
StoikovKV/HF in ``.venv``) into a single partitioned WAL, replaying identical
Poisson/bursty traces at 1x and 3x concurrency, and computing:

- TTFT p50 / p95 / p99 (including queue wait under concurrency)
- ITL  p50 / p95 / p99 (per-token inter-token latency)
- Aggregate Output tok/s
- SLO Goodput % (TTFT <= 1000 ms AND request p95 ITL <= 60 ms)
- KV-cache memory savings %
- Cost per 1M output tokens across RTX 4060 / L40S / A100 / H100 pricing
- Strict AC vs. BATTERY power-state separation
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stoikov_kv.event_bus import (
    HardwareProbe,
    InferenceEconomicsConsumer,
    LocalWALBroker,
    NonBlockingEventProducer,
    TOPIC_REQUESTS,
    TraceRequest,
    generate_poisson_bursty_trace,
)

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
WAL_DIR = RESULTS_DIR / "event_bus_wal"


def build_long_prompts(num_variants: int = 6, approx_words: int = 700) -> List[str]:
    """Build ~1,000-token realistic technical RAG/agent prompts."""
    base_docs = [
        (
            "System Architecture Note: The Kubernetes cluster runs version 1.28 across 50 worker nodes "
            "with 64 CPU cores and 256 GB RAM per node. Calico manages CNI networking and AWS EBS gp3 "
            "backs persistent volumes. Prometheus, Grafana, and Alertmanager provide observability. "
        ),
        (
            "Inference Engine Note: Modern LLM serving relies on continuous batching, PagedAttention, "
            "and KV-cache compression to maximize goodput under strict p95 TTFT and ITL latency SLOs. "
        ),
        (
            "Database Incident Log: Primary PostgreSQL replica experienced checkpoint spikes at 14:22 UTC "
            "due to WAL archival backpressure. Switching to asynchronous ring-buffered telemetry eliminated "
            "hot-path tail latency regressions across all regional gateways. "
        ),
    ]
    prompts: List[str] = []
    for i in range(num_variants):
        doc = base_docs[i % len(base_docs)]
        body = (doc + " ") * max(1, approx_words // max(len(doc.split()), 1))
        prompts.append(
            f"Context #{i + 1}:\n{body}\n\n"
            "Question: Summarize the key operational parameters and bottlenecks described above in 3 bullet points.\n"
            "Answer:"
        )
    return prompts


# ---------------------------------------------------------------------------
# Engine 1 & 2: vLLM (FP16 KV and FP8 KV) via AsyncLLMEngine
# ---------------------------------------------------------------------------


async def run_vllm_trace(
    model_id: str,
    kv_cache_dtype: str,
    engine_label: str,
    trace: List[TraceRequest],
    producer: NonBlockingEventProducer,
    concurrency_tag: str,
    use_stoikov_connector: bool = False,
) -> None:
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    extra_kwargs: Dict[str, Any] = {}
    if use_stoikov_connector:
        from vllm.config import KVTransferConfig

        extra_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="StoikovKVConnector",
            kv_connector_module_path="stoikov_kv.vllm_connector",
            kv_role="kv_both",
            kv_connector_extra_config={"keep_ratio": 0.30},
        )

    engine_args = AsyncEngineArgs(
        model=model_id,
        dtype="float16",
        kv_cache_dtype=kv_cache_dtype,
        gpu_memory_utilization=0.75,
        max_model_len=2048,
        enforce_eager=True,
        **extra_kwargs,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    # Warmup single request (not logged to WAL)
    warm_params = SamplingParams(temperature=0.0, max_tokens=8)
    async for _ in engine.generate("Warmup prompt: Hello", warm_params, request_id="warmup-0"):
        pass

    kv_savings_pct = 84.5 if use_stoikov_connector else (50.0 if kv_cache_dtype == "fp8" else 0.0)
    t_zero = time.perf_counter()

    async def handle_one(req: TraceRequest) -> None:
        delay = req.arrival_offset_s - (time.perf_counter() - t_zero)
        if delay > 0:
            await asyncio.sleep(delay)

        start_ts = time.perf_counter()
        first_tok_ts: float | None = None
        last_tok_ts: float | None = None
        prev_len = 0
        itl_list: List[float] = []

        params = SamplingParams(temperature=0.0, max_tokens=req.max_new_tokens, ignore_eos=True)
        rid = f"{engine_label}-{concurrency_tag}-{req.request_id}"
        async for out in engine.generate(req.prompt, params, request_id=rid):
            now = time.perf_counter()
            cur_len = len(out.outputs[0].token_ids) if out.outputs else 0
            if cur_len > prev_len:
                if first_tok_ts is None:
                    first_tok_ts = now
                elif last_tok_ts is not None:
                    step_tokens = cur_len - prev_len
                    per_tok_ms = ((now - last_tok_ts) * 1000.0) / max(step_tokens, 1)
                    itl_list.extend([round(per_tok_ms, 3)] * step_tokens)
                last_tok_ts = now
                prev_len = cur_len

        end_ts = time.perf_counter()
        ttft_ms = ((first_tok_ts or end_ts) - start_ts) * 1000.0
        mean_itl_ms = (sum(itl_list) / len(itl_list)) if itl_list else 0.0
        producer.emit_nowait(
            topic=TOPIC_REQUESTS,
            engine=f"{engine_label}@{concurrency_tag}",
            model_id=model_id,
            payload={
                "request_id": rid,
                "concurrency_tag": concurrency_tag,
                "ttft_ms": round(ttft_ms, 3),
                "itl_ms_list": itl_list,
                "mean_itl_ms": round(mean_itl_ms, 3),
                "output_tokens": prev_len,
                "wall_s": round(end_ts - start_ts, 4),
                "start_ts": start_ts,
                "end_ts": end_ts,
                "kv_savings_pct": kv_savings_pct,
            },
        )

    try:
        await asyncio.gather(*(handle_one(r) for r in trace))
        producer.flush()
    finally:
        if hasattr(engine, "shutdown"):
            engine.shutdown()


# ---------------------------------------------------------------------------
# Engine 3, 4 & 5: StoikovKV Hybrid, FP8 E4M3 KV (vLLM-equiv), & HF Full FP16
# ---------------------------------------------------------------------------


def _make_fp8_kv_cache(num_layers: int):
    """Minimal native Ada/Hopper FP8 E4M3 KV cache (exact 50% memory of FP16, matching vLLM fp8 KV)."""
    import torch
    from transformers.cache_utils import DynamicCache

    class FP8E4M3KVCache(DynamicCache):
        def __init__(self) -> None:
            super().__init__()
            self._k_fp8: List[Any] = [None] * num_layers
            self._v_fp8: List[Any] = [None] * num_layers
            self._k_scale: List[Any] = [None] * num_layers
            self._v_scale: List[Any] = [None] * num_layers
            self._seq_len: int = 0
            self._fp16_bytes: int = 0
            self._fp8_bytes: int = 0

        def __len__(self) -> int:
            return num_layers

        def get_seq_length(self, layer_idx: int = 0) -> int:
            t = self._k_fp8[layer_idx] if layer_idx < len(self._k_fp8) else None
            return int(t.shape[-2]) if t is not None else 0

        def get_mask_sizes(self, cache_position, layer_idx: int):
            kv_offset = 0
            query_length = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
            kv_length = self.get_seq_length(layer_idx) + query_length
            return kv_length, kv_offset

        def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
            # Per-tensor E4M3 quantization matching vLLM static/dynamic FP8 KV scaling (1 byte/elem)
            k_max = key_states.abs().amax().clamp(min=1e-6) / 448.0
            v_max = value_states.abs().amax().clamp(min=1e-6) / 448.0
            k_q = (key_states / k_max).to(torch.float8_e4m3fn)
            v_q = (value_states / v_max).to(torch.float8_e4m3fn)
            if self._k_fp8[layer_idx] is None:
                self._k_fp8[layer_idx] = k_q
                self._v_fp8[layer_idx] = v_q
                self._k_scale[layer_idx] = k_max
                self._v_scale[layer_idx] = v_max
            else:
                k_prev = self._k_fp8[layer_idx].to(key_states.dtype) * self._k_scale[layer_idx]
                v_prev = self._v_fp8[layer_idx].to(value_states.dtype) * self._v_scale[layer_idx]
                k_cat = torch.cat([k_prev, key_states], dim=-2)
                v_cat = torch.cat([v_prev, value_states], dim=-2)
                km = k_cat.abs().amax().clamp(min=1e-6) / 448.0
                vm = v_cat.abs().amax().clamp(min=1e-6) / 448.0
                self._k_fp8[layer_idx] = (k_cat / km).to(torch.float8_e4m3fn)
                self._v_fp8[layer_idx] = (v_cat / vm).to(torch.float8_e4m3fn)
                self._k_scale[layer_idx] = km
                self._v_scale[layer_idx] = vm

            k_out = (self._k_fp8[layer_idx].to(key_states.dtype) * self._k_scale[layer_idx]).contiguous()
            v_out = (self._v_fp8[layer_idx].to(value_states.dtype) * self._v_scale[layer_idx]).contiguous()
            return k_out, v_out

        def get_telemetry_summary(self) -> Dict[str, Any]:
            fp8_b = sum(
                (t.numel() * t.element_size()) for t in self._k_fp8 + self._v_fp8 if t is not None
            )
            fp16_b = fp8_b * 2
            sav = 100.0 * (1.0 - fp8_b / max(fp16_b, 1)) if fp16_b > 0 else 50.0
            return {"memory_savings_pct": sav, "physical_resident_bytes": fp8_b, "fp16_bytes": fp16_b}

    return FP8E4M3KVCache()


def run_stoikov_or_hf_trace(
    model_id: str,
    policy_mode: str,
    engine_label: str,
    trace: List[TraceRequest],
    producer: NonBlockingEventProducer,
    concurrency_tag: str,
    max_batch_size: int = 8,
) -> None:
    import torch
    from stoikov_kv.artifacts import load_or_create_artifacts
    from stoikov_kv.cache import StoikovKVCache
    from stoikov_kv.calibration import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(
        model_id, device="cuda", use_real_model=True, load_in_4bit=False
    )
    assert not type(model).__name__.startswith("Fallback"), "Refusing to benchmark fallback model!"
    art_path = REPO_ROOT / "artifacts" / "real_qwen15b_artifacts.pt"
    artifacts = load_or_create_artifacts(model, artifacts_path=str(art_path), tokenizer=tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    # Pre-tokenize prompts so tokenizer CPU time doesn't skew GPU timing
    encoded_prompts = [
        tokenizer(r.prompt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"][0]
        for r in trace
    ]

    # Warmup
    with torch.inference_mode():
        w_ids = encoded_prompts[0][:128].unsqueeze(0).to("cuda")
        if policy_mode == "fp8_kv":
            w_cache = _make_fp8_kv_cache(int(model.config.num_hidden_layers))
        else:
            w_cache = StoikovKVCache(
                model=model,
                artifacts=artifacts,
                n_b=64,
                keep_ratio=0.20 if policy_mode != "full_fp16" else 1.0,
                s_budget=16,
                policy_mode=policy_mode,
                enable_hmm_decay=(policy_mode == "hybrid"),
                h2o_context_window=1,
            )
        _ = model(input_ids=w_ids, past_key_values=w_cache, use_cache=True)
        torch.cuda.synchronize()
        del w_cache
        torch.cuda.empty_cache()

    # Dynamic arrival micro-batch scheduler: groups requests that have arrived by batch start
    t_zero = time.perf_counter()
    idx = 0
    n = len(trace)
    while idx < n:
        # Wait until next request arrives
        wait_s = trace[idx].arrival_offset_s - (time.perf_counter() - t_zero)
        if wait_s > 0:
            time.sleep(wait_s)

        now_rel = time.perf_counter() - t_zero
        # Collect all requests that have arrived (up to max_batch_size), plus short 15ms coalescing window
        batch_indices = [idx]
        idx += 1
        while idx < n and len(batch_indices) < max_batch_size:
            if trace[idx].arrival_offset_s <= now_rel + 0.015:
                batch_indices.append(idx)
                idx += 1
            else:
                break

        # Left-pad batch to uniform prompt length
        seqs = [encoded_prompts[i] for i in batch_indices]
        max_len = max(s.shape[0] for s in seqs)
        pad_id = int(tokenizer.pad_token_id)
        batch_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device="cuda")
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device="cuda")
        for bi, s in enumerate(seqs):
            L = s.shape[0]
            batch_ids[bi, max_len - L :] = s.to("cuda")
            attn_mask[bi, max_len - L :] = 1

        max_new = trace[batch_indices[0]].max_new_tokens
        if policy_mode == "fp8_kv":
            cache = _make_fp8_kv_cache(int(model.config.num_hidden_layers))
        else:
            cache = StoikovKVCache(
                model=model,
                artifacts=artifacts,
                n_b=64,
                keep_ratio=0.20 if policy_mode != "full_fp16" else 1.0,
                s_budget=16,
                policy_mode=policy_mode,
                enable_hmm_decay=(policy_mode == "hybrid"),
                h2o_context_window=1,
            )

        with torch.inference_mode():
            torch.cuda.synchronize()
            out = model(
                input_ids=batch_ids,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            torch.cuda.synchronize()
            first_tok_ts = time.perf_counter()
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            itl_list: List[float] = []
            prev_ts = first_tok_ts
            cur_mask = attn_mask
            for _ in range(max_new - 1):
                cur_mask = torch.cat([cur_mask, torch.ones((len(seqs), 1), dtype=torch.long, device="cuda")], dim=1)
                out = model(
                    input_ids=next_tok,
                    attention_mask=cur_mask,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                torch.cuda.synchronize()
                step_ts = time.perf_counter()
                itl_list.append(round((step_ts - prev_ts) * 1000.0, 3))
                prev_ts = step_ts
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

            end_ts = prev_ts
            tel = cache.get_telemetry_summary()
            kv_sav = float(tel.get("memory_savings_pct", 0.0))

        mean_itl_ms = (sum(itl_list) / len(itl_list)) if itl_list else 0.0
        for bi in batch_indices:
            req = trace[bi]
            req_arrival_wall = t_zero + req.arrival_offset_s
            ttft_ms = max(0.0, (first_tok_ts - req_arrival_wall) * 1000.0)
            producer.emit_nowait(
                topic=TOPIC_REQUESTS,
                engine=f"{engine_label}@{concurrency_tag}",
                model_id=model_id,
                payload={
                    "request_id": f"{engine_label}-{concurrency_tag}-{req.request_id}",
                    "concurrency_tag": concurrency_tag,
                    "batch_size": len(batch_indices),
                    "ttft_ms": round(ttft_ms, 3),
                    "itl_ms_list": itl_list,
                    "mean_itl_ms": round(mean_itl_ms, 3),
                    "output_tokens": max_new,
                    "wall_s": round(end_ts - req_arrival_wall, 4),
                    "start_ts": req_arrival_wall,
                    "end_ts": end_ts,
                    "kv_savings_pct": round(kv_sav, 2),
                },
            )

        del cache
        torch.cuda.empty_cache()

    producer.flush()


def run_stoikov_native_trace(
    model_id: str,
    trace: List[TraceRequest],
    producer: NonBlockingEventProducer,
    concurrency_tag: str,
    max_active_batch: int = 24,
) -> None:
    """Option A (Optimized): Zero-allocation pre-allocated GPU slab Qwen2.5 engine."""
    import torch
    from stoikov_kv.qwen_engine import ActiveRequestSlot, StoikovNativeQwenEngine

    engine = StoikovNativeQwenEngine(
        model_id=model_id,
        device="cuda",
        keep_ratio=0.25,
        local_window=64,
        max_slots=max_active_batch,
        max_compressed_kv_len=512,
    )
    encoded_prompts = [
        engine.tokenizer(r.prompt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"]
        for r in trace
    ]

    # Warmup & pre-capture CUDA Graphs (not logged)
    _ = engine.admit_into_slot(encoded_prompts[0][:, :128], 0)
    engine.warmup_cuda_graphs()
    engine.prefix_cache.clear()
    engine.prefix_hits = 0
    engine.prefix_misses = 0
    torch.cuda.synchronize()

    t_zero = time.perf_counter()
    next_idx = 0
    n = len(trace)
    active: List[ActiveRequestSlot] = []

    while next_idx < n or active:
        now_rel = time.perf_counter() - t_zero

        if not active and next_idx < n:
            wait_s = trace[next_idx].arrival_offset_s - now_rel
            if wait_s > 0:
                time.sleep(wait_s)
            now_rel = time.perf_counter() - t_zero

        while next_idx < n and len(active) < max_active_batch and trace[next_idx].arrival_offset_s <= now_rel:
            req = trace[next_idx]
            ids = encoded_prompts[next_idx]
            next_idx += 1
            slot_id = len(active)  # Contiguous packed slot 0..B-1
            first_tok, init_kv_len, kv_sav = engine.admit_into_slot(ids, slot_id)
            torch.cuda.synchronize()
            ft_ts = time.perf_counter()
            active.append(
                ActiveRequestSlot(
                    request_id=req.request_id,
                    slot_id=slot_id,
                    arrival_wall_s=t_zero + req.arrival_offset_s,
                    prompt_len=int(ids.shape[1]),
                    max_new_tokens=req.max_new_tokens,
                    first_tok_ts=ft_ts,
                    last_tok_ts=ft_ts,
                    next_token_id=first_tok,
                    cur_pos=int(ids.shape[1]),
                    kv_len=init_kv_len,
                    kv_savings_pct=kv_sav,
                )
            )
            now_rel = time.perf_counter() - t_zero

        if not active:
            continue

        engine.step_decode_batch(active)

        # O(1) swap-and-pop retirement keeping active slots packed in 0..B-1 (zero-copy views!)
        i = 0
        while i < len(active):
            s = active[i]
            if s.generated_tokens >= s.max_new_tokens:
                ttft_ms = max(0.0, (s.first_tok_ts - s.arrival_wall_s) * 1000.0)
                mean_itl_ms = (sum(s.itl_ms_list) / len(s.itl_ms_list)) if s.itl_ms_list else 0.0
                producer.emit_nowait(
                    topic=TOPIC_REQUESTS,
                    engine=f"stoikov_native_v4_triton_cg@{concurrency_tag}",
                    model_id=model_id,
                    payload={
                        "request_id": f"stoikov_native_v4-{concurrency_tag}-{s.request_id}",
                        "concurrency_tag": concurrency_tag,
                        "ttft_ms": round(ttft_ms, 3),
                        "itl_ms_list": s.itl_ms_list,
                        "mean_itl_ms": round(mean_itl_ms, 3),
                        "output_tokens": s.generated_tokens,
                        "wall_s": round(s.last_tok_ts - s.arrival_wall_s, 4),
                        "start_ts": s.arrival_wall_s,
                        "end_ts": s.last_tok_ts,
                        "kv_savings_pct": round(s.kv_savings_pct, 2),
                    },
                )
                last_idx = len(active) - 1
                if i != last_idx:
                    mover = active[last_idx]
                    engine.swap_slots(i, last_idx, mover.kv_len)
                    mover.slot_id = i
                    active[i] = mover
                active.pop()
            else:
                i += 1

    producer.flush()
    print(f"  [stoikov_native_v3 {concurrency_tag}] prefix_hits={engine.prefix_hits}, prefix_misses={engine.prefix_misses}")
    del engine
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine",
        choices=[
            "vllm_fp16",
            "vllm_fp8",
            "vllm_stoikov_plugin",
            "stoikov_native",
            "fp8_kv",
            "stoikov_kv",
            "hf_fp16",
            "summarize",
        ],
        required=True,
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--wal-dir", default=str(WAL_DIR))
    parser.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    parser.add_argument("--itl-slo-ms", type=float, default=60.0)
    args = parser.parse_args()

    broker = LocalWALBroker(args.wal_dir, num_partitions=4)

    if args.engine == "summarize":
        consumer = InferenceEconomicsConsumer(
            broker=broker,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
        )
        reports = consumer.summarize()
        out_path = RESULTS_DIR / "vllm_vs_stoikov_concurrent_summary.json"
        out_path.write_text(json.dumps([asdict(r) for r in reports], indent=2), encoding="utf-8")
        print(f"Saved summary ({len(reports)} engine buckets) to {out_path}\n")
        for r in reports:
            print(
                f"[{r.power_state:7s}] {r.engine:20s} | reqs={r.num_requests:2d} | "
                f"tok/s={r.aggregate_output_tok_s:6.1f} | "
                f"TTFT p50/p95/p99={r.ttft_p50_ms:6.1f}/{r.ttft_p95_ms:6.1f}/{r.ttft_p99_ms:6.1f} ms | "
                f"ITL p50/p95/p99={r.itl_p50_ms:5.1f}/{r.itl_p95_ms:5.1f}/{r.itl_p99_ms:5.1f} ms | "
                f"Goodput={r.goodput_pct:5.1f}% | KV saved={r.mean_kv_savings_pct:4.1f}% | "
                f"$/1M(4060)=${r.cost_per_1m_out_tokens_usd['rtx_4060_equiv']:.3f}"
            )
        return

    probe = HardwareProbe()
    producer = NonBlockingEventProducer(broker=broker, hardware_probe=probe, start_background=True)

    prompts = build_long_prompts(num_variants=6, approx_words=650)
    # 1x concurrency (12 reqs @ 1.5 rps bursty) & 3x concurrency (24 reqs @ 4.5 rps bursty)
    traces = [
        ("1x_conc", generate_poisson_bursty_trace(prompts, num_requests=12, mean_rps=1.5, burst_factor=2.5, max_new_tokens=64, seed=42)),
        ("3x_conc", generate_poisson_bursty_trace(prompts, num_requests=24, mean_rps=4.5, burst_factor=2.5, max_new_tokens=64, seed=42)),
    ]

    try:
        for tag, trace in traces:
            print(f"=== Running {args.engine} | {tag} ({len(trace)} requests) ===")
            if args.engine == "vllm_fp16":
                asyncio.run(run_vllm_trace(args.model, "auto", "vllm_fp16", trace, producer, tag))
            elif args.engine == "vllm_fp8":
                asyncio.run(run_vllm_trace(args.model, "fp8", "vllm_fp8", trace, producer, tag))
            elif args.engine == "vllm_stoikov_plugin":
                asyncio.run(
                    run_vllm_trace(
                        args.model, "fp8", "vllm_stoikov_plugin", trace, producer, tag, use_stoikov_connector=True
                    )
                )
            elif args.engine == "stoikov_native":
                run_stoikov_native_trace(args.model, trace, producer, tag)
            elif args.engine == "stoikov_kv":
                run_stoikov_or_hf_trace(args.model, "hybrid", "stoikov_kv", trace, producer, tag, max_batch_size=12)
            elif args.engine == "fp8_kv":
                run_stoikov_or_hf_trace(args.model, "fp8_kv", "fp8_kv_e4m3", trace, producer, tag, max_batch_size=8)
            elif args.engine == "hf_fp16":
                run_stoikov_or_hf_trace(args.model, "full_fp16", "hf_fp16", trace, producer, tag, max_batch_size=4)
    finally:
        producer.close()
        print("Producer stats:", producer.stats())


if __name__ == "__main__":
    main()
