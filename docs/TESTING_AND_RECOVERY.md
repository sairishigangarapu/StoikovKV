# StoikovKV Testing, Parity & Recovery Specification

This document defines the automated verification gates for the **StoikovKV Inference Engine**, **Triton GPU Kernels**, **Zero-JVM Event Bus**, **OpenTelemetry Control Plane**, and **Security Hardening**.

---

## 1. Automated Test Suites (`tests/`)

| Test File | Coverage | Command |
| :--- | :--- | :--- |
| [`tests/test_calibration_and_codec.py`](../tests/test_calibration_and_codec.py) | Streaming $U_Q$ calibration, sign alignment, FP64 ridge residual (`< 1.5e-15`), 1-step & `speculative_encode`, `3s+2` byte quantization, `L*` break-even | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_calibration_and_codec.py -v` |
| [`tests/test_cache_and_speculative.py`](../tests/test_cache_and_speculative.py) | 3-tier head routing, physical == logical unified slabs, bounded prefill decay floor (`min=0.35`), O(1) in-slab `crop()` rollback, Matryoshka single-pass verification | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_cache_and_speculative.py -v` |
| [`tests/test_fused_sdpa_and_cuda_graph.py`](../tests/test_fused_sdpa_and_cuda_graph.py) | Split-K GQA `triton_fused_lexico_sdpa` parity (`max_err < 2e-2`), `CUDAGraphDecodeRunner` exact parity & eager fallback, `use_speculative_encode=True` cache wiring | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_fused_sdpa_and_cuda_graph.py -v` |
| [`tests/test_event_bus.py`](../tests/test_event_bus.py) | Non-blocking ring buffer drop semantics, partitioned WAL replay, strict `AC` vs. `BATTERY` separation, `RedpandaKafkaBroker` fallback, multi-node OTel & Prometheus export | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_event_bus.py -v` |
| [`tests/test_hikvp_and_atlas.py`](../tests/test_hikvp_and_atlas.py) | 3-level pre-RoPE `HiKVP` tree, GPU LRU hit/eviction, lossless rollback, `AtlasKV` Doc2KV / `MeMo` bidirectional KG2KV & rectangular attention | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_hikvp_and_atlas.py -v` |
| [`tests/test_gpu_engine_quant_and_memo.py`](../tests/test_gpu_engine_quant_and_memo.py) | 13-preset hardware dispatch matrix (`select_kernel_config`), KIVI 2-bit quantization, `MeMo` inverse consolidation | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_gpu_engine_quant_and_memo.py -v` |
| [`tests/test_inkling_and_compare_api.py`](../tests/test_inkling_and_compare_api.py) | 48-pass looped `Inkling2LoopForCausalLM` engine, 6-layer draft shortcut, FastAPI endpoint validation | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_inkling_and_compare_api.py -v` |
| [`tests/test_security_hardening.py`](../tests/test_security_hardening.py) | `weights_only=True`, `O_NOFOLLOW` symlink refusal, DNS-rebinding `Host` guard, CSRF `Origin` guard, streaming `413` byte ceiling, constant-time HMAC auth | `PYTHONPATH=src .venv/bin/python -m pytest tests/test_security_hardening.py -v` |

---

## 2. Numerical Parity & Frontend Build Gates

1. **Triton Ragged GQA FlashDecoding Parity (`qwen_engine.py`):** `triton_slab_kv_write_and_gqa_decode` verified against exact PyTorch SDPA across ragged sequence lengths (`12..400`) at **`max_err = 0.000244`** (`< 2e-3` gate).
2. **OpenTelemetry Frontend Build Gate (`frontend/`):** `cd frontend && npm run build` must exit `0` with zero TypeScript or ESLint errors.
3. **Security Audit Loop:** `bash loops/security_audit_loop.sh` (`8/8` PASS).

---

## 3. OOM & Fault Recovery Protocol (`stoikov-inference/`)

- **Peer Residency Arbitration:** `run/gpu_residency.lock` + peer `/unload` ensures mutually exclusive 7B/Inkling GPU residency on `8 GiB` VRAM hosts.
- **Deterministic OOM Ladder (`RecoveryController`):** On `torch.OutOfMemoryError`, clears cache (`torch.cuda.empty_cache()`), retries up to `oom_retry_limit` (`2`), records structured recovery events, and degrades cleanly without crashing the worker process.
- **Telemetry Backpressure Isolation:** `NonBlockingEventProducer.emit_nowait()` drops excess telemetry events rather than blocking inference decode when the WAL/broker stalls.
