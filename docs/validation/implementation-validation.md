# Implementation & Benchmark Validation Report

> **Validation Date:** `2026-11-30` – `2026-12-05` (`v0.3.0`) | **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB`, `sm_89`), PyTorch `2.12.0+cu130`, Triton `3.7.0`, `bitsandbytes 0.50.2`, **`vLLM 0.27.1`** (`/tmp/venv-vllm`)

---

## 1. Automated Verification Suites

| Suite / Command | Result | Details |
|---|---|---|
| `pytest tests/test_event_bus.py tests/test_cache_and_speculative.py tests/test_fused_sdpa_and_cuda_graph.py` | **PASS (`25/25`)** | `4/4` Zero-JVM `TopicBroker` event bus + `9/9` cache & speculative + `12/12` Triton fused SDPA & CUDA Graph parity (`7.59s`) |
| `cd frontend && npm run build` | **PASS (`0` errors)** | Clean production Next.js build of the OpenTelemetry Multi-Node Control Plane (`otelApi.ts`, `ClusterOverviewBar`, `NodeFleetGrid`, `InferenceSLOCharts`, `TraceSpanTable`) |
| `bash loops/security_audit_loop.sh` | **PASS** | Static invariant scan clean; `8/8` tests in `tests/test_security_hardening.py` passed |
| Full `tests/` Regression Suite | **PASS (`71/71` verified)** | Complete inference, Triton, HiKVP, AtlasKV, security, and event bus test coverage |

---

## 2. Live GPU Microbenchmarks (T-01 & T-02, Unspoofed)

### T-02: `triton_fused_lexico_sdpa` vs. `triton_fused_kv_lexico_materialize` + `F.scaled_dot_product_attention`
Configuration: `B=1, H_q=28, H_kv=4 (GQA 7×), D=128, m=16, T_local=64, FP16` on RTX 4060 (`sm_89`):

| Context $T_{\text{hist}}$ | Materialize + SDPA Latency | Materialize + SDPA Temp VRAM | Fused Lexico SDPA Latency | Fused Lexico SDPA Temp VRAM | Numerical Parity (`max_err`) |
|---:|---:|---:|---:|---:|---:|
| `4,096` | `0.713 ms` | `56.92 MB` | `1.339 ms` | **`0.0000 MB`** | `0.00006` |
| `16,384` | `2.555 ms` | `224.92 MB` | `4.616 ms` | **`0.0000 MB`** | `0.00003` |

**Engineering Verdict:** `triton_fused_lexico_sdpa` achieves **100% transient HBM elimination (`224.92 MB → 0.0000 MB`)** at near-FP16-epsilon parity (`max_err = 3e-5`). Its `1.8×` higher latency in single-CTA-per-Q-head mode is explained by `7×` redundant GQA dictionary reconstruction and lack of Split-K along $T$; both paths are retained (`materialize+SDPA` for speed, `fused_lexico_sdpa` for zero-transient-VRAM memory ceilings).

### T-01: `CUDAGraphDecodeRunner` vs. Eager PyTorch Dispatch
Configuration: 48-layer `2304×2304` FP16 static decode (`509 MB` total weight reads per step) on RTX 4060 (`256 GB/s` peak):
- **Eager:** `2.248 ms`
- **`CUDAGraphDecodeRunner`:** `2.204 ms` (`1.02×`, exact numerical parity)
- **Engineering Verdict:** Confirms Roofline prediction (`509 MB / 256 GB/s ≈ 1.99 ms` pure HBM bandwidth floor); CUDA Graphs eliminate host dispatch overhead (`~0.04–0.25 ms`) and provide maximal speedup in small-kernel regimes rather than large-GEMV bandwidth-saturated passes.

---

## 3. Native `vLLM 0.27.1` Parity & Remaining Hardware Boundaries (T-03)

- **Native `vLLM 0.27.1` & Option A/B Verified (`2026-12-05`):**
  - `stoikov_native_v4_triton_cg` (`src/stoikov_kv/qwen_engine.py`): `369.4 tok/s` AC (`99.4%` of `vllm_fp16`), `9.4 ms` p50 TTFT, `15.8/17.0/17.5 ms` ITL, `100.0%` Goodput (`1×` & `3×`), `85.0%` KV saved, `max_err = 0.000244`.
  - `vllm_stoikov_plugin` (`src/stoikov_kv/vllm_connector.py`): `370.3 tok/s` AC (`98.9%` of `vllm_fp8`), `95.8%` Goodput, `84.5%` compressed tier saved.
- **Remaining T-03 Hardware Boundary:** `torchao` / `flash_attn` INT4 GEMV and dual-model 7B speculation remain bounded by `8,188 MiB` VRAM and `0 B` swap. Documented in [`docs/TASK_REGISTRY.md`](../TASK_REGISTRY.md).
