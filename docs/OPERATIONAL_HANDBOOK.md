# StoikovKV Operational Handbook

Complete runbook for operating the **StoikovKV Inference Engine**, the **FastAPI OpenTelemetry Multi-Node Control Plane**, the **`stoikov-inference` Microservice**, and the **Zero-JVM Kafka-Style Event Bus**.

---

## 1. Environment & Quickstart

```bash
export PYTHONPATH="$PWD/src:$PWD/shared:$PWD/stoikov-inference:$PWD"

# Verify core inference + event bus + Triton unit tests
.venv/bin/python -m pytest tests/test_event_bus.py tests/test_cache_and_speculative.py tests/test_fused_sdpa_and_cuda_graph.py -v
```

### Launching the Inference Gateway + OpenTelemetry Dashboard

```bash
# Terminal 1: FastAPI Inference & OpenTelemetry Gateway (port 8000)
PYTHONPATH=src:. .venv/bin/python scripts/serve.py

# Terminal 2: OpenTelemetry Multi-Node Next.js Dashboard (port 3000)
cd frontend && npm run dev
```

### Launching the 24/7 `stoikov-inference` Microservice

```bash
# systemd units (under deployment/systemd/)
#   stoikov-inference.service  (Inkling-2-Mini / primary inference worker)
#   stoikov-qwen.service       (Qwen2.5-7B NF4 worker with gpu_residency.lock peer /unload)
# Docker Compose (under deployment/docker/Dockerfile.inference + docker-compose.yml)
```

---

## 2. Key Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `STOIKOV_API_KEY` | *(unset)* | Optional constant-time HMAC bearer/`X-API-Key` guard (`_security.py`) |
| `STOIKOV_WAL_DIR` | `benchmarks/results/event_bus_wal` | Partitioned zero-JVM WAL directory for `LocalWALBroker` |
| `STOIKOV_KAFKA_BOOTSTRAP` | *(unset)* | Optional Redpanda/Kafka bootstrap servers (activates `RedpandaKafkaBroker`) |
| `STOIKOV_NODE_ID` | `socket.gethostname()` | Node identifier emitted in OpenTelemetry snapshots & Prometheus labels |
| `TRITON_CACHE_DIR` | `~/.cache/stoikov_kv/triton` | Private `0o700` per-UID Triton kernel cache |

---

## 3. OpenTelemetry & Prometheus Endpoints (`server/routes/otel.py`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/v1/otel/cluster` | `GET` | Live multi-node topology, per-GPU VRAM/util/temp/power, AC vs. BATTERY SLO/FinOps table, and OTel trace spans |
| `/api/v1/otel/ingest` | `POST` | Batched non-blocking ingest (`max 512` events/batch) from remote `vLLM`, `SGLang`, `TRT-LLM`, or `StoikovKV` nodes |
| `/api/v1/otel/metrics` | `GET` | Prometheus / OpenMetrics `0.0.4` text exposition for Grafana / Prometheus scrapers |
| `/api/v1/health` | `GET` | Liveness probe (exempt from API key auth) |

---

## 4. Reproducible Benchmark & Audit Runbooks

```bash
# 1. Real pretrained quality suite (WikiText-103 PPL, LongBench, 7B multi_fact_qa)
PYTHONPATH=src .venv/bin/python benchmarks/bench_real_quality_and_multifact.py

# 2. Concurrent 1x & 3x Poisson/bursty trace (stoikov_native_v4_triton_cg -> WAL)
PYTHONPATH=src .venv/bin/python benchmarks/bench_vllm_vs_stoikov_concurrent.py --engine stoikov_native

# 3. Native vLLM 0.27.1 (vllm_fp16, vllm_fp8, vllm_stoikov_plugin -> same WAL)
VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=src /tmp/venv-vllm/bin/python benchmarks/bench_vllm_vs_stoikov_concurrent.py --engine vllm_stoikov_plugin

# 4. Unified AC vs. BATTERY SLO & FinOps summary from WAL
PYTHONPATH=src .venv/bin/python benchmarks/bench_vllm_vs_stoikov_concurrent.py --engine summarize
```

---

## 5. Power-State Hygiene & Troubleshooting

- **Always verify AC power before latency/throughput benchmarks:** Check `cat /sys/class/power_supply/ACAD/online` (`1` = AC, `0` = Battery). `HardwareProbe` tags every WAL event automatically so `AC` and `BATTERY` metrics are never conflated.
- **OOM Recovery (`stoikov-inference`):** `RecoveryController` executes deterministic escalation (clear CUDA cache → unload peer model via `gpu_residency.lock` → tighten `keep_ratio` → return structured `503`).
- **Disk Space:** Keep `UV_CACHE_DIR` and large benchmark artifacts on `/mnt/storage` rather than root `/` if root free space drops below `2 GiB`.
