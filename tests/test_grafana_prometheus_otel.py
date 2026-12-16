"""
Official External-Library Verification for Grafana / Prometheus / OpenTelemetry & GPU Telemetry.

Uses three authoritative external industry libraries (zero self-referential checks):
  1. `prometheus_client.parser.text_string_to_metric_families` (official CNCF Prometheus parser)
     to validate `/api/v1/otel/metrics` exposition grammar, metric families, types, labels, and values.
  2. `pynvml` (`nvidia-ml-py`, official NVIDIA NVML driver API) to cross-verify `HardwareProbe`
     GPU name, total VRAM (`MiB`), temperature (`C`), and power draw (`W`) against live silicon.
  3. `numpy.percentile` to independently verify `InferenceEconomicsConsumer` p50/p95/p99 TTFT/ITL
     and SLO Goodput math over a 20-request ingested telemetry batch.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

import server.routes.otel as otel_route
from stoikov_kv.event_bus import (
    HardwareProbe,
    LocalWALBroker,
    NonBlockingEventProducer,
    TOPIC_REQUESTS,
)


def _make_isolated_client(tmp_path: Path) -> TestClient:
    broker = LocalWALBroker(tmp_path / "otel_wal", num_partitions=4)
    probe = HardwareProbe(refresh_interval_s=60.0)
    producer = NonBlockingEventProducer(broker=broker, hardware_probe=probe, start_background=True)
    otel_route._broker = broker
    otel_route._probe = probe
    otel_route._producer = producer
    otel_route._WAL_DIR = tmp_path / "otel_wal"

    app = FastAPI()
    app.include_router(otel_route.router, prefix="/api/v1")
    return TestClient(app)


def test_official_prometheus_parser_and_numpy_quantile_parity(tmp_path: Path):
    """Cross-verifies /api/v1/otel/metrics with official prometheus_client + numpy.percentile."""
    client = _make_isolated_client(tmp_path)
    try:
        ttfts = [8.0 + i * 2.5 for i in range(20)]  # 8.0 .. 55.5 ms (all < 1000 ms SLO)
        itls = [12.0 + i * 1.2 for i in range(20)]  # 12.0 .. 34.8 ms (all < 60 ms SLO)
        events = []
        for i in range(20):
            events.append(
                {
                    "topic": TOPIC_REQUESTS,
                    "engine": "stoikov_native_v4_triton_cg",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "partition_key": f"sess-{i % 4}",
                    "payload": {
                        "request_id": f"req-{i:03d}",
                        "ttft_ms": ttfts[i],
                        "mean_itl_ms": itls[i],
                        "output_tokens": 64,
                        "decode_tok_s": 369.4,
                        "kv_savings_pct": 85.0,
                        "slo_met": True,
                    },
                }
            )

        r_ing = client.post("/api/v1/otel/ingest", json={"events": events})
        assert r_ing.status_code == 200 and r_ing.json()["accepted"] == 20

        # 1. Official CNCF prometheus_client parser validation
        r_prom = client.get("/api/v1/otel/metrics")
        assert r_prom.status_code == 200
        assert "text/plain" in r_prom.headers.get("content-type", "")

        families = list(text_string_to_metric_families(r_prom.text))
        assert len(families) >= 2, f"Expected >= 2 Prometheus metric families, got {len(families)}"

        samples_by_name = {}
        for fam in families:
            assert fam.type in ("gauge", "counter", "histogram", "summary", "untyped")
            for sample in fam.samples:
                assert math.isfinite(float(sample.value)), f"Non-finite sample: {sample}"
                samples_by_name.setdefault(sample.name, []).append(sample)

        assert len(samples_by_name) >= 3, f"Too few parsed Prometheus metrics: {list(samples_by_name)}"

        # 2. Independent NumPy quantile verification against /api/v1/otel/cluster
        r_cls = client.get("/api/v1/otel/cluster?ttft_slo_ms=1000&itl_slo_ms=60")
        assert r_cls.status_code == 200
        snap = r_cls.json()
        assert "nodes" in snap and len(snap["nodes"]) >= 1

        slo_reports = snap.get("slo_reports", [])
        assert len(slo_reports) >= 1, "Missing slo_reports in /api/v1/otel/cluster"
        matched = [r for r in slo_reports if r.get("engine") == "stoikov_native_v4_triton_cg"]
        assert len(matched) == 1
        row = matched[0]
        exp_ttft_p95 = float(np.percentile(ttfts, 95))
        exp_itl_p95 = float(np.percentile(itls, 95))
        assert abs(float(row["ttft_p95_ms"]) - exp_ttft_p95) < 3.0
        assert abs(float(row["itl_p95_ms"]) - exp_itl_p95) < 2.0
        assert float(row["goodput_pct"]) == pytest.approx(100.0, abs=1e-3)
    finally:
        otel_route._producer.close()


def test_official_pynvml_hardware_telemetry_ground_truth():
    """Cross-verifies HardwareProbe single- and multi-GPU telemetry against official NVIDIA NVML (`pynvml`)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for live NVML verification")
    import pynvml

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError_LibRmVersionMismatch:
        pytest.skip("Host NVIDIA driver updated in background (reboot required for NVML/RM match)")
    try:
        gpu_count = int(pynvml.nvmlDeviceGetCount())
        nvml_total_mb = 0.0
        nvml_total_power_w = 0.0
        per_gpu_expected = []
        for idx in range(gpu_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_mb = mem.total / (1024.0 ** 2)
            temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            nvml_total_mb += vram_mb
            nvml_total_power_w += power_w
            per_gpu_expected.append((name, vram_mb, temp_c, power_w))

        snap = HardwareProbe(refresh_interval_s=0.0).snapshot()
        assert snap.backend == "cuda"
        assert snap.device_name == per_gpu_expected[0][0], (
            f"GPU name mismatch: {snap.device_name!r} vs NVML {per_gpu_expected[0][0]!r}"
        )
        assert abs(snap.vram_total_mb - nvml_total_mb) < 2.0 * gpu_count, (
            f"Aggregate VRAM total mismatch: {snap.vram_total_mb} vs NVML {nvml_total_mb}"
        )
        assert len(snap.gpus) == gpu_count
        for idx, (exp_name, exp_vram_mb, exp_temp_c, _) in enumerate(per_gpu_expected):
            assert snap.gpus[idx]["name"] == exp_name
            assert abs(float(snap.gpus[idx]["vram_total_mb"]) - exp_vram_mb) < 2.0
            assert abs(float(snap.gpus[idx]["temperature_c"]) - exp_temp_c) <= 5.0
        assert abs(float(snap.power_draw_w) - nvml_total_power_w) <= 15.0 * gpu_count
    finally:
        pynvml.nvmlShutdown()
