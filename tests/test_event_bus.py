"""Unit tests for the zero-JVM Kafka-style Unified Control & Telemetry Event Bus."""

from __future__ import annotations

import time
from pathlib import Path

from stoikov_kv.event_bus import (
    HardwareSnapshot,
    InferenceEconomicsConsumer,
    LocalWALBroker,
    NonBlockingEventProducer,
    RedpandaKafkaBroker,
    TOPIC_REQUESTS,
    TOPIC_TELEMETRY,
    build_otel_cluster_snapshot,
    detect_power_state,
    export_prometheus_metrics,
    generate_poisson_bursty_trace,
)


def test_non_blocking_producer_never_stalls_and_drops_on_backpressure(tmp_path: Path) -> None:
    broker = LocalWALBroker(tmp_path / "wal", num_partitions=2)
    # Start without background flusher and tiny queue to verify non-blocking drop semantics
    producer = NonBlockingEventProducer(
        broker=broker,
        max_buffer_size=4,
        start_background=False,
    )
    hw = {"device_name": "RTX 4060", "power_state": "AC", "backend": "cuda"}
    t0 = time.perf_counter()
    results = [
        producer.emit_nowait(
            topic=TOPIC_REQUESTS,
            engine="stoikov_kv",
            model_id="Qwen2.5-1.5B",
            payload={"request_id": f"r-{i}", "ttft_ms": 20.0, "output_tokens": 32},
            hardware_override=hw,
        )
        for i in range(10)
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert results[:4] == [True, True, True, True]
    assert results[4:] == [False] * 6
    assert elapsed_ms < 50.0  # strictly non-blocking
    stats = producer.stats()
    assert stats["emitted_events"] == 4
    assert stats["dropped_events"] == 6

    flushed = producer.flush()
    assert flushed == 4
    consumed = list(broker.consume(TOPIC_REQUESTS))
    assert len(consumed) == 4
    assert [ev.payload["request_id"] for ev in sorted(consumed, key=lambda e: e.payload["request_id"])] == [
        "r-0",
        "r-1",
        "r-2",
        "r-3",
    ]


def test_wal_partitioning_replay_and_ac_battery_separation(tmp_path: Path) -> None:
    broker = LocalWALBroker(tmp_path / "wal", num_partitions=4)
    producer = NonBlockingEventProducer(
        broker=broker,
        max_buffer_size=64,
        flush_interval_ms=20.0,
        start_background=True,
    )

    hw_ac = {"device_name": "NVIDIA RTX 4060", "power_state": "AC", "backend": "cuda"}
    hw_bat = {"device_name": "NVIDIA RTX 4060", "power_state": "BATTERY", "backend": "cuda"}

    # Emit 6 AC requests for vllm_fp8 and 6 AC + 4 BATTERY for stoikov_kv
    for i in range(6):
        producer.emit_nowait(
            TOPIC_REQUESTS,
            engine="vllm_fp8",
            model_id="Qwen2.5-1.5B",
            payload={
                "request_id": f"vllm-{i}",
                "ttft_ms": 80.0 + i * 10.0,
                "itl_ms_list": [12.0, 14.0, 15.0],
                "output_tokens": 64,
                "wall_s": 1.0,
                "start_ts": 100.0 + i * 0.1,
                "end_ts": 101.0 + i * 0.1,
                "kv_savings_pct": 50.0,
            },
            hardware_override=hw_ac,
        )
        producer.emit_nowait(
            TOPIC_REQUESTS,
            engine="stoikov_kv",
            model_id="Qwen2.5-1.5B",
            payload={
                "request_id": f"skv-ac-{i}",
                "ttft_ms": 40.0 + i * 5.0,
                "itl_ms_list": [10.0, 11.0, 12.0],
                "output_tokens": 64,
                "wall_s": 0.8,
                "start_ts": 200.0 + i * 0.1,
                "end_ts": 200.8 + i * 0.1,
                "kv_savings_pct": 78.5,
            },
            hardware_override=hw_ac,
        )

    for i in range(4):
        producer.emit_nowait(
            TOPIC_REQUESTS,
            engine="stoikov_kv",
            model_id="Qwen2.5-1.5B",
            payload={
                "request_id": f"skv-bat-{i}",
                "ttft_ms": 220.0 + i * 15.0,
                "itl_ms_list": [45.0, 55.0, 60.0],
                "output_tokens": 64,
                "wall_s": 2.0,
                "start_ts": 300.0 + i * 0.5,
                "end_ts": 302.0 + i * 0.5,
                "kv_savings_pct": 78.5,
            },
            hardware_override=hw_bat,
        )

    producer.close()

    consumer = InferenceEconomicsConsumer(broker=broker, ttft_slo_ms=200.0, itl_slo_ms=30.0)
    reports = consumer.summarize()
    assert len(reports) == 3  # Strictly separated: (stoikov_kv, AC), (stoikov_kv, BATTERY), (vllm_fp8, AC)
    by_key = {(r.engine, r.power_state): r for r in reports}

    skv_ac = by_key[("stoikov_kv", "AC")]
    skv_bat = by_key[("stoikov_kv", "BATTERY")]
    vllm_ac = by_key[("vllm_fp8", "AC")]

    assert skv_ac.num_requests == 6
    assert skv_ac.goodput_pct == 100.0
    assert skv_ac.mean_kv_savings_pct == 78.5
    assert skv_bat.num_requests == 4
    assert skv_bat.goodput_pct == 0.0  # Battery-throttled requests fail 30ms ITL SLO
    assert vllm_ac.num_requests == 6
    assert vllm_ac.cost_per_1m_out_tokens_usd["rtx_4060_equiv"] > 0.0

    # Consumer group offset commit / replay check
    broker.commit_offset("finops-group", TOPIC_REQUESTS, 0, 2)
    assert broker.get_committed_offset("finops-group", TOPIC_REQUESTS, 0) == 2


def test_poisson_bursty_trace_reproducibility_and_power_detection() -> None:
    t1 = generate_poisson_bursty_trace(["hello", "world"], num_requests=12, mean_rps=2.0, seed=7)
    t2 = generate_poisson_bursty_trace(["hello", "world"], num_requests=12, mean_rps=2.0, seed=7)
    assert t1 == t2
    assert len(t1) == 12
    assert t1[0].arrival_offset_s == 0.0
    assert all(t1[i].arrival_offset_s >= t1[i - 1].arrival_offset_s for i in range(1, len(t1)))
    assert detect_power_state() in {"AC", "BATTERY", "UNKNOWN"}


def test_multi_node_otel_snapshot_redpanda_fallback_and_prometheus(tmp_path: Path) -> None:
    broker = RedpandaKafkaBroker(bootstrap_servers="127.0.0.1:9092", fallback_wal_dir=tmp_path / "wal")
    producer = NonBlockingEventProducer(broker=broker, max_buffer_size=32, start_background=False)

    # Simulate 2 heterogeneous nodes: NVIDIA A100 (vLLM FP8) + AMD MI300X (StoikovKV)
    hw_nv = {
        "node_id": "gpu-node-us-east-01",
        "backend": "cuda",
        "device_name": "NVIDIA A100-SXM4-80GB",
        "arch": "sm_80",
        "vram_total_mb": 163840.0,
        "vram_used_mb": 98304.0,
        "power_draw_w": 540.0,
        "power_state": "AC",
        "gpus": [
            {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "backend": "cuda", "arch": "sm_80", "vram_total_mb": 81920.0, "vram_used_mb": 49152.0, "utilization_pct": 82.0, "temperature_c": 64.0, "power_draw_w": 270.0},
            {"index": 1, "name": "NVIDIA A100-SXM4-80GB", "backend": "cuda", "arch": "sm_80", "vram_total_mb": 81920.0, "vram_used_mb": 49152.0, "utilization_pct": 79.0, "temperature_c": 63.0, "power_draw_w": 270.0},
        ],
    }
    hw_amd = {
        "node_id": "gpu-node-eu-west-02",
        "backend": "rocm",
        "device_name": "AMD Instinct MI300X",
        "arch": "gfx942",
        "vram_total_mb": 196608.0,
        "vram_used_mb": 65536.0,
        "power_draw_w": 410.0,
        "power_state": "AC",
        "gpus": [
            {"index": 0, "name": "AMD Instinct MI300X", "backend": "rocm", "arch": "gfx942", "vram_total_mb": 196608.0, "vram_used_mb": 65536.0, "utilization_pct": 68.0, "temperature_c": 58.0, "power_draw_w": 410.0},
        ],
    }

    producer.emit_nowait(
        TOPIC_REQUESTS,
        engine="vllm_fp8",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        payload={"request_id": "req-nv-1", "ttft_ms": 120.0, "mean_itl_ms": 18.0, "output_tokens": 128, "wall_s": 2.4, "kv_savings_pct": 50.0},
        hardware_override=hw_nv,
    )
    producer.emit_nowait(
        TOPIC_REQUESTS,
        engine="stoikov_kv",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        payload={"request_id": "req-amd-1", "ttft_ms": 95.0, "mean_itl_ms": 14.0, "output_tokens": 128, "wall_s": 1.9, "kv_savings_pct": 81.2},
        hardware_override=hw_amd,
    )
    producer.flush()

    snap = build_otel_cluster_snapshot(broker=broker, local_probe=None, ttft_slo_ms=500.0, itl_slo_ms=40.0)
    assert snap["cluster_summary"]["total_nodes"] == 2
    assert snap["cluster_summary"]["total_gpus"] == 3
    assert snap["cluster_summary"]["total_requests"] == 2
    assert len(snap["recent_traces"]) == 2
    assert len(snap["slo_reports"]) == 2

    prom = export_prometheus_metrics(snap)
    assert "stoikov_gpu_vram_used_megabytes" in prom
    assert "gpu-node-us-east-01" in prom
    assert "gpu-node-eu-west-02" in prom
    assert "stoikov_inference_kv_savings_percent" in prom
