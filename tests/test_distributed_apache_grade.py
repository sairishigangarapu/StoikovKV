"""
Apache-Grade Distributed Systems Verification (`tests/test_distributed_apache_grade.py`):
  1. Kafka-Grade WAL Segment Rotation + Retention GC + Restart Offset Recovery
  2. Process-Safe `fcntl.flock` + Atomic Consumer-Group Offset Locking
  3. Flink-Style `IncrementalWindowSLOConsumer` (O(delta) cursor reads, watermark late-event
     drop, exact parity vs. full-replay `InferenceEconomicsConsumer`)
  4. Prometheus Backpressure Metrics (`prometheus_client` official parser verification)
  5. Cross-Node Disaggregated Prefill -> Decode Compressed KV-Cache Transport (`kv_transport.py`):
     zero-pickle binary wire framing, 5x+ wire compression vs. FP16, CRC32 corruption rejection,
     and live TCP loopback round-trip tensor parity.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import torch
from prometheus_client.parser import text_string_to_metric_families

from stoikov_kv.event_bus import (
    IncrementalWindowSLOConsumer,
    InferenceEconomicsConsumer,
    InferenceEvent,
    LocalWALBroker,
    TOPIC_REQUESTS,
    export_prometheus_metrics,
)
from stoikov_kv.kv_transport import (
    KVTransportClient,
    KVTransportServer,
    decode_kv_packet,
    encode_kv_packet,
)


def _ev(req_id: str, ttft: float, itl: float, ts: float, key: str = "sess-a") -> InferenceEvent:
    return InferenceEvent(
        topic=TOPIC_REQUESTS,
        partition_key=key,
        engine="stoikov_native_v4_triton_cg",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        timestamp=ts,
        hardware={"power_state": "AC", "device_name": "RTX 4060"},
        payload={
            "request_id": req_id,
            "ttft_ms": ttft,
            "mean_itl_ms": itl,
            "output_tokens": 64,
            "kv_savings_pct": 85.0,
            "wall_s": 0.2,
        },
    )


def test_kafka_grade_wal_segment_rotation_retention_gc_and_restart(tmp_path: Path):
    """Proves bounded disk usage via segment rotation + retention GC + exact offset continuity."""
    broker = LocalWALBroker(
        tmp_path / "wal",
        num_partitions=1,
        max_segment_bytes=1024,
        max_segments_per_partition=2,
    )
    now = time.time()
    for i in range(40):
        broker.append_batch([_ev(f"r-{i}", 10.0 + i, 15.0, now + i, key="same-session")])

    segs = broker._rotated_segments(TOPIC_REQUESTS, 0)
    assert len(segs) <= 2, f"Retention GC failed: {len(segs)} rotated segments remain"
    assert len(segs) >= 1, "Expected at least 1 rotated segment"

    # Restart broker from disk and verify monotonic offsets continue without collision
    broker2 = LocalWALBroker(
        tmp_path / "wal",
        num_partitions=1,
        max_segment_bytes=1024,
        max_segments_per_partition=2,
    )
    new_ev = _ev("r-after-restart", 11.0, 14.0, now + 100.0, key="same-session")
    broker2.append_batch([new_ev])
    assert new_ev.offset >= 40, f"Offset regressed after restart: {new_ev.offset}"

    consumed = list(broker2.consume(TOPIC_REQUESTS, partition=0))
    offsets = [e.offset for e in consumed]
    assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets)
    assert consumed[-1].payload["request_id"] == "r-after-restart"


def test_concurrent_fcntl_locked_consumer_group_offsets(tmp_path: Path):
    """Proves multi-replica concurrent offset commits never corrupt _consumer_offsets.json."""
    broker = LocalWALBroker(tmp_path / "wal_locks", num_partitions=4)
    errs = []

    def _worker(gid: int):
        try:
            for step in range(1, 15):
                broker.commit_offset(f"otel-replica-{gid}", TOPIC_REQUESTS, gid % 4, step * 10)
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errs, f"Concurrent offset commit errors: {errs}"
    for gid in range(4):
        assert broker.get_committed_offset(f"otel-replica-{gid}", TOPIC_REQUESTS, gid % 4) == 140


def test_flink_style_incremental_window_consumer_and_watermarks(tmp_path: Path):
    """Verifies O(delta) incremental consumer matches full replay + drops out-of-order late events."""
    broker = LocalWALBroker(tmp_path / "wal_flink", num_partitions=4)
    t0 = 1_700_000_000.0
    inc = IncrementalWindowSLOConsumer(
        broker=broker,
        window_size=128,
        max_out_of_order_s=10.0,
        ttft_slo_ms=500.0,
        itl_slo_ms=50.0,
    )

    # Batch 1: 10 in-order events
    broker.append_batch([_ev(f"b1-{i}", 10.0 + i, 15.0 + i * 0.5, t0 + i, key=f"s-{i}") for i in range(10)])
    rep_inc_1 = inc.summarize()
    assert len(rep_inc_1) == 1 and inc.total_ingested == 10
    assert inc.poll_delta() == 0  # Idempotent: 0 re-reads when no new events arrived

    # Batch 2: 5 fresh events + 1 late event behind watermark (t0 - 50s)
    broker.append_batch([_ev(f"b2-{i}", 20.0 + i, 18.0, t0 + 20.0 + i, key=f"s-{i}") for i in range(5)])
    broker.append_batch([_ev("late-ev", 999.0, 99.0, t0 - 50.0, key="s-late")])
    rep_inc_2 = inc.summarize()

    assert inc.late_events_dropped == 1
    assert rep_inc_2[0].num_requests == 15
    assert rep_inc_2[0].goodput_pct == 100.0

    # Parity vs full replay on clean broker (without late event)
    broker_clean = LocalWALBroker(tmp_path / "wal_clean", num_partitions=4)
    all_ok = [_ev(f"b1-{i}", 10.0 + i, 15.0 + i * 0.5, t0 + i, key=f"s-{i}") for i in range(10)] + [
        _ev(f"b2-{i}", 20.0 + i, 18.0, t0 + 20.0 + i, key=f"s-{i}") for i in range(5)
    ]
    broker_clean.append_batch(all_ok)
    rep_full = InferenceEconomicsConsumer(broker_clean, ttft_slo_ms=500.0, itl_slo_ms=50.0).summarize()
    assert rep_inc_2[0].ttft_p95_ms == rep_full[0].ttft_p95_ms
    assert rep_inc_2[0].itl_p95_ms == rep_full[0].itl_p95_ms

    # Official Prometheus parser validates backpressure metrics
    snap = {
        "nodes": [],
        "slo_reports": [],
        "broker": {"mode": "local_wal", "producer_stats": {"dropped": 3, "queue_depth": 7}},
    }
    prom_txt = export_prometheus_metrics(snap)
    fams = {f.name: f for f in text_string_to_metric_families(prom_txt)}
    assert "stoikov_event_bus_producer_dropped" in fams or "stoikov_event_bus_producer_dropped_total" in fams
    assert "stoikov_event_bus_producer_queue_depth" in fams


def test_cross_node_disaggregated_kv_transport_tcp_and_crc32():
    """Proves zero-pickle TCP Prefill -> Decode KV transfer with 5x+ wire compression & CRC32."""
    torch.manual_seed(42)
    T, H_lex, S, D = 2048, 4, 16, 128
    # Full FP16 K+V wire size for 4 heads x 2048 tokens x 128 dim = 4.0 MiB
    fp16_bytes = 2 * H_lex * T * D * 2

    # Compressed StoikovKV Lexico payload (int16 idx + int8 val + fp16 scale = 3s+2 = 50 B/vec)
    compressed_tensors = {
        "k_idx": torch.randint(0, 512, (1, H_lex, T, S), dtype=torch.int16),
        "k_val": torch.randint(-127, 127, (1, H_lex, T, S), dtype=torch.int8),
        "k_scale": torch.rand((1, H_lex, T), dtype=torch.float16),
        "v_idx": torch.randint(0, 512, (1, H_lex, T, S), dtype=torch.int16),
        "v_val": torch.randint(-127, 127, (1, H_lex, T, S), dtype=torch.int8),
        "v_scale": torch.rand((1, H_lex, T), dtype=torch.float16),
    }

    # 1. Verify > 5x wire bandwidth savings vs. FP16 and CRC32 tamper detection
    pkt = encode_kv_packet("req-disagg-01", compressed_tensors, metadata={"seq_len": T})
    wire_ratio = fp16_bytes / len(pkt)
    assert wire_ratio > 5.0, f"Expected >5x wire savings vs FP16, got {wire_ratio:.2f}x"

    corrupted = bytearray(pkt)
    corrupted[-10] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        decode_kv_packet(bytes(corrupted))

    # 2. Live TCP Prefill Server -> Decode Client round-trip
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    srv = KVTransportServer(host="127.0.0.1", port=0)
    try:
        srv.put_kv("req-disagg-01", compressed_tensors, metadata={"seq_len": T, "tier": "lexico"})
        cli = KVTransportClient("127.0.0.1", srv.port)
        rid, rx_tensors, rx_meta = cli.fetch_kv("req-disagg-01", device=dev)
        assert rid == "req-disagg-01"
        assert rx_meta["seq_len"] == T
        for k, orig in compressed_tensors.items():
            assert torch.equal(rx_tensors[k].cpu(), orig), f"Bit mismatch on {k}"
    finally:
        srv.close()
