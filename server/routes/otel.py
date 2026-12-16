"""OpenTelemetry Multi-Node, Multi-GPU & Inference Observability Routes.

Exposes:
- ``GET  /api/v1/otel/cluster`` : Unified multi-node OpenTelemetry JSON snapshot
- ``POST /api/v1/otel/ingest``  : Multi-node OTLP/event-bus batch ingest endpoint
- ``GET  /api/v1/otel/metrics`` : Prometheus / OpenMetrics text exposition
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from stoikov_kv.event_bus import (
    HardwareProbe,
    LocalWALBroker,
    NonBlockingEventProducer,
    RedpandaKafkaBroker,
    TOPIC_REQUESTS,
    TOPIC_TELEMETRY,
    build_otel_cluster_snapshot,
    export_prometheus_metrics,
)

router = APIRouter(prefix="/otel", tags=["opentelemetry"])

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_WAL_DIR = Path(os.environ.get("STOIKOV_WAL_DIR") or (_REPO_ROOT / "benchmarks" / "results" / "event_bus_wal"))
_BOOTSTRAP = os.environ.get("STOIKOV_KAFKA_BOOTSTRAP", "").strip()

if _BOOTSTRAP:
    _broker = RedpandaKafkaBroker(bootstrap_servers=_BOOTSTRAP, fallback_wal_dir=_WAL_DIR)
else:
    _broker = LocalWALBroker(_WAL_DIR, num_partitions=4)

_probe = HardwareProbe(refresh_interval_s=2.0)
_producer = NonBlockingEventProducer(broker=_broker, hardware_probe=_probe, start_background=True)


class OTelIngestItem(BaseModel):
    topic: Literal[
        "inference.requests",
        "inference.telemetry",
        "inference.kv_state",
        "inference.policy",
    ] = Field(default=TOPIC_REQUESTS)
    engine: str = Field(..., min_length=1, max_length=64)
    model_id: str = Field(..., min_length=1, max_length=128)
    payload: Dict[str, Any] = Field(default_factory=dict)
    hardware: Optional[Dict[str, Any]] = None
    partition_key: Optional[str] = None


class OTelIngestBatch(BaseModel):
    events: List[OTelIngestItem] = Field(..., max_length=512)


@router.get("/cluster")
async def get_otel_cluster(
    ttft_slo_ms: float = Query(default=1000.0, ge=1.0, le=60000.0),
    itl_slo_ms: float = Query(default=60.0, ge=1.0, le=5000.0),
    max_traces: int = Query(default=40, ge=1, le=200),
) -> Dict[str, Any]:
    """Return live multi-node, multi-GPU & inference SLO/trace OpenTelemetry snapshot."""
    snap = await asyncio.to_thread(
        build_otel_cluster_snapshot,
        broker=_broker,
        local_probe=_probe,
        ttft_slo_ms=ttft_slo_ms,
        itl_slo_ms=itl_slo_ms,
        max_recent_traces=max_traces,
    )
    snap["broker"] = {
        "mode": getattr(_broker, "transport_mode", "local_wal"),
        "producer_stats": _producer.stats(),
    }
    return snap


@router.post("/ingest")
async def ingest_otel_events(batch: OTelIngestBatch) -> Dict[str, Any]:
    """Ingest telemetry/request events from remote inference nodes into the unified WAL."""
    accepted = 0
    dropped = 0
    for item in batch.events:
        ok = _producer.emit_nowait(
            topic=item.topic or TOPIC_TELEMETRY,
            engine=item.engine,
            model_id=item.model_id,
            payload=item.payload,
            partition_key=item.partition_key,
            hardware_override=item.hardware,
        )
        if ok:
            accepted += 1
        else:
            dropped += 1
    await asyncio.to_thread(_producer.flush)
    return {"accepted": accepted, "dropped": dropped, "producer_stats": _producer.stats()}


@router.get("/metrics", response_class=PlainTextResponse)
async def get_prometheus_metrics(
    ttft_slo_ms: float = Query(default=1000.0, ge=1.0, le=60000.0),
    itl_slo_ms: float = Query(default=60.0, ge=1.0, le=5000.0),
) -> PlainTextResponse:
    """Prometheus / OpenMetrics text exposition endpoint."""
    snap = await asyncio.to_thread(
        build_otel_cluster_snapshot,
        broker=_broker,
        local_probe=_probe,
        ttft_slo_ms=ttft_slo_ms,
        itl_slo_ms=itl_slo_ms,
    )
    return PlainTextResponse(content=export_prometheus_metrics(snap), media_type="text/plain; version=0.0.4")
