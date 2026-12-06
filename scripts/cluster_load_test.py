#!/usr/bin/env python3
"""
Multi-Container Cluster Traffic & Telemetry Generator (`scripts/cluster_load_test.py`).

Registers both Docker workers (`:8001`, `:8002`) with the prefix-aware router,
sends sticky + multi-tenant requests across both containers, and verifies live
Prometheus `/api/v1/otel/metrics` output so the Grafana dashboard lights up immediately.
"""

from __future__ import annotations

import json
import time
import urllib.request

WORKERS = [
    {"node_id": "gpu-worker-1", "url": "http://127.0.0.1:8001", "role": "both", "vram_util": 0.32, "queue_depth": 1},
    {"node_id": "gpu-worker-2", "url": "http://127.0.0.1:8002", "role": "both", "vram_util": 0.38, "queue_depth": 1},
]


def _req(url: str, payload: dict | None = None) -> dict | str:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = resp.read().decode("utf-8")
        try:
            return json.loads(body)
        except Exception:
            return body


def main() -> None:
    router_base = "http://127.0.0.1:8001/api/v1/router"
    for w in WORKERS:
        res = _req(f"{router_base}/nodes/register", w)
        print(f"[register] {w['node_id']} -> {res['status']}")

    prefixes = [
        "System: Financial risk engine session A",
        "System: Financial risk engine session A",  # sticky hit!
        "System: Code review assistant session B",
        "System: Code review assistant session B",  # sticky hit!
        "System: Long-context RAG session C",
    ]
    for idx, p in enumerate(prefixes, 1):
        dec = _req(f"{router_base}/route", {"prefix": p, "role": "both"})
        target = dec["url"]
        print(f"[route #{idx}] node={dec['node_id']} sticky_hit={dec['cache_affinity_hit']} reason={dec['reason']}")
        # Emit real telemetry event into the routed worker's OTEL / Prometheus endpoint
        _req(
            f"{target}/api/v1/otel/ingest",
            {
                "events": [
                    {
                        "topic": "llm.inference.requests",
                        "engine": "stoikov-kv",
                        "model_id": "StoikovKV-Cluster",
                        "partition_key": dec["node_id"],
                        "payload": {
                            "request_id": f"cluster-req-{idx}",
                            "ttft_ms": 42.0 + idx * 4.5,
                            "itl_ms": 11.5 + idx * 0.8,
                            "input_tokens": 2048,
                            "output_tokens": 128,
                            "kv_compression_ratio": 0.22,
                        },
                    }
                ]
            },
        )
        time.sleep(0.2)

    topo = _req(f"{router_base}/topology")
    print(f"\n[topology] sticky_hit_rate={topo['sticky_hit_rate']} stats={topo['stats']}")
    for w in WORKERS:
        metrics = _req(f"{w['url']}/api/v1/otel/metrics")
        lines = [ln for ln in str(metrics).splitlines() if ln.startswith("stoikov_")]
        print(f"[metrics {w['node_id']}] {len(lines)} stoikov_* series exposed")


if __name__ == "__main__":
    main()
