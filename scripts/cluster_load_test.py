#!/usr/bin/env python3
"""
Multi-Container Cluster Traffic & Telemetry Generator (`scripts/cluster_load_test.py`).

Registers both Docker workers (`:8001`, `:8002`) with the prefix-aware router,
demonstrates sticky prefix routing + VRAM pressure shedding across containers,
ingests real `inference.requests` events into both workers, and prints live
Prometheus `/api/v1/otel/metrics` series so Grafana lights up immediately.
"""

from __future__ import annotations

import json
import time
import urllib.request

WORKERS = [
    {"node_id": "gpu-worker-1", "url": "http://127.0.0.1:8001", "role": "both", "vram_util": 0.32, "queue_depth": 1},
    {"node_id": "gpu-worker-2", "url": "http://127.0.0.1:8002", "role": "both", "vram_util": 0.35, "queue_depth": 1},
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

    steps = [
        ("System: Financial risk engine session A", False),
        ("System: Financial risk engine session A", False),  # sticky hit on worker-1
        ("System: Financial risk engine session A", True),   # VRAM pressure -> shed to worker-2!
        ("System: Code review assistant session B", False),
        ("System: Code review assistant session B", False),  # sticky hit on worker-2
    ]

    for idx, (prefix, trigger_vram_spike) in enumerate(steps, 1):
        if trigger_vram_spike:
            _req(f"{router_base}/nodes/heartbeat", {"node_id": "gpu-worker-1", "vram_util": 0.94, "queue_depth": 8, "healthy": True})
        dec = _req(f"{router_base}/route", {"prefix": prefix, "role": "both"})
        target = dec["url"]
        print(f"[route #{idx}] node={dec['node_id']} sticky_hit={dec['cache_affinity_hit']} reason={dec['reason']}")
        _req(
            f"{target}/api/v1/otel/ingest",
            {
                "events": [
                    {
                        "topic": "inference.requests",
                        "engine": "stoikov_kv",
                        "model_id": "StoikovKV-Cluster",
                        "partition_key": dec["node_id"],
                        "payload": {
                            "request_id": f"cluster-req-{idx}",
                            "ttft_ms": 42.0 + idx * 5.0,
                            "mean_itl_ms": 11.5 + idx * 0.9,
                            "input_tokens": 2048,
                            "output_tokens": 128,
                            "decode_tok_s": 310.0 + idx * 12.0,
                            "kv_savings_pct": 78.5,
                            "slo_met": True,
                        },
                    }
                ]
            },
        )
        time.sleep(0.15)

    # Restore worker-1 VRAM to normal
    _req(f"{router_base}/nodes/heartbeat", {"node_id": "gpu-worker-1", "vram_util": 0.35, "queue_depth": 1, "healthy": True})
    time.sleep(0.6)  # Allow background WAL flush before scraping

    topo = _req(f"{router_base}/topology")
    print(f"\n[topology] sticky_hit_rate={topo['sticky_hit_rate']} stats={topo['stats']}")
    for w in WORKERS:
        metrics = str(_req(f"{w['url']}/api/v1/otel/metrics"))
        inf_lines = [ln for ln in metrics.splitlines() if ln.startswith("stoikov_inference_")]
        print(f"\n[metrics {w['node_id']}] {len(inf_lines)} inference series:")
        for ln in inf_lines:
            print(f"  {ln}")


if __name__ == "__main__":
    main()
