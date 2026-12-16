"""HTTP adapter exposing the inference contract (spec 2.3).

Endpoints:
    POST /infer            -> InferenceResponse
    POST /infer/cancel     -> cancel in-flight + queued work
    GET  /health           -> HealthReport
    GET  /readiness        -> ReadinessReport
    GET  /metrics          -> MetricsReport
    GET  /recovery         -> recovery history
    POST /shutdown         -> graceful shutdown (guarded by API key)
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn

from stoikov_shared.config import REPO_ROOT, load_settings
from stoikov_shared.contracts.inference import (
    HealthReport,
    HealthStatus,
    InferenceRequest,
    InferenceResponse,
    MetricsReport,
    ReadinessReport,
)
from stoikov_shared.logging import configure_logging, get_logger

from .recovery import RecoveryController
from .resources import snapshot
from .runtime import ModelRuntime, RuntimeConfig
from .worker import InferenceWorker, WorkerConfig

logger = get_logger("inference.service")

_START = time.monotonic()


def build_app(
    runtime: Optional[ModelRuntime] = None,
    worker: Optional[InferenceWorker] = None,
    api_key: Optional[str] = None,
    role: Optional[str] = None,
) -> FastAPI:
    settings = load_settings()
    active_role = (role or os.environ.get("INFERENCE_ROLE", "inkling")).strip().lower()
    is_qwen = active_role == "qwen"
    inf = settings.qwen if is_qwen else settings.inference
    peer_url = None
    if not settings.lifecycle.simultaneous_residency:
        if is_qwen:
            peer_url = f"http://{settings.inference.host}:{settings.inference.port}/unload"
        elif settings.qwen.enabled:
            peer_url = f"http://{settings.qwen.host}:{settings.qwen.port}/unload"

    key = api_key if api_key is not None else settings.inference.api_key

    if runtime is None:
        runtime = ModelRuntime(
            RuntimeConfig(
                model_name=inf.model_name,
                artifacts_path=inf.artifacts_path,
                device=inf.device,
                load_in_4bit=inf.load_in_4bit,
                real_model=inf.real_model,
                trust_remote_code=getattr(inf, "trust_remote_code", False),
                simultaneous_residency=settings.lifecycle.simultaneous_residency,
                peer_unload_url=peer_url,
                peer_api_key=key,
                gpu_lock_path=str(REPO_ROOT / "run" / "gpu_residency.lock"),
            )
        )
    if worker is None:
        worker = InferenceWorker(
            runtime=runtime,
            config=WorkerConfig(
                queue_capacity=inf.queue_capacity,
                request_timeout_ms=inf.request_timeout_ms,
                oom_retry_limit=getattr(inf, "oom_retry_limit", 2),
                idle_unload_s=float(settings.lifecycle.idle_unload_s),
            ),
            recovery=RecoveryController(
                f"{active_role}_worker", hysteresis_s=settings.lifecycle.hysteresis_s
            ),
        )

    app = FastAPI(
        title=f"StoikovKV Inference Service ({active_role})",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type"],
    )
    app.state.runtime = runtime
    app.state.worker = worker
    app.state.api_key = key

    def require_key(
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None),
    ) -> None:
        if not key:
            return
        import hmac

        raw = x_api_key or (
            authorization[7:].strip()
            if authorization and authorization.lower().startswith("bearer ")
            else (authorization.strip() if authorization else "")
        )
        if not raw or not hmac.compare_digest(raw.encode("utf-8"), key.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.on_event("startup")
    async def _startup() -> None:
        worker.start()
        logger.info("inference_service_started", model=inf.model_name, host=inf.host, port=inf.port)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        worker.stop()
        logger.info("inference_service_stopped")

    @app.post("/infer", response_model=InferenceResponse, dependencies=[Depends(require_key)])
    def infer(request: InferenceRequest) -> InferenceResponse:
        return worker.submit(request)

    @app.post("/infer/stream", dependencies=[Depends(require_key)])
    async def infer_stream(request: InferenceRequest) -> StreamingResponse:
        """Async SSE endpoint that offloads worker submission off the event loop and streams text + telemetry."""
        async def _event_stream() -> AsyncGenerator[str, None]:
            resp = await asyncio.to_thread(worker.submit, request)
            if resp.error:
                payload = {"event": "error", "request_id": resp.request_id, "error": resp.error, "degraded": resp.degraded}
                yield f"data: {json.dumps(payload)}\n\n"
                return
            # Stream generated text in small chunks so clients render incrementally without blocking.
            text = resp.text or ""
            chunk_size = 24
            for i in range(0, len(text), chunk_size):
                yield f"data: {json.dumps({'event': 'delta', 'request_id': resp.request_id, 'text': text[i : i + chunk_size]})}\n\n"
            done_payload = {
                "event": "done",
                "request_id": resp.request_id,
                "model_id": resp.model_id,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
                "telemetry": resp.telemetry,
                "degraded": resp.degraded,
            }
            yield f"data: {json.dumps(done_payload)}\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @app.post("/infer/cancel", dependencies=[Depends(require_key)])
    def cancel() -> Dict[str, Any]:
        worker.cancel_all()
        return {"cancelled": True}

    @app.get("/health", response_model=HealthReport)
    async def health() -> HealthReport:
        runtime_health = runtime.health()
        state = worker.recovery.state.value
        if state == "HEALTHY":
            status = HealthStatus.HEALTHY
        elif state in {"DEGRADED", "RESOURCE_PRESSURE", "RECOVERING"}:
            status = HealthStatus.DEGRADED
        elif state == "FALLBACK_ACTIVE":
            status = HealthStatus.DEGRADED
        else:
            status = HealthStatus.UNHEALTHY
        return HealthReport(
            status=status,
            model_id=runtime.config.model_name,
            model_loaded=runtime.is_loaded,
            uptime_s=round(time.monotonic() - _START, 2),
            active_requests=1 if worker.queue_depth else 0,
            queue_depth=worker.queue_depth,
            recovery_state=state,
            details=runtime_health,
        )

    @app.get("/readiness", response_model=ReadinessReport)
    async def readiness() -> ReadinessReport:
        reasons: List[str] = []
        if not runtime.is_loaded:
            reasons.append("model_not_loaded")
        if worker.recovery.state.value == "FAILED":
            reasons.append("recovery_failed")
        return ReadinessReport(
            ready=not reasons,
            reasons=reasons,
            model_id=runtime.config.model_name,
        )

    @app.get("/metrics", response_model=MetricsReport)
    async def metrics() -> MetricsReport:
        m = await asyncio.to_thread(worker.metrics)
        res = m.pop("resources", {})
        return MetricsReport(
            model_id=runtime.config.model_name,
            requests_total=m["requests_total"],
            requests_failed=m["requests_failed"],
            requests_cancelled=m["requests_cancelled"],
            oom_events=m["oom_events"],
            restarts=runtime.load_count,
            avg_latency_ms=m["avg_latency_ms"],
            p99_latency_ms=m["p99_latency_ms"],
            gpu_memory_used_mb=round(res.get("gpu_memory_used_mb", 0.0), 1),
            gpu_memory_total_mb=round(res.get("gpu_memory_total_mb", 0.0), 1),
            ram_used_mb=round(res.get("ram_used_mb", 0.0), 1),
            ram_total_mb=round(res.get("ram_total_mb", 0.0), 1),
            extra={"recovery_state": m["recovery_state"], "queue_depth": m["queue_depth"]},
        )

    @app.get("/recovery", dependencies=[Depends(require_key)])
    async def recovery_history() -> Dict[str, Any]:
        return {
            "state": worker.recovery.state.value,
            "transitions": [t.model_dump() for t in worker.recovery.history()],
        }

    @app.post("/unload", dependencies=[Depends(require_key)])
    def unload_model() -> Dict[str, Any]:
        """Release GPU VRAM without stopping the 24/7 HTTP worker (enables Inkling <-> Qwen hot-swap)."""
        was_loaded = runtime.is_loaded
        runtime.unload()
        return {"unloaded": True, "was_loaded": was_loaded, "model_id": runtime.config.model_name}

    @app.post("/load", dependencies=[Depends(require_key)])
    def load_model() -> Dict[str, Any]:
        """Pre-warm the model on GPU (evicts peer model first if simultaneous_residency=False)."""
        runtime.load()
        return {"loaded": runtime.is_loaded, "model_id": runtime.config.model_name}

    @app.post("/shutdown", dependencies=[Depends(require_key)])
    def shutdown() -> Response:
        worker.stop()
        runtime.unload()
        return Response(status_code=202, content='{"shutting_down": true}')

    return app


def main() -> None:  # pragma: no cover - process entry point
    settings = load_settings()
    role = os.environ.get("INFERENCE_ROLE", "inkling").strip().lower()
    is_qwen = role == "qwen"
    cfg = settings.qwen if is_qwen else settings.inference
    configure_logging(
        "qwen" if is_qwen else "inference",
        level=settings.log_level,
        json_output=settings.log_json,
        log_dir=settings.log_dir,
    )
    app = build_app(role=role)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_config=None)


if __name__ == "__main__":  # pragma: no cover
    main()
