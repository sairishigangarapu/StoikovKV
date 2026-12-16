"""Bounded inference worker with OOM recovery (spec 17.1-17.2).

The worker is a single-threaded consumer over a bounded queue. Only one
request executes on the GPU at a time, matching the protected engine's own
``_gpu_lock`` semantics. On OOM it escalates through a configurable ladder:

    normal -> reduced max_new_tokens -> reduced context -> retry-exhausted
"""

from __future__ import annotations

from collections import deque
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from stoikov_shared.contracts.inference import InferenceRequest, InferenceResponse
from stoikov_shared.contracts.events import RecoveryState
from stoikov_shared.logging import get_logger

from .recovery import RecoveryController
from .resources import snapshot
from .runtime import ModelRuntime, is_oom_error

logger = get_logger("inference.worker")


@dataclass
class WorkerConfig:
    queue_capacity: int = 16
    request_timeout_ms: int = 180_000
    oom_retry_limit: int = 2
    min_new_tokens: int = 16
    min_prompt_chars: int = 4_000
    idle_unload_s: float = 0.0


@dataclass
class _Job:
    request: InferenceRequest
    submitted_at: float = field(default_factory=time.monotonic)
    cancelled: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    result: Optional[InferenceResponse] = None


class InferenceWorker:
    """Owns the model runtime and serializes GPU work."""

    def __init__(
        self,
        runtime: ModelRuntime,
        config: Optional[WorkerConfig] = None,
        recovery: Optional[RecoveryController] = None,
    ) -> None:
        self.runtime = runtime
        self.config = config or WorkerConfig()
        self.recovery = recovery or RecoveryController("inference_worker")
        self._queue: "queue.Queue[Optional[_Job]]" = queue.Queue(maxsize=self.config.queue_capacity)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._active: Optional[_Job] = None
        self._active_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.requests_total = 0
        self.requests_failed = 0
        self.requests_cancelled = 0
        self.oom_events = 0
        self._max_latency_samples = 512
        self.latencies: Deque[float] = deque(maxlen=self._max_latency_samples)
        self._last_activity_at: float = time.monotonic()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="inference-worker", daemon=True)
        self._thread.start()
        logger.info("worker_started", queue_capacity=self.config.queue_capacity)

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread:
            self._thread.join(timeout=timeout)
        logger.info("worker_stopped")

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    # -- submission --------------------------------------------------------
    def submit(self, request: InferenceRequest) -> InferenceResponse:
        """Blocking submit that waits for the response or a timeout."""
        job = _Job(request=request)
        try:
            self._queue.put(job, timeout=max(request.timeout_ms / 1000.0, 0.1))
        except queue.Full:
            with self._stats_lock:
                self.requests_failed += 1
            return InferenceResponse(
                request_id=request.request_id,
                model_id=self.runtime.config.model_name,
                text="",
                error="queue_full",
                degraded=True,
            )

        return self._await(job)

    def _await(self, job: _Job) -> InferenceResponse:
        remaining = max(0.0, (job.submitted_at + job.request.timeout_ms / 1000.0) - time.monotonic())
        job.done.wait(timeout=remaining)
        if job.result is not None:
            return job.result
        if job.cancelled.is_set():
            with self._stats_lock:
                self.requests_cancelled += 1
            return InferenceResponse(
                request_id=job.request.request_id,
                model_id=self.runtime.config.model_name,
                text="",
                cancelled=True,
                error="cancelled",
            )

        job.cancelled.set()
        with self._stats_lock:
            self.requests_failed += 1
        logger.warning("request_timeout", request_id=job.request.request_id)
        return InferenceResponse(
            request_id=job.request.request_id,
            model_id=self.runtime.config.model_name,
            text="",
            error="timeout",
            degraded=True,
        )

    def cancel_all(self) -> None:
        with self._active_lock:
            if self._active is not None:
                self._active.cancelled.set()
                self._active.done.set()
        drained = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item.cancelled.set()
                item.done.set()
                drained += 1
        if drained:
            logger.info("queue_drained", count=drained)

    # -- execution ---------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                if (
                    self.config.idle_unload_s > 0
                    and self.runtime.is_loaded
                    and (time.monotonic() - self._last_activity_at) >= self.config.idle_unload_s
                ):
                    logger.info("idle_unload_triggered", idle_s=round(time.monotonic() - self._last_activity_at, 1))
                    self.runtime.unload()
                continue
            if job is None:
                break
            with self._active_lock:
                self._active = job
            try:
                self._last_activity_at = time.monotonic()
                job.result = self._execute(job)
            except Exception as exc:  # never let the worker thread die
                logger.exception("worker_job_crashed")
                job.result = InferenceResponse(
                    request_id=job.request.request_id,
                    model_id=self.runtime.config.model_name,
                    text="",
                    error=f"internal_error: {exc}",
                    degraded=True,
                )
            finally:
                self._last_activity_at = time.monotonic()
                job.done.set()
                with self._active_lock:
                    self._active = None

    def _build_engine_kwargs(self, request: InferenceRequest, shrink: float = 1.0) -> Dict[str, Any]:
        from stoikov_kv._security import sanitize_chat_content

        if request.messages:
            parts = [f"{m.role}: {sanitize_chat_content(m.content)}" for m in request.messages]
            parts.append("assistant:")
            prompt = "\n".join(parts)
        else:
            prompt = request.prompt or ""

        if shrink < 1.0:
            limit = max(self.config.min_prompt_chars, int(len(prompt) * shrink))
            prompt = prompt[:limit]

        max_new = max(self.config.min_new_tokens, int(request.max_new_tokens * shrink))

        return {
            "prompt": prompt,
            "max_new_tokens": max_new,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "speculative": request.speculative,
            "policy_mode": request.policy_mode,
        }

    def _execute(self, job: _Job) -> InferenceResponse:
        request = job.request
        t0 = time.monotonic()
        with self._stats_lock:
            self.requests_total += 1

        attempt = 0
        retry_limit = self.config.oom_retry_limit
        shrink = 1.0
        last_error: Optional[str] = None

        while attempt <= retry_limit:
            if job.cancelled.is_set():
                with self._stats_lock:
                    self.requests_cancelled += 1
                return InferenceResponse(
                    request_id=request.request_id,
                    model_id=self.runtime.config.model_name,
                    text="",
                    cancelled=True,
                    error="cancelled",
                )
            try:
                kwargs = self._build_engine_kwargs(request, shrink=shrink)
                result = self.runtime.generate(kwargs)
                latency_ms = (time.monotonic() - t0) * 1000.0
                with self._stats_lock:
                    self.latencies.append(latency_ms)
                if self.recovery.state in {
                    RecoveryState.RECOVERING,
                    RecoveryState.DEGRADED,
                    RecoveryState.RESOURCE_PRESSURE,
                    RecoveryState.FALLBACK_ACTIVE,
                }:
                    self.recovery.transition(
                        RecoveryState.HEALTHY,
                        trigger="inference_succeeded",
                        recovery_outcome="restored_healthy",
                    )
                return InferenceResponse(
                    request_id=request.request_id,
                    model_id=str(result.get("model_id") or self.runtime.config.model_name),
                    text=str(result.get("text", "")),
                    prompt_tokens=int(result.get("prompt_tokens", 0)),
                    completion_tokens=int(result.get("completion_tokens", 0)),
                    total_tokens=int(result.get("total_tokens", 0)),
                    latency_ms=latency_ms,
                    telemetry=dict(result.get("telemetry", {})),
                    degraded=shrink < 1.0,
                )
            except Exception as exc:
                last_error = str(exc)
                if not is_oom_error(exc):
                    logger.exception("inference_error", request_id=request.request_id)
                    with self._stats_lock:
                        self.requests_failed += 1
                    return InferenceResponse(
                        request_id=request.request_id,
                        model_id=self.runtime.config.model_name,
                        text="",
                        error="inference_error",
                        degraded=True,
                    )

                with self._stats_lock:
                    self.oom_events += 1
                snap = snapshot()
                logger.error(
                    "cuda_oom_detected",
                    request_id=request.request_id,
                    attempt=attempt,
                    gpu_used_mb=round(snap.gpu_memory_used_mb, 1),
                    gpu_total_mb=round(snap.gpu_memory_total_mb, 1),
                    shrink=shrink,
                )
                self.recovery.transition(
                    RecoveryState.OOM_DETECTED,
                    trigger=f"cuda_oom_request:{request.request_id}",
                    gpu_used_mb=round(snap.gpu_memory_used_mb, 1),
                )
                self._reclaim_gpu()
                self.recovery.transition(
                    RecoveryState.RECOVERING,
                    trigger="oom_cleanup",
                    recovery_action="empty_cache_and_shrink",
                    recovery_outcome=f"retry_attempt_{attempt + 1}",
                )
                shrink *= 0.5
                attempt += 1

        with self._stats_lock:
            self.requests_failed += 1
        self.recovery.transition(
            RecoveryState.FALLBACK_ACTIVE,
            trigger="oom_retries_exhausted",
            recovery_action="escalate_to_fallback",
            recovery_outcome="request_failed",
        )
        return InferenceResponse(
            request_id=request.request_id,
            model_id=self.runtime.config.model_name,
            text="",
            error=f"oom_after_{retry_limit}_retries",
            degraded=True,
            fallback_used=True,
        )

    def _reclaim_gpu(self) -> None:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- telemetry ---------------------------------------------------------
    def metrics(self) -> Dict[str, Any]:
        import math

        with self._stats_lock:
            lat = sorted(self.latencies)
            avg = sum(lat) / len(lat) if lat else 0.0
            p99 = lat[min(len(lat) - 1, max(0, math.ceil(len(lat) * 0.99) - 1))] if lat else 0.0
            total = self.requests_total
            failed = self.requests_failed
            cancelled = self.requests_cancelled
            oom = self.oom_events
        snap = snapshot()
        return {
            "requests_total": total,
            "requests_failed": failed,
            "requests_cancelled": cancelled,
            "oom_events": oom,
            "avg_latency_ms": round(avg, 2),
            "p99_latency_ms": round(p99, 2),
            "queue_depth": self.queue_depth,
            "recovery_state": self.recovery.state.value,
            "resources": snap.to_dict(),
        }
