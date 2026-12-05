"""Inference-service wire contract (spec section 2.3).

These models define the boundary between the trading platform and the
protected StoikovKV subsystem. The trading side only ever constructs requests
that match this schema, and the adapter only ever returns responses matching it.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class InferenceRole(str, Enum):
    INKLING = "inkling"
    QWEN = "qwen"
    GENERIC = "generic"


class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    LOADING = "loading"
    STOPPED = "stopped"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)
    role: str
    content: str


class InferenceRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    role: InferenceRole = InferenceRole.GENERIC
    messages: List[Message] = Field(default_factory=list)
    prompt: Optional[str] = None
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int = Field(default=50, ge=0, le=250000)
    speculative: bool = True
    policy_mode: str = "hybrid"
    json_schema: Optional[Dict[str, Any]] = None
    timeout_ms: int = Field(default=120_000, ge=100)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at_ns: int = 0


class InferenceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    model_id: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    telemetry: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    cancelled: bool = False
    degraded: bool = False
    fallback_used: bool = False


class HealthReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: HealthStatus
    service: str = "stoikov-inference"
    model_id: Optional[str] = None
    model_loaded: bool = False
    uptime_s: float = 0.0
    active_requests: int = 0
    queue_depth: int = 0
    recovery_state: str = "HEALTHY"
    details: Dict[str, Any] = Field(default_factory=dict)


class ReadinessReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    ready: bool
    reasons: List[str] = Field(default_factory=list)
    model_id: Optional[str] = None


class MetricsReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    service: str = "stoikov-inference"
    model_id: Optional[str] = None
    requests_total: int = 0
    requests_failed: int = 0
    requests_cancelled: int = 0
    oom_events: int = 0
    restarts: int = 0
    avg_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    gpu_memory_used_mb: float = 0.0
    gpu_memory_total_mb: float = 0.0
    ram_used_mb: float = 0.0
    ram_total_mb: float = 0.0
    last_telemetry: Dict[str, Any] = Field(default_factory=dict)
    extra: Dict[str, Any] = Field(default_factory=dict)
