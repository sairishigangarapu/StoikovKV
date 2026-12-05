"""Wire contracts between platform services."""

from .inference import (
    HealthReport,
    HealthStatus,
    InferenceRequest,
    InferenceResponse,
    InferenceRole,
    Message,
    MetricsReport,
    ReadinessReport,
)
from .events import SystemEvent, RecoveryTransition, RecoveryState

__all__ = [
    "HealthReport",
    "HealthStatus",
    "InferenceRequest",
    "InferenceResponse",
    "InferenceRole",
    "Message",
    "MetricsReport",
    "ReadinessReport",
    "SystemEvent",
    "RecoveryTransition",
    "RecoveryState",
]
