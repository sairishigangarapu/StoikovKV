"""Cross-service operational events: recovery state machine and system events."""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class RecoveryState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    RESOURCE_PRESSURE = "RESOURCE_PRESSURE"
    OOM_DETECTED = "OOM_DETECTED"
    RECOVERING = "RECOVERING"
    FALLBACK_ACTIVE = "FALLBACK_ACTIVE"
    FAILED = "FAILED"


class RecoveryTransition(BaseModel):
    """An auditable state-machine edge with its trigger and outcome."""

    model_config = ConfigDict(frozen=True)

    transition_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    component: str
    previous_state: RecoveryState
    new_state: RecoveryState
    trigger: str
    recovery_action: Optional[str] = None
    recovery_outcome: Optional[str] = None
    timestamp_ns: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SystemEvent(BaseModel):
    """Generic structured operational event, aligned to the logging schema."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int
    service: str
    event_type: str
    severity: str = "info"
    message: str = ""
    process_id: Optional[int] = None
    request_id: Optional[str] = None
    event_id: Optional[str] = None
    instrument_id: Optional[str] = None
    strategy_id: Optional[str] = None
    model_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
