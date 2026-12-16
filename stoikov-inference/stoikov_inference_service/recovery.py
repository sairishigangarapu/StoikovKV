"""Recovery state machine with hysteresis (spec 17.5).

Transitions are recorded as :class:`RecoveryTransition` objects so the whole
recovery narrative can be replayed from the log.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Deque, List, Optional

from stoikov_shared.contracts.events import RecoveryState, RecoveryTransition
from stoikov_shared.logging import get_logger
from stoikov_shared.timeutil import now_ns

logger = get_logger("inference.recovery")

#: Allowed edges. Anything else is ignored, which prevents flapping between
#: states that were never logically reachable from each other.
_ALLOWED = {
    RecoveryState.HEALTHY: {
        RecoveryState.DEGRADED,
        RecoveryState.RESOURCE_PRESSURE,
        RecoveryState.OOM_DETECTED,
        RecoveryState.FAILED,
    },
    RecoveryState.DEGRADED: {
        RecoveryState.HEALTHY,
        RecoveryState.RESOURCE_PRESSURE,
        RecoveryState.OOM_DETECTED,
        RecoveryState.FAILED,
    },
    RecoveryState.RESOURCE_PRESSURE: {
        RecoveryState.HEALTHY,
        RecoveryState.DEGRADED,
        RecoveryState.OOM_DETECTED,
        RecoveryState.RECOVERING,
        RecoveryState.FAILED,
    },
    RecoveryState.OOM_DETECTED: {
        RecoveryState.RECOVERING,
        RecoveryState.FAILED,
    },
    RecoveryState.RECOVERING: {
        RecoveryState.HEALTHY,
        RecoveryState.DEGRADED,
        RecoveryState.FALLBACK_ACTIVE,
        RecoveryState.OOM_DETECTED,
        RecoveryState.FAILED,
    },
    RecoveryState.FALLBACK_ACTIVE: {
        RecoveryState.RECOVERING,
        RecoveryState.HEALTHY,
        RecoveryState.DEGRADED,
        RecoveryState.FAILED,
    },
    RecoveryState.FAILED: {
        RecoveryState.RECOVERING,
        RecoveryState.HEALTHY,
    },
}


class RecoveryController:
    """Thread-safe state machine recording every transition."""

    def __init__(
        self,
        component: str,
        hysteresis_s: float = 30.0,
        history_limit: int = 256,
        on_transition: Optional[Callable[[RecoveryTransition], None]] = None,
    ) -> None:
        self.component = component
        self.hysteresis_s = float(hysteresis_s)
        self._state = RecoveryState.HEALTHY
        self._lock = threading.RLock()
        self._history: Deque[RecoveryTransition] = deque(maxlen=history_limit)
        self._last_change = time.monotonic()
        self._on_transition = on_transition

    @property
    def state(self) -> RecoveryState:
        with self._lock:
            return self._state

    def _in_hysteresis(self) -> bool:
        return (time.monotonic() - self._last_change) < self.hysteresis_s

    def transition(
        self,
        new_state: RecoveryState,
        trigger: str,
        recovery_action: Optional[str] = None,
        recovery_outcome: Optional[str] = None,
        force: bool = False,
        **metadata,
    ) -> bool:
        with self._lock:
            if new_state is self._state:
                return False
            if (
                not force
                and new_state is RecoveryState.HEALTHY
                and self._state in {RecoveryState.DEGRADED, RecoveryState.RESOURCE_PRESSURE, RecoveryState.FALLBACK_ACTIVE}
                and self._in_hysteresis()
            ):
                return False
            if not force and new_state not in _ALLOWED.get(self._state, set()):
                logger.warning(
                    "recovery_transition_rejected",
                    component=self.component,
                    previous=self._state.value,
                    requested=new_state.value,
                    trigger=trigger,
                )
                return False

            transition = RecoveryTransition(
                component=self.component,
                previous_state=self._state,
                new_state=new_state,
                trigger=trigger,
                recovery_action=recovery_action,
                recovery_outcome=recovery_outcome,
                timestamp_ns=now_ns(),
                metadata=metadata,
            )
            self._state = new_state
            self._last_change = time.monotonic()
            self._history.append(transition)

        logger.info(
            "recovery_transition",
            component=transition.component,
            previous_state=transition.previous_state.value,
            new_state=transition.new_state.value,
            trigger=transition.trigger,
            recovery_action=transition.recovery_action,
            recovery_outcome=transition.recovery_outcome,
            extra_metadata=metadata,
        )
        if self._on_transition is not None:
            try:
                self._on_transition(transition)
            except Exception:  # pragma: no cover - observer must not break FSM
                logger.exception("recovery_observer_failed")
        return True

    def should_relax(self) -> bool:
        """True when we have been stable long enough to consider relaxing."""
        with self._lock:
            return (
                self._state in {RecoveryState.DEGRADED, RecoveryState.FALLBACK_ACTIVE}
                and not self._in_hysteresis()
            )

    def history(self) -> List[RecoveryTransition]:
        with self._lock:
            return list(self._history)

    def reset(self) -> None:
        with self._lock:
            self.transition(RecoveryState.HEALTHY, trigger="manual_reset", force=True)
