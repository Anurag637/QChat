import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitSnapshot:
    model_id: str
    state: str
    failure_count: int
    success_count: int


class CircuitBreaker:
    """Per-model circuit breaker with monotonic recovery timer."""

    def __init__(
        self,
        model_id: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        half_open_success_threshold: int = 1,
    ):
        self.model_id = model_id
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_seconds = max(1.0, recovery_timeout_seconds)
        self.half_open_success_threshold = max(1, half_open_success_threshold)

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.opened_at: float = 0.0

    def allow_request(self) -> bool:
        """Check whether traffic can pass; transitions OPEN -> HALF_OPEN after cooldown."""
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if (time.monotonic() - self.opened_at) >= self.recovery_timeout_seconds:
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                return True
            return False
        return True

    def record_success(self) -> None:
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.half_open_success_threshold:
                self.reset()
        else:
            self.failure_count = 0
            self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self.failure_count += 1
        if self.state == CircuitState.HALF_OPEN or self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            self.opened_at = time.monotonic()

    def reset(self) -> None:
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.opened_at = 0.0

    def snapshot(self) -> CircuitSnapshot:
        # Refresh state if cooldown elapsed so observability reflects current status
        if self.state == CircuitState.OPEN:
            self.allow_request()
        return CircuitSnapshot(
            model_id=self.model_id,
            state=self.state.value,
            failure_count=self.failure_count,
            success_count=self.success_count,
        )


class CircuitBreakerRegistry:
    """Maintains per-model CircuitBreaker instances."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout_seconds: float = 30.0):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._breakers: Dict[str, CircuitBreaker] = {}

    def get(self, model_id: str) -> CircuitBreaker:
        if model_id not in self._breakers:
            self._breakers[model_id] = CircuitBreaker(
                model_id=model_id,
                failure_threshold=self.failure_threshold,
                recovery_timeout_seconds=self.recovery_timeout_seconds,
            )
        return self._breakers[model_id]

    def reset(self, model_id: Optional[str] = None) -> None:
        if model_id is not None:
            breaker = self._breakers.get(model_id)
            if breaker is not None:
                breaker.reset()
            return
        for cb in self._breakers.values():
            cb.reset()

    def all_states(self) -> Dict[str, CircuitSnapshot]:
        return {mid: cb.snapshot() for mid, cb in self._breakers.items()}


def is_client_auth_error(error: Optional[str]) -> bool:
    """Return True when an error is a caller credential failure (401/403) rather than upstream outage."""
    low = (error or "").lower()
    return (
        "(401)" in low
        or "(403)" in low
        or "invalid api key" in low
        or "incorrect api key" in low
        or "api key not valid" in low
    )
