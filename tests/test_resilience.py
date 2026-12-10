import asyncio
import time

import pytest

from backend.app.resilience.circuit_breaker import CircuitBreaker, CircuitState
from backend.app.resilience.rate_limiter import SlidingWindowRateLimiter


def test_circuit_breaker_lifecycle():
    cb = CircuitBreaker(model_id="test/model", failure_threshold=2, recovery_timeout_seconds=1.0)
    assert cb.allow_request() is True
    assert cb.snapshot().state == CircuitState.CLOSED.value

    cb.record_failure()
    assert cb.snapshot().state == CircuitState.CLOSED.value

    cb.record_failure()
    assert cb.snapshot().state == CircuitState.OPEN.value
    assert cb.allow_request() is False

    # Simulate cooldown expiry
    cb.opened_at = time.monotonic() - 2.0
    assert cb.allow_request() is True
    assert cb.snapshot().state == CircuitState.HALF_OPEN.value

    cb.record_success()
    assert cb.snapshot().state == CircuitState.CLOSED.value
    assert cb.snapshot().failure_count == 0


@pytest.mark.asyncio
async def test_sliding_window_rate_limiter_subsecond_uniqueness():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    r1, r2, r3 = await asyncio.gather(
        limiter.check("client-a"),
        limiter.check("client-a"),
        limiter.check("client-a"),
    )
    allowed_count = sum(1 for r in (r1, r2, r3) if r.allowed)
    assert allowed_count == 2
    other_client = await limiter.check("client-b")
    assert other_client.allowed is True
