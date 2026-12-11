import asyncio
import hashlib
import math
import time
import uuid
import weakref
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict

from fastapi import HTTPException, Request, Response, status

from backend.app.cache.store import InMemoryTTLStore, get_cache
from backend.app.core.config import get_settings


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int


class SlidingWindowRateLimiter:
    """
    Sliding-window rate limiter supporting Redis sorted sets or an async-safe
    in-memory deque fallback. Uses unique request tokens to avoid 1-second collisions.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._loop_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._loop_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._loop_locks[loop] = lock
        return lock

    async def check(self, identifier: str) -> RateLimitResult:
        cache = await get_cache()
        if isinstance(cache, InMemoryTTLStore) or not hasattr(cache, "zremrangebyscore"):
            return await self._check_memory(identifier)
        return await self._check_redis(cache, identifier)

    async def _check_memory(self, identifier: str) -> RateLimitResult:
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._get_lock():
            bucket = self._buckets[identifier]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            count = len(bucket)
            if count >= self.max_requests:
                oldest = bucket[0] if bucket else now
                reset = max(1, math.ceil((oldest + self.window_seconds) - now))
                return RateLimitResult(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    reset_seconds=reset,
                )

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            oldest = bucket[0]
            reset = max(1, math.ceil((oldest + self.window_seconds) - now))
            return RateLimitResult(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                reset_seconds=reset,
            )

    async def _check_redis(self, redis_client, identifier: str) -> RateLimitResult:
        now = time.time()
        cutoff = now - self.window_seconds
        key = f"rate_limit:{identifier}"
        member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"

        pipe = redis_client.pipeline()
        pipe.zremrangebyscore(key, 0, cutoff)
        pipe.zcard(key)
        _, current_count = await pipe.execute()

        if int(current_count) >= self.max_requests:
            return RateLimitResult(
                allowed=False,
                limit=self.max_requests,
                remaining=0,
                reset_seconds=self.window_seconds,
            )

        pipe = redis_client.pipeline()
        pipe.zadd(key, {member: now})
        pipe.expire(key, self.window_seconds)
        await pipe.execute()

        remaining = max(0, self.max_requests - (int(current_count) + 1))
        return RateLimitResult(
            allowed=True,
            limit=self.max_requests,
            remaining=remaining,
            reset_seconds=self.window_seconds,
        )


def _client_identifier(request: Request) -> str:
    token = (request.headers.get("X-API-Key") or "").strip()
    if not token:
        auth = (request.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
    if token:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        return f"key:{digest}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


async def enforce_rate_limit(request: Request, response: Response) -> None:
    """FastAPI dependency enforcing per-client sliding-window rate limits."""
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return

    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter(
            max_requests=settings.RATE_LIMIT_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )
        request.app.state.rate_limiter = limiter

    result = await limiter.check(_client_identifier(request))
    response.headers["X-RateLimit-Limit"] = str(result.limit)
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    response.headers["X-RateLimit-Reset"] = str(result.reset_seconds)

    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please wait before retrying.",
            headers={
                "Retry-After": str(result.reset_seconds),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.reset_seconds),
            },
        )
