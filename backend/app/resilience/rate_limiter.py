import asyncio
import hashlib
import math
import os
import secrets
import time
import uuid
import weakref
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict

from fastapi import HTTPException, Request, Response, status

from backend.app.cache.store import InMemoryTTLStore, get_cache
from backend.app.core.config import get_settings
from backend.app.core.security import decode_session_token, extract_session_token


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
            if len(self._buckets) > 2048:
                stale = [k for k, q in self._buckets.items() if k != identifier and (not q or q[-1] <= cutoff)]
                for k in stale:
                    del self._buckets[k]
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


    async def peek_blocked(self, identifier: str) -> RateLimitResult:
        """Check whether identifier is already at/over max_requests without recording a new hit."""
        cache = await get_cache()
        if isinstance(cache, InMemoryTTLStore) or not hasattr(cache, "zremrangebyscore"):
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
                    return RateLimitResult(allowed=False, limit=self.max_requests, remaining=0, reset_seconds=reset)
                return RateLimitResult(
                    allowed=True,
                    limit=self.max_requests,
                    remaining=max(0, self.max_requests - count),
                    reset_seconds=self.window_seconds,
                )

        now = time.time()
        cutoff = now - self.window_seconds
        key = f"rate_limit:{identifier}"
        pipe = cache.pipeline()
        pipe.zremrangebyscore(key, 0, cutoff)
        pipe.zcard(key)
        _, current_count = await pipe.execute()
        count = int(current_count)
        if count >= self.max_requests:
            return RateLimitResult(
                allowed=False,
                limit=self.max_requests,
                remaining=0,
                reset_seconds=self.window_seconds,
            )
        return RateLimitResult(
            allowed=True,
            limit=self.max_requests,
            remaining=max(0, self.max_requests - count),
            reset_seconds=self.window_seconds,
        )

    async def clear(self, identifier: str) -> None:
        cache = await get_cache()
        if isinstance(cache, InMemoryTTLStore) or not hasattr(cache, "delete"):
            async with self._get_lock():
                self._buckets.pop(identifier, None)
            return
        await cache.delete(f"rate_limit:{identifier}")


def _client_ip(request: Request) -> str:
    if os.environ.get("VERCEL"):
        vercel_fwd = (request.headers.get("X-Vercel-Forwarded-For") or "").strip()
        if vercel_fwd:
            return vercel_fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _client_identifier(request: Request) -> str:
    settings = get_settings()
    allowed_keys = settings.resolved_api_keys
    if allowed_keys:
        token = (request.headers.get("X-API-Key") or "").strip()
        if not token:
            auth = (request.headers.get("Authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
        if token and any(secrets.compare_digest(token, valid) for valid in allowed_keys):
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"key:{digest}"

    session_tok = extract_session_token(request)
    claims = decode_session_token(session_tok)
    if claims and claims.get("sub"):
        return f"usr:{claims['sub']}"

    return f"ip:{_client_ip(request)}"


def _get_limiter(request: Request, attr_name: str, max_requests: int, window_seconds: int) -> SlidingWindowRateLimiter:
    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, attr_name, None)
    if limiter is None or limiter.max_requests != max(1, max_requests) or limiter.window_seconds != max(1, window_seconds):
        limiter = SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=window_seconds)
        setattr(request.app.state, attr_name, limiter)
    return limiter


async def _enforce_bucket(
    limiter: SlidingWindowRateLimiter,
    identifier: str,
    response: Response,
    detail: str,
) -> None:
    result = await limiter.check(identifier)
    response.headers["X-RateLimit-Limit"] = str(result.limit)
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    response.headers["X-RateLimit-Reset"] = str(result.reset_seconds)

    if not result.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={
                "Retry-After": str(result.reset_seconds),
                "X-RateLimit-Limit": str(result.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(result.reset_seconds),
            },
        )


async def enforce_rate_limit(request: Request, response: Response) -> None:
    """FastAPI dependency enforcing per-client sliding-window rate limits."""
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return
    limiter = _get_limiter(request, "rate_limiter", settings.RATE_LIMIT_REQUESTS, settings.RATE_LIMIT_WINDOW_SECONDS)
    await _enforce_bucket(
        limiter,
        _client_identifier(request),
        response,
        "Rate limit exceeded. Please wait before retrying.",
    )


async def enforce_auth_rate_limit(request: Request, response: Response) -> None:
    """Stricter IP-bound rate limiter protecting auth, OAuth, and vault routes from cookie-rotation bypass."""
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return
    auth_limit = min(20, max(5, settings.RATE_LIMIT_REQUESTS // 3))
    limiter = _get_limiter(request, "auth_rate_limiter", auth_limit, settings.RATE_LIMIT_WINDOW_SECONDS)
    await _enforce_bucket(
        limiter,
        f"auth_ip:{_client_ip(request)}",
        response,
        "Too many authentication requests. Please wait before retrying.",
    )


def _failure_bucket_key(email: str) -> str:
    return f"login_fail:{hashlib.sha256(email.strip().lower().encode('utf-8')).hexdigest()[:20]}"


async def check_login_lockout(request: Request, email: str) -> None:
    """Reject password guesses on accounts experiencing repeated failed attempts."""
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return
    limiter = _get_limiter(request, "login_failure_limiter", 8, 300)
    res = await limiter.peek_blocked(_failure_bucket_key(email))
    if not res.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts for this account. Try again in a few minutes.",
            headers={"Retry-After": str(res.reset_seconds)},
        )


async def record_login_failure(request: Request, email: str) -> None:
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return
    limiter = _get_limiter(request, "login_failure_limiter", 8, 300)
    await limiter.check(_failure_bucket_key(email))


async def clear_login_failures(request: Request, email: str) -> None:
    settings = get_settings()
    if not settings.RATE_LIMIT_ENABLED:
        return
    limiter = _get_limiter(request, "login_failure_limiter", 8, 300)
    await limiter.clear(_failure_bucket_key(email))
