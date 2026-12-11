import asyncio
import logging
import time
from typing import Dict, Optional, Tuple

import redis.asyncio as redis

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class InMemoryTTLStore:
    """Bounded in-memory cache with per-key TTL expiration for local/single-process use."""

    def __init__(self, max_entries: int = 1000):
        self._max_entries = max_entries
        self._store: Dict[str, Tuple[float, str]] = {}

    async def get(self, key: str) -> Optional[str]:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        return value

    async def setex(self, key: str, ttl_seconds: int, value: str) -> None:
        if len(self._store) >= self._max_entries and key not in self._store:
            oldest_key = next(iter(self._store))
            self._store.pop(oldest_key, None)
        self._store[key] = (time.monotonic() + max(1, ttl_seconds), value)

    async def ping(self) -> bool:
        return True

    async def clear(self) -> None:
        self._store.clear()

    async def aclose(self) -> None:
        self._store.clear()


_cache_store: Optional[object] = None
_cache_loop = None
_last_redis_retry: float = 0.0


async def init_cache():
    """Initialize Redis cache when REDIS_URL is configured and reachable; otherwise use InMemoryTTLStore."""
    global _cache_store, _cache_loop, _last_redis_retry
    redis_url = (get_settings().REDIS_URL or "").strip()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None

    if redis_url:
        _last_redis_retry = time.monotonic()
        try:
            client = redis.from_url(redis_url, decode_responses=True)
            await client.ping()
            _cache_store = client
            _cache_loop = running
            logger.info("Connected to Redis cache.")
            return _cache_store
        except Exception as exc:
            logger.warning("Redis unavailable (%s); falling back to InMemoryTTLStore.", exc)

    if not isinstance(_cache_store, InMemoryTTLStore):
        _cache_store = InMemoryTTLStore()
    _cache_loop = running
    return _cache_store


async def close_cache() -> None:
    """Close active cache backend."""
    global _cache_store, _cache_loop
    if _cache_store is not None and hasattr(_cache_store, "aclose"):
        try:
            await _cache_store.aclose()
        except Exception:
            pass
    _cache_store = None
    _cache_loop = None


async def get_cache():
    """Return active cache store, reinitializing safely if Redis crossed event loops."""
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None

    if _cache_store is None:
        return await init_cache()
    if (
        isinstance(_cache_store, InMemoryTTLStore)
        and (get_settings().REDIS_URL or "").strip()
        and (time.monotonic() - _last_redis_retry) >= 60.0
    ):
        return await init_cache()
    if not isinstance(_cache_store, InMemoryTTLStore) and _cache_loop is not running:
        return await init_cache()
    return _cache_store
