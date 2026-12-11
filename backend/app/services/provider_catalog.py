import asyncio
import hashlib
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.openai_compat import OpenAICompatibleProvider

CLOUD_PROVIDERS = ("google", "groq", "openrouter", "huggingface")
_CACHE_TTL_SECONDS = 600.0
_KEY_CATALOG_CACHE: Dict[Tuple[str, str], Tuple[float, Set[str]]] = {}


def clear_catalog_cache() -> None:
    """Clear the cached live-key model catalogs (primarily for tests)."""
    _KEY_CATALOG_CACHE.clear()


def canonical_model_id(provider: str, raw_model_id: str) -> str:
    """Normalize a provider-native model ID into QChat's canonical registry ID."""
    cleaned = raw_model_id.strip()
    if provider == "huggingface" or cleaned.startswith(f"{provider}/"):
        return cleaned
    return f"{provider}/{cleaned}"


def _infer_model_spec(
    provider: str,
    raw_id: str,
    context_length: int = 32768,
    allowed_user_ids: Optional[frozenset[str]] = None,
) -> ModelSpec:
    canon = canonical_model_id(provider, raw_id)
    lower = raw_id.lower()
    if "lite" in lower or "mini" in lower or "20b" in lower or "8b" in lower or "flash" in lower:
        tier = "fast"
    elif "120b" in lower or "pro" in lower or "carbon" in lower or "argon" in lower or "large" in lower:
        tier = "premium"
    else:
        tier = "capable"

    is_vision = any(k in lower for k in ("gemini", "vl", "vision", "4o", "claude", "gemma-4", "maverick", "scout"))
    cost = 0.0 if ":free" in lower else (0.00008 if tier == "fast" else 0.00025 if tier == "capable" else 0.00080)
    latency = 140.0 if provider == "groq" and tier == "fast" else (240.0 if tier == "fast" else 360.0)
    short_name = raw_id.split("/")[-1]
    return ModelSpec(
        id=canon,
        provider=provider,
        provider_model_id=raw_id,
        display_name=f"{short_name} ({provider.title()})",
        tier=tier,
        description=f"Auto-synced live {provider.title()} model ({raw_id}).",
        max_tokens=max(4096, min(2000000, context_length or 32768)),
        cost_per_1k_tokens=cost,
        avg_latency_ms=latency,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=is_vision,
        allowed_user_ids=allowed_user_ids,
    )


async def _fetch_provider_allowed_ids(
    provider_name: str,
    provider_obj: OpenAICompatibleProvider,
    key_override: Optional[str],
    force_refresh: bool = False,
    owner_user_id: Optional[str] = None,
) -> Optional[Set[str]]:
    effective_key = (key_override or provider_obj.api_key or "").strip()
    if not effective_key:
        return None
    is_user_private_key = bool(owner_user_id and key_override and key_override.strip() != (provider_obj.api_key or "").strip())

    key_hash = hashlib.sha256(effective_key.encode("utf-8")).hexdigest()[:12]
    cache_key = (provider_name, key_hash)
    now = time.monotonic()

    if not force_refresh:
        cached = _KEY_CATALOG_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]

    remote = await provider_obj.fetch_live_models(api_key_override=effective_key)
    if not remote:
        return None

    canonical_pairs: List[Tuple[str, Dict[str, Any]]] = [
        (canonical_model_id(provider_name, item["id"]), item) for item in remote
    ]
    allowed_set = {canon for canon, _ in canonical_pairs}

    # Auto-register accessible models when compact catalog (Google/Groq) or when zero defaults matched
    matched_existing = sum(1 for m in model_registry.list_models() if m.provider == provider_name and m.id in allowed_set)
    register_limit = 20 if provider_name in {"google", "groq"} else (6 if matched_existing == 0 else 0)
    if register_limit > 0:
        added = 0
        scoped_users = frozenset({owner_user_id}) if (is_user_private_key and owner_user_id) else None
        for canon, item in canonical_pairs:
            existing_spec = model_registry.get(canon)
            if existing_spec is None:
                model_registry.register(
                    _infer_model_spec(
                        provider_name,
                        item["id"],
                        int(item.get("context_length") or 32768),
                        allowed_user_ids=scoped_users,
                    )
                )
                added += 1
                if added >= register_limit:
                    break
            elif existing_spec.allowed_user_ids is not None:
                # Expand visibility cleanly if another user's live key also grants access (or server key unlocks globally)
                next_allowed = None if scoped_users is None else (existing_spec.allowed_user_ids | scoped_users)
                model_registry.register(
                    ModelSpec(
                        **{**existing_spec.__dict__, "allowed_user_ids": next_allowed}
                    )
                )

    _KEY_CATALOG_CACHE[cache_key] = (now + _CACHE_TTL_SECONDS, allowed_set)
    return allowed_set


def get_cached_live_model_ids(
    providers: Dict[str, Any],
    provider_keys: Dict[str, str],
) -> Dict[str, Set[str]]:
    """Synchronously read non-expired cached live model IDs per active provider (0 HTTP calls)."""
    now = time.monotonic()
    allowed_map: Dict[str, Set[str]] = {}
    for name in CLOUD_PROVIDERS:
        prov = providers.get(name)
        if not isinstance(prov, OpenAICompatibleProvider):
            continue
        effective_key = (provider_keys.get(name) or prov.api_key or "").strip()
        if not effective_key:
            continue
        key_hash = hashlib.sha256(effective_key.encode("utf-8")).hexdigest()[:12]
        cached = _KEY_CATALOG_CACHE.get((name, key_hash))
        if cached is not None and cached[0] > now and cached[1]:
            allowed_map[name] = cached[1]
    return allowed_map


async def resolve_live_model_ids(
    providers: Dict[str, Any],
    provider_keys: Dict[str, str],
    force_refresh: bool = False,
    owner_user_id: Optional[str] = None,
) -> Dict[str, Set[str]]:
    """Concurrently resolve accessible model IDs per live provider from cached/live /models responses."""
    tasks = []
    target_names: List[str] = []
    for name in CLOUD_PROVIDERS:
        prov = providers.get(name)
        if not isinstance(prov, OpenAICompatibleProvider):
            continue
        key_val = (provider_keys.get(name) or prov.api_key or "").strip()
        if not key_val:
            continue
        target_names.append(name)
        tasks.append(
            _fetch_provider_allowed_ids(
                name,
                prov,
                provider_keys.get(name),
                force_refresh=force_refresh,
                owner_user_id=owner_user_id,
            )
        )

    if not tasks:
        return {}

    results = await asyncio.gather(*tasks, return_exceptions=True)
    allowed_map: Dict[str, Set[str]] = {}
    for name, res in zip(target_names, results):
        if isinstance(res, set) and res:
            allowed_map[name] = res
    return allowed_map


async def sync_all_live_providers(
    providers: Dict[str, Any],
    provider_keys: Dict[str, str],
    owner_user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify credentials and sync active model catalogs across all active cloud providers."""
    active_names = []
    for name in CLOUD_PROVIDERS:
        prov = providers.get(name)
        if not isinstance(prov, OpenAICompatibleProvider):
            continue
        if (provider_keys.get(name) or prov.api_key or "").strip():
            active_names.append(name)

    async def _check_one(name: str) -> Dict[str, Any]:
        prov: OpenAICompatibleProvider = providers[name]
        override = provider_keys.get(name)
        ok, msg = await prov.check_credentials(api_key_override=override)
        synced_count = 0
        if ok:
            allowed = await _fetch_provider_allowed_ids(
                name,
                prov,
                override,
                force_refresh=True,
                owner_user_id=owner_user_id,
            )
            synced_count = (
                len(allowed)
                if allowed
                else sum(1 for m in model_registry.list_models() if m.provider == name and m.is_visible_to(owner_user_id))
            )
        return {"provider": name, "ok": ok, "message": msg, "synced_count": synced_count}

    results = await asyncio.gather(*[_check_one(n) for n in active_names]) if active_names else []
    synced_providers = [r["provider"] for r in results if r["ok"]]
    visible_total = sum(1 for m in model_registry.list_models() if m.is_visible_to(owner_user_id))
    return {
        "synced_providers": synced_providers,
        "total_models": visible_total,
        "results": list(results),
    }
