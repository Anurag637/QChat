from typing import Dict, Optional

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.cache.store import get_cache
from backend.app.core.config import get_settings
from backend.app.core.security import decode_session_token, extract_session_token
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.providers.google import create_google_provider
from backend.app.providers.groq import create_groq_provider
from backend.app.providers.huggingface import create_huggingface_provider
from backend.app.providers.local import create_local_provider
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.providers.openrouter import create_openrouter_provider
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry
from backend.app.services.auth_service import AuthService

_BYOK_HEADERS: Dict[str, str] = {
    "google": "X-Google-Key",
    "groq": "X-Groq-Key",
    "openrouter": "X-OpenRouter-Key",
    "huggingface": "X-HF-Key",
}


def get_providers(request: Request) -> Dict[str, OpenAICompatibleProvider]:
    providers = getattr(request.app.state, "providers", None)
    if providers is None:
        providers = {
            "google": create_google_provider(),
            "groq": create_groq_provider(),
            "openrouter": create_openrouter_provider(),
            "huggingface": create_huggingface_provider(),
            "local": create_local_provider(),
        }
        request.app.state.providers = providers
    return providers


def get_circuits(request: Request) -> CircuitBreakerRegistry:
    circuits = getattr(request.app.state, "circuits", None)
    if circuits is None:
        settings = get_settings()
        circuits = CircuitBreakerRegistry(
            failure_threshold=settings.CIRCUIT_FAILURE_THRESHOLD,
            recovery_timeout_seconds=settings.CIRCUIT_RECOVERY_SECONDS,
        )
        request.app.state.circuits = circuits
    return circuits


def extract_provider_keys(request: Request) -> Dict[str, str]:
    """Extract optional client-supplied BYOK API keys when ALLOW_CLIENT_PROVIDER_KEYS is enabled."""
    if not get_settings().ALLOW_CLIENT_PROVIDER_KEYS:
        return {}
    keys: Dict[str, str] = {}
    for provider_name, header_name in _BYOK_HEADERS.items():
        val = (request.headers.get(header_name) or "").strip()
        if val and len(val) <= 512 and not any(ord(c) < 32 or ord(c) == 127 for c in val):
            keys[provider_name] = val
    return keys


async def get_optional_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """Return the signed-in User from session cookie/Bearer JWT, or None for Guest mode."""
    if hasattr(request.state, "_qchat_user_loaded"):
        return getattr(request.state, "_qchat_user", None)
    token = extract_session_token(request)
    claims = decode_session_token(token)
    user: Optional[User] = None
    if claims and claims.get("sub"):
        jti = claims.get("jti")
        revoked = False
        if jti:
            cache = await get_cache()
            if await cache.get(f"revoked_jwt:{jti}"):
                revoked = True
        if not revoked:
            candidate = await db.get(User, str(claims["sub"]))
            if candidate is not None and int(claims.get("tv", 0)) == int(getattr(candidate, "token_version", 0) or 0):
                user = candidate
    request.state._qchat_user_loaded = True
    request.state._qchat_user = user
    return user


async def require_authenticated_user(
    user: Optional[User] = Depends(get_optional_current_user),
) -> User:
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in required for account settings or cloud key vault.",
        )
    return user


async def resolve_effective_provider_keys(
    request: Request,
    db: AsyncSession,
    user: Optional[User] = None,
) -> Dict[str, str]:
    """Combine logged-in user's encrypted cloud vault keys with explicit request BYOK header overrides."""
    merged: Dict[str, str] = {}
    if user is not None:
        merged.update(await AuthService.get_decrypted_vault_keys(db, user.id))
    merged.update(extract_provider_keys(request))
    return merged
