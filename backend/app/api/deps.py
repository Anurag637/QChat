from typing import Dict

from fastapi import Request

from backend.app.core.config import get_settings
from backend.app.providers.google import create_google_provider
from backend.app.providers.groq import create_groq_provider
from backend.app.providers.huggingface import create_huggingface_provider
from backend.app.providers.local import create_local_provider
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.providers.openrouter import create_openrouter_provider
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry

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
        if val:
            keys[provider_name] = val
    return keys
