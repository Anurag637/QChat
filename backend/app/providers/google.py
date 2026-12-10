from typing import Optional

import httpx

from backend.app.core.config import get_settings
from backend.app.providers.openai_compat import OpenAICompatibleProvider


def create_google_provider(client: Optional[httpx.AsyncClient] = None) -> OpenAICompatibleProvider:
    """Create Google Gemini provider using Google AI Studio's official OpenAI-compatible API."""
    settings = get_settings()
    return OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=settings.resolved_google_api_key,
        env_var_name="GOOGLE_API_KEY",
        timeout_seconds=settings.PROVIDER_TIMEOUT_SECONDS,
        client=client,
    )
