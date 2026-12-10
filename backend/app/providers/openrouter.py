from typing import Optional

import httpx

from backend.app.core.config import get_settings
from backend.app.providers.openai_compat import OpenAICompatibleProvider


def create_openrouter_provider(client: Optional[httpx.AsyncClient] = None) -> OpenAICompatibleProvider:
    """Create OpenRouter multi-model API provider."""
    settings = get_settings()
    return OpenAICompatibleProvider(
        provider_name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.OPENROUTER_API_KEY,
        env_var_name="OPENROUTER_API_KEY",
        timeout_seconds=settings.PROVIDER_TIMEOUT_SECONDS,
        extra_headers={
            "HTTP-Referer": "https://qchat.local",
            "X-Title": "QChat LLM Gateway",
        },
        client=client,
    )
