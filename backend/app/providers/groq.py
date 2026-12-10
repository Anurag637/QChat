from typing import Optional

import httpx

from backend.app.core.config import get_settings
from backend.app.providers.openai_compat import OpenAICompatibleProvider


def create_groq_provider(client: Optional[httpx.AsyncClient] = None) -> OpenAICompatibleProvider:
    settings = get_settings()
    return OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.GROQ_API_KEY,
        env_var_name="GROQ_API_KEY",
        timeout_seconds=settings.PROVIDER_TIMEOUT_SECONDS,
        client=client,
    )
