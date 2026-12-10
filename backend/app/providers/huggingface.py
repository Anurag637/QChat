from typing import Optional

import httpx

from backend.app.core.config import get_settings
from backend.app.providers.openai_compat import OpenAICompatibleProvider


def create_huggingface_provider(client: Optional[httpx.AsyncClient] = None) -> OpenAICompatibleProvider:
    settings = get_settings()
    return OpenAICompatibleProvider(
        provider_name="HuggingFace",
        base_url="https://router.huggingface.co/v1",
        api_key=settings.HUGGINGFACE_API_KEY,
        env_var_name="HUGGINGFACE_API_KEY",
        timeout_seconds=settings.PROVIDER_TIMEOUT_SECONDS,
        client=client,
    )
