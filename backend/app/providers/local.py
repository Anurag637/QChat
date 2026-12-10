import logging
from typing import List, Optional
from urllib.parse import urlparse

import httpx

from backend.app.core.config import get_settings
from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.openai_compat import OpenAICompatibleProvider

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_loopback_url(raw_url: str) -> str:
    """Validate that a user-provided local runner URL resolves strictly to loopback (SSRF guard)."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in _LOOPBACK_HOSTS:
        raise ValueError("Custom local runner URLs must target localhost or 127.0.0.1.")
    return raw_url.strip().rstrip("/")


class LocalProvider(OpenAICompatibleProvider):
    """Provider targeting locally downloaded LLMs (Ollama, LM Studio, llama.cpp, vLLM)."""

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        openai_local_base_url: Optional[str] = None,
        api_key: str = "local",
        timeout_seconds: float = 60.0,
        client: Optional[httpx.AsyncClient] = None,
    ):
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.openai_local_base_url = openai_local_base_url.rstrip("/") if openai_local_base_url else None
        default_base = self.openai_local_base_url or f"{self.ollama_base_url}/v1"
        super().__init__(
            provider_name="Local",
            base_url=default_base,
            api_key=api_key,
            env_var_name="LOCAL_LLM_BASE_URL",
            timeout_seconds=timeout_seconds,
            mock_when_unconfigured=False,
            client=client,
        )

    @property
    def is_live(self) -> bool:
        return any(m.provider == "local" for m in model_registry.list_models())


def create_local_provider(client: Optional[httpx.AsyncClient] = None) -> LocalProvider:
    settings = get_settings()
    return LocalProvider(
        ollama_base_url=settings.OLLAMA_BASE_URL,
        openai_local_base_url=settings.LOCAL_LLM_BASE_URL,
        api_key=settings.LOCAL_LLM_API_KEY,
        timeout_seconds=max(settings.PROVIDER_TIMEOUT_SECONDS, 60.0),
        client=client,
    )


async def discover_local_models(
    provider: LocalProvider,
    custom_url: Optional[str] = None,
    probe_client: Optional[httpx.AsyncClient] = None,
) -> List[ModelSpec]:
    """
    Probe Ollama (/api/tags) and/or OpenAI-compatible local server (/v1/models),
    registering every downloaded model into ModelRegistry with $0.00 cost.
    """
    discovered: List[ModelSpec] = []
    seen_ids: set[str] = set()
    owns_client = probe_client is None
    client = probe_client or httpx.AsyncClient(timeout=1.5)

    try:
        targets: List[str] = []
        if custom_url:
            targets.append(validate_loopback_url(custom_url))
        else:
            targets.append(provider.ollama_base_url)
            targets.append(provider.openai_local_base_url or "http://localhost:1234/v1")

        for base in targets:
            # 1. Try Ollama native /api/tags
            ollama_root = base[:-3] if base.endswith("/v1") else base
            try:
                res = await client.get(f"{ollama_root}/api/tags")
                if res.status_code == 200:
                    data = res.json()
                    for item in data.get("models") or []:
                        name = (item.get("name") or "").strip()
                        if not name:
                            continue
                        full_id = f"local/{name}"
                        if full_id in seen_ids:
                            continue
                        seen_ids.add(full_id)
                        details = item.get("details") or {}
                        param_size = details.get("parameter_size", "")
                        family = details.get("family", "local")
                        desc = f"Local Ollama model ({family} {param_size}) running on {ollama_root}.".strip()
                        discovered.append(
                            ModelSpec(
                                id=full_id,
                                provider="local",
                                provider_model_id=name,
                                display_name=f"{name} (Local)",
                                tier=_infer_local_tier(name),
                                description=desc,
                                max_tokens=32768,
                                cost_per_1k_tokens=0.0,
                                avg_latency_ms=320.0,
                                supports_code=("coder" in name.lower() or "code" in name.lower() or "qwen" in name.lower()),
                                supports_reasoning=True,
                                is_local_discovered=True,
                                base_url=f"{ollama_root}/v1",
                            )
                        )
                    continue
            except Exception:
                pass

            # 2. Try OpenAI-compatible /v1/models (LM Studio, llama.cpp, vLLM, Jan)
            oai_base = base if base.endswith("/v1") else f"{base}/v1"
            try:
                res = await client.get(f"{oai_base}/models")
                if res.status_code == 200:
                    data = res.json()
                    for item in data.get("data") or []:
                        name = (item.get("id") or "").strip()
                        if not name:
                            continue
                        full_id = f"local/{name}"
                        if full_id in seen_ids:
                            continue
                        seen_ids.add(full_id)
                        discovered.append(
                            ModelSpec(
                                id=full_id,
                                provider="local",
                                provider_model_id=name,
                                display_name=f"{name} (Local)",
                                tier=_infer_local_tier(name),
                                description=f"Local OpenAI-compatible model served at {oai_base}.",
                                max_tokens=32768,
                                cost_per_1k_tokens=0.0,
                                avg_latency_ms=320.0,
                                supports_code=("coder" in name.lower() or "code" in name.lower()),
                                supports_reasoning=True,
                                is_local_discovered=True,
                                base_url=oai_base,
                            )
                        )
            except Exception:
                pass
    finally:
        if owns_client:
            await client.aclose()

    model_registry.replace_local_discovered(discovered)
    return discovered


def _infer_local_tier(name: str) -> str:
    lower = name.lower()
    if any(tag in lower for tag in ("1b", "2b", "3b", "4b", "mini", "tiny", "flash")):
        return "fast"
    if any(tag in lower for tag in ("32b", "70b", "72b", "pro")):
        return "premium"
    return "capable"
