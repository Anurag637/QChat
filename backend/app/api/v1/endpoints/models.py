import os
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    get_circuits,
    get_optional_current_user,
    get_providers,
    resolve_effective_provider_keys,
)
from backend.app.core.config import get_settings
from backend.app.core.security import require_api_key
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.local import LocalProvider, discover_local_models
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.model import (
    CustomModelCreateRequest,
    LocalDiscoverRequest,
    LocalDiscoverResponse,
    ModelInfo,
    ProviderStatusItem,
    ProviderSyncItem,
    ProviderSyncResponse,
    ProviderTestRequest,
    ProviderTestResponse,
)
from backend.app.services.model_service import CustomModelService
from backend.app.services.provider_catalog import sync_all_live_providers

router = APIRouter()


def _spec_to_info(m: ModelSpec, request: Request) -> ModelInfo:
    circuits = get_circuits(request)
    return ModelInfo(
        id=m.id,
        provider=m.provider,
        provider_model_id=m.provider_model_id,
        display_name=m.display_name,
        status=m.status,
        tier=m.tier,
        description=m.description,
        max_tokens=m.max_tokens,
        cost_per_1k_tokens=m.cost_per_1k_tokens,
        avg_latency_ms=m.avg_latency_ms,
        supports_code=m.supports_code,
        supports_reasoning=m.supports_reasoning,
        supports_vision=m.supports_vision,
        circuit_state=circuits.get(m.id).snapshot().state,
        is_custom=m.is_custom,
        is_local_discovered=m.is_local_discovered,
    )


def _visible_models_for_user(user_id: Optional[str]) -> List[ModelSpec]:
    return [
        m
        for m in model_registry.list_models()
        if not (m.is_custom and m.owner_user_id is not None and m.owner_user_id != user_id)
    ]


@router.get("", response_model=List[ModelInfo])
async def list_models(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[ModelInfo]:
    """List all built-in, user-owned custom, and discovered local models."""
    uid = user.id if user else None
    await CustomModelService.sync_from_db(db, user_id=uid)
    return [_spec_to_info(m, request) for m in _visible_models_for_user(uid)]


@router.get("/providers", response_model=List[ProviderStatusItem])
async def list_providers_status(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[ProviderStatusItem]:
    """Report configuration and active status for all 5 providers."""
    uid = user.id if user else None
    await CustomModelService.sync_from_db(db, user_id=uid)
    settings = get_settings()
    providers = get_providers(request)
    byok = await resolve_effective_provider_keys(request, db, user)
    models = _visible_models_for_user(uid)

    hints = {
        "google": "https://generativelanguage.googleapis.com/v1beta/openai",
        "groq": "https://api.groq.com/openai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "huggingface": "https://router.huggingface.co/v1",
        "local": settings.LOCAL_LLM_BASE_URL or settings.OLLAMA_BASE_URL,
    }
    items: List[ProviderStatusItem] = []
    for name in ("google", "groq", "openrouter", "huggingface", "local"):
        provider_obj = providers.get(name)
        server_ok = bool(provider_obj and provider_obj.is_live)
        active = server_ok or bool(byok.get(name))
        count = sum(1 for m in models if m.provider == name)
        items.append(
            ProviderStatusItem(
                provider=name,
                configured_on_server=server_ok,
                active=active,
                model_count=count,
                endpoint_hint=hints[name],
            )
        )
    return items


@router.post("/local/discover", response_model=LocalDiscoverResponse, dependencies=[Depends(enforce_rate_limit)])
async def discover_local(
    payload: LocalDiscoverRequest,
    request: Request,
    _: str | None = Depends(require_api_key),
) -> LocalDiscoverResponse:
    """Probe local Ollama / LM Studio / llama.cpp endpoints and register downloaded models."""
    if os.environ.get("VERCEL"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Local runner discovery is disabled in cloud serverless deployments.",
        )
    providers = get_providers(request)
    local_provider = providers.get("local")
    if not isinstance(local_provider, LocalProvider):
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Local provider unavailable.")

    try:
        specs = await discover_local_models(local_provider, custom_url=payload.local_base_url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return LocalDiscoverResponse(
        discovered_count=len(specs),
        models=[_spec_to_info(m, request) for m in specs],
    )


@router.post(
    "/custom",
    response_model=ModelInfo,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_custom_model(
    payload: CustomModelCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ModelInfo:
    """Register a custom model for Google, Groq, OpenRouter, Hugging Face, or Local."""
    spec = await CustomModelService(db, user_id=user.id if user else None).register_custom_model(payload)
    return _spec_to_info(spec, request)


@router.delete(
    "/custom/{model_id:path}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(enforce_rate_limit)],
)
async def delete_custom_model(
    model_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    """Delete a user-registered custom model."""
    await CustomModelService(db, user_id=user.id if user else None).delete_custom_model(model_id)


@router.post(
    "/providers/test",
    response_model=ProviderTestResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def test_provider_credentials(
    payload: ProviderTestRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ProviderTestResponse:
    """Verify server, vault, or BYOK credentials for a cloud provider against its official endpoint."""
    providers = get_providers(request)
    provider = providers.get(payload.provider)
    if provider is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found.")
    byok = await resolve_effective_provider_keys(request, db, user)
    ok, msg = await provider.check_credentials(api_key_override=byok.get(payload.provider))
    return ProviderTestResponse(provider=payload.provider, ok=ok, message=msg)


@router.post(
    "/providers/sync",
    response_model=ProviderSyncResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def sync_providers_catalog(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ProviderSyncResponse:
    """Verify all active cloud API keys in parallel and sync accessible live model catalogs."""
    uid = user.id if user else None
    await CustomModelService.sync_from_db(db, user_id=uid)
    byok = await resolve_effective_provider_keys(request, db, user)
    data = await sync_all_live_providers(get_providers(request), byok)
    return ProviderSyncResponse(
        synced_providers=data["synced_providers"],
        total_models=data["total_models"],
        results=[ProviderSyncItem(**item) for item in data["results"]],
    )
