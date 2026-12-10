from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import extract_provider_keys, get_circuits, get_providers
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.routing import (
    ArenaRequest,
    ArenaResponse,
    RouteAnalyzeRequest,
    RouteAnalyzeResponse,
)
from backend.app.services.routing_service import RoutingService

router = APIRouter()


@router.post(
    "/analyze",
    response_model=RouteAnalyzeResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def analyze_prompt(
    payload: RouteAnalyzeRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> RouteAnalyzeResponse:
    """Analyze prompt, apply guardrails & semantic cache, route across 5 providers, and log."""
    service = RoutingService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=extract_provider_keys(request),
    )
    return await service.analyze_prompt(payload)


@router.post(
    "/arena",
    response_model=ArenaResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def run_arena(
    payload: ArenaRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> ArenaResponse:
    """Execute 2-4 models concurrently on the same prompt and return ranked comparison metrics."""
    service = RoutingService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=extract_provider_keys(request),
    )
    return await service.run_arena(payload)
