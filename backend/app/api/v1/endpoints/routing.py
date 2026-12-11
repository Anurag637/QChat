from typing import Optional

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import (
    get_circuits,
    get_optional_current_user,
    get_providers,
    resolve_effective_provider_keys,
)
from backend.app.core.security import require_api_key
from backend.app.db.models import User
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
    user: Optional[User] = Depends(get_optional_current_user),
) -> RouteAnalyzeResponse:
    """Analyze prompt, apply guardrails & semantic cache, route across 5 providers, and log."""
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    service = RoutingService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=provider_keys,
        user=user,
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
    user: Optional[User] = Depends(get_optional_current_user),
) -> ArenaResponse:
    """Execute 2-4 models concurrently on the same prompt and return ranked comparison metrics."""
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    service = RoutingService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=provider_keys,
        user=user,
    )
    return await service.run_arena(payload)
