from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_circuits, get_optional_current_user
from backend.app.core.security import require_api_key
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.metrics import MetricsResponse
from backend.app.services.monitoring_service import MonitoringService

router = APIRouter()


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> MetricsResponse:
    """Return aggregated request, latency percentiles, cost, circuit, and per-model metrics scoped by user."""
    service = MonitoringService(db=db, circuits=get_circuits(request), user_id=user.id if user else None)
    return await service.get_system_metrics()


@router.get("/export")
async def export_logs(
    request: Request,
    fmt: str = Query(default="json", pattern="^(json|csv)$"),
    limit: int = Query(default=500, ge=1, le=2000),
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> Response:
    """Download recent inference telemetry in CSV or JSON format scoped by user."""
    service = MonitoringService(db=db, circuits=get_circuits(request), user_id=user.id if user else None)
    content = await service.export_logs(fmt=fmt, limit=limit)
    if fmt == "csv":
        return Response(
            content=content,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="qchat-telemetry.csv"'},
        )
    return Response(
        content=content,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="qchat-telemetry.json"'},
    )


@router.post("/circuits/reset", dependencies=[Depends(enforce_rate_limit)])
async def reset_circuits(
    request: Request,
    model_id: Optional[str] = Query(default=None),
    _: str | None = Depends(require_api_key),
) -> dict:
    """Manually reset circuit breakers (all or a specific model)."""
    circuits = get_circuits(request)
    circuits.reset(model_id=model_id)
    return {"status": "reset", "model_id": model_id or "all"}
