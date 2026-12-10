from datetime import datetime, timezone
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.db.models import InferenceLog


async def get_daily_spend(db: AsyncSession) -> float:
    """Return cumulative cost_estimate recorded since 00:00 UTC today."""
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    stmt = select(func.coalesce(func.sum(InferenceLog.cost_estimate), 0.0)).where(
        InferenceLog.timestamp >= today_start
    )
    val = (await db.execute(stmt)).scalar_one_or_none()
    return round(float(val or 0.0), 6)


async def enforce_daily_budget(db: AsyncSession) -> Optional[float]:
    """Raise HTTP 402 if MAX_DAILY_BUDGET_USD is set and today's spend has reached the cap."""
    limit = get_settings().MAX_DAILY_BUDGET_USD
    if limit is None or limit <= 0:
        return None
    spent = await get_daily_spend(db)
    if spent >= limit:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=f"Daily budget limit (${limit:.4f}) exhausted (spent ${spent:.4f}).",
        )
    return spent
