from typing import List, Optional

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_optional_current_user
from backend.app.core.security import require_api_key
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.template import PromptTemplateCreateRequest, PromptTemplateResponse
from backend.app.services.template_service import TemplateService

router = APIRouter(dependencies=[Depends(enforce_rate_limit)])


@router.get("", response_model=List[PromptTemplateResponse])
async def list_templates(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[PromptTemplateResponse]:
    return await TemplateService(db, user_id=user.id if user else None).list_templates()


@router.post("", response_model=PromptTemplateResponse, status_code=status.HTTP_201_CREATED)
async def create_template(
    payload: PromptTemplateCreateRequest,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> PromptTemplateResponse:
    return await TemplateService(db, user_id=user.id if user else None).create_template(payload)


@router.delete("/{template_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_template(
    template_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    await TemplateService(db, user_id=user.id if user else None).delete_template(template_id)
