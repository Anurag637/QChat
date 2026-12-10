from typing import List

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.template import PromptTemplateCreateRequest, PromptTemplateResponse
from backend.app.services.template_service import TemplateService

router = APIRouter()


@router.get("", response_model=List[PromptTemplateResponse])
async def list_templates(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> List[PromptTemplateResponse]:
    return await TemplateService(db).list_templates()


@router.post("", response_model=PromptTemplateResponse, status_code=status.HTTP_201_CREATED)
async def create_template(
    payload: PromptTemplateCreateRequest,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> PromptTemplateResponse:
    return await TemplateService(db).create_template(payload)


@router.delete("/{template_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_template(
    template_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> None:
    await TemplateService(db).delete_template(template_id)
