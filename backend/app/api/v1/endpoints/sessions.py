from typing import List

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import extract_provider_keys, get_circuits, get_providers
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.schemas.chat import (
    ChatSessionCreateRequest,
    ChatSessionDetail,
    ChatSessionSummary,
    ChatSessionUpdateRequest,
)
from backend.app.services.chat_service import ChatService

router = APIRouter()


def _chat_service(request: Request, db: AsyncSession) -> ChatService:
    return ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=extract_provider_keys(request),
    )


@router.get("", response_model=List[ChatSessionSummary])
async def list_sessions(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> List[ChatSessionSummary]:
    return await _chat_service(request, db).list_sessions()


@router.post("", response_model=ChatSessionDetail, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: ChatSessionCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> ChatSessionDetail:
    return await _chat_service(request, db).create_session(payload)


@router.get("/{session_id}", response_model=ChatSessionDetail)
async def get_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> ChatSessionDetail:
    return await _chat_service(request, db).get_session(session_id)


@router.patch("/{session_id}", response_model=ChatSessionDetail)
async def rename_session(
    session_id: str,
    payload: ChatSessionUpdateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> ChatSessionDetail:
    return await _chat_service(request, db).rename_session(session_id, payload.title)


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> None:
    await _chat_service(request, db).delete_session(session_id)
