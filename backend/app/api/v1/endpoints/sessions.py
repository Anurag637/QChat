from typing import List, Optional

from fastapi import APIRouter, Depends, Request, status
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
from backend.app.schemas.chat import (
    ChatSessionCreateRequest,
    ChatSessionDetail,
    ChatSessionSummary,
    ChatSessionUpdateRequest,
    PublicSharedSessionResponse,
    ShareSessionResponse,
)
from backend.app.services.chat_service import ChatService

router = APIRouter(dependencies=[Depends(enforce_rate_limit)])


async def _chat_service(request: Request, db: AsyncSession, user: Optional[User]) -> ChatService:
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    return ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=provider_keys,
        user=user,
    )


@router.get("", response_model=List[ChatSessionSummary])
async def list_sessions(
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[ChatSessionSummary]:
    return await (await _chat_service(request, db, user)).list_sessions()


@router.post("", response_model=ChatSessionDetail, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: ChatSessionCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ChatSessionDetail:
    return await (await _chat_service(request, db, user)).create_session(payload)


@router.get("/public/{share_token}", response_model=PublicSharedSessionResponse)
async def get_public_shared_session(
    share_token: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PublicSharedSessionResponse:
    """Retrieve a publicly shared read-only conversation by share token."""
    service = ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys={},
        user=None,
    )
    return await service.get_public_session(share_token)


@router.get("/{session_id}", response_model=ChatSessionDetail)
async def get_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ChatSessionDetail:
    return await (await _chat_service(request, db, user)).get_session(session_id)


@router.patch("/{session_id}", response_model=ChatSessionDetail)
async def rename_session(
    session_id: str,
    payload: ChatSessionUpdateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ChatSessionDetail:
    return await (await _chat_service(request, db, user)).rename_session(session_id, payload.title)


@router.post("/{session_id}/share", response_model=ShareSessionResponse)
async def share_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ShareSessionResponse:
    """Create or re-enable a public read-only link for an owned session."""
    return await (await _chat_service(request, db, user)).share_session(session_id)


@router.delete("/{session_id}/share", response_model=ShareSessionResponse)
async def unshare_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> ShareSessionResponse:
    """Revoke public sharing for an owned session."""
    return await (await _chat_service(request, db, user)).unshare_session(session_id)


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    await (await _chat_service(request, db, user)).delete_session(session_id)
