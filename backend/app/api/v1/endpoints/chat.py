from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import extract_provider_keys, get_circuits, get_providers
from backend.app.core.security import require_api_key
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse, ChatFeedbackRequest
from backend.app.services.chat_service import ChatService

router = APIRouter()


@router.post(
    "/completions",
    response_model=ChatCompletionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
):
    """Execute an auto-routed multi-turn chat completion across all 5 providers (JSON or SSE)."""
    service = ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=extract_provider_keys(request),
    )
    if payload.stream:
        return StreamingResponse(
            service.stream(payload),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    return await service.complete(payload)


@router.post("/feedback")
async def submit_chat_feedback(
    payload: ChatFeedbackRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
) -> dict:
    """Attach positive or negative user feedback to an inference request log."""
    service = ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=extract_provider_keys(request),
    )
    return await service.record_feedback(payload.request_id, payload.rating)
