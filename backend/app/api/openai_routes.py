import time
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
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
from backend.app.models.registry import model_registry
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.chat import ChatCompletionRequest, ChatMessagePayload
from backend.app.schemas.openai import (
    OpenAIChatChoice,
    OpenAIChatCompletionRequest,
    OpenAIChatCompletionResponse,
    OpenAIChatMessage,
    OpenAIUsage,
)
from backend.app.services.chat_service import ChatService
from backend.app.services.model_service import CustomModelService

openai_router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible"])


@openai_router.get("/models")
async def openai_list_models(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> dict:
    """OpenAI SDK compatible model list endpoint."""
    uid = user.id if user else None
    await CustomModelService.sync_from_db(db, user_id=uid)
    visible = [
        m
        for m in model_registry.list_models()
        if not (m.is_custom and m.owner_user_id is not None and m.owner_user_id != uid)
    ]
    return {
        "object": "list",
        "data": [
            {
                "id": m.id,
                "object": "model",
                "created": 1735689600,
                "owned_by": m.provider,
            }
            for m in visible
        ],
    }


@openai_router.post(
    "/chat/completions",
    dependencies=[Depends(enforce_rate_limit)],
)
async def openai_chat_completions(
    payload: OpenAIChatCompletionRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
):
    """Drop-in OpenAI SDK compatible `/v1/chat/completions` supporting `model="auto"` smart routing."""
    preferred_model = None if payload.model in ("", "auto", "qchat-auto") else payload.model
    internal_req = ChatCompletionRequest(
        messages=[ChatMessagePayload(role=m.role, content=m.content) for m in payload.messages],
        preferred_model=preferred_model,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        stream=payload.stream,
    )
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    service = ChatService(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=provider_keys,
        user=user,
    )

    if payload.stream:
        return StreamingResponse(
            service.stream(internal_req, openai_format=True),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    res = await service.complete(internal_req)
    total_tokens = res.prompt_tokens + res.completion_tokens
    return OpenAIChatCompletionResponse(
        id=f"chatcmpl-{res.request_id}",
        created=int(time.time()),
        model=res.selected_model,
        choices=[
            OpenAIChatChoice(
                index=0,
                message=OpenAIChatMessage(role="assistant", content=res.message.content),
            )
        ],
        usage=OpenAIUsage(
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            total_tokens=total_tokens,
        ),
        qchat_routing={
            "strategy": res.strategy_used,
            "intent": res.intent,
            "complexity": res.complexity,
            "provider": res.provider,
        },
    )
