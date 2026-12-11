import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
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
from backend.app.routing.engine import SmartRouter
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
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    providers = get_providers(request)
    circuits = get_circuits(request)

    if payload.tools and not payload.stream:
        uid = user.id if user else None
        await CustomModelService.sync_from_db(db, user_id=uid)
        router = SmartRouter(registry=model_registry, circuits=circuits)
        prompt_hint = next(
            (m.content or "" for m in reversed(payload.messages) if m.role == "user"),
            "Function call request",
        )
        plan = router.analyze_prompt(
            prompt=prompt_hint or "Function call",
            preferred_model=preferred_model,
            max_tokens=payload.max_tokens,
            live_providers={k for k, p in providers.items() if p.is_live or bool(provider_keys.get(k))},
            user_id=uid,
        )
        spec = plan.selected_model
        prov = providers.get(spec.provider)
        if prov is None:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Provider unavailable.")
        res = await prov.complete(
            model_id=spec.provider_model_id,
            messages=[m.model_dump(exclude_none=True) for m in payload.messages],
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            api_key_override=provider_keys.get(spec.provider),
            base_url_override=spec.base_url,
            tools=payload.tools,
            tool_choice=payload.tool_choice,
        )
        if res.status != "success":
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=res.error or "Completion failed.")
        formatted_calls = (
            [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                for tc in res.tool_calls
            ]
            if res.tool_calls
            else None
        )
        total_tokens = res.prompt_tokens + res.completion_tokens
        return OpenAIChatCompletionResponse(
            id=f"chatcmpl-{int(time.time())}",
            created=int(time.time()),
            model=spec.id,
            choices=[
                OpenAIChatChoice(
                    index=0,
                    message=OpenAIChatMessage(
                        role="assistant",
                        content=res.text or None,
                        tool_calls=formatted_calls,
                    ),
                    finish_reason="tool_calls" if formatted_calls else (res.finish_reason or "stop"),
                )
            ],
            usage=OpenAIUsage(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                total_tokens=total_tokens,
            ),
            qchat_routing={"strategy": plan.strategy_used, "intent": plan.intent, "provider": spec.provider},
        )

    internal_req = ChatCompletionRequest(
        messages=[ChatMessagePayload(role=m.role, content=m.content or "") for m in payload.messages],
        preferred_model=preferred_model,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        stream=payload.stream,
    )
    service = ChatService(
        db=db,
        providers=providers,
        circuits=circuits,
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
