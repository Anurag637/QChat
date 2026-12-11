import json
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
from backend.app.core.budget import enforce_daily_budget
from backend.app.core.config import get_settings
from backend.app.core.guardrails import evaluate_guardrails
from backend.app.core.logging import generate_request_id, request_id_var
from backend.app.core.security import require_api_key
from backend.app.db.models import InferenceLog, User
from backend.app.db.session import get_db
from backend.app.models.registry import model_registry
from backend.app.resilience.circuit_breaker import is_client_auth_error
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.routing.engine import SmartRouter
from backend.app.schemas.chat import ChatAttachment, ChatCompletionRequest, ChatMessagePayload
from backend.app.schemas.openai import (
    OpenAIChatChoice,
    OpenAIChatCompletionRequest,
    OpenAIChatCompletionResponse,
    OpenAIChatMessage,
    OpenAIUsage,
)
from backend.app.services.auth_service import AuthService
from backend.app.services.chat_service import ChatService
from backend.app.services.model_service import CustomModelService
from backend.app.services.provider_catalog import get_cached_live_model_ids

openai_router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible"])


def _extract_openai_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _extract_openai_attachments(content: object) -> list[ChatAttachment]:
    if not isinstance(content, list):
        return []
    out: list[ChatAttachment] = []
    for idx, part in enumerate(content):
        if isinstance(part, dict) and part.get("type") == "image_url":
            url_obj = part.get("image_url")
            url_val = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
            if isinstance(url_val, str) and url_val.startswith("data:image/"):
                out.append(ChatAttachment(name=f"image_{idx + 1}.png", data_url=url_val))
    return out[:5]


@openai_router.get("/models")
async def openai_list_models(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> dict:
    """OpenAI SDK compatible model list endpoint."""
    uid = user.id if user else None
    await CustomModelService.sync_from_db(db, user_id=uid)
    visible = [m for m in model_registry.list_models() if m.is_visible_to(uid)]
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

    if payload.tools:
        uid = user.id if user else None
        await enforce_daily_budget(db, user_id=uid)
        await CustomModelService.sync_from_db(db, user_id=uid)
        router = SmartRouter(registry=model_registry, circuits=circuits)
        guard_mode = get_settings().GUARDRAILS_MODE
        raw_hint = next(
            (_extract_openai_text(m.content) for m in reversed(payload.messages) if m.role == "user"),
            "Function call request",
        )
        guard = evaluate_guardrails((raw_hint or "Function call")[:32000], mode=guard_mode)
        if guard.blocked:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=guard.block_reason)
        prompt_hint = guard.sanitized_text or "Function call"
        allowed_live_ids = get_cached_live_model_ids(providers, provider_keys)

        try:
            plan = router.analyze_prompt(
                prompt=prompt_hint,
                preferred_model=preferred_model,
                max_tokens=payload.max_tokens,
                routing_policy=user.routing_policy if user else "balanced",
                live_providers={k for k, p in providers.items() if p.is_live or bool(provider_keys.get(k))},
                allowed_live_ids=allowed_live_ids,
                user_id=uid,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConnectionAbortedError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        spec = plan.selected_model
        prov = providers.get(spec.provider)
        breaker = circuits.get(spec.id)
        if prov is None:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Provider unavailable.")
        if not breaker.allow_request():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Circuit breaker open for '{spec.id}'.",
            )

        out_messages = [m.model_dump(exclude_none=True) for m in payload.messages]
        for msg_d in out_messages:
            if msg_d.get("role") == "user":
                if isinstance(msg_d.get("content"), str):
                    g_msg = evaluate_guardrails(msg_d["content"], mode=guard_mode)
                    if g_msg.blocked:
                        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=g_msg.block_reason)
                    msg_d["content"] = g_msg.sanitized_text
                elif isinstance(msg_d.get("content"), list):
                    for part in msg_d["content"]:
                        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                            g_msg = evaluate_guardrails(part["text"], mode=guard_mode)
                            if g_msg.blocked:
                                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=g_msg.block_reason)
                            part["text"] = g_msg.sanitized_text
        persona_prefix = AuthService.build_persona_prefix(user)
        if persona_prefix:
            out_messages.insert(0, {"role": "system", "content": persona_prefix})

        t_start = time.perf_counter()
        res = await prov.complete(
            model_id=spec.provider_model_id,
            messages=out_messages,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            api_key_override=provider_keys.get(spec.provider),
            base_url_override=spec.base_url,
            tools=payload.tools,
            tool_choice=payload.tool_choice,
        )
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        req_id = request_id_var.get()
        if not req_id or req_id == "-":
            req_id = generate_request_id()
        if res.status != "success":
            if not is_client_auth_error(res.error):
                breaker.record_failure()
            db.add(
                InferenceLog(
                    request_id=req_id,
                    user_id=uid,
                    prompt=prompt_hint,
                    selected_model=spec.id,
                    strategy_used=f"{plan.strategy_used} [tools]",
                    routing_policy=plan.routing_policy,
                    intent=plan.intent,
                    complexity=plan.complexity,
                    response_text="",
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    tokens_per_second=0.0,
                    cost_estimate=0.0,
                    status="error",
                    error_message=res.error or "Completion failed.",
                    guardrail_flags=",".join(guard.flags),
                )
            )
            await db.commit()
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=res.error or "Completion failed.")
        breaker.record_success()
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
        cost_est = (
            0.0
            if res.is_mock
            else round((total_tokens / 1000.0) * spec.cost_per_1k_tokens, 6)
        )
        db.add(
            InferenceLog(
                request_id=req_id,
                user_id=uid,
                prompt=prompt_hint,
                selected_model=spec.id,
                strategy_used=f"{plan.strategy_used} [tools]",
                routing_policy=plan.routing_policy,
                intent=plan.intent,
                complexity=plan.complexity,
                response_text=res.text or (json.dumps(formatted_calls) if formatted_calls else ""),
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=latency_ms,
                tokens_per_second=round(res.completion_tokens / (latency_ms / 1000.0), 2) if latency_ms > 0 else 0.0,
                cost_estimate=cost_est,
                status="success",
                cache_hit=False,
                cache_type="miss",
                guardrail_flags=",".join(guard.flags),
            )
        )
        await db.commit()
        if payload.stream:
            async def _stream_tool_response():
                created_ts = int(time.time())
                delta: dict = {"role": "assistant"}
                if res.text:
                    delta["content"] = res.text
                if formatted_calls:
                    delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(formatted_calls)]
                yield (
                    f"data: {json.dumps({'id': f'chatcmpl-{req_id}', 'object': 'chat.completion.chunk', 'created': created_ts, 'model': spec.id, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n"
                )
                finish = "tool_calls" if formatted_calls else (res.finish_reason or "stop")
                yield (
                    f"data: {json.dumps({'id': f'chatcmpl-{req_id}', 'object': 'chat.completion.chunk', 'created': created_ts, 'model': spec.id, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]})}\n\n"
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _stream_tool_response(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return OpenAIChatCompletionResponse(
            id=f"chatcmpl-{req_id}",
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

    normalized_messages = []
    for m in payload.messages:
        raw_text = _extract_openai_text(m.content)
        atts = _extract_openai_attachments(m.content)
        if m.role == "tool":
            normalized_messages.append(
                ChatMessagePayload(
                    role="assistant",
                    content=f"[Tool Result ({m.tool_call_id or 'tool'})]: {(raw_text or '[empty]')[:31000]}",
                )
            )
        elif m.role == "assistant" and not raw_text.strip() and m.tool_calls:
            normalized_messages.append(
                ChatMessagePayload(
                    role="assistant",
                    content=f"[Tool Calls]: {json.dumps(m.tool_calls)[:31000]}",
                )
            )
        else:
            text_val = raw_text.strip()[:32000] or "[empty]"
            normalized_messages.append(ChatMessagePayload(role=m.role, content=text_val, attachments=atts))

    internal_req = ChatCompletionRequest(
        messages=normalized_messages,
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
        prepared = await service.prepare_stream(internal_req)
        return StreamingResponse(
            service.stream(internal_req, openai_format=True, prepared=prepared),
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
