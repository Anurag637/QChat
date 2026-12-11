import json
import secrets
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.budget import enforce_daily_budget
from backend.app.core.config import get_settings
from backend.app.core.guardrails import evaluate_guardrails
from backend.app.core.logging import generate_request_id, request_id_var
from backend.app.db.models import ChatMessage, ChatSession, InferenceLog, User
from backend.app.db.session import get_session_factory
from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.base import ProviderResult
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry, is_client_auth_error
from backend.app.routing.engine import (
    SmartRouter,
    is_provider_wide_error,
    select_execution_candidates,
)
from backend.app.schemas.chat import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessagePayload,
    ChatMessageRecord,
    ChatSessionCreateRequest,
    ChatSessionDetail,
    ChatSessionSummary,
    PublicSharedSessionResponse,
    ShareSessionResponse,
)
from backend.app.services.auth_service import AuthService
from backend.app.services.model_service import CustomModelService
from backend.app.services.monitoring_service import MonitoringService
from backend.app.services.provider_catalog import get_cached_live_model_ids, resolve_live_model_ids


async def rebuild_session_history(
    db: AsyncSession,
    session_id: str,
    prior_messages: List[Dict[str, Any]],
    last_user_content: str,
    now: datetime,
) -> None:
    """Replace session history while preserving existing model/cost/latency metadata on unchanged turns."""
    existing_msgs = (
        await db.execute(
            select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id.asc())
        )
    ).scalars().all()
    meta_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for em in existing_msgs:
        meta_by_key.setdefault((em.role, em.content), []).append(
            {
                "model_used": em.model_used,
                "strategy_used": em.strategy_used,
                "latency_ms": float(em.latency_ms or 0.0),
                "cost_estimate": float(em.cost_estimate or 0.0),
                "prompt_tokens": int(em.prompt_tokens or 0),
                "completion_tokens": int(em.completion_tokens or 0),
            }
        )

    await db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
    non_system = [m for m in prior_messages if m.get("role") != "system"]
    for idx, pm in enumerate(non_system):
        role = str(pm.get("role") or "user")
        is_last_user = idx == len(non_system) - 1 and role == "user"
        content_text = last_user_content if is_last_user else str(pm.get("content", ""))
        saved_meta = {}
        queue = meta_by_key.get((role, content_text))
        if queue:
            saved_meta = queue.pop(0)
        db.add(
            ChatMessage(
                session_id=session_id,
                role=role,
                content=content_text,
                model_used=saved_meta.get("model_used"),
                strategy_used=saved_meta.get("strategy_used"),
                latency_ms=saved_meta.get("latency_ms", 0.0),
                cost_estimate=saved_meta.get("cost_estimate", 0.0),
                prompt_tokens=saved_meta.get("prompt_tokens", 0),
                completion_tokens=saved_meta.get("completion_tokens", 0),
                created_at=now,
            )
        )


class ChatService:
    """Handles persistent multi-turn sessions, guardrails, 5-provider completions, and SSE streaming."""

    def __init__(
        self,
        db: AsyncSession,
        providers: Dict[str, OpenAICompatibleProvider],
        circuits: Optional[CircuitBreakerRegistry] = None,
        provider_keys: Optional[Dict[str, str]] = None,
        user: Optional[User] = None,
    ):
        self.db = db
        self.providers = providers
        self.circuits = circuits or CircuitBreakerRegistry()
        self.provider_keys = provider_keys or {}
        self.user = user
        self.user_id = user.id if user else None
        self.router = SmartRouter(registry=model_registry, circuits=self.circuits)

    def _live_providers(self) -> set[str]:
        return {
            name
            for name, provider in self.providers.items()
            if provider.is_live or bool(self.provider_keys.get(name))
        }

    # ---------------------------------------------------------
    # Session Management
    # ---------------------------------------------------------

    async def _get_owned_session(self, session_id: str) -> ChatSession:
        sess = await self.db.get(ChatSession, session_id)
        if sess is None or sess.user_id != self.user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
        return sess

    async def create_session(self, payload: ChatSessionCreateRequest) -> ChatSessionDetail:
        if payload.preferred_model:
            await CustomModelService.sync_from_db(self.db, user_id=self.user_id)
            spec = model_registry.get(payload.preferred_model)
            if spec is None or (spec.is_custom and spec.owner_user_id not in (None, self.user_id)):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model '{payload.preferred_model}' is not registered.",
                )

        now = datetime.now(timezone.utc)
        session_obj = ChatSession(
            id=uuid.uuid4().hex[:16],
            user_id=self.user_id,
            title=payload.title.strip(),
            system_prompt=payload.system_prompt.strip(),
            preferred_model=payload.preferred_model,
            routing_policy=payload.routing_policy or (self.user.routing_policy if self.user else "balanced"),
            created_at=now,
            updated_at=now,
        )
        self.db.add(session_obj)
        await self.db.commit()
        await self.db.refresh(session_obj)
        return self._to_session_detail(session_obj, [])

    async def list_sessions(self) -> List[ChatSessionSummary]:
        stmt = (
            select(
                ChatSession,
                func.count(ChatMessage.id).label("msg_count"),
            )
            .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
            .where(ChatSession.user_id == self.user_id)
            .group_by(ChatSession.id)
            .order_by(ChatSession.updated_at.desc())
            .limit(50)
        )
        rows = (await self.db.execute(stmt)).all()
        return [
            ChatSessionSummary(
                id=sess.id,
                title=sess.title,
                routing_policy=sess.routing_policy,
                preferred_model=sess.preferred_model,
                message_count=int(msg_count or 0),
                is_public=bool(sess.is_public),
                share_token=sess.share_token,
                updated_at=sess.updated_at.isoformat(),
            )
            for sess, msg_count in rows
        ]

    async def get_session(self, session_id: str) -> ChatSessionDetail:
        sess = await self._get_owned_session(session_id)
        msgs_stmt = select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id.asc())
        msgs = (await self.db.execute(msgs_stmt)).scalars().all()
        return self._to_session_detail(sess, list(msgs))

    async def delete_session(self, session_id: str) -> None:
        sess = await self._get_owned_session(session_id)
        await self.db.delete(sess)
        await self.db.commit()

    async def rename_session(self, session_id: str, title: str) -> ChatSessionDetail:
        sess = await self._get_owned_session(session_id)
        cleaned = title.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Session title cannot be empty.",
            )
        sess.title = cleaned[:200]
        sess.updated_at = datetime.now(timezone.utc)
        await self.db.commit()
        await self.db.refresh(sess)
        msg_res = await self.db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        return self._to_session_detail(sess, list(msg_res.scalars().all()))

    async def share_session(self, session_id: str) -> ShareSessionResponse:
        sess = await self._get_owned_session(session_id)
        if not sess.share_token:
            sess.share_token = secrets.token_urlsafe(16)
        sess.is_public = True
        await self.db.commit()
        await self.db.refresh(sess)
        return ShareSessionResponse(
            session_id=sess.id,
            is_public=True,
            share_token=sess.share_token,
        )

    async def unshare_session(self, session_id: str) -> ShareSessionResponse:
        sess = await self._get_owned_session(session_id)
        sess.is_public = False
        sess.share_token = None
        await self.db.commit()
        return ShareSessionResponse(
            session_id=sess.id,
            is_public=False,
            share_token=None,
        )

    async def get_public_session(self, share_token: str) -> PublicSharedSessionResponse:
        sess = (
            await self.db.execute(
                select(ChatSession).where(
                    ChatSession.share_token == share_token,
                    ChatSession.is_public.is_(True),
                )
            )
        ).scalar_one_or_none()
        if sess is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Shared conversation not found.")
        author_name = "Guest"
        if sess.user_id:
            name_val = (
                await self.db.execute(select(User.name).where(User.id == sess.user_id))
            ).scalar_one_or_none()
            if name_val:
                author_name = name_val
        msgs_stmt = select(ChatMessage).where(ChatMessage.session_id == sess.id).order_by(ChatMessage.id.asc())
        msgs = list((await self.db.execute(msgs_stmt)).scalars().all())
        return PublicSharedSessionResponse(
            title=sess.title,
            author_name=author_name,
            created_at=sess.created_at.isoformat(),
            messages=self._to_message_records(msgs),
        )

    async def record_feedback(self, request_id: str, rating: str) -> Dict[str, str]:
        rows = (
            await self.db.execute(select(InferenceLog).where(InferenceLog.request_id == request_id))
        ).scalars().all()
        owned_rows = [r for r in rows if r.user_id == self.user_id]
        if not owned_rows:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Inference log not found for request_id.")
        for row in owned_rows:
            row.feedback = rating
        await self.db.commit()
        return {"request_id": request_id, "feedback": rating}

    # ---------------------------------------------------------
    # Chat Completions
    # ---------------------------------------------------------

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        plan, msg_dicts, user_prompt_text, guardrail_flags = await self._prepare_execution(request)
        primary = plan.selected_model
        candidates = select_execution_candidates(plan, request.preferred_model, self._live_providers())

        start = time.perf_counter()
        executed = primary
        result: Optional[ProviderResult] = None
        fallback_triggered = False
        fallback_from: Optional[str] = None
        skipped_providers: set[str] = set()

        for idx, candidate in enumerate(candidates):
            if candidate.provider in skipped_providers:
                continue
            provider = self.providers.get(candidate.provider)
            breaker = self.circuits.get(candidate.id)
            if provider is None or not breaker.allow_request():
                continue

            res = await provider.complete(
                model_id=candidate.provider_model_id,
                messages=msg_dicts,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                api_key_override=self.provider_keys.get(candidate.provider),
                base_url_override=candidate.base_url,
            )
            if res.status == "success":
                breaker.record_success()
                executed = candidate
                result = res
                fallback_triggered = idx > 0
                fallback_from = primary.id if fallback_triggered else None
                break
            if not is_client_auth_error(res.error):
                breaker.record_failure()
            if "(404)" in (res.error or ""):
                await resolve_live_model_ids(
                    {candidate.provider: provider},
                    self.provider_keys,
                    force_refresh=True,
                    owner_user_id=self.user_id,
                )
            elif is_provider_wide_error(res.error):
                skipped_providers.add(candidate.provider)
            result = res

        if result is None or result.status != "success":
            err_msg = result.error if result else "No healthy provider available"
            req_id = request_id_var.get()
            if not req_id or req_id == "-":
                req_id = generate_request_id()
            await self._record_error_log(
                db=self.db,
                user_id=self.user_id,
                request_id=req_id,
                prompt=user_prompt_text,
                model=executed,
                plan=plan,
                error_message=err_msg,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                prompt_tokens=result.prompt_tokens if result else plan.estimated_tokens,
                guardrail_flags=guardrail_flags,
                fallback_triggered=fallback_triggered,
                fallback_from=fallback_from,
            )
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=err_msg)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        tps = round(result.completion_tokens / (latency_ms / 1000.0), 2) if latency_ms > 0 and result.completion_tokens else 0.0
        cost = (
            0.0
            if result.is_mock
            else round(((result.prompt_tokens + result.completion_tokens) / 1000.0) * executed.cost_per_1k_tokens, 6)
        )
        req_id = request_id_var.get()
        if not req_id or req_id == "-":
            req_id = generate_request_id()

        strategy_display = plan.strategy_used
        if fallback_triggered and fallback_from:
            strategy_display += f" [FALLBACK from {fallback_from}]"

        await self._persist_turn(
            session_id=request.session_id,
            user_prompt=user_prompt_text,
            assistant_text=result.text,
            request_id=req_id,
            model=executed,
            strategy_used=strategy_display,
            routing_policy=plan.routing_policy,
            intent=plan.intent,
            complexity=plan.complexity,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            cost_estimate=cost,
            guardrail_flags=guardrail_flags,
            fallback_triggered=fallback_triggered,
            fallback_from=fallback_from,
            replace_history=request.replace_history,
            prior_messages=msg_dicts,
        )

        return ChatCompletionResponse(
            request_id=req_id,
            session_id=request.session_id,
            selected_model=executed.id,
            provider=executed.provider,
            strategy_used=strategy_display,
            intent=plan.intent,
            complexity=plan.complexity,
            message=ChatMessagePayload(role="assistant", content=result.text),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=latency_ms,
            estimated_cost=cost,
            fallback_triggered=fallback_triggered,
            fallback_from=fallback_from,
            is_mock=result.is_mock,
        )

    async def prepare_stream(self, request: ChatCompletionRequest):
        """Validate guardrails, budget, and routing plan before starting an SSE response."""
        return await self._prepare_execution(request)

    async def stream(
        self,
        request: ChatCompletionRequest,
        openai_format: bool = False,
        prepared: Optional[Tuple[Any, List[Dict[str, Any]], str, List[str]]] = None,
    ) -> AsyncIterator[str]:
        plan, msg_dicts, user_prompt_text, guardrail_flags = (
            prepared if prepared is not None else await self._prepare_execution(request)
        )
        primary = plan.selected_model
        candidates = select_execution_candidates(plan, request.preferred_model, self._live_providers())

        req_id = request_id_var.get()
        if not req_id or req_id == "-":
            req_id = generate_request_id()

        start = time.perf_counter()
        chunks: List[str] = []
        prompt_tokens = plan.estimated_tokens
        completion_tokens = 0
        is_mock = False
        error_msg: Optional[str] = None
        completed_success = False
        executed = primary
        fallback_triggered = False
        fallback_from: Optional[str] = None
        meta_sent = False
        created_ts = int(time.time())
        skipped_providers: set[str] = set()

        def _build_meta_sse(model_spec: ModelSpec, strat: str) -> str:
            return self._sse(
                "meta",
                {
                    "request_id": req_id,
                    "selected_model": model_spec.id,
                    "provider": model_spec.provider,
                    "strategy_used": strat,
                    "intent": plan.intent,
                    "complexity": plan.complexity,
                    "guardrail_flags": guardrail_flags,
                    "fallback_triggered": fallback_triggered,
                    "fallback_from": fallback_from,
                },
            )

        for idx, candidate in enumerate(candidates):
            if candidate.provider in skipped_providers:
                continue
            provider = self.providers.get(candidate.provider)
            breaker = self.circuits.get(candidate.id)
            if provider is None or not breaker.allow_request():
                continue

            error_msg = None
            candidate_had_error = False
            async for chunk in provider.stream_complete(
                model_id=candidate.provider_model_id,
                messages=msg_dicts,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                api_key_override=self.provider_keys.get(candidate.provider),
                base_url_override=candidate.base_url,
            ):
                if chunk.error:
                    error_msg = chunk.error
                    candidate_had_error = True
                    if not is_client_auth_error(chunk.error):
                        breaker.record_failure()
                    if "(404)" in chunk.error:
                        await resolve_live_model_ids(
                            {candidate.provider: provider},
                            self.provider_keys,
                            force_refresh=True,
                            owner_user_id=self.user_id,
                        )
                    elif is_provider_wide_error(chunk.error):
                        skipped_providers.add(candidate.provider)
                    if chunks:
                        # Bytes were already streamed to the client on this candidate; abort cleanly.
                        if openai_format:
                            yield f"data: {json.dumps({'error': {'message': error_msg}})}\n\n"
                        else:
                            yield self._sse("error", {"error": error_msg})
                    break
                if chunk.delta:
                    if not meta_sent:
                        executed = candidate
                        fallback_triggered = idx > 0
                        fallback_from = primary.id if fallback_triggered else None
                        strat = plan.strategy_used + (
                            f" [FALLBACK from {fallback_from}]" if fallback_triggered and fallback_from else ""
                        )
                        if not openai_format:
                            yield _build_meta_sse(executed, strat)
                        meta_sent = True
                    chunks.append(chunk.delta)
                    if openai_format:
                        oai_chunk = {
                            "id": f"chatcmpl-{req_id}",
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": candidate.id,
                            "choices": [{"index": 0, "delta": {"content": chunk.delta}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(oai_chunk)}\n\n"
                    else:
                        yield self._sse("delta", {"content": chunk.delta})
                if chunk.done:
                    is_mock = chunk.is_mock
                    prompt_tokens = chunk.prompt_tokens or prompt_tokens
                    completion_tokens = chunk.completion_tokens or max(1, sum(len(c) for c in chunks) // 4)

            if not candidate_had_error:
                executed = candidate
                fallback_triggered = idx > 0
                fallback_from = primary.id if fallback_triggered else None
                breaker.record_success()
                completed_success = True
                break
            if chunks:
                break

        if error_msg or not completed_success:
            final_err = error_msg or "No healthy provider available."
            factory = get_session_factory()
            async with factory() as err_db:
                await self._record_error_log(
                    db=err_db,
                    user_id=self.user_id,
                    request_id=req_id,
                    prompt=user_prompt_text,
                    model=executed,
                    plan=plan,
                    error_message=final_err,
                    latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                    prompt_tokens=prompt_tokens,
                    guardrail_flags=guardrail_flags,
                    fallback_triggered=fallback_triggered,
                    fallback_from=fallback_from,
                )
            if not chunks:
                if not openai_format and not meta_sent:
                    yield _build_meta_sse(executed, plan.strategy_used)
                if openai_format:
                    yield f"data: {json.dumps({'error': {'message': final_err}})}\n\n"
                else:
                    yield self._sse("error", {"error": final_err})
            return

        strategy_display = plan.strategy_used
        if fallback_triggered and fallback_from:
            strategy_display += f" [FALLBACK from {fallback_from}]"

        if not meta_sent and not openai_format:
            yield _build_meta_sse(executed, strategy_display)

        full_text = "".join(chunks)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        tps = round(completion_tokens / (latency_ms / 1000.0), 2) if latency_ms > 0 and completion_tokens else 0.0
        cost = (
            0.0
            if is_mock
            else round(((prompt_tokens + completion_tokens) / 1000.0) * executed.cost_per_1k_tokens, 6)
        )

        factory = get_session_factory()
        async with factory() as stream_db:
            helper = ChatService(
                db=stream_db,
                providers=self.providers,
                circuits=self.circuits,
                provider_keys=self.provider_keys,
                user=self.user,
            )
            await helper._persist_turn(
                session_id=request.session_id,
                user_prompt=user_prompt_text,
                assistant_text=full_text,
                request_id=req_id,
                model=executed,
                strategy_used=strategy_display,
                routing_policy=plan.routing_policy,
                intent=plan.intent,
                complexity=plan.complexity,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                tokens_per_second=tps,
                cost_estimate=cost,
                guardrail_flags=guardrail_flags,
                fallback_triggered=fallback_triggered,
                fallback_from=fallback_from,
                replace_history=request.replace_history,
                prior_messages=msg_dicts,
            )

        if openai_format:
            final_chunk = {
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": executed.id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"
        else:
            yield self._sse(
                "done",
                {
                    "request_id": req_id,
                    "session_id": request.session_id,
                    "selected_model": executed.id,
                    "latency_ms": latency_ms,
                    "tokens_per_second": tps,
                    "estimated_cost": cost,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "is_mock": is_mock,
                    "fallback_triggered": fallback_triggered,
                    "fallback_from": fallback_from,
                },
            )

    async def _prepare_execution(self, request: ChatCompletionRequest):
        last_user = next((m.content.strip() for m in reversed(request.messages) if m.role == "user"), "")
        if not last_user:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="At least one non-empty user message is required.",
            )

        await enforce_daily_budget(self.db, user_id=self.user_id)
        await CustomModelService.sync_from_db(self.db, user_id=self.user_id)
        telemetry_hints = await MonitoringService.get_telemetry_hints(self.db, user_id=self.user_id)
        allowed_live_ids = get_cached_live_model_ids(self.providers, self.provider_keys)

        guard_mode = get_settings().GUARDRAILS_MODE
        all_flags: List[str] = []
        sanitized_messages: List[Dict[str, Any]] = []
        sanitized_last_user = last_user
        last_att_names: List[str] = []

        for msg in request.messages:
            sanitized_atts: List[Dict[str, str]] = []
            if msg.role == "user":
                outcome = evaluate_guardrails(msg.content, mode=guard_mode)
                if outcome.blocked:
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=outcome.block_reason)
                for flag in outcome.flags:
                    if flag not in all_flags:
                        all_flags.append(flag)
                for att in msg.attachments:
                    att_dict: Dict[str, str] = {"name": att.name, "mime_type": att.mime_type}
                    if att.text_content is not None:
                        att_outcome = evaluate_guardrails(att.text_content, mode=guard_mode)
                        if att_outcome.blocked:
                            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=att_outcome.block_reason)
                        for flag in att_outcome.flags:
                            if flag not in all_flags:
                                all_flags.append(flag)
                        att_dict["text_content"] = att_outcome.sanitized_text
                    if att.data_url is not None:
                        att_dict["data_url"] = att.data_url
                    sanitized_atts.append(att_dict)
                msg_entry: Dict[str, Any] = {"role": msg.role, "content": outcome.sanitized_text}
                if sanitized_atts:
                    msg_entry["attachments"] = sanitized_atts
                    last_att_names = [a["name"] for a in sanitized_atts]
                else:
                    last_att_names = []
                sanitized_messages.append(msg_entry)
                sanitized_last_user = outcome.sanitized_text.strip()
            else:
                sanitized_messages.append({"role": msg.role, "content": msg.content})

        persisted_user_prompt = sanitized_last_user
        if last_att_names:
            persisted_user_prompt = f"{sanitized_last_user}\n\n[Attachments: {', '.join(last_att_names)}]"

        session_obj: Optional[ChatSession] = None
        if request.session_id:
            session_obj = await self.db.get(ChatSession, request.session_id)
            if session_obj is not None and session_obj.user_id != self.user_id:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found.")
            if session_obj is None:
                # Serverless instances (e.g. Vercel /tmp SQLite) do not share container-local DB state;
                # restore the session record on demand instead of failing with 404.
                now = datetime.now(timezone.utc)
                system_msg = next((m["content"] for m in sanitized_messages if m["role"] == "system"), "")
                session_obj = ChatSession(
                    id=request.session_id,
                    user_id=self.user_id,
                    title=sanitized_last_user[:60] + ("..." if len(sanitized_last_user) > 60 else ""),
                    system_prompt=system_msg,
                    preferred_model=request.preferred_model,
                    routing_policy=request.routing_policy or (self.user.routing_policy if self.user else "balanced"),
                    created_at=now,
                    updated_at=now,
                )
                self.db.add(session_obj)
                await self.db.commit()
                await self.db.refresh(session_obj)

        has_images = any(
            bool(att.get("data_url"))
            for m in sanitized_messages
            for att in m.get("attachments", [])
        )
        effective_preferred = (
            request.preferred_model
            or (session_obj.preferred_model if session_obj else None)
            or (self.user.preferred_model if self.user else None)
        )
        effective_policy = (
            request.routing_policy
            or (session_obj.routing_policy if session_obj else None)
            or (self.user.routing_policy if self.user else "balanced")
        )
        try:
            plan = self.router.analyze_prompt(
                prompt=sanitized_last_user,
                preferred_model=effective_preferred,
                max_tokens=request.max_tokens,
                routing_policy=effective_policy,
                live_providers=self._live_providers(),
                telemetry_hints=telemetry_hints,
                require_vision=has_images,
                allowed_live_ids=allowed_live_ids,
                user_id=self.user_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConnectionAbortedError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        persona_prefix = AuthService.build_persona_prefix(self.user)
        existing_sys_idx = next((i for i, m in enumerate(sanitized_messages) if m["role"] == "system"), None)
        if existing_sys_idx is not None:
            if persona_prefix:
                existing_content = str(sanitized_messages[existing_sys_idx].get("content", "")).strip()
                sanitized_messages[existing_sys_idx]["content"] = (
                    f"{persona_prefix}\n\n{existing_content}" if existing_content else persona_prefix
                )
        else:
            system_parts: List[str] = []
            if persona_prefix:
                system_parts.append(persona_prefix)
            if session_obj and session_obj.system_prompt:
                system_parts.append(session_obj.system_prompt)
            if system_parts:
                sanitized_messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

        return plan, sanitized_messages, persisted_user_prompt, all_flags

    async def _persist_turn(
        self,
        session_id: Optional[str],
        user_prompt: str,
        assistant_text: str,
        request_id: str,
        model: ModelSpec,
        strategy_used: str,
        routing_policy: str,
        intent: str,
        complexity: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        tokens_per_second: float,
        cost_estimate: float,
        guardrail_flags: List[str],
        fallback_triggered: bool,
        fallback_from: Optional[str],
        replace_history: bool = False,
        prior_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if session_id:
            sess = await self.db.get(ChatSession, session_id)
            if sess is not None:
                now = datetime.now(timezone.utc)
                if sess.title == "New Chat":
                    sess.title = user_prompt[:60] + ("..." if len(user_prompt) > 60 else "")
                sess.updated_at = now
                if replace_history and prior_messages is not None:
                    await rebuild_session_history(
                        db=self.db,
                        session_id=session_id,
                        prior_messages=prior_messages,
                        last_user_content=user_prompt,
                        now=now,
                    )
                else:
                    self.db.add(ChatMessage(session_id=session_id, role="user", content=user_prompt, created_at=now))
                self.db.add(
                    ChatMessage(
                        session_id=session_id,
                        role="assistant",
                        content=assistant_text,
                        model_used=model.id,
                        strategy_used=strategy_used,
                        latency_ms=latency_ms,
                        cost_estimate=cost_estimate,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        created_at=now,
                    )
                )

        self.db.add(
            InferenceLog(
                request_id=request_id,
                user_id=self.user_id,
                prompt=user_prompt,
                selected_model=model.id,
                strategy_used=strategy_used,
                routing_policy=routing_policy,
                intent=intent,
                complexity=complexity,
                response_text=assistant_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                tokens_per_second=tokens_per_second,
                cost_estimate=cost_estimate,
                status="success",
                cache_hit=False,
                cache_type="miss",
                guardrail_flags=",".join(guardrail_flags),
                fallback_triggered=fallback_triggered,
                fallback_from=fallback_from,
            )
        )
        await self.db.commit()

    @staticmethod
    async def _record_error_log(
        db: AsyncSession,
        user_id: Optional[str],
        request_id: str,
        prompt: str,
        model: ModelSpec,
        plan: Any,
        error_message: str,
        latency_ms: float,
        prompt_tokens: int,
        guardrail_flags: List[str],
        fallback_triggered: bool,
        fallback_from: Optional[str],
    ) -> None:
        db.add(
            InferenceLog(
                request_id=request_id,
                user_id=user_id,
                prompt=prompt,
                selected_model=model.id,
                strategy_used=plan.strategy_used,
                routing_policy=plan.routing_policy,
                intent=plan.intent,
                complexity=plan.complexity,
                response_text="",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency_ms,
                tokens_per_second=0.0,
                cost_estimate=0.0,
                status="error",
                error_message=error_message,
                cache_hit=False,
                cache_type="miss",
                guardrail_flags=",".join(guardrail_flags),
                fallback_triggered=fallback_triggered,
                fallback_from=fallback_from,
            )
        )
        await db.commit()

    @staticmethod
    def _sse(event_name: str, payload: dict) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"

    @staticmethod
    def _to_message_records(msgs: List[ChatMessage]) -> List[ChatMessageRecord]:
        return [
            ChatMessageRecord(
                id=m.id,
                role=m.role,
                content=m.content,
                model_used=m.model_used,
                strategy_used=m.strategy_used,
                latency_ms=round(float(m.latency_ms or 0.0), 2),
                cost_estimate=round(float(m.cost_estimate or 0.0), 6),
                prompt_tokens=int(m.prompt_tokens or 0),
                completion_tokens=int(m.completion_tokens or 0),
                created_at=m.created_at.isoformat(),
            )
            for m in msgs
        ]

    @classmethod
    def _to_session_detail(cls, sess: ChatSession, msgs: List[ChatMessage]) -> ChatSessionDetail:
        return ChatSessionDetail(
            id=sess.id,
            title=sess.title,
            system_prompt=sess.system_prompt,
            routing_policy=sess.routing_policy,
            preferred_model=sess.preferred_model,
            is_public=bool(sess.is_public),
            share_token=sess.share_token,
            messages=cls._to_message_records(msgs),
            created_at=sess.created_at.isoformat(),
            updated_at=sess.updated_at.isoformat(),
        )
