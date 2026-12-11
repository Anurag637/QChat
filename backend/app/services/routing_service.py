import asyncio
import hashlib
import json
import logging
import time
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.cache.semantic import SemanticPromptCache
from backend.app.cache.store import get_cache
from backend.app.core.budget import enforce_daily_budget
from backend.app.core.config import get_settings
from backend.app.core.guardrails import evaluate_guardrails
from backend.app.core.logging import generate_request_id, request_id_var
from backend.app.db.models import InferenceLog, User
from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.base import ProviderResult
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry, is_client_auth_error
from backend.app.routing.engine import (
    SmartRouter,
    is_provider_wide_error,
    select_execution_candidates,
)
from backend.app.schemas.routing import (
    ArenaModelResult,
    ArenaRequest,
    ArenaResponse,
    CandidateScoreSchema,
    RouteAnalyzeRequest,
    RouteAnalyzeResponse,
    ShadowComparisonSchema,
)
from backend.app.services.auth_service import AuthService
from backend.app.services.model_service import CustomModelService
from backend.app.services.monitoring_service import MonitoringService
from backend.app.services.provider_catalog import get_cached_live_model_ids

logger = logging.getLogger(__name__)


class RoutingService:
    """Coordinates guardrails, budget checks, 5-provider routing, semantic cache, fallback, shadow runs, and arena."""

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

    async def analyze_prompt(self, request: RouteAnalyzeRequest) -> RouteAnalyzeResponse:
        cleaned_prompt = request.prompt.strip()
        if not cleaned_prompt:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Prompt must not be empty or whitespace.",
            )

        settings = get_settings()
        guard = evaluate_guardrails(cleaned_prompt, mode=request.guardrails_mode or settings.GUARDRAILS_MODE)
        if guard.blocked:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=guard.block_reason)
        effective_prompt = guard.sanitized_text

        await enforce_daily_budget(self.db, user_id=self.user_id)
        await CustomModelService.sync_from_db(self.db, user_id=self.user_id)
        telemetry_hints = await MonitoringService.get_telemetry_hints(self.db, user_id=self.user_id)
        allowed_live_ids = get_cached_live_model_ids(self.providers, self.provider_keys)
        persona_prefix = AuthService.build_persona_prefix(self.user)
        model_prompt = f"{persona_prefix}\n\n{effective_prompt}" if persona_prefix else effective_prompt
        key_fp = (
            hashlib.sha256(
                "|".join(f"{k}:{v}" for k, v in sorted(self.provider_keys.items())).encode("utf-8")
            ).hexdigest()[:12]
            if self.provider_keys
            else "default"
        )
        user_scope = (
            f"{self.user_id}:{hashlib.sha256(persona_prefix.encode('utf-8')).hexdigest()[:12]}:{key_fp}"
            if self.user_id
            else f"guest:{key_fp}"
        )

        live_providers = self._live_providers()
        try:
            plan = self.router.analyze_prompt(
                prompt=effective_prompt,
                preferred_model=request.preferred_model or (self.user.preferred_model if self.user else None),
                max_tokens=request.max_tokens,
                routing_policy=request.routing_policy or (self.user.routing_policy if self.user else "balanced"),
                max_cost_usd=request.max_cost_usd,
                live_providers=live_providers,
                telemetry_hints=telemetry_hints,
                allowed_live_ids=allowed_live_ids,
                user_id=self.user_id,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConnectionAbortedError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        primary_model = plan.selected_model
        store = await get_cache()
        sem_cache = SemanticPromptCache(
            store=store,
            ttl_seconds=settings.CACHE_TTL_SECONDS,
            threshold=settings.SEMANTIC_CACHE_THRESHOLD,
        )
        exact_key, bucket_key = self._build_cache_keys(
            model_id=primary_model.id,
            prompt=effective_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            user_scope=user_scope,
        )

        start = time.perf_counter()
        cache_hit = False
        cache_type = "miss"
        cache_similarity = 0.0
        is_mock = False
        status_flag = "success"
        error_msg: Optional[str] = None
        prompt_tokens = plan.estimated_tokens
        completion_tokens = 0
        response_text = ""
        executed_model = primary_model
        fallback_triggered = False
        fallback_from: Optional[str] = None

        if not request.shadow_mode:
            hit = await sem_cache.lookup(
                exact_key=exact_key,
                bucket_key=bucket_key,
                prompt=effective_prompt,
                semantic_enabled=bool(settings.SEMANTIC_CACHE_ENABLED and request.semantic_cache),
            )
            if hit is not None:
                cached_data, cache_type, cache_similarity = hit
                response_text = cached_data["text"]
                prompt_tokens = int(cached_data.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(cached_data.get("completion_tokens", 0))
                cache_hit = True

        shadow_task = None
        shadow_spec: Optional[ModelSpec] = None
        if request.shadow_mode:
            shadow_spec = self._resolve_shadow_model(
                primary=primary_model,
                ranked=plan.ranked_candidates,
                requested_shadow=request.shadow_model,
            )

        if not cache_hit:
            candidates_to_try = select_execution_candidates(plan, request.preferred_model, live_providers)

            async def _execute_primary_with_fallback() -> Tuple[ModelSpec, ProviderResult, bool, Optional[str]]:
                last_error_result: Optional[ProviderResult] = None
                last_model = primary_model
                skipped_providers: set[str] = set()
                for idx, candidate in enumerate(candidates_to_try):
                    if candidate.provider in skipped_providers:
                        continue
                    last_model = candidate
                    result = await self._invoke_model(
                        model=candidate,
                        prompt=model_prompt,
                        max_tokens=request.max_tokens,
                        temperature=request.temperature,
                    )
                    if result.status == "success":
                        did_fallback = idx > 0
                        origin = primary_model.id if did_fallback else None
                        return candidate, result, did_fallback, origin
                    if is_provider_wide_error(result.error):
                        skipped_providers.add(candidate.provider)
                    last_error_result = result
                return (
                    last_model,
                    last_error_result or ProviderResult(status="error", text="", error="All candidates failed"),
                    len(candidates_to_try) > 1,
                    primary_model.id if len(candidates_to_try) > 1 else None,
                )

            if shadow_spec is not None:
                shadow_task = asyncio.create_task(
                    self._run_shadow(
                        model=shadow_spec,
                        prompt=model_prompt,
                        max_tokens=request.max_tokens,
                        temperature=request.temperature,
                    )
                )

            executed_model, result, fallback_triggered, fallback_from = await _execute_primary_with_fallback()
            is_mock = result.is_mock
            prompt_tokens = result.prompt_tokens or prompt_tokens
            completion_tokens = result.completion_tokens

            if result.status == "success":
                response_text = result.text
                if not result.is_mock and not fallback_triggered:
                    await sem_cache.save(
                        exact_key=exact_key,
                        bucket_key=bucket_key,
                        prompt=effective_prompt,
                        payload={
                            "text": response_text,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                        },
                        semantic_enabled=bool(settings.SEMANTIC_CACHE_ENABLED and request.semantic_cache),
                    )
            else:
                status_flag = "error"
                error_msg = result.error or "Provider execution failed"
                response_text = f"Inference error: {error_msg}"

        shadow_result: Optional[ShadowComparisonSchema] = None
        if shadow_task is not None:
            shadow_result = await shadow_task

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        tps = self._calc_tps(completion_tokens, latency_ms, cache_hit)
        if cache_hit or status_flag != "success" or is_mock:
            cost_estimate = 0.0
        else:
            cost_estimate = round(((prompt_tokens + completion_tokens) / 1000.0) * executed_model.cost_per_1k_tokens, 6)

        req_id = request_id_var.get()
        if not req_id or req_id == "-":
            req_id = generate_request_id()

        strategy_display = plan.strategy_used
        if cache_hit:
            strategy_display += f" [{cache_type.upper()} CACHE HIT]"
        if fallback_triggered and fallback_from:
            strategy_display += f" [FALLBACK from {fallback_from}]"

        log_entry = InferenceLog(
            request_id=req_id,
            user_id=self.user_id,
            prompt=effective_prompt,
            selected_model=executed_model.id,
            strategy_used=strategy_display,
            routing_policy=plan.routing_policy,
            intent=plan.intent,
            complexity=plan.complexity,
            response_text=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            cost_estimate=cost_estimate,
            status=status_flag,
            error_message=error_msg,
            cache_hit=cache_hit,
            cache_type=cache_type,
            guardrail_flags=",".join(guard.flags),
            fallback_triggered=fallback_triggered,
            fallback_from=fallback_from,
            shadow_model=shadow_result.model_id if shadow_result else None,
            shadow_latency_ms=shadow_result.latency_ms if shadow_result else None,
            shadow_cost=shadow_result.estimated_cost if shadow_result else None,
        )
        self.db.add(log_entry)
        await self.db.commit()

        return RouteAnalyzeResponse(
            request_id=req_id,
            selected_model=executed_model.id,
            provider=executed_model.provider,
            routing_policy=plan.routing_policy,
            alternative_candidates=plan.alternative_candidates,
            candidate_scores=[
                CandidateScoreSchema(
                    model_id=c.model_id,
                    provider=c.provider,
                    tier=c.tier,
                    total_score=c.total_score,
                    capability_score=c.capability_score,
                    speed_score=c.speed_score,
                    cost_score=c.cost_score,
                    circuit_state=self.circuits.get(c.model_id).snapshot().state,
                    selected=(c.model_id == executed_model.id),
                )
                for c in plan.candidate_scores
            ],
            strategy_used=strategy_display,
            intent=plan.intent,
            complexity=plan.complexity,
            estimated_cost=cost_estimate,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_hit=cache_hit,
            cache_type=cache_type,
            cache_similarity=cache_similarity,
            guardrail_flags=guard.flags,
            redacted_count=guard.redacted_count,
            fallback_triggered=fallback_triggered,
            fallback_from=fallback_from,
            is_mock=is_mock,
            status=status_flag,
            response_text=response_text,
            shadow_comparison=shadow_result,
        )

    async def run_arena(self, request: ArenaRequest) -> ArenaResponse:
        """Benchmark up to 4 models concurrently on the same sanitized prompt."""
        cleaned = request.prompt.strip()
        if not cleaned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Prompt must not be empty or whitespace.",
            )

        settings = get_settings()
        guard = evaluate_guardrails(cleaned, mode=request.guardrails_mode or settings.GUARDRAILS_MODE)
        if guard.blocked:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=guard.block_reason)
        effective_prompt = guard.sanitized_text

        await enforce_daily_budget(self.db, user_id=self.user_id)
        await CustomModelService.sync_from_db(self.db, user_id=self.user_id)
        telemetry_hints = await MonitoringService.get_telemetry_hints(self.db, user_id=self.user_id)
        allowed_live_ids = get_cached_live_model_ids(self.providers, self.provider_keys)
        persona_prefix = AuthService.build_persona_prefix(self.user)
        model_prompt = f"{persona_prefix}\n\n{effective_prompt}" if persona_prefix else effective_prompt

        specs: List[ModelSpec] = []
        if request.models:
            for mid in request.models:
                spec = model_registry.get(mid)
                if spec is None or not spec.is_visible_to(self.user_id):
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{mid}' not found.")
                if spec not in specs:
                    specs.append(spec)
        else:
            plan = self.router.analyze_prompt(
                prompt=effective_prompt,
                max_tokens=request.max_tokens,
                live_providers=self._live_providers(),
                telemetry_hints=telemetry_hints,
                allowed_live_ids=allowed_live_ids,
                user_id=self.user_id,
            )
            specs = plan.ranked_candidates[:3]

        async def _bench_one(spec: ModelSpec) -> ArenaModelResult:
            start = time.perf_counter()
            res = await self._invoke_model(
                model=spec,
                prompt=model_prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            tps = self._calc_tps(res.completion_tokens, latency_ms, False)
            cost = (
                0.0
                if (res.status != "success" or res.is_mock)
                else round(((res.prompt_tokens + res.completion_tokens) / 1000.0) * spec.cost_per_1k_tokens, 6)
            )
            return ArenaModelResult(
                model_id=spec.id,
                provider=spec.provider,
                tier=spec.tier,
                latency_ms=latency_ms,
                tokens_per_second=tps,
                estimated_cost=cost,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                is_mock=res.is_mock,
                status=res.status,
                response_text=res.text if res.status == "success" else f"Error: {res.error}",
            )

        results = list(await asyncio.gather(*[_bench_one(s) for s in specs]))
        successful = [r for r in results if r.status == "success"]
        fastest = min(successful, key=lambda r: r.latency_ms).model_id if successful else None
        cheapest = min(successful, key=lambda r: r.estimated_cost).model_id if successful else None

        req_id = request_id_var.get()
        if not req_id or req_id == "-":
            req_id = generate_request_id()

        for r in results:
            self.db.add(
                InferenceLog(
                    request_id=req_id,
                    user_id=self.user_id,
                    prompt=effective_prompt,
                    selected_model=r.model_id,
                    strategy_used="arena_benchmark",
                    routing_policy="arena",
                    intent="benchmark",
                    complexity="medium",
                    response_text=r.response_text,
                    prompt_tokens=r.prompt_tokens,
                    completion_tokens=r.completion_tokens,
                    latency_ms=r.latency_ms,
                    tokens_per_second=r.tokens_per_second,
                    cost_estimate=r.estimated_cost,
                    status=r.status,
                    cache_hit=False,
                    cache_type="miss",
                    guardrail_flags=",".join(guard.flags),
                )
            )
        await self.db.commit()

        return ArenaResponse(
            request_id=req_id,
            fastest_model=fastest,
            cheapest_model=cheapest,
            guardrail_flags=guard.flags,
            redacted_count=guard.redacted_count,
            results=results,
        )

    async def _invoke_model(
        self,
        model: ModelSpec,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> ProviderResult:
        provider = self.providers.get(model.provider)
        if provider is None:
            return ProviderResult(status="error", text="", error=f"Provider '{model.provider}' unavailable")

        breaker = self.circuits.get(model.id)
        if not breaker.allow_request():
            return ProviderResult(status="error", text="", error=f"Circuit breaker open for '{model.id}'")

        result = await provider.complete(
            model_id=model.provider_model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key_override=self.provider_keys.get(model.provider),
            base_url_override=model.base_url,
        )
        if result.status == "success":
            breaker.record_success()
        elif not is_client_auth_error(result.error):
            breaker.record_failure()
        return result

    def _resolve_shadow_model(
        self,
        primary: ModelSpec,
        ranked: List[ModelSpec],
        requested_shadow: Optional[str],
    ) -> Optional[ModelSpec]:
        if requested_shadow:
            spec = model_registry.get(requested_shadow)
            if spec is None or not spec.is_visible_to(self.user_id):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Shadow model '{requested_shadow}' is not registered.",
                )
            return spec if spec.id != primary.id else None
        for candidate in ranked:
            if candidate.id != primary.id:
                return candidate
        return None

    async def _run_shadow(
        self,
        model: ModelSpec,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> ShadowComparisonSchema:
        start = time.perf_counter()
        result = await self._invoke_model(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        tps = self._calc_tps(result.completion_tokens, latency_ms, False)
        if result.status == "success" and not result.is_mock:
            cost = round(((result.prompt_tokens + result.completion_tokens) / 1000.0) * model.cost_per_1k_tokens, 6)
        else:
            cost = 0.0
        return ShadowComparisonSchema(
            model_id=model.id,
            provider=model.provider,
            latency_ms=latency_ms,
            tokens_per_second=tps,
            estimated_cost=cost,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            is_mock=result.is_mock,
            status=result.status,
            response_text=result.text if result.status == "success" else f"Shadow error: {result.error}",
        )

    @staticmethod
    def _calc_tps(completion_tokens: int, latency_ms: float, cache_hit: bool) -> float:
        if cache_hit or latency_ms <= 0 or completion_tokens <= 0:
            return 0.0
        return round(completion_tokens / (latency_ms / 1000.0), 2)

    @staticmethod
    def _build_cache_keys(
        model_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        user_scope: str = "guest",
    ) -> Tuple[str, str]:
        exact_raw = json.dumps(
            {
                "scope": user_scope,
                "model": model_id,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": round(temperature, 3),
            },
            sort_keys=True,
        )
        exact_digest = hashlib.sha256(exact_raw.encode("utf-8")).hexdigest()
        bucket_raw = f"{user_scope}:{model_id}:{max_tokens}:{round(temperature, 3)}"
        bucket_digest = hashlib.sha256(bucket_raw.encode("utf-8")).hexdigest()[:24]
        return f"prompt_cache:{exact_digest}", f"semantic_bucket:{bucket_digest}"
