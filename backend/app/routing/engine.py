import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from backend.app.models.registry import ModelRegistry, ModelSpec, model_registry
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry, CircuitState


class RoutingPolicy(str, Enum):
    BALANCED = "balanced"
    COST_SAVER = "cost_saver"
    SPEED_FIRST = "speed_first"
    QUALITY_MAX = "quality_max"
    LOCAL_FIRST = "local_first"


_POLICY_WEIGHTS: Dict[RoutingPolicy, Tuple[float, float, float]] = {
    RoutingPolicy.BALANCED: (0.45, 0.30, 0.25),
    RoutingPolicy.COST_SAVER: (0.25, 0.20, 0.55),
    RoutingPolicy.SPEED_FIRST: (0.25, 0.55, 0.20),
    RoutingPolicy.QUALITY_MAX: (0.65, 0.20, 0.15),
    RoutingPolicy.LOCAL_FIRST: (0.35, 0.25, 0.40),
}


@dataclass(frozen=True)
class CandidateScore:
    model_id: str
    provider: str
    tier: str
    total_score: float
    capability_score: float
    speed_score: float
    cost_score: float
    circuit_state: str
    selected: bool


@dataclass(frozen=True)
class RoutingPlan:
    """Result produced by SmartRouter including full candidate ranking."""

    selected_model: ModelSpec
    ranked_candidates: List[ModelSpec]
    alternative_candidates: List[str]
    candidate_scores: List[CandidateScore]
    strategy_used: str
    routing_policy: str
    intent: str
    complexity: str
    estimated_tokens: int


class SmartRouter:
    """
    Policy-driven, circuit-aware multi-factor router over ModelRegistry.
    Supports Google, Groq, OpenRouter, Hugging Face, and Local downloaded models.
    """

    _CODE_RE = re.compile(
        r"(```|\b(code|python|javascript|typescript|sql|function|class|def|import|debug|refactor|api|regex|dockerfile)\b)",
        re.IGNORECASE,
    )
    _REASONING_RE = re.compile(
        r"\b(analyze|compare|architecture|trade-?off|explain|prove|why|design|evaluate|strategy|algorithm)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        registry: ModelRegistry = model_registry,
        circuits: Optional[CircuitBreakerRegistry] = None,
    ):
        self._registry = registry
        self._circuits = circuits

    def analyze_prompt(
        self,
        prompt: str,
        preferred_model: Optional[str] = None,
        max_tokens: int = 1024,
        routing_policy: str = "balanced",
        max_cost_usd: Optional[float] = None,
        live_providers: Optional[Set[str]] = None,
        telemetry_hints: Optional[Dict[str, Dict[str, float]]] = None,
        require_vision: bool = False,
        allowed_live_ids: Optional[Dict[str, Set[str]]] = None,
        user_id: Optional[str] = None,
    ) -> RoutingPlan:
        """Analyze prompt characteristics and pick an ordered execution plan."""
        intent = self._classify_intent(prompt)
        estimated_tokens = max(1, len(prompt) // 4)
        complexity = self._classify_complexity(prompt, estimated_tokens, intent)
        policy = self._parse_policy(routing_policy)

        raw_models = self._registry.list_models()
        all_models = [
            m
            for m in raw_models
            if not (m.is_custom and m.owner_user_id is not None and m.owner_user_id != user_id)
        ]
        if not all_models:
            raise RuntimeError("ModelRegistry is empty.")

        live_set = live_providers or set()
        hints = telemetry_hints or {}

        if preferred_model:
            override = self._registry.get(preferred_model)
            if override is None or (
                override.is_custom and override.owner_user_id is not None and override.owner_user_id != user_id
            ):
                raise KeyError(f"Model '{preferred_model}' is not registered.")
            if self._is_circuit_open(override.id):
                raise ConnectionAbortedError(f"Circuit breaker is open for '{override.id}'.")

            others = self._score_and_sort(
                [m for m in all_models if m.id != override.id and not self._is_circuit_open(m.id)],
                intent=intent,
                complexity=complexity,
                policy=policy,
                live_providers=live_set,
                telemetry_hints=hints,
                require_vision=require_vision,
            )
            override_breakdown = self._score_breakdown(
                override,
                intent=intent,
                complexity=complexity,
                policy=policy,
                live_providers=live_set,
                telemetry_hints=hints,
                require_vision=require_vision,
                selected=True,
            )
            candidate_scores = [override_breakdown] + [
                self._score_breakdown(
                    m,
                    intent=intent,
                    complexity=complexity,
                    policy=policy,
                    live_providers=live_set,
                    telemetry_hints=hints,
                    require_vision=require_vision,
                    selected=False,
                )
                for m, _ in others
            ]
            return RoutingPlan(
                selected_model=override,
                ranked_candidates=[override] + [m for m, _ in others],
                alternative_candidates=[m.id for m, _ in others[:3]],
                candidate_scores=candidate_scores,
                strategy_used=f"manual_override (policy={policy.value}, intent={intent})",
                routing_policy=policy.value,
                intent=intent,
                complexity=complexity,
                estimated_tokens=estimated_tokens,
            )

        healthy = [m for m in all_models if not self._is_circuit_open(m.id)]
        if not healthy:
            healthy = list(all_models)

        eligible = [m for m in healthy if m.max_tokens >= max_tokens] or healthy

        if allowed_live_ids:
            accessible = [
                m
                for m in eligible
                if m.provider not in allowed_live_ids or m.id in allowed_live_ids[m.provider]
            ]
            if accessible:
                eligible = accessible

        budget_note = ""
        if max_cost_usd is not None and max_cost_usd > 0:
            projected_tokens = estimated_tokens + max_tokens
            within_budget = [
                m for m in eligible if ((projected_tokens / 1000.0) * m.cost_per_1k_tokens) <= max_cost_usd
            ]
            if within_budget:
                eligible = within_budget
                budget_note = f", budget<=${max_cost_usd:.4f}"
            else:
                eligible = sorted(eligible, key=lambda m: m.cost_per_1k_tokens)[:2]
                budget_note = ", budget_clamped"

        scored = self._score_and_sort(
            eligible,
            intent=intent,
            complexity=complexity,
            policy=policy,
            live_providers=live_set,
            telemetry_hints=hints,
            require_vision=require_vision,
        )
        selected = scored[0][0]
        ranked_models = [m for m, _ in scored]
        alternatives = [m.id for m in ranked_models[1:4]]

        candidate_scores = [
            self._score_breakdown(
                m,
                intent=intent,
                complexity=complexity,
                policy=policy,
                live_providers=live_set,
                telemetry_hints=hints,
                require_vision=require_vision,
                selected=(m.id == selected.id),
            )
            for m in ranked_models
        ]

        return RoutingPlan(
            selected_model=selected,
            ranked_candidates=ranked_models,
            alternative_candidates=alternatives,
            candidate_scores=candidate_scores,
            strategy_used=f"smart_router (policy={policy.value}, intent={intent}, complexity={complexity}{budget_note})",
            routing_policy=policy.value,
            intent=intent,
            complexity=complexity,
            estimated_tokens=estimated_tokens,
        )

    def _is_circuit_open(self, model_id: str) -> bool:
        if self._circuits is None:
            return False
        return not self._circuits.get(model_id).allow_request()

    def _circuit_state(self, model_id: str) -> str:
        if self._circuits is None:
            return CircuitState.CLOSED.value
        return self._circuits.get(model_id).snapshot().state

    @staticmethod
    def _parse_policy(raw: str) -> RoutingPolicy:
        try:
            return RoutingPolicy(raw.lower())
        except ValueError:
            return RoutingPolicy.BALANCED

    def _classify_intent(self, prompt: str) -> str:
        if self._CODE_RE.search(prompt):
            return "code"
        if self._REASONING_RE.search(prompt):
            return "reasoning"
        if len(prompt.strip()) <= 140:
            return "fast_qa"
        return "general"

    def _classify_complexity(self, prompt: str, estimated_tokens: int, intent: str) -> str:
        if estimated_tokens >= 250 or (self._CODE_RE.search(prompt) and self._REASONING_RE.search(prompt)):
            return "high"
        if estimated_tokens >= 60 or intent in {"code", "reasoning"}:
            return "medium"
        return "low"

    def _score_and_sort(
        self,
        models: List[ModelSpec],
        intent: str,
        complexity: str,
        policy: RoutingPolicy,
        live_providers: Set[str],
        telemetry_hints: Optional[Dict[str, Dict[str, float]]] = None,
        require_vision: bool = False,
    ) -> List[Tuple[ModelSpec, float]]:
        hints = telemetry_hints or {}
        scored = [
            (
                m,
                self._score_components(
                    m,
                    intent=intent,
                    complexity=complexity,
                    policy=policy,
                    live_providers=live_providers,
                    telemetry_hint=hints.get(m.id),
                    require_vision=require_vision,
                )[0],
            )
            for m in models
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def _score_breakdown(
        self,
        model: ModelSpec,
        intent: str,
        complexity: str,
        policy: RoutingPolicy,
        live_providers: Set[str],
        selected: bool,
        telemetry_hints: Optional[Dict[str, Dict[str, float]]] = None,
        require_vision: bool = False,
    ) -> CandidateScore:
        hints = telemetry_hints or {}
        total, cap, spd, cst = self._score_components(
            model,
            intent=intent,
            complexity=complexity,
            policy=policy,
            live_providers=live_providers,
            telemetry_hint=hints.get(model.id),
            require_vision=require_vision,
        )
        return CandidateScore(
            model_id=model.id,
            provider=model.provider,
            tier=model.tier,
            total_score=total,
            capability_score=cap,
            speed_score=spd,
            cost_score=cst,
            circuit_state=self._circuit_state(model.id),
            selected=selected,
        )

    @staticmethod
    def _score_components(
        model: ModelSpec,
        intent: str,
        complexity: str,
        policy: RoutingPolicy,
        live_providers: Set[str],
        telemetry_hint: Optional[Dict[str, float]] = None,
        require_vision: bool = False,
    ) -> Tuple[float, float, float, float]:
        cap = 0.20
        if intent == "code":
            cap += 0.45 if model.supports_code else 0.0
            if "coder" in model.id.lower() or "qwen" in model.id.lower():
                cap += 0.10
        elif intent == "reasoning":
            cap += 0.45 if model.supports_reasoning else 0.0
        elif intent == "fast_qa":
            cap += 0.40 if model.tier == "fast" else 0.15
        else:
            cap += 0.30 if model.tier in {"fast", "standard", "capable"} else 0.20

        if complexity == "high":
            cap += {"premium": 0.25, "capable": 0.18, "standard": 0.08, "fast": 0.0}.get(model.tier, 0.0)
        elif complexity == "medium":
            cap += {"capable": 0.20, "standard": 0.18, "premium": 0.14, "fast": 0.08}.get(model.tier, 0.0)
        else:
            cap += {"fast": 0.25, "standard": 0.15, "capable": 0.08, "premium": 0.02}.get(model.tier, 0.0)
        cap = min(1.0, round(cap, 4))

        effective_latency = model.avg_latency_ms
        feedback_bonus = 0.0
        if telemetry_hint:
            emp_latency = telemetry_hint.get("avg_latency_ms")
            if emp_latency and emp_latency > 0:
                effective_latency = (0.5 * model.avg_latency_ms) + (0.5 * emp_latency)
            feedback_bonus = max(-0.08, min(0.08, float(telemetry_hint.get("feedback_bonus") or 0.0)))

        speed = round(1.0 / (1.0 + effective_latency / 400.0), 4)
        cost = round(1.0 / (1.0 + model.cost_per_1k_tokens * 1500.0), 4)

        w_cap, w_spd, w_cst = _POLICY_WEIGHTS[policy]
        total = (cap * w_cap) + (speed * w_spd) + (cost * w_cst) + feedback_bonus

        if policy == RoutingPolicy.LOCAL_FIRST and model.provider == "local":
            total += 0.50

        if live_providers and model.provider in live_providers:
            total += 0.60

        if require_vision:
            total += 0.40 if model.supports_vision else -0.40

        return round(total, 4), cap, speed, cost


def select_execution_candidates(
    plan: RoutingPlan,
    preferred_model: Optional[str],
    live_providers: Optional[Set[str]] = None,
    limit: int = 8,
) -> List[ModelSpec]:
    """Build ordered failover candidates, staying on live providers when configured."""
    if preferred_model:
        return [plan.selected_model]
    ranked = plan.ranked_candidates
    live_set = live_providers or set()
    if live_set:
        live_only = [m for m in ranked if m.provider in live_set]
        if live_only:
            ranked = live_only
    return ranked[:limit]


def is_provider_wide_error(error_msg: Optional[str]) -> bool:
    """Return True when an upstream error applies to the whole provider rather than one model ID."""
    if not error_msg:
        return False
    lowered = error_msg.lower()
    return (
        "(401)" in lowered
        or "(403)" in lowered
        or "(502)" in lowered
        or "(503)" in lowered
        or "connection error" in lowered
    )
