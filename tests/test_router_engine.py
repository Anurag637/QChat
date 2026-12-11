import pytest

from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry
from backend.app.routing.engine import SmartRouter


def test_fast_qa_routes_to_fast_tier():
    router = SmartRouter()
    plan = router.analyze_prompt("What is 2 + 2?")
    assert plan.intent == "fast_qa"
    assert plan.complexity == "low"
    assert plan.selected_model.id == "groq/openai/gpt-oss-20b"
    assert len(plan.alternative_candidates) == 3
    assert plan.selected_model.id not in plan.alternative_candidates


def test_code_prompt_routes_to_code_capable_model():
    router = SmartRouter()
    plan = router.analyze_prompt("Write a Python function to parse nested JSON safely.")
    assert plan.intent == "code"
    assert plan.complexity == "medium"
    assert plan.selected_model.supports_code is True


def test_high_complexity_reasoning_prompt():
    router = SmartRouter()
    long_prompt = (
        "Analyze and compare microservices vs modular monolith architecture trade-offs "
        "for a multi-region system handling high write throughput. " * 12
    )
    plan = router.analyze_prompt(long_prompt)
    assert plan.intent == "reasoning"
    assert plan.complexity == "high"
    assert plan.selected_model.tier in {"capable", "premium"}


def test_preferred_model_override_and_open_circuit_guard():
    circuits = CircuitBreakerRegistry(failure_threshold=1)
    router = SmartRouter(circuits=circuits)

    plan = router.analyze_prompt(
        "Hello world",
        preferred_model="mistralai/Mistral-Large-4-1T-A52B",
    )
    assert plan.selected_model.id == "mistralai/Mistral-Large-4-1T-A52B"
    assert plan.strategy_used.startswith("manual_override")

    circuits.get("mistralai/Mistral-Large-4-1T-A52B").record_failure()
    with pytest.raises(ConnectionAbortedError):
        router.analyze_prompt(
            "Hello world",
            preferred_model="mistralai/Mistral-Large-4-1T-A52B",
        )


def test_unknown_preferred_model_raises():
    router = SmartRouter()
    with pytest.raises(KeyError):
        router.analyze_prompt("Hello", preferred_model="nonexistent/model")


def test_live_provider_preference():
    router = SmartRouter()
    plan = router.analyze_prompt(
        "Write a SQL query to aggregate daily active users",
        live_providers={"huggingface"},
    )
    assert plan.selected_model.provider == "huggingface"


def test_routing_policies_and_circuit_skip():
    circuits = CircuitBreakerRegistry(failure_threshold=1)
    router = SmartRouter(circuits=circuits)

    cost_plan = router.analyze_prompt(
        "Analyze system design",
        routing_policy="cost_saver",
        max_cost_usd=0.0001,
    )
    assert cost_plan.routing_policy == "cost_saver"
    assert cost_plan.selected_model.cost_per_1k_tokens <= 0.00011

    quality_plan = router.analyze_prompt(
        "Analyze and compare distributed consensus algorithms in detail",
        routing_policy="quality_max",
    )
    first_choice = quality_plan.selected_model.id

    # Trip circuit breaker on first choice and verify auto-route skips it
    circuits.get(first_choice).record_failure()
    rerouted = router.analyze_prompt(
        "Analyze and compare distributed consensus algorithms in detail",
        routing_policy="quality_max",
    )
    assert rerouted.selected_model.id != first_choice


def test_telemetry_hints_adjust_routing_scores():
    router = SmartRouter()
    baseline = router.analyze_prompt("What is the capital of France?", routing_policy="balanced")
    winner_id = baseline.selected_model.id
    runner_up = next(c for c in baseline.candidate_scores if c.model_id != winner_id)

    hints = {
        winner_id: {"avg_latency_ms": 2200.0, "feedback_bonus": -0.08},
        runner_up.model_id: {"avg_latency_ms": 80.0, "feedback_bonus": 0.08},
    }
    informed = router.analyze_prompt(
        "What is the capital of France?",
        routing_policy="balanced",
        telemetry_hints=hints,
    )
    scores_by_id = {c.model_id: c.total_score for c in informed.candidate_scores}
    base_by_id = {c.model_id: c.total_score for c in baseline.candidate_scores}
    assert scores_by_id[runner_up.model_id] > base_by_id[runner_up.model_id]
    assert scores_by_id[winner_id] < base_by_id[winner_id]


def test_vision_and_allowed_live_ids_routing():
    router = SmartRouter()
    vision_plan = router.analyze_prompt(
        "Analyze this screenshot",
        live_providers={"groq", "google"},
        require_vision=True,
    )
    assert vision_plan.selected_model.supports_vision is True

    scoped_plan = router.analyze_prompt(
        "What is 2 + 2?",
        live_providers={"groq"},
        allowed_live_ids={"groq": {"groq/openai/gpt-oss-120b"}},
    )
    assert scoped_plan.selected_model.id == "groq/openai/gpt-oss-120b"
