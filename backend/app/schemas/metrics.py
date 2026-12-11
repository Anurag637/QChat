from typing import Dict, List, Optional

from pydantic import BaseModel


class PerModelMetrics(BaseModel):
    requests: int
    error_rate: float
    avg_latency_ms: float
    avg_tokens_per_sec: float = 0.0
    total_cost: float


class CircuitStatusSchema(BaseModel):
    model_id: str
    state: str
    failure_count: int


class RecentRequestLog(BaseModel):
    request_id: str
    timestamp: Optional[str] = None
    selected_model: str
    routing_policy: str
    intent: str
    complexity: str
    latency_ms: float
    tokens_per_second: float = 0.0
    cost_estimate: float
    cache_hit: bool
    cache_type: str = "miss"
    guardrail_flags: str = ""
    fallback_triggered: bool
    status: str
    feedback: Optional[str] = None


class MetricsResponse(BaseModel):
    total_requests: int
    success_rate: float
    error_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_tokens_per_sec: float = 0.0
    cache_hit_rate: float
    semantic_cache_hits: int = 0
    fallback_rate: float
    total_cost: float
    daily_spend_usd: float = 0.0
    daily_budget_usd: Optional[float] = None
    feedback_count: int = 0
    feedback_positive_rate: Optional[float] = None
    circuit_states: Dict[str, CircuitStatusSchema]
    per_model_stats: Dict[str, PerModelMetrics]
    recent_requests: List[RecentRequestLog]
