from typing import List, Optional

from pydantic import BaseModel, Field


class CandidateScoreSchema(BaseModel):
    model_id: str
    provider: str
    tier: str
    total_score: float
    capability_score: float
    speed_score: float
    cost_score: float
    circuit_state: str
    selected: bool


class ShadowComparisonSchema(BaseModel):
    model_id: str
    provider: str
    latency_ms: float
    tokens_per_second: float = 0.0
    estimated_cost: float
    prompt_tokens: int
    completion_tokens: int
    is_mock: bool
    status: str
    response_text: str


class RouteAnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000)
    preferred_model: Optional[str] = None
    routing_policy: Optional[str] = Field(default=None)
    guardrails_mode: Optional[str] = Field(default=None, pattern="^(off|audit|redact|block)$")
    max_cost_usd: Optional[float] = Field(default=None, gt=0.0, le=10.0)
    max_tokens: int = Field(default=1024, ge=16, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    semantic_cache: bool = True
    shadow_mode: bool = False
    shadow_model: Optional[str] = None


class RouteAnalyzeResponse(BaseModel):
    request_id: str
    selected_model: str
    provider: str
    routing_policy: str
    alternative_candidates: List[str]
    candidate_scores: List[CandidateScoreSchema]
    strategy_used: str
    intent: str
    complexity: str
    estimated_cost: float
    latency_ms: float
    tokens_per_second: float = 0.0
    prompt_tokens: int
    completion_tokens: int
    cache_hit: bool
    cache_type: str = "miss"
    cache_similarity: float = 0.0
    guardrail_flags: List[str] = []
    redacted_count: int = 0
    fallback_triggered: bool = False
    fallback_from: Optional[str] = None
    is_mock: bool
    status: str
    response_text: str
    shadow_comparison: Optional[ShadowComparisonSchema] = None


class ArenaRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000)
    models: Optional[List[str]] = Field(default=None, min_length=2, max_length=4)
    max_tokens: int = Field(default=512, ge=16, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    guardrails_mode: Optional[str] = Field(default=None, pattern="^(off|audit|redact|block)$")


class ArenaModelResult(BaseModel):
    model_id: str
    provider: str
    tier: str
    latency_ms: float
    tokens_per_second: float
    estimated_cost: float
    prompt_tokens: int
    completion_tokens: int
    is_mock: bool
    status: str
    response_text: str


class ArenaResponse(BaseModel):
    request_id: str
    fastest_model: Optional[str] = None
    cheapest_model: Optional[str] = None
    guardrail_flags: List[str] = []
    redacted_count: int = 0
    results: List[ArenaModelResult]
