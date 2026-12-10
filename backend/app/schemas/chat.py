from typing import List, Optional

from pydantic import BaseModel, Field


class ChatMessagePayload(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=32000)


class ChatCompletionRequest(BaseModel):
    messages: List[ChatMessagePayload] = Field(..., min_length=1, max_length=100)
    session_id: Optional[str] = None
    preferred_model: Optional[str] = None
    routing_policy: str = Field(default="balanced")
    max_tokens: int = Field(default=1024, ge=16, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False


class ChatCompletionResponse(BaseModel):
    request_id: str
    session_id: Optional[str] = None
    selected_model: str
    provider: str
    strategy_used: str
    intent: str
    complexity: str
    message: ChatMessagePayload
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost: float
    fallback_triggered: bool = False
    fallback_from: Optional[str] = None
    is_mock: bool


class ChatSessionCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=200)
    system_prompt: str = Field(default="", max_length=8000)
    preferred_model: Optional[str] = None
    routing_policy: str = Field(default="balanced")


class ChatMessageRecord(BaseModel):
    id: int
    role: str
    content: str
    model_used: Optional[str] = None
    strategy_used: Optional[str] = None
    latency_ms: float
    cost_estimate: float
    prompt_tokens: int
    completion_tokens: int
    created_at: str


class ChatSessionSummary(BaseModel):
    id: str
    title: str
    routing_policy: str
    preferred_model: Optional[str] = None
    message_count: int
    updated_at: str


class ChatSessionDetail(BaseModel):
    id: str
    title: str
    system_prompt: str
    routing_policy: str
    preferred_model: Optional[str] = None
    messages: List[ChatMessageRecord]
    created_at: str
    updated_at: str
