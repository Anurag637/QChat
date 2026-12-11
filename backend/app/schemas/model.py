from typing import List, Optional

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    id: str
    provider: str
    provider_model_id: str
    display_name: str
    status: str
    tier: str
    description: str
    max_tokens: int
    cost_per_1k_tokens: float
    avg_latency_ms: float
    supports_code: bool
    supports_reasoning: bool
    supports_vision: bool = False
    circuit_state: str = "closed"
    is_custom: bool = False
    is_local_discovered: bool = False


class CustomModelCreateRequest(BaseModel):
    provider: str = Field(..., pattern="^(google|groq|openrouter|huggingface|local)$")
    model_id: str = Field(..., min_length=2, max_length=160)
    display_name: Optional[str] = Field(default=None, max_length=160)
    tier: str = Field(default="capable", pattern="^(fast|standard|capable|premium)$")
    description: str = Field(default="", max_length=300)
    max_tokens: int = Field(default=8192, ge=256, le=2000000)
    cost_per_1k_tokens: float = Field(default=0.0, ge=0.0, le=1.0)
    supports_code: bool = True
    supports_reasoning: bool = True
    base_url: Optional[str] = Field(default=None, max_length=256)


class LocalDiscoverRequest(BaseModel):
    local_base_url: Optional[str] = Field(default=None, max_length=256)


class LocalDiscoverResponse(BaseModel):
    discovered_count: int
    models: List[ModelInfo]


class ProviderStatusItem(BaseModel):
    provider: str
    configured_on_server: bool
    active: bool
    model_count: int
    endpoint_hint: str


class ProviderTestRequest(BaseModel):
    provider: str = Field(..., pattern="^(google|groq|openrouter|huggingface)$")


class ProviderTestResponse(BaseModel):
    provider: str
    ok: bool
    message: str


class ProviderSyncItem(BaseModel):
    provider: str
    ok: bool
    message: str
    synced_count: int = 0


class ProviderSyncResponse(BaseModel):
    synced_providers: List[str]
    total_models: int
    results: List[ProviderSyncItem]
