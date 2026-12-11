import re
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

_IMAGE_DATA_URL_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/=]+$")


class ChatAttachment(BaseModel):
    """Safe multimodal attachment: either a base64 image data URL or small text/code snippet."""

    name: str = Field(..., min_length=1, max_length=160)
    mime_type: str = Field(..., min_length=3, max_length=100)
    data_url: Optional[str] = Field(default=None, max_length=5_500_000)
    text_content: Optional[str] = Field(default=None, max_length=120_000)

    @field_validator("data_url")
    @classmethod
    def _validate_image_data_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not _IMAGE_DATA_URL_RE.match(cleaned):
            raise ValueError("Only base64 PNG/JPEG/WEBP/GIF data URLs are allowed for image attachments.")
        return cleaned


class ChatMessagePayload(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=32000)
    attachments: List[ChatAttachment] = Field(default_factory=list, max_length=5)


class ChatCompletionRequest(BaseModel):
    messages: List[ChatMessagePayload] = Field(..., min_length=1, max_length=100)
    session_id: Optional[str] = Field(default=None, max_length=64)
    preferred_model: Optional[str] = None
    routing_policy: Optional[str] = Field(default=None)
    max_tokens: int = Field(default=1024, ge=16, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False
    replace_history: bool = False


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
    routing_policy: Optional[str] = Field(default=None)


class ChatSessionUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class ChatFeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=4, max_length=64)
    rating: Literal["up", "down"]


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
    is_public: bool = False
    share_token: Optional[str] = None
    updated_at: str


class ChatSessionDetail(BaseModel):
    id: str
    title: str
    system_prompt: str
    routing_policy: str
    preferred_model: Optional[str] = None
    is_public: bool = False
    share_token: Optional[str] = None
    messages: List[ChatMessageRecord]
    created_at: str
    updated_at: str


class ShareSessionResponse(BaseModel):
    session_id: str
    is_public: bool
    share_token: Optional[str] = None


class PublicSharedSessionResponse(BaseModel):
    title: str
    author_name: str
    created_at: str
    messages: List[ChatMessageRecord]
