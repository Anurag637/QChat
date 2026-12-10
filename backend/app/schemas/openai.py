from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class OpenAIChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=32000)


class OpenAIChatCompletionRequest(BaseModel):
    model: str = Field(default="auto")
    messages: List[OpenAIChatMessage] = Field(..., min_length=1, max_length=100)
    max_tokens: int = Field(default=1024, ge=16, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False


class OpenAIChatChoice(BaseModel):
    index: int
    message: OpenAIChatMessage
    finish_reason: str = "stop"


class OpenAIUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenAIChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[OpenAIChatChoice]
    usage: OpenAIUsage
    qchat_routing: Optional[Dict[str, str]] = None
