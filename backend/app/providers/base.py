from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ToolCall:
    """Structured tool invocation returned by an LLM provider."""

    id: str
    name: str
    arguments_json: str = "{}"


@dataclass(frozen=True)
class ProviderResult:
    """Normalized completion response from any LLM provider."""

    status: str  # "success" | "error"
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None
    is_mock: bool = False
    tool_calls: Tuple[ToolCall, ...] = ()
    finish_reason: Optional[str] = None


@dataclass(frozen=True)
class StreamChunk:
    """Normalized streaming delta emitted during SSE generation."""

    delta: str = ""
    done: bool = False
    is_mock: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None
