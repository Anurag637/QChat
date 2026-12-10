from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ProviderResult:
    """Normalized completion response from any LLM provider."""

    status: str  # "success" | "error"
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None
    is_mock: bool = False


@dataclass(frozen=True)
class StreamChunk:
    """Normalized streaming delta emitted during SSE generation."""

    delta: str = ""
    done: bool = False
    is_mock: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None
