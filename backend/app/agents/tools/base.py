from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import User


@dataclass
class AgentContext:
    """Scoped runtime context passed to every tool execution."""

    db: AsyncSession
    user_id: Optional[str] = None
    user: Optional[User] = None
    session_id: Optional[str] = None
    provider_keys: Dict[str, str] = field(default_factory=dict)
    http_client: Optional[httpx.AsyncClient] = None
    inline_csv_name: Optional[str] = None
    inline_csv_text: Optional[str] = None
    url_resolver: Optional[Any] = None


@dataclass
class ToolExecutionResult:
    """Structured outcome returned by an agent tool."""

    ok: bool
    output: str
    citations: List[Dict[str, str]] = field(default_factory=list)
    chart_payload: Optional[Dict[str, Any]] = None


class AgentTool(ABC):
    """Base contract for tools callable by QChat agents."""

    name: str
    description: str
    risk_level: Literal["read_only", "compute_safe", "external_write"] = "read_only"
    requires_approval: bool = False
    parameters_schema: Dict[str, Any]

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }

    @abstractmethod
    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        """Validate tool inputs cleanly and return bounded, sanitized results."""
