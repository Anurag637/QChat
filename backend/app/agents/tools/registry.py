from typing import Dict, List, Optional

from backend.app.agents.tools.base import AgentTool
from backend.app.agents.tools.calculator import CalculatorTool
from backend.app.agents.tools.data_tools import CsvAnalyzeTool
from backend.app.agents.tools.knowledge_tools import (
    MemorySearchTool,
    RagSearchTool,
    SaveMemoryTool,
    SaveTemplateTool,
)
from backend.app.agents.tools.web_tools import WebFetchTool, WebSearchTool
from backend.app.schemas.agent import AgentToolInfo

_TOOLS: List[AgentTool] = [
    WebSearchTool(),
    WebFetchTool(),
    CalculatorTool(),
    CsvAnalyzeTool(),
    RagSearchTool(),
    MemorySearchTool(),
    SaveMemoryTool(),
    SaveTemplateTool(),
]

TOOL_REGISTRY: Dict[str, AgentTool] = {tool.name: tool for tool in _TOOLS}


def get_tools_for_names(names: Optional[List[str]]) -> List[AgentTool]:
    if not names:
        return [TOOL_REGISTRY[n] for n in ("web_search", "web_fetch", "calculator", "rag_search", "memory_search")]
    return [TOOL_REGISTRY[n] for n in names if n in TOOL_REGISTRY]


def list_tool_infos() -> List[AgentToolInfo]:
    return [
        AgentToolInfo(
            name=t.name,
            description=t.description,
            risk_level=t.risk_level,
            requires_approval=t.requires_approval,
            parameters_schema=t.parameters_schema,
        )
        for t in _TOOLS
    ]
