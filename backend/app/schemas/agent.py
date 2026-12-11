from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AgentToolInfo(BaseModel):
    name: str
    description: str
    risk_level: Literal["read_only", "compute_safe", "external_write"]
    requires_approval: bool
    parameters_schema: Dict[str, Any] = Field(default_factory=dict)


class AgentDefinitionCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=300)
    mode: Literal["react", "research", "debate", "analyst"] = "react"
    system_prompt: str = Field(default="", max_length=6000)
    allowed_tools: List[str] = Field(default_factory=lambda: ["web_search", "web_fetch", "calculator"])
    planner_model: Optional[str] = Field(default=None, max_length=128)
    synthesizer_model: Optional[str] = Field(default=None, max_length=128)
    max_steps: int = Field(default=5, ge=1, le=8)


class AgentDefinitionResponse(BaseModel):
    id: str
    name: str
    description: str
    mode: str
    system_prompt: str
    allowed_tools: List[str]
    planner_model: Optional[str] = None
    synthesizer_model: Optional[str] = None
    max_steps: int
    is_builtin: bool
    created_at: str


class AgentRunRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    session_id: Optional[str] = Field(default=None, max_length=64)
    agent_id: Optional[str] = None
    mode: Optional[Literal["react", "research", "debate", "analyst"]] = None
    preferred_model: Optional[str] = None
    routing_policy: Optional[str] = None
    allowed_tools: Optional[List[str]] = None
    max_steps: Optional[int] = Field(default=None, ge=1, le=8)
    max_tokens: int = Field(default=1536, ge=64, le=8192)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    stream: bool = True
    csv_attachment_name: Optional[str] = None
    csv_attachment_text: Optional[str] = Field(default=None, max_length=120000)
    system_prompt: Optional[str] = Field(default=None, max_length=8000)
    replace_history: bool = False
    prior_messages: Optional[List[Dict[str, Any]]] = None


class AgentApprovalRequest(BaseModel):
    approved: bool = True


class AgentStepResponse(BaseModel):
    step_index: int
    step_type: str
    model_used: Optional[str] = None
    tool_name: Optional[str] = None
    input_json: Optional[str] = None
    output_preview: str = ""
    citations: List[Dict[str, str]] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_estimate: float = 0.0
    created_at: str


class PendingApprovalPayload(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class AgentRunResponse(BaseModel):
    run_id: str
    session_id: Optional[str] = None
    agent_id: Optional[str] = None
    mode: str
    status: str
    final_answer: str = ""
    pending_approval: Optional[PendingApprovalPayload] = None
    total_steps: int = 0
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    is_mock: bool = False
    chart_payload: Optional[Dict[str, Any]] = None
    steps: List[AgentStepResponse] = Field(default_factory=list)
    created_at: str
    completed_at: Optional[str] = None


class UserDocumentCreateRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    mime_type: str = Field(default="text/plain", max_length=100)
    content: str = Field(..., min_length=1, max_length=250_000)


class UserDocumentResponse(BaseModel):
    id: str
    filename: str
    mime_type: str
    char_count: int
    chunk_count: int
    created_at: str


class UserMemoryCreateRequest(BaseModel):
    category: str = Field(default="general", min_length=1, max_length=64)
    content: str = Field(..., min_length=2, max_length=1000)


class UserMemoryResponse(BaseModel):
    id: str
    category: str
    content: str
    created_at: str
