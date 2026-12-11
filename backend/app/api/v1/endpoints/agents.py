from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.orchestrator import AgentOrchestrator
from backend.app.agents.service import AgentService
from backend.app.agents.tools.registry import list_tool_infos
from backend.app.api.deps import (
    get_circuits,
    get_optional_current_user,
    get_providers,
    resolve_effective_provider_keys,
)
from backend.app.core.security import require_api_key
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import enforce_rate_limit
from backend.app.schemas.agent import (
    AgentApprovalRequest,
    AgentDefinitionCreateRequest,
    AgentDefinitionResponse,
    AgentRunRequest,
    AgentRunResponse,
    AgentToolInfo,
    UserDocumentCreateRequest,
    UserDocumentResponse,
    UserMemoryCreateRequest,
    UserMemoryResponse,
)

router = APIRouter()


async def _orchestrator(request: Request, db: AsyncSession, user: Optional[User]) -> AgentOrchestrator:
    provider_keys = await resolve_effective_provider_keys(request, db, user)
    return AgentOrchestrator(
        db=db,
        providers=get_providers(request),
        circuits=get_circuits(request),
        provider_keys=provider_keys,
        user=user,
        http_client=getattr(request.app.state, "agent_http_client", None),
        url_resolver=getattr(request.app.state, "agent_url_resolver", None),
    )


@router.get("/tools", response_model=List[AgentToolInfo])
async def get_available_tools(_: str | None = Depends(require_api_key)) -> List[AgentToolInfo]:
    """List built-in agent tools, parameter schemas, and approval risk policies."""
    return list_tool_infos()


@router.get("", response_model=List[AgentDefinitionResponse])
async def list_agents(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[AgentDefinitionResponse]:
    return await AgentService(db, user_id=user.id if user else None).list_agents()


@router.post(
    "",
    response_model=AgentDefinitionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_agent(
    payload: AgentDefinitionCreateRequest,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> AgentDefinitionResponse:
    return await AgentService(db, user_id=user.id if user else None).create_agent(payload)


@router.delete("/{agent_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(enforce_rate_limit)])
async def delete_agent(
    agent_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    await AgentService(db, user_id=user.id if user else None).delete_agent(agent_id)


@router.post("/run", dependencies=[Depends(enforce_rate_limit)])
async def run_agent(
    payload: AgentRunRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
):
    """Execute a multi-step ReAct, Deep Research, Debate, or Data Analysis agent run (JSON or SSE)."""
    orch = await _orchestrator(request, db, user)
    if payload.stream:
        prepared = await orch.prepare_run(payload)
        return StreamingResponse(
            orch.stream_run(payload, prepared=prepared),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return await orch.run(payload)


@router.get("/runs/{run_id}", response_model=AgentRunResponse)
async def get_agent_run(
    run_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> AgentRunResponse:
    return await AgentService(db, user_id=user.id if user else None).get_run(run_id)


@router.post("/runs/{run_id}/approve", dependencies=[Depends(enforce_rate_limit)])
async def approve_agent_action(
    run_id: str,
    payload: AgentApprovalRequest,
    request: Request,
    stream: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
):
    """Approve or decline a paused Human-in-the-Loop tool call and resume execution."""
    orch = await _orchestrator(request, db, user)
    if stream:
        prepared = await orch.prepare_approval(run_id)
        return StreamingResponse(
            orch.stream_approval(run_id, approved=payload.approved, prepared=prepared),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return await orch.resume_approval(run_id, approved=payload.approved)


@router.get("/documents", response_model=List[UserDocumentResponse])
async def list_documents(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[UserDocumentResponse]:
    return await AgentService(db, user_id=user.id if user else None).list_documents()


@router.post(
    "/documents",
    response_model=UserDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_document(
    payload: UserDocumentCreateRequest,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> UserDocumentResponse:
    return await AgentService(db, user_id=user.id if user else None).ingest_document(payload)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(enforce_rate_limit)])
async def delete_document(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    await AgentService(db, user_id=user.id if user else None).delete_document(doc_id)


@router.get("/memories", response_model=List[UserMemoryResponse])
async def list_memories(
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> List[UserMemoryResponse]:
    return await AgentService(db, user_id=user.id if user else None).list_memories()


@router.post(
    "/memories",
    response_model=UserMemoryResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def create_memory(
    payload: UserMemoryCreateRequest,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> UserMemoryResponse:
    return await AgentService(db, user_id=user.id if user else None).create_memory(payload)


@router.delete("/memories/{mem_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(enforce_rate_limit)])
async def delete_memory(
    mem_id: str,
    db: AsyncSession = Depends(get_db),
    _: str | None = Depends(require_api_key),
    user: Optional[User] = Depends(get_optional_current_user),
) -> None:
    await AgentService(db, user_id=user.id if user else None).delete_memory(mem_id)
