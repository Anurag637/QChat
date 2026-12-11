import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from sqlalchemy import select

from backend.app.agents.tools.base import AgentContext, AgentTool, ToolExecutionResult
from backend.app.db.models import PromptTemplate, UserDocument, UserDocumentChunk, UserMemory

_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


class RagSearchTool(AgentTool):
    name = "rag_search"
    description = "Search the signed-in user's private uploaded Knowledge Base documents cleanly."
    risk_level = "read_only"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search keywords to match against private uploaded documents."},
            "top_k": {"type": "integer", "default": 4},
        },
        "required": ["query"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        query = str(args.get("query") or "").strip()
        top_k = max(1, min(6, int(args.get("top_k") or 4)))
        if not query:
            return ToolExecutionResult(ok=False, output="RAG search query cannot be empty.")

        q_tokens = _tokenize(query)
        rows = (
            await ctx.db.execute(
                select(UserDocumentChunk, UserDocument.filename)
                .join(UserDocument, UserDocument.id == UserDocumentChunk.document_id)
                .where(UserDocumentChunk.user_id == ctx.user_id)
            )
        ).all()
        if not rows:
            return ToolExecutionResult(ok=True, output="No private Knowledge Base documents uploaded yet.")

        scored: List[tuple[float, str, int, str]] = []
        for chunk, filename in rows:
            text = chunk.content_text or ""
            c_tokens = _tokenize(text)
            overlap = len(q_tokens & c_tokens)
            exact_bonus = 2.0 if query.lower() in text.lower() else 0.0
            score = overlap + exact_bonus
            if score > 0 or not q_tokens:
                scored.append((score, filename, int(chunk.chunk_index), text))

        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return ToolExecutionResult(ok=True, output=f"No matching passages found in Knowledge Base for '{query}'.")

        lines: List[str] = ["[PRIVATE_KNOWLEDGE_BASE]"]
        citations: List[Dict[str, str]] = []
        for _, fname, cidx, text in scored[:top_k]:
            excerpt = text[:1200]
            lines.append(f"Source: {fname} (chunk {cidx + 1})\n{excerpt}")
            citations.append({"title": f"{fname} (chunk {cidx + 1})", "url": ""})
        lines.append("[/PRIVATE_KNOWLEDGE_BASE]")
        return ToolExecutionResult(ok=True, output="\n\n".join(lines), citations=citations)


class MemorySearchTool(AgentTool):
    name = "memory_search"
    description = "Retrieve saved persistent preferences and project facts for the current user."
    risk_level = "read_only"
    requires_approval = False
    parameters_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Optional topic filter for user memories."},
        },
        "required": [],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        rows = (
            await ctx.db.execute(
                select(UserMemory)
                .where(UserMemory.user_id == ctx.user_id)
                .order_by(UserMemory.created_at.desc())
                .limit(20)
            )
        ).scalars().all()
        if not rows:
            return ToolExecutionResult(ok=True, output="No saved memories found for this user.")

        q = str(args.get("query") or "").strip().lower()
        q_toks = _tokenize(q)
        filtered = [
            m
            for m in rows
            if not q_toks or (q_toks & _tokenize(m.content)) or q in (m.category or "").lower()
        ] or list(rows[:5])

        lines = [f"- [{m.category}] {m.content}" for m in filtered[:8]]
        return ToolExecutionResult(ok=True, output="Saved user memories:\n" + "\n".join(lines))


class SaveMemoryTool(AgentTool):
    name = "save_memory"
    description = "Persist an important user preference or recurring project fact across sessions (requires user approval)."
    risk_level = "external_write"
    requires_approval = True
    parameters_schema = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "Short category like 'stack', 'preference', or 'project'."},
            "content": {"type": "string", "description": "Concise fact to remember."},
        },
        "required": ["content"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        content = str(args.get("content") or "").strip()[:1000]
        category = str(args.get("category") or "general").strip()[:64] or "general"
        if not content:
            return ToolExecutionResult(ok=False, output="Memory content cannot be empty.")

        row = UserMemory(
            id=f"mem_{uuid.uuid4().hex[:14]}",
            user_id=ctx.user_id,
            category=category,
            content=content,
            source_session_id=ctx.session_id,
            created_at=datetime.now(timezone.utc),
        )
        ctx.db.add(row)
        await ctx.db.commit()
        return ToolExecutionResult(ok=True, output=f"Saved persistent memory [{category}]: {content}")


class SaveTemplateTool(AgentTool):
    name = "save_template"
    description = "Save a reusable prompt template for the current user (requires user approval)."
    risk_level = "external_write"
    requires_approval = True
    parameters_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Template name."},
            "content": {"type": "string", "description": "Prompt text with optional {{variables}}."},
            "category": {"type": "string", "default": "agent"},
        },
        "required": ["name", "content"],
    }

    async def execute(self, args: Dict[str, Any], ctx: AgentContext) -> ToolExecutionResult:
        name = str(args.get("name") or "").strip()[:120]
        content = str(args.get("content") or "").strip()[:4000]
        category = str(args.get("category") or "agent").strip()[:64] or "agent"
        if not name or not content:
            return ToolExecutionResult(ok=False, output="Both 'name' and 'content' are required.")

        existing = (
            await ctx.db.execute(
                select(PromptTemplate).where(
                    PromptTemplate.name == name,
                    PromptTemplate.user_id == ctx.user_id,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            return ToolExecutionResult(ok=False, output=f"Template named '{name}' already exists.")

        row = PromptTemplate(
            id=f"tmpl_{uuid.uuid4().hex[:12]}",
            user_id=ctx.user_id,
            name=name,
            category=category,
            description="Saved by QChat Agent",
            content=content,
            default_policy="balanced",
            is_builtin=False,
            created_at=datetime.now(timezone.utc),
        )
        ctx.db.add(row)
        await ctx.db.commit()
        return ToolExecutionResult(ok=True, output=f"Saved template '{name}' ({row.id}).")
