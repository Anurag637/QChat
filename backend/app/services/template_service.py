import re
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import PromptTemplate
from backend.app.schemas.template import PromptTemplateCreateRequest, PromptTemplateResponse

_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")

_BUILTIN_TEMPLATES = [
    {
        "id": "tpl-code-review",
        "name": "Code Review & Security Audit",
        "category": "coding",
        "description": "Review code for correctness, edge cases, security risks, and complexity.",
        "default_policy": "quality_max",
        "content": (
            "Review the following {{language}} code for bugs, security issues, and performance improvements. "
            "Provide concrete fixes.\n\n```{{language}}\n{{code}}\n```"
        ),
    },
    {
        "id": "tpl-sql-tuning",
        "name": "SQL Query Optimizer",
        "category": "data",
        "description": "Optimize slow SQL queries and suggest indexes.",
        "default_policy": "balanced",
        "content": (
            "Optimize this {{dialect}} SQL query for a table with {{row_count}} rows. "
            "Suggest composite indexes and explain the execution plan improvements.\n\n```sql\n{{query}}\n```"
        ),
    },
    {
        "id": "tpl-arch-adr",
        "name": "Architecture Decision Record",
        "category": "architecture",
        "description": "Draft a concise ADR comparing technical options and trade-offs.",
        "default_policy": "quality_max",
        "content": (
            "Analyze and compare {{option_a}} vs {{option_b}} for {{use_case}}. "
            "Include latency, cost, scalability, and operational trade-offs."
        ),
    },
    {
        "id": "tpl-bug-rca",
        "name": "Bug Root Cause Analysis",
        "category": "debugging",
        "description": "Diagnose stack traces or error symptoms and propose a minimal patch.",
        "default_policy": "speed_first",
        "content": (
            "Diagnose the root cause of this {{component}} error and provide a minimal fix:\n\n"
            "Error:\n{{error_message}}"
        ),
    },
]


class TemplateService:
    """Manages reusable parameterized prompt templates."""

    def __init__(self, db: AsyncSession, user_id: Optional[str] = None):
        self.db = db
        self.user_id = user_id

    @staticmethod
    async def seed_defaults(db: AsyncSession) -> None:
        existing = (await db.execute(select(PromptTemplate.id))).scalars().all()
        existing_set = set(existing)
        added = False
        now = datetime.now(timezone.utc)
        for tpl in _BUILTIN_TEMPLATES:
            if tpl["id"] not in existing_set:
                db.add(
                    PromptTemplate(
                        id=tpl["id"],
                        name=tpl["name"],
                        category=tpl["category"],
                        description=tpl["description"],
                        content=tpl["content"],
                        default_policy=tpl["default_policy"],
                        is_builtin=True,
                        created_at=now,
                    )
                )
                added = True
        if added:
            try:
                await db.commit()
            except IntegrityError:
                await db.rollback()

    async def list_templates(self) -> List[PromptTemplateResponse]:
        owner_filter = (
            or_(PromptTemplate.is_builtin.is_(True), PromptTemplate.user_id == self.user_id)
            if self.user_id
            else or_(PromptTemplate.is_builtin.is_(True), PromptTemplate.user_id.is_(None))
        )
        rows = (
            await self.db.execute(
                select(PromptTemplate).where(owner_filter).order_by(PromptTemplate.is_builtin.desc(), PromptTemplate.name)
            )
        ).scalars().all()
        return [self._to_response(r) for r in rows]

    async def create_template(self, payload: PromptTemplateCreateRequest) -> PromptTemplateResponse:
        owner_filter = (
            or_(PromptTemplate.is_builtin.is_(True), PromptTemplate.user_id == self.user_id)
            if self.user_id
            else or_(PromptTemplate.is_builtin.is_(True), PromptTemplate.user_id.is_(None))
        )
        dup = (
            await self.db.execute(
                select(PromptTemplate).where(PromptTemplate.name == payload.name.strip(), owner_filter)
            )
        ).scalar_one_or_none()
        if dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Template '{payload.name}' already exists.",
            )

        tpl = PromptTemplate(
            id=f"tpl-{uuid.uuid4().hex[:10]}",
            user_id=self.user_id,
            name=payload.name.strip(),
            category=payload.category.strip(),
            description=payload.description.strip(),
            content=payload.content,
            default_policy=payload.default_policy,
            is_builtin=False,
            created_at=datetime.now(timezone.utc),
        )
        self.db.add(tpl)
        await self.db.commit()
        await self.db.refresh(tpl)
        return self._to_response(tpl)

    async def delete_template(self, template_id: str) -> None:
        tpl = await self.db.get(PromptTemplate, template_id)
        if tpl is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Template not found.")
        if tpl.is_builtin:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Built-in templates cannot be deleted.")
        if tpl.user_id != self.user_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Template not found.")
        await self.db.delete(tpl)
        await self.db.commit()

    @staticmethod
    def extract_variables(content: str) -> List[str]:
        seen: List[str] = []
        for match in _VAR_RE.findall(content):
            if match not in seen:
                seen.append(match)
        return seen

    @classmethod
    def _to_response(cls, row: PromptTemplate) -> PromptTemplateResponse:
        return PromptTemplateResponse(
            id=row.id,
            name=row.name,
            category=row.category,
            description=row.description,
            content=row.content,
            variables=cls.extract_variables(row.content),
            default_policy=row.default_policy,
            is_builtin=bool(row.is_builtin),
            created_at=row.created_at.isoformat() if row.created_at else None,
        )
