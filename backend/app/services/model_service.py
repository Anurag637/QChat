import hashlib
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models import CustomModel
from backend.app.models.registry import ModelSpec, model_registry
from backend.app.providers.local import validate_loopback_url
from backend.app.schemas.model import CustomModelCreateRequest


class CustomModelService:
    """Persists user-defined models (Google, Groq, OpenRouter, HF, Local) in SQLite and ModelRegistry."""

    def __init__(self, db: AsyncSession, user_id: Optional[str] = None):
        self.db = db
        self.user_id = user_id

    @staticmethod
    async def load_from_db(db: AsyncSession, user_id: Optional[str] = None) -> None:
        await CustomModelService.sync_from_db(db, user_id=user_id)

    @staticmethod
    async def sync_from_db(db: AsyncSession, user_id: Optional[str] = None) -> None:
        """Synchronize in-memory custom models with persisted DB records scoped cleanly by owner."""
        owner_filter = (
            or_(CustomModel.user_id == user_id, CustomModel.user_id.is_(None))
            if user_id
            else CustomModel.user_id.is_(None)
        )
        rows = (await db.execute(select(CustomModel).where(owner_filter))).scalars().all()
        db_ids = {row.id for row in rows}
        for existing in model_registry.list_models():
            # Only remove stale custom models belonging to this user's own tenant scope;
            # never evict other authenticated users' models in shared worker memory.
            if existing.is_custom and existing.owner_user_id == user_id and existing.id not in db_ids:
                model_registry.unregister(existing.id)
        for row in rows:
            model_registry.register(
                ModelSpec(
                    id=row.id,
                    provider=row.provider,
                    provider_model_id=row.provider_model_id,
                    display_name=row.display_name,
                    tier=row.tier,
                    description=row.description,
                    max_tokens=row.max_tokens,
                    cost_per_1k_tokens=row.cost_per_1k_tokens,
                    avg_latency_ms=300.0,
                    supports_code=bool(row.supports_code),
                    supports_reasoning=bool(row.supports_reasoning),
                    is_custom=True,
                    base_url=row.base_url,
                    owner_user_id=row.user_id,
                )
            )

    async def register_custom_model(self, payload: CustomModelCreateRequest) -> ModelSpec:
        raw_model_id = payload.model_id.strip()
        if payload.provider == "huggingface":
            canonical_id = raw_model_id
        elif raw_model_id.startswith(f"{payload.provider}/"):
            canonical_id = raw_model_id
            raw_model_id = raw_model_id.split("/", 1)[1]
        else:
            canonical_id = f"{payload.provider}/{raw_model_id}"

        validated_base_url: str | None = None
        if payload.base_url:
            if payload.provider != "local":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Custom base_url is only allowed for the 'local' provider.",
                )
            try:
                validated_base_url = validate_loopback_url(payload.base_url)
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        existing_db = await self.db.get(CustomModel, canonical_id)
        existing_reg = model_registry.get(canonical_id)
        if existing_db is not None:
            if existing_db.user_id == self.user_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Model '{canonical_id}' is already registered.",
                )
            if self.user_id:
                candidate_id = f"{self.user_id}/{canonical_id}"
                if len(candidate_id) > 160:
                    digest = hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:12]
                    candidate_id = f"{candidate_id[:147]}_{digest}"
                canonical_id = candidate_id
                existing_db = await self.db.get(CustomModel, canonical_id)
                if existing_db is not None:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=f"Model '{canonical_id}' is already registered.",
                    )
            else:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Model '{canonical_id}' is already registered.",
                )
        elif existing_reg is not None and not existing_reg.is_custom:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Model '{canonical_id}' is already registered.",
            )

        display = (payload.display_name or raw_model_id).strip()
        desc = payload.description.strip() or f"Custom {payload.provider} model ({raw_model_id})."
        cost = 0.0 if payload.provider == "local" else payload.cost_per_1k_tokens

        row = CustomModel(
            id=canonical_id,
            user_id=self.user_id,
            provider=payload.provider,
            provider_model_id=raw_model_id,
            display_name=display,
            tier=payload.tier,
            description=desc,
            max_tokens=payload.max_tokens,
            cost_per_1k_tokens=cost,
            supports_code=payload.supports_code,
            supports_reasoning=payload.supports_reasoning,
            base_url=validated_base_url,
            created_at=datetime.now(timezone.utc),
        )
        self.db.add(row)
        try:
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Model '{canonical_id}' is already registered.",
            ) from exc

        spec = ModelSpec(
            id=canonical_id,
            provider=payload.provider,
            provider_model_id=raw_model_id,
            display_name=display,
            tier=payload.tier,
            description=desc,
            max_tokens=payload.max_tokens,
            cost_per_1k_tokens=cost,
            avg_latency_ms=300.0,
            supports_code=payload.supports_code,
            supports_reasoning=payload.supports_reasoning,
            is_custom=True,
            base_url=validated_base_url,
            owner_user_id=self.user_id,
        )
        model_registry.register(spec)
        return spec

    async def delete_custom_model(self, model_id: str) -> None:
        row = await self.db.get(CustomModel, model_id)
        if row is None or row.user_id != self.user_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Custom model not found (built-in models cannot be deleted).",
            )
        await self.db.delete(row)
        await self.db.commit()
        model_registry.unregister(model_id)

    @staticmethod
    def list_custom_ids() -> List[str]:
        return [m.id for m in model_registry.list_models() if m.is_custom]
