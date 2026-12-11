import re
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.core.security import (
    create_session_token,
    decrypt_secret,
    encrypt_secret,
    hash_password,
    mask_secret,
    verify_password,
)
from backend.app.db.models import User, UserProviderKey
from backend.app.schemas.auth import (
    AuthLoginRequest,
    AuthRegisterRequest,
    UserProfileResponse,
    UserProfileUpdateRequest,
    VaultKeyStatusItem,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SUPPORTED_VAULT_PROVIDERS = ("google", "groq", "openrouter", "huggingface")


class AuthService:
    """Handles user registration, sign-in, Google OAuth, persona settings, and Fernet key vaults."""

    def __init__(self, db: AsyncSession):
        self.db = db

    @staticmethod
    def to_profile_response(user: User) -> UserProfileResponse:
        return UserProfileResponse(
            id=user.id,
            email=user.email,
            name=user.name,
            avatar_url=user.avatar_url,
            about_me=user.about_me or "",
            response_style=user.response_style or "",
            preferred_model=user.preferred_model,
            routing_policy=user.routing_policy or "balanced",
            has_password=bool(user.password_hash),
            has_google=bool(user.google_sub),
            created_at=user.created_at.isoformat(),
        )

    @staticmethod
    def build_persona_prefix(user: Optional[User]) -> str:
        """Build user personalization system context when about_me or response_style is set."""
        if user is None:
            return ""
        parts: List[str] = []
        if user.name:
            parts.append(f"User's name: {user.name.strip()}")
        if (user.about_me or "").strip():
            parts.append(f"About user: {user.about_me.strip()[:800]}")
        if (user.response_style or "").strip():
            parts.append(f"Preferred response style: {user.response_style.strip()[:800]}")
        if not parts:
            return ""
        return "[User Personalization]\n" + "\n".join(parts)

    async def register_email_user(self, payload: AuthRegisterRequest) -> Tuple[User, str]:
        email = payload.email.strip().lower()
        if not _EMAIL_RE.match(email):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Enter a valid email address.")
        name = payload.name.strip()
        if not name:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Name is required.")

        existing = (await self.db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if existing is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists.")

        now = datetime.now(timezone.utc)
        user = User(
            id=f"usr_{uuid.uuid4().hex[:14]}",
            email=email,
            name=name[:120],
            password_hash=hash_password(payload.password),
            created_at=now,
            updated_at=now,
            last_login_at=now,
        )
        self.db.add(user)
        try:
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            ) from exc
        await self.db.refresh(user)
        token = create_session_token(user.id, user.email, token_version=int(user.token_version or 0))
        return user, token

    async def authenticate_email_user(self, payload: AuthLoginRequest) -> Tuple[User, str]:
        email = payload.email.strip().lower()
        user = (await self.db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if user is None or not verify_password(payload.password, user.password_hash):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

        user.last_login_at = datetime.now(timezone.utc)
        await self.db.commit()
        await self.db.refresh(user)
        return user, create_session_token(user.id, user.email, token_version=int(user.token_version or 0))

    async def upsert_google_oauth_user(
        self,
        code: str,
        redirect_uri: str,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> Tuple[User, str]:
        settings = get_settings()
        if not settings.google_oauth_enabled:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Google OAuth is not configured on this server.",
            )

        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(timeout=15.0)
        try:
            token_res = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "code": code,
                    "client_id": settings.GOOGLE_OAUTH_CLIENT_ID,
                    "client_secret": settings.GOOGLE_OAUTH_CLIENT_SECRET,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
            )
            if token_res.status_code >= 400:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Google token exchange failed.")
            access_token = (token_res.json().get("access_token") or "").strip()
            if not access_token:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Google access token.")

            info_res = await client.get(
                "https://openidconnect.googleapis.com/v1/userinfo",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if info_res.status_code >= 400:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Could not fetch Google profile.")
            profile = info_res.json()
        finally:
            if owns_client:
                await client.aclose()

        google_sub = str(profile.get("sub") or "").strip()
        email = str(profile.get("email") or "").strip().lower()
        email_verified = bool(profile.get("email_verified"))
        name = str(profile.get("name") or email.split("@")[0] or "Google User").strip()[:120]
        avatar_url = str(profile.get("picture") or "").strip()[:500] or None

        if not google_sub or not email or not email_verified:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Verified Google email is required for sign-in.",
            )

        user = (await self.db.execute(select(User).where(User.google_sub == google_sub))).scalar_one_or_none()
        matched_by_email_only = False
        if user is None:
            user = (await self.db.execute(select(User).where(User.email == email))).scalar_one_or_none()
            matched_by_email_only = user is not None

        now = datetime.now(timezone.utc)
        if user is None:
            user = User(
                id=f"usr_{uuid.uuid4().hex[:14]}",
                email=email,
                name=name,
                google_sub=google_sub,
                avatar_url=avatar_url,
                created_at=now,
                updated_at=now,
                last_login_at=now,
            )
            self.db.add(user)
        else:
            # Invalidate unverified local password and revoke prior sessions when verified Google ownership
            # takes over an unlinked email-only account (prevents pre-OAuth account hijacking).
            if matched_by_email_only and user.google_sub is None and user.password_hash is not None:
                user.password_hash = None
                user.token_version = int(user.token_version or 0) + 1
            user.google_sub = user.google_sub or google_sub
            if avatar_url:
                user.avatar_url = avatar_url
            user.last_login_at = now

        try:
            await self.db.commit()
        except IntegrityError:
            await self.db.rollback()
            existing = (
                await self.db.execute(
                    select(User).where((User.google_sub == google_sub) | (User.email == email))
                )
            ).scalar_one_or_none()
            if existing is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Account conflict during Google sign-in. Please retry.",
                )
            user = existing
        await self.db.refresh(user)
        return user, create_session_token(user.id, user.email, token_version=int(user.token_version or 0))

    async def update_profile(self, user: User, payload: UserProfileUpdateRequest) -> User:
        name = payload.name.strip()
        if not name:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Display name cannot be empty.")
        pref_model = (payload.preferred_model or "").strip() or None
        if pref_model:
            from backend.app.models.registry import model_registry
            from backend.app.services.model_service import CustomModelService

            await CustomModelService.sync_from_db(self.db, user_id=user.id)
            spec = model_registry.get(pref_model)
            if spec is None or not spec.is_visible_to(user.id):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model '{pref_model}' is not registered.",
                )
        user.name = name[:120]
        user.about_me = payload.about_me.strip()[:2000]
        user.response_style = payload.response_style.strip()[:2000]
        user.preferred_model = pref_model
        user.routing_policy = payload.routing_policy
        user.updated_at = datetime.now(timezone.utc)
        await self.db.commit()
        await self.db.refresh(user)
        return user

    async def list_vault_keys(self, user_id: str) -> List[VaultKeyStatusItem]:
        rows = (
            await self.db.execute(select(UserProviderKey).where(UserProviderKey.user_id == user_id))
        ).scalars().all()
        by_provider = {r.provider: r for r in rows}
        items: List[VaultKeyStatusItem] = []
        for provider in _SUPPORTED_VAULT_PROVIDERS:
            row = by_provider.get(provider)
            items.append(
                VaultKeyStatusItem(
                    provider=provider,
                    configured=row is not None,
                    key_hint=row.key_hint if row else None,
                    updated_at=row.updated_at.isoformat() if row and row.updated_at else None,
                )
            )
        return items

    async def upsert_vault_keys(self, user_id: str, keys: Dict[str, str]) -> List[VaultKeyStatusItem]:
        now = datetime.now(timezone.utc)
        for provider, raw_val in keys.items():
            if provider not in _SUPPORTED_VAULT_PROVIDERS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Unsupported vault provider '{provider}'.",
                )
            cleaned = (raw_val or "").strip()
            if cleaned and (len(cleaned) > 512 or any(ord(c) < 32 or ord(c) == 127 for c in cleaned)):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid API key format for '{provider}'.",
                )
            existing = (
                await self.db.execute(
                    select(UserProviderKey).where(
                        UserProviderKey.user_id == user_id,
                        UserProviderKey.provider == provider,
                    )
                )
            ).scalar_one_or_none()
            if not cleaned:
                if existing is not None:
                    await self.db.delete(existing)
                continue

            cipher = encrypt_secret(cleaned)
            hint = mask_secret(cleaned)
            if existing is None:
                self.db.add(
                    UserProviderKey(
                        user_id=user_id,
                        provider=provider,
                        encrypted_key=cipher,
                        key_hint=hint,
                        updated_at=now,
                    )
                )
            else:
                existing.encrypted_key = cipher
                existing.key_hint = hint
                existing.updated_at = now

        await self.db.commit()
        return await self.list_vault_keys(user_id)

    async def delete_vault_key(self, user_id: str, provider: str) -> None:
        if provider not in _SUPPORTED_VAULT_PROVIDERS:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found.")
        await self.db.execute(
            delete(UserProviderKey).where(
                UserProviderKey.user_id == user_id,
                UserProviderKey.provider == provider,
            )
        )
        await self.db.commit()

    @staticmethod
    async def get_decrypted_vault_keys(db: AsyncSession, user_id: Optional[str]) -> Dict[str, str]:
        if not user_id:
            return {}
        rows = (
            await db.execute(select(UserProviderKey).where(UserProviderKey.user_id == user_id))
        ).scalars().all()
        decrypted: Dict[str, str] = {}
        for row in rows:
            plain = decrypt_secret(row.encrypted_key)
            if plain:
                decrypted[row.provider] = plain
        return decrypted
