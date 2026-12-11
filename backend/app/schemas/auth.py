import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]{2,}$")


def _normalize_valid_email(value: str) -> str:
    cleaned = (value or "").strip().lower()
    if len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address.")
    return cleaned


class AuthRegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    name: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        return _normalize_valid_email(v)


class AuthLoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        return _normalize_valid_email(v)


class UserProfileUpdateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    about_me: str = Field(default="", max_length=2000)
    response_style: str = Field(default="", max_length=2000)
    preferred_model: Optional[str] = Field(default=None, max_length=128)
    routing_policy: str = Field(default="balanced", pattern="^(balanced|cost_saver|speed_first|quality_max|local_first)$")


class UserProfileResponse(BaseModel):
    id: str
    email: str
    name: str
    avatar_url: Optional[str] = None
    about_me: str = ""
    response_style: str = ""
    preferred_model: Optional[str] = None
    routing_policy: str = "balanced"
    has_password: bool = True
    has_google: bool = False
    created_at: str


class VaultKeyStatusItem(BaseModel):
    provider: str
    configured: bool
    key_hint: Optional[str] = None
    updated_at: Optional[str] = None


class VaultKeysUpdateRequest(BaseModel):
    keys: Dict[str, str] = Field(default_factory=dict)


class AuthStateResponse(BaseModel):
    authenticated: bool
    user: Optional[UserProfileResponse] = None
    google_oauth_enabled: bool = False
    vault_keys: List[VaultKeyStatusItem] = Field(default_factory=list)
