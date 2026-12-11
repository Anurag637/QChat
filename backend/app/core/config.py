import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
_EPHEMERAL_FALLBACK_AUTH_SECRET = secrets.token_urlsafe(48)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "QChat LLM Gateway"
    APP_ENV: str = "development"
    DEBUG: bool = False
    VERSION: str = "3.1.0"
    API_V1_PREFIX: str = "/api/v1"

    # Optional API key protection (single key or comma-separated multi-user keys). When unset, gateway runs in open demo mode.
    API_KEY: Optional[str] = None
    API_KEYS: Optional[str] = None
    ALLOW_CLIENT_PROVIDER_KEYS: bool = True

    # User Authentication, Sessions & Encrypted Cloud Vault
    AUTH_SECRET: Optional[str] = None
    SESSION_COOKIE_NAME: str = "qchat_session"
    SESSION_TTL_SECONDS: int = 1209600  # 14 days
    GOOGLE_OAUTH_CLIENT_ID: Optional[str] = None
    GOOGLE_OAUTH_CLIENT_SECRET: Optional[str] = None
    GOOGLE_OAUTH_REDIRECT_URI: Optional[str] = None

    # Upstream Cloud Provider API Keys (unset => simulated mock fallback unless BYOK header supplied)
    GOOGLE_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None
    HUGGINGFACE_API_KEY: Optional[str] = None

    # Local Downloaded Models (Ollama, LM Studio, llama.cpp, vLLM, Jan)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LOCAL_LLM_BASE_URL: Optional[str] = None
    LOCAL_LLM_API_KEY: str = "local"
    LOCAL_DISCOVERY_ON_STARTUP: bool = False

    # Persistence & cache
    DATABASE_URL: Optional[str] = None
    REDIS_URL: Optional[str] = None
    CACHE_TTL_SECONDS: int = 3600
    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.86

    # Resilience, Guardrails & Budget
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    CIRCUIT_FAILURE_THRESHOLD: int = 3
    CIRCUIT_RECOVERY_SECONDS: float = 30.0
    DEFAULT_ROUTING_POLICY: str = "balanced"
    GUARDRAILS_MODE: str = "redact"  # off | audit | redact | block
    MAX_DAILY_BUDGET_USD: Optional[float] = None

    # Security / CORS
    CORS_ORIGINS: List[str] = []

    # Inference defaults
    MAX_TOKENS_DEFAULT: int = 1024
    MAX_TOKENS_LIMIT: int = 8192
    PROVIDER_TIMEOUT_SECONDS: float = 30.0

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = True

    @field_validator("MAX_DAILY_BUDGET_USD", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def resolved_api_keys(self) -> List[str]:
        keys: List[str] = []
        if self.API_KEY and self.API_KEY.strip():
            keys.append(self.API_KEY.strip())
        if self.API_KEYS:
            for item in self.API_KEYS.split(","):
                cleaned = item.strip()
                if cleaned and cleaned not in keys:
                    keys.append(cleaned)
        return keys

    @property
    def resolved_google_api_key(self) -> Optional[str]:
        return (self.GOOGLE_API_KEY or self.GEMINI_API_KEY or "").strip() or None

    @property
    def auth_secret_configured(self) -> bool:
        return bool((self.AUTH_SECRET or "").strip())

    @property
    def resolved_auth_secret(self) -> str:
        raw = (self.AUTH_SECRET or "").strip()
        if raw:
            return raw
        return _EPHEMERAL_FALLBACK_AUTH_SECRET

    @property
    def google_oauth_enabled(self) -> bool:
        return bool((self.GOOGLE_OAUTH_CLIENT_ID or "").strip() and (self.GOOGLE_OAUTH_CLIENT_SECRET or "").strip())

    @property
    def resolved_database_url(self) -> str:
        raw = (
            self.DATABASE_URL
            or os.environ.get("POSTGRES_URL")
            or os.environ.get("POSTGRES_PRISMA_URL")
            or ""
        ).strip()
        if raw:
            if raw.startswith("postgres://"):
                raw = "postgresql+asyncpg://" + raw[len("postgres://"):]
            elif raw.startswith("postgresql://") and "+asyncpg" not in raw:
                raw = "postgresql+asyncpg://" + raw[len("postgresql://"):]
            return raw
        if os.environ.get("VERCEL"):
            return "sqlite+aiosqlite:////tmp/qchat.db"
        return "sqlite+aiosqlite:///./qchat.db"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
