import secrets
from typing import Optional

from fastapi import Header, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from backend.app.core.config import get_settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(
    api_key: Optional[str] = Security(_api_key_header),
    authorization: Optional[str] = Header(default=None),
) -> Optional[str]:
    """
    Enforce authentication when Settings.API_KEY or API_KEYS is configured.
    Accepts either `X-API-Key: <key>` or OpenAI-style `Authorization: Bearer <key>`.
    """
    allowed = get_settings().resolved_api_keys
    if not allowed:
        return None

    token = (api_key or "").strip()
    if not token and authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key or Bearer token.",
        )

    matched = False
    for candidate in allowed:
        if secrets.compare_digest(token, candidate):
            matched = True
    if not matched:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )

    return token
