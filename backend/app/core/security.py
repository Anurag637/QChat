import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, Optional

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Header, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from backend.app.core.config import get_settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = os.urandom(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )
    return f"scrypt${_b64u_encode(salt)}${_b64u_encode(derived)}"


def verify_password(password: str, stored_hash: Optional[str]) -> bool:
    """Verify a plaintext password against a stored scrypt hash."""
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    try:
        _, salt_b64, digest_b64 = stored_hash.split("$", 2)
        salt = _b64u_decode(salt_b64)
        expected = _b64u_decode(digest_b64)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=_SCRYPT_N,
            r=_SCRYPT_R,
            p=_SCRYPT_P,
            dklen=len(expected),
        )
        return secrets.compare_digest(derived, expected)
    except Exception:
        return False


def _sign_payload(payload: Dict[str, Any]) -> str:
    header = _b64u_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    body = _b64u_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{body}".encode("ascii")
    sig = hmac.new(get_settings().resolved_auth_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{body}.{_b64u_encode(sig)}"


def _verify_signed_payload(token: str) -> Optional[Dict[str, Any]]:
    if not token or token.count(".") != 2:
        return None
    try:
        header, body, sig_b64 = token.split(".", 2)
        signing_input = f"{header}.{body}".encode("ascii")
        expected_sig = hmac.new(
            get_settings().resolved_auth_secret.encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        if not secrets.compare_digest(_b64u_decode(sig_b64), expected_sig):
            return None
        payload = json.loads(_b64u_decode(body).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        exp = payload.get("exp")
        if exp is not None and time.time() > float(exp):
            return None
        return payload
    except Exception:
        return None


def create_session_token(
    user_id: str,
    email: str,
    ttl_seconds: Optional[int] = None,
    token_version: int = 0,
) -> str:
    """Create a signed HS256 session JWT for an authenticated user."""
    settings = get_settings()
    ttl = ttl_seconds if ttl_seconds is not None else settings.SESSION_TTL_SECONDS
    now = int(time.time())
    return _sign_payload(
        {
            "sub": user_id,
            "email": email,
            "typ": "session",
            "jti": secrets.token_urlsafe(12),
            "tv": int(token_version),
            "iat": now,
            "exp": now + ttl,
        }
    )


def decode_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Decode and verify a signed session token; returns claims or None."""
    if not token:
        return None
    payload = _verify_signed_payload(token.strip())
    if payload and payload.get("typ") == "session" and payload.get("sub"):
        return payload
    return None


def create_oauth_state_token(redirect_next: str = "/") -> str:
    """Generate a short-lived signed CSRF state token for OAuth login."""
    now = int(time.time())
    return _sign_payload(
        {"typ": "oauth_state", "nonce": secrets.token_urlsafe(12), "next": redirect_next, "exp": now + 600}
    )


def verify_oauth_state_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    payload = _verify_signed_payload(token.strip())
    if payload and payload.get("typ") == "oauth_state":
        return payload
    return None


def _vault_fernet() -> Fernet:
    key_material = hashlib.sha256(f"vault:{get_settings().resolved_auth_secret}".encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(key_material))


def encrypt_secret(plaintext: str) -> str:
    """Encrypt an upstream provider API key using Fernet authenticated encryption."""
    return _vault_fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str) -> Optional[str]:
    """Decrypt a stored encrypted API key; returns None if corrupted or wrong key."""
    if not ciphertext:
        return None
    try:
        return _vault_fernet().decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def mask_secret(raw: str) -> str:
    """Return a non-recoverable masked hint like 'AIza••••8f2a' for UI display."""
    clean = (raw or "").strip()
    if len(clean) <= 10:
        return "••••"
    return f"{clean[:4]}••••{clean[-4:]}"


def extract_session_token(request: Request) -> Optional[str]:
    """Read signed user session token from HttpOnly cookie (or Bearer token when API_KEY auth isn't active)."""
    cookie_name = get_settings().SESSION_COOKIE_NAME
    cookie_tok = (request.cookies.get(cookie_name) or "").strip()
    if cookie_tok:
        return cookie_tok
    if not get_settings().resolved_api_keys:
        auth = (request.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            cand = auth[7:].strip()
            if cand.count(".") == 2:
                return cand
    return None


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
