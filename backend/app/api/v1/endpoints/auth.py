import re
import time
from typing import List, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_optional_current_user, require_authenticated_user
from backend.app.cache.store import get_cache
from backend.app.core.config import get_settings
from backend.app.core.security import (
    create_oauth_state_token,
    decode_session_token,
    extract_session_token,
    verify_oauth_state_token,
)
from backend.app.db.models import User
from backend.app.db.session import get_db
from backend.app.resilience.rate_limiter import (
    check_login_lockout,
    clear_login_failures,
    enforce_auth_rate_limit,
    record_login_failure,
)
from backend.app.schemas.auth import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthStateResponse,
    UserProfileResponse,
    UserProfileUpdateRequest,
    VaultKeysUpdateRequest,
    VaultKeyStatusItem,
)
from backend.app.services.auth_service import AuthService

router = APIRouter()
_OAUTH_STATE_COOKIE = "qchat_oauth_state"


def _set_session_cookie(response: Response, request: Request, token: str) -> None:
    settings = get_settings()
    is_https = request.url.scheme == "https" or request.headers.get("X-Forwarded-Proto", "") == "https"
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def _clear_session_cookie(response: Response, request: Optional[Request] = None) -> None:
    is_https = bool(
        request and (request.url.scheme == "https" or request.headers.get("X-Forwarded-Proto", "") == "https")
    )
    response.delete_cookie(
        key=get_settings().SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_https,
    )


def _google_redirect_uri(request: Request) -> str:
    settings = get_settings()
    if settings.GOOGLE_OAUTH_REDIRECT_URI and settings.GOOGLE_OAUTH_REDIRECT_URI.strip():
        return settings.GOOGLE_OAUTH_REDIRECT_URI.strip()
    raw_proto = (request.headers.get("X-Forwarded-Proto") or request.url.scheme or "https").strip().lower()
    proto = raw_proto if raw_proto in ("http", "https") else request.url.scheme
    raw_host = (request.headers.get("Host") or request.url.netloc or "").strip()
    host = raw_host if re.fullmatch(r"[A-Za-z0-9.\-:]+", raw_host) else request.url.netloc
    return f"{proto}://{host}/api/v1/auth/google/callback"


@router.get("/me", response_model=AuthStateResponse)
async def auth_me(
    user: Optional[User] = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
) -> AuthStateResponse:
    settings = get_settings()
    if user is None:
        return AuthStateResponse(
            authenticated=False,
            user=None,
            google_oauth_enabled=settings.google_oauth_enabled,
            vault_keys=[],
        )
    svc = AuthService(db)
    return AuthStateResponse(
        authenticated=True,
        user=svc.to_profile_response(user),
        google_oauth_enabled=settings.google_oauth_enabled,
        vault_keys=await svc.list_vault_keys(user.id),
    )


@router.post(
    "/register",
    response_model=AuthStateResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
async def register(
    payload: AuthRegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthStateResponse:
    svc = AuthService(db)
    user, token = await svc.register_email_user(payload)
    _set_session_cookie(response, request, token)
    return AuthStateResponse(
        authenticated=True,
        user=svc.to_profile_response(user),
        google_oauth_enabled=get_settings().google_oauth_enabled,
        vault_keys=await svc.list_vault_keys(user.id),
    )


@router.post(
    "/login",
    response_model=AuthStateResponse,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
async def login(
    payload: AuthLoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthStateResponse:
    await check_login_lockout(request, payload.email)
    svc = AuthService(db)
    try:
        user, token = await svc.authenticate_email_user(payload)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            await record_login_failure(request, payload.email)
        raise
    await clear_login_failures(request, payload.email)
    _set_session_cookie(response, request, token)
    return AuthStateResponse(
        authenticated=True,
        user=svc.to_profile_response(user),
        google_oauth_enabled=get_settings().google_oauth_enabled,
        vault_keys=await svc.list_vault_keys(user.id),
    )


@router.post("/logout")
async def logout(request: Request, response: Response) -> dict:
    tok = extract_session_token(request)
    claims = decode_session_token(tok)
    if claims and claims.get("jti"):
        exp = float(claims.get("exp") or 0)
        ttl = max(60, int(exp - time.time())) if exp > time.time() else get_settings().SESSION_TTL_SECONDS
        cache = await get_cache()
        await cache.setex(f"revoked_jwt:{claims['jti']}", ttl, "1")
    _clear_session_cookie(response, request)
    return {"status": "logged_out"}


@router.patch(
    "/profile",
    response_model=UserProfileResponse,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
async def update_profile(
    payload: UserProfileUpdateRequest,
    user: User = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfileResponse:
    svc = AuthService(db)
    updated = await svc.update_profile(user, payload)
    return svc.to_profile_response(updated)


@router.get("/vault/keys", response_model=List[VaultKeyStatusItem])
async def list_vault_keys(
    user: User = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> List[VaultKeyStatusItem]:
    return await AuthService(db).list_vault_keys(user.id)


@router.put(
    "/vault/keys",
    response_model=List[VaultKeyStatusItem],
    dependencies=[Depends(enforce_auth_rate_limit)],
)
async def update_vault_keys(
    payload: VaultKeysUpdateRequest,
    user: User = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> List[VaultKeyStatusItem]:
    return await AuthService(db).upsert_vault_keys(user.id, payload.keys)


@router.delete(
    "/vault/keys/{provider}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(enforce_auth_rate_limit)],
)
async def delete_vault_key(
    provider: str,
    user: User = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    await AuthService(db).delete_vault_key(user.id, provider)


@router.get("/google/login", dependencies=[Depends(enforce_auth_rate_limit)])
async def google_oauth_login(request: Request):
    settings = get_settings()
    if not settings.google_oauth_enabled:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Google OAuth is not configured on this server (set GOOGLE_OAUTH_CLIENT_ID and GOOGLE_OAUTH_CLIENT_SECRET).",
        )
    state_token = create_oauth_state_token("/")
    params = urlencode(
        {
            "client_id": settings.GOOGLE_OAUTH_CLIENT_ID,
            "redirect_uri": _google_redirect_uri(request),
            "response_type": "code",
            "scope": "openid email profile",
            "access_type": "online",
            "prompt": "select_account",
            "state": state_token,
        }
    )
    redirect = RedirectResponse(url=f"https://accounts.google.com/o/oauth2/v2/auth?{params}", status_code=302)
    is_https = request.url.scheme == "https" or request.headers.get("X-Forwarded-Proto", "") == "https"
    redirect.set_cookie(
        key=_OAUTH_STATE_COOKIE,
        value=state_token,
        max_age=600,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )
    return redirect


@router.get("/google/callback", dependencies=[Depends(enforce_auth_rate_limit)])
async def google_oauth_callback(
    request: Request,
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    if error:
        return RedirectResponse(url=f"/?{urlencode({'auth_error': error})}", status_code=302)
    cookie_state = request.cookies.get(_OAUTH_STATE_COOKIE) or ""
    if not code or not state or state != cookie_state or verify_oauth_state_token(state) is None:
        return RedirectResponse(url="/?auth_error=invalid_oauth_state", status_code=302)

    oauth_client = getattr(request.app.state, "oauth_http_client", None)
    _, session_token = await AuthService(db).upsert_google_oauth_user(
        code=code,
        redirect_uri=_google_redirect_uri(request),
        http_client=oauth_client,
    )
    redirect = RedirectResponse(url="/", status_code=302)
    redirect.delete_cookie(key=_OAUTH_STATE_COOKIE, path="/")
    _set_session_cookie(redirect, request, session_token)
    return redirect
