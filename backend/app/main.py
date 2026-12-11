import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path

mimetypes.add_type("application/manifest+json", ".webmanifest")

from typing import Optional

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_circuits, get_optional_current_user
from backend.app.api.openai_routes import openai_router
from backend.app.api.router import api_router
from backend.app.cache.store import close_cache, init_cache
from backend.app.core.config import get_settings
from backend.app.core.logging import generate_request_id, request_id_var, setup_logging
from backend.app.core.security import require_api_key
from backend.app.db.models import User
from backend.app.db.session import close_db, get_db, get_session_factory, init_db
from backend.app.models.registry import model_registry
from backend.app.providers.google import create_google_provider
from backend.app.providers.groq import create_groq_provider
from backend.app.providers.huggingface import create_huggingface_provider
from backend.app.providers.local import create_local_provider, discover_local_models
from backend.app.providers.openrouter import create_openrouter_provider
from backend.app.resilience.circuit_breaker import CircuitBreakerRegistry, CircuitState
from backend.app.resilience.rate_limiter import SlidingWindowRateLimiter
from backend.app.services.model_service import CustomModelService
from backend.app.services.provider_catalog import clear_catalog_cache

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging()
    clear_catalog_cache()
    model_registry.reset_defaults()
    await init_db()
    async with get_session_factory()() as db:
        await CustomModelService.load_from_db(db)
    await init_cache()

    local_provider = create_local_provider()
    app.state.providers = {
        "google": create_google_provider(),
        "groq": create_groq_provider(),
        "openrouter": create_openrouter_provider(),
        "huggingface": create_huggingface_provider(),
        "local": local_provider,
    }
    if settings.LOCAL_DISCOVERY_ON_STARTUP:
        await discover_local_models(local_provider)

    app.state.circuits = CircuitBreakerRegistry(
        failure_threshold=settings.CIRCUIT_FAILURE_THRESHOLD,
        recovery_timeout_seconds=settings.CIRCUIT_RECOVERY_SECONDS,
    )
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.RATE_LIMIT_REQUESTS,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
    )

    logger.info("QChat LLM Gateway v%s initialized.", settings.VERSION)
    try:
        yield
    finally:
        for provider in getattr(app.state, "providers", {}).values():
            await provider.aclose()
        await close_cache()
        await close_db()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.VERSION,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_and_security_headers(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or generate_request_id()
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"

        if not request.url.path.startswith(("/docs", "/redoc", "/openapi.json")):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; "
                "script-src 'self'; "
                "style-src 'self'; "
                "img-src 'self' data:; "
                "connect-src 'self'; "
                "object-src 'none'; "
                "base-uri 'none'; "
                "frame-ancestors 'none'; "
                "form-action 'self'"
            )
        if (
            request.url.path.startswith(
                (
                    "/api/v1/auth",
                    "/api/v1/sessions",
                    "/api/v1/agents",
                    "/api/v1/monitoring",
                    "/api/v1/models",
                    "/api/v1/templates",
                    "/metrics",
                )
            )
            and not request.url.path.startswith("/api/v1/sessions/public")
        ):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        detail = (
            "Internal server error."
            if settings.APP_ENV.lower() == "production"
            else f"Internal server error ({type(exc).__name__})."
        )
        return JSONResponse(status_code=500, content={"detail": detail})

    if settings.CORS_ORIGINS:
        allow_creds = "*" not in settings.CORS_ORIGINS
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.CORS_ORIGINS,
            allow_credentials=allow_creds,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=[
                "Content-Type",
                "Authorization",
                "X-API-Key",
                "X-Request-ID",
                "X-Google-Key",
                "X-Groq-Key",
                "X-OpenRouter-Key",
                "X-HF-Key",
            ],
        )

    app.include_router(api_router, prefix=settings.API_V1_PREFIX)
    app.include_router(openai_router)

    @app.get("/health")
    async def health_check():
        providers = getattr(app.state, "providers", {})
        live_providers = [name for name, p in providers.items() if p.is_live]
        circuits: CircuitBreakerRegistry | None = getattr(app.state, "circuits", None)
        open_circuits = (
            [mid for mid, snap in circuits.all_states().items() if snap.state == CircuitState.OPEN.value]
            if circuits
            else []
        )
        local_count = sum(1 for m in model_registry.list_models() if m.provider == "local")
        return {
            "status": "ok",
            "version": settings.VERSION,
            "is_serverless": bool(os.environ.get("VERCEL")),
            "database_ephemeral": bool(
                os.environ.get("VERCEL") and settings.resolved_database_url.startswith("sqlite")
            ),
            "auth_required": bool(settings.resolved_api_keys),
            "auth_secret_configured": settings.auth_secret_configured,
            "allow_client_keys": settings.ALLOW_CLIENT_PROVIDER_KEYS,
            "rate_limit_enabled": settings.RATE_LIMIT_ENABLED,
            "semantic_cache_enabled": settings.SEMANTIC_CACHE_ENABLED,
            "guardrails_mode": settings.GUARDRAILS_MODE,
            "live_providers": live_providers,
            "local_models_count": local_count,
            "open_circuits": open_circuits,
        }

    @app.get("/metrics")
    async def prometheus_metrics(
        request: Request,
        db: AsyncSession = Depends(get_db),
        _: str | None = Depends(require_api_key),
        user: Optional[User] = Depends(get_optional_current_user),
    ) -> Response:
        from backend.app.services.monitoring_service import MonitoringService

        content = await MonitoringService(
            db=db,
            circuits=get_circuits(request),
            user_id=user.id if user else None,
        ).prometheus_metrics()
        return Response(content=content, media_type="text/plain; version=0.0.4; charset=utf-8")

    # Serve single public/ directory locally (on Vercel, CDN serves public/ directly)
    if not os.environ.get("VERCEL"):
        public_dir = Path(__file__).resolve().parents[2] / "public"
        if public_dir.is_dir():
            app.mount("/", StaticFiles(directory=str(public_dir), html=True), name="public")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
