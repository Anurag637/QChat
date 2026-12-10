import asyncio
from typing import AsyncGenerator, Optional

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from backend.app.core.config import get_settings
from backend.app.db.models import Base

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None
_configured_url: Optional[str] = None
_schema_ready_url: Optional[str] = None
_init_lock = asyncio.Lock()


def configure_database(database_url: Optional[str] = None) -> AsyncEngine:
    """Create or reconfigure the async SQLAlchemy engine and session maker."""
    global _engine, _session_factory, _configured_url, _schema_ready_url
    settings = get_settings()
    url = database_url or settings.resolved_database_url
    _engine = create_async_engine(url, echo=settings.DEBUG, future=True)
    _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)
    _configured_url = url
    _schema_ready_url = None
    return _engine


def get_engine() -> AsyncEngine:
    """Return the active AsyncEngine, initializing lazily if needed."""
    if _engine is None:
        return configure_database()
    return _engine


async def _seed_initial_data() -> None:
    """Populate default prompt templates and persisted custom models if empty."""
    assert _session_factory is not None
    from backend.app.services.model_service import CustomModelService
    from backend.app.services.template_service import TemplateService

    async with _session_factory() as db:
        await TemplateService.seed_defaults(db)
        await CustomModelService.load_from_db(db)


async def ensure_schema_ready(database_url: Optional[str] = None) -> None:
    """Idempotently ensure DB tables exist and defaults are seeded (handles skipped ASGI lifespan on serverless)."""
    global _schema_ready_url
    target_url = database_url or _configured_url or get_settings().resolved_database_url
    if _engine is None or database_url:
        configure_database(database_url)
    assert _engine is not None

    if _schema_ready_url == _configured_url and _configured_url == target_url:
        return

    async with _init_lock:
        if _schema_ready_url == _configured_url and _configured_url is not None:
            return
        async with _engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await _seed_initial_data()
        _schema_ready_url = _configured_url


async def init_db(database_url: Optional[str] = None) -> None:
    """Initialize database schema."""
    await ensure_schema_ready(database_url)


async def close_db() -> None:
    """Dispose the database engine."""
    global _engine, _session_factory, _configured_url, _schema_ready_url
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        _configured_url = None
        _schema_ready_url = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return active async session maker, initializing lazily if needed."""
    if _session_factory is None:
        configure_database()
    assert _session_factory is not None
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session after guaranteeing schema initialization."""
    await ensure_schema_ready()
    factory = get_session_factory()
    async with factory() as session:
        yield session
