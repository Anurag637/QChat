from typing import AsyncGenerator, Optional

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from backend.app.core.config import get_settings
from backend.app.db.models import Base

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def configure_database(database_url: Optional[str] = None) -> AsyncEngine:
    """Create or reconfigure the async SQLAlchemy engine and session maker."""
    global _engine, _session_factory
    settings = get_settings()
    url = database_url or settings.resolved_database_url
    _engine = create_async_engine(url, echo=settings.DEBUG, future=True)
    _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)
    return _engine


def get_engine() -> AsyncEngine:
    """Return the active AsyncEngine, initializing lazily if needed."""
    if _engine is None:
        return configure_database()
    return _engine


async def init_db(database_url: Optional[str] = None) -> None:
    """Initialize database schema."""
    engine = configure_database(database_url) if database_url or _engine is None else _engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db() -> None:
    """Dispose the database engine."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return active async session maker, initializing lazily if needed."""
    if _session_factory is None:
        configure_database()
    assert _session_factory is not None
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
