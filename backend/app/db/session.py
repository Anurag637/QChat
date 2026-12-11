import asyncio
import os
import weakref
from pathlib import Path
from typing import AsyncGenerator, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.core.config import get_settings
from backend.app.db.models import Base

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None
_configured_url: Optional[str] = None
_schema_ready_url: Optional[str] = None
_engine_loop_ref: Optional[weakref.ref[asyncio.AbstractEventLoop]] = None
_loop_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_loop_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _loop_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _loop_locks[loop] = lock
    return lock


def _prepare_engine_args(url: str) -> tuple[str, dict]:
    """Build SQLAlchemy async engine URL & kwargs safe for SQLite and serverless Postgres."""
    kwargs: dict = {}
    is_serverless = bool(os.environ.get("VERCEL"))

    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 15}
        if is_serverless:
            # NullPool ensures connections are never pooled across ephemeral serverless event loops
            kwargs["poolclass"] = NullPool
        sqlite_path = _extract_sqlite_file_path(url)
        if sqlite_path is not None:
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    elif url.startswith("postgresql+asyncpg://"):
        connect_args: dict = {}
        if is_serverless:
            kwargs["poolclass"] = NullPool
            connect_args["statement_cache_size"] = 0
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        ssl_mode = (query.pop("sslmode", [""])[0] or "").lower()
        if ssl_mode in ("require", "verify-ca", "verify-full"):
            connect_args["ssl"] = "require"
        if connect_args:
            kwargs["connect_args"] = connect_args
        clean_query = urlencode(query, doseq=True)
        url = urlunparse(parsed._replace(query=clean_query))

    return url, kwargs


def _extract_sqlite_file_path(url: str) -> Optional[Path]:
    if not url.startswith("sqlite"):
        return None
    if url in ("sqlite+aiosqlite://", "sqlite+aiosqlite:///:memory:", "sqlite:///:memory:"):
        return None
    parsed = urlparse(url)
    path_str = parsed.path or ""
    if not path_str:
        return None
    # SQLAlchemy sqlite:///relative vs sqlite:////absolute
    if path_str.startswith("/") and len(path_str) > 2 and path_str[2] == ":":
        path_str = path_str.lstrip("/")
    elif url.startswith("sqlite+aiosqlite:///") and not url.startswith("sqlite+aiosqlite:////"):
        path_str = path_str.lstrip("/")
    return Path(path_str)


def _current_loop_matches_engine() -> bool:
    if _engine_loop_ref is None:
        return True
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        return True
    recorded = _engine_loop_ref()
    return recorded is running and not running.is_closed()


def configure_database(database_url: Optional[str] = None) -> AsyncEngine:
    """Create or reconfigure the async SQLAlchemy engine and session maker."""
    global _engine, _session_factory, _configured_url, _schema_ready_url, _engine_loop_ref
    settings = get_settings()
    if _engine is not None:
        try:
            _engine.sync_engine.dispose()
        except Exception:
            pass
    raw_url = database_url or settings.resolved_database_url
    final_url, extra_kwargs = _prepare_engine_args(raw_url)
    _engine = create_async_engine(final_url, echo=settings.DEBUG, future=True, **extra_kwargs)
    _session_factory = async_sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)
    _configured_url = raw_url
    _schema_ready_url = None
    try:
        _engine_loop_ref = weakref.ref(asyncio.get_running_loop())
    except RuntimeError:
        _engine_loop_ref = None
    return _engine


def get_engine() -> AsyncEngine:
    """Return the active AsyncEngine, initializing lazily if needed."""
    if _engine is None:
        return configure_database()
    return _engine


async def _seed_initial_data() -> None:
    """Populate default prompt templates, built-in agents, and persisted custom models if empty."""
    assert _session_factory is not None
    from backend.app.agents.service import AgentService
    from backend.app.services.model_service import CustomModelService
    from backend.app.services.template_service import TemplateService

    async with _session_factory() as db:
        await TemplateService.seed_defaults(db)
        await AgentService.seed_defaults(db)
        await CustomModelService.load_from_db(db)


def _run_schema_migrations(sync_conn) -> None:
    """Apply safe additive column migrations to existing databases."""
    inspector = inspect(sync_conn)
    bool_false_default = "FALSE" if sync_conn.dialect.name == "postgresql" else "0"

    if inspector.has_table("inference_logs"):
        cols = {c["name"] for c in inspector.get_columns("inference_logs")}
        if "feedback" not in cols:
            sync_conn.execute(text("ALTER TABLE inference_logs ADD COLUMN feedback VARCHAR(16)"))
        if "user_id" not in cols:
            sync_conn.execute(text("ALTER TABLE inference_logs ADD COLUMN user_id VARCHAR(64)"))

    if inspector.has_table("chat_sessions"):
        cols = {c["name"] for c in inspector.get_columns("chat_sessions")}
        if "user_id" not in cols:
            sync_conn.execute(text("ALTER TABLE chat_sessions ADD COLUMN user_id VARCHAR(64)"))
        if "share_token" not in cols:
            sync_conn.execute(text("ALTER TABLE chat_sessions ADD COLUMN share_token VARCHAR(64)"))
        if "is_public" not in cols:
            sync_conn.execute(
                text(f"ALTER TABLE chat_sessions ADD COLUMN is_public BOOLEAN NOT NULL DEFAULT {bool_false_default}")
            )

    if inspector.has_table("prompt_templates"):
        cols = {c["name"] for c in inspector.get_columns("prompt_templates")}
        if "user_id" not in cols:
            sync_conn.execute(text("ALTER TABLE prompt_templates ADD COLUMN user_id VARCHAR(64)"))

    if inspector.has_table("custom_models"):
        cols = {c["name"] for c in inspector.get_columns("custom_models")}
        if "user_id" not in cols:
            sync_conn.execute(text("ALTER TABLE custom_models ADD COLUMN user_id VARCHAR(64)"))

    if inspector.has_table("agent_runs"):
        cols = {c["name"] for c in inspector.get_columns("agent_runs")}
        if "pending_tool_json" not in cols:
            sync_conn.execute(text("ALTER TABLE agent_runs ADD COLUMN pending_tool_json TEXT"))
        if "messages_json" not in cols:
            sync_conn.execute(text("ALTER TABLE agent_runs ADD COLUMN messages_json TEXT"))

    if inspector.has_table("agent_steps"):
        cols = {c["name"] for c in inspector.get_columns("agent_steps")}
        if "citations_json" not in cols:
            sync_conn.execute(text("ALTER TABLE agent_steps ADD COLUMN citations_json TEXT"))

    if inspector.has_table("users"):
        cols = {c["name"] for c in inspector.get_columns("users")}
        if "token_version" not in cols:
            sync_conn.execute(text("ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0"))

    if inspector.has_table("user_documents"):
        cols = {c["name"] for c in inspector.get_columns("user_documents")}
        if "raw_content" not in cols:
            sync_conn.execute(text("ALTER TABLE user_documents ADD COLUMN raw_content TEXT"))


async def ensure_schema_ready(database_url: Optional[str] = None) -> None:
    """Idempotently ensure DB tables exist, loop bindings are fresh, and defaults are seeded."""
    global _schema_ready_url
    target_url = database_url or get_settings().resolved_database_url

    need_reconfigure = (
        _engine is None
        or (database_url is not None and database_url != _configured_url)
        or _configured_url != target_url
        or not _current_loop_matches_engine()
    )
    if need_reconfigure:
        configure_database(target_url)

    sqlite_file = _extract_sqlite_file_path(target_url)
    file_missing = sqlite_file is not None and not sqlite_file.exists()

    if _schema_ready_url == _configured_url and _configured_url == target_url and not file_missing:
        return

    lock = _get_loop_lock()
    async with lock:
        sqlite_file = _extract_sqlite_file_path(target_url)
        file_missing = sqlite_file is not None and not sqlite_file.exists()
        if _schema_ready_url == _configured_url and _configured_url == target_url and not file_missing:
            return
        assert _engine is not None
        async with _engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(_run_schema_migrations)
        await _seed_initial_data()
        _schema_ready_url = _configured_url


async def init_db(database_url: Optional[str] = None) -> None:
    """Initialize database schema."""
    await ensure_schema_ready(database_url)


async def close_db() -> None:
    """Dispose the database engine."""
    global _engine, _session_factory, _configured_url, _schema_ready_url, _engine_loop_ref
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        _configured_url = None
        _schema_ready_url = None
        _engine_loop_ref = None


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return active async session maker, initializing lazily if needed."""
    if _session_factory is None or not _current_loop_matches_engine():
        configure_database()
    assert _session_factory is not None
    return _session_factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session after guaranteeing schema and loop compatibility."""
    await ensure_schema_ready()
    factory = get_session_factory()
    async with factory() as session:
        yield session
