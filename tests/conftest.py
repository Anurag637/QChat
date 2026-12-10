from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.main import create_app


@pytest.fixture
def make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Factory fixture creating an isolated TestClient backed by a temp SQLite DB."""
    created_clients: list[TestClient] = []

    def _factory(**env_overrides: str) -> TestClient:
        db_file = tmp_path / f"test_{len(created_clients)}.db"
        monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
        monkeypatch.setenv("REDIS_URL", "")
        monkeypatch.setenv("GOOGLE_API_KEY", "")
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setenv("GROQ_API_KEY", "")
        monkeypatch.setenv("OPENROUTER_API_KEY", "")
        monkeypatch.setenv("HUGGINGFACE_API_KEY", "")
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", "")
        monkeypatch.setenv("LOCAL_DISCOVERY_ON_STARTUP", "false")
        monkeypatch.setenv("API_KEY", "")
        monkeypatch.setenv("ALLOW_CLIENT_PROVIDER_KEYS", "true")
        monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
        monkeypatch.setenv("GUARDRAILS_MODE", "redact")
        monkeypatch.setenv("MAX_DAILY_BUDGET_USD", "")
        monkeypatch.setenv("SEMANTIC_CACHE_ENABLED", "true")
        monkeypatch.setenv("LOG_JSON", "false")

        for k, v in env_overrides.items():
            monkeypatch.setenv(k, v)

        get_settings.cache_clear()
        app = create_app()
        client = TestClient(app)
        client.__enter__()
        created_clients.append(client)
        return client

    yield _factory

    for client in reversed(created_clients):
        client.__exit__(None, None, None)
    get_settings.cache_clear()


@pytest.fixture
def client(make_client) -> Iterator[TestClient]:
    yield make_client()
