import json

import httpx
import pytest

from backend.app.models.registry import model_registry
from backend.app.providers.local import LocalProvider, discover_local_models, validate_loopback_url
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.routing.engine import SmartRouter


@pytest.mark.asyncio
async def test_local_discovery_ollama_and_ssrf_guard():
    # Reject non-loopback custom local URLs
    with pytest.raises(ValueError):
        validate_loopback_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        validate_loopback_url("https://evil.example.com/v1")

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen2.5-coder:7b", "details": {"family": "qwen2", "parameter_size": "7B"}},
                        {"name": "llama3.2:3b", "details": {"family": "llama", "parameter_size": "3B"}},
                    ]
                },
            )
        return httpx.Response(404)

    probe_client = httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler))
    local_provider = LocalProvider(ollama_base_url="http://localhost:11434")
    try:
        discovered = await discover_local_models(
            local_provider,
            custom_url="http://localhost:11434",
            probe_client=probe_client,
        )
        assert len(discovered) == 2
        ids = {m.id for m in discovered}
        assert "local/qwen2.5-coder:7b" in ids
        assert "local/llama3.2:3b" in ids
        assert all(m.cost_per_1k_tokens == 0.0 for m in discovered)
    finally:
        await probe_client.aclose()
        await local_provider.aclose()
        model_registry.reset_defaults()


def test_google_openrouter_and_local_first_routing(make_client):
    client = make_client(GOOGLE_API_KEY="google-env-key", OPENROUTER_API_KEY="or-env-key")

    providers_res = client.get("/api/v1/models/providers")
    assert providers_res.status_code == 200
    status_map = {p["provider"]: p for p in providers_res.json()}
    assert set(status_map.keys()) == {"google", "groq", "openrouter", "huggingface", "local"}
    assert status_map["google"]["configured_on_server"] is True
    assert status_map["openrouter"]["configured_on_server"] is True
    assert status_map["groq"]["configured_on_server"] is False

    # Mock Google & OpenRouter HTTP transports
    google_calls = 0
    or_calls = 0

    def google_handler(request: httpx.Request) -> httpx.Response:
        nonlocal google_calls
        google_calls += 1
        assert request.headers["Authorization"] == "Bearer google-env-key"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Response from Gemini 3.8 Flash"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 12},
            },
        )

    def or_handler(request: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        assert request.headers["Authorization"] == "Bearer byok-or-override"
        assert request.headers["X-Title"] == "QChat LLM Gateway"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Response from OpenRouter"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="google-env-key",
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(google_handler)),
    )
    client.app.state.providers["openrouter"] = OpenAICompatibleProvider(
        provider_name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        api_key="or-env-key",
        env_var_name="OPENROUTER_API_KEY",
        extra_headers={"HTTP-Referer": "https://qchat.local", "X-Title": "QChat LLM Gateway"},
        client=httpx.AsyncClient(transport=httpx.MockTransport(or_handler)),
    )

    g_res = client.post(
        "/api/v1/routing/analyze",
        json={"prompt": "Say hi", "preferred_model": "google/gemini-3.8-flash"},
    )
    assert g_res.status_code == 200
    assert g_res.json()["response_text"] == "Response from Gemini 3.8 Flash"
    assert google_calls == 1

    # BYOK header overrides server key cleanly
    or_res = client.post(
        "/api/v1/routing/analyze",
        headers={"X-OpenRouter-Key": "byok-or-override"},
        json={"prompt": "Say hi", "preferred_model": "openrouter/openai/gpt-4o-mini"},
    )
    assert or_res.status_code == 200
    assert or_res.json()["response_text"] == "Response from OpenRouter"
    assert or_calls == 1


def test_custom_model_registration_local_execution_and_routing(client):
    # Register a custom local model pointing to localhost loopback
    create_res = client.post(
        "/api/v1/models/custom",
        json={
            "provider": "local",
            "model_id": "llama3.2:latest",
            "display_name": "My Local Llama 3.2",
            "tier": "capable",
            "base_url": "http://localhost:11434/v1",
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["id"] == "local/llama3.2:latest"
    assert created["is_custom"] is True
    assert created["cost_per_1k_tokens"] == 0.0

    # Verify SmartRouter with local_first policy chooses the local model
    plan = SmartRouter().analyze_prompt("Summarize this paragraph", routing_policy="local_first")
    assert plan.selected_model.id == "local/llama3.2:latest"

    # Mock local provider HTTP endpoint and invoke via API
    def local_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "llama3.2:latest"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Offline response from local Llama 3.2"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )

    client.app.state.providers["local"] = LocalProvider(
        client=httpx.AsyncClient(transport=httpx.MockTransport(local_handler)),
    )

    run_res = client.post(
        "/api/v1/routing/analyze",
        json={"prompt": "Hello offline", "routing_policy": "local_first"},
    )
    assert run_res.status_code == 200
    rdata = run_res.json()
    assert rdata["selected_model"] == "local/llama3.2:latest"
    assert rdata["estimated_cost"] == 0.0
    assert rdata["response_text"] == "Offline response from local Llama 3.2"

    # Non-loopback custom local URL rejected with 400
    bad_local = client.post(
        "/api/v1/models/custom",
        json={
            "provider": "local",
            "model_id": "bad-model",
            "base_url": "http://10.0.0.5:11434/v1",
        },
    )
    assert bad_local.status_code == 400

    # Delete custom model
    del_res = client.delete("/api/v1/models/custom/local/llama3.2:latest")
    assert del_res.status_code == 204


def test_provider_key_verification_and_error_extraction(make_client):
    client = make_client()

    # Unconfigured provider reports ok=False
    missing = client.post("/api/v1/models/providers/test", json={"provider": "google"})
    assert missing.status_code == 200
    assert missing.json()["ok"] is False

    def google_check_handler(request: httpx.Request) -> httpx.Response:
        token = request.headers.get("Authorization", "")
        if token == "Bearer valid-google-key":
            return httpx.Response(200, json={"data": [{"id": "gemini-3.8-flash"}]})
        return httpx.Response(401, json={"error": {"message": "API key not valid. Please pass a valid key."}})

    client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=None,
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(google_check_handler)),
    )

    bad = client.post(
        "/api/v1/models/providers/test",
        headers={"X-Google-Key": "bad-key"},
        json={"provider": "google"},
    )
    assert bad.status_code == 200
    assert bad.json()["ok"] is False
    assert "API key not valid" in bad.json()["message"]

    good = client.post(
        "/api/v1/models/providers/test",
        headers={"X-Google-Key": "valid-google-key"},
        json={"provider": "google"},
    )
    assert good.status_code == 200
    assert good.json()["ok"] is True
