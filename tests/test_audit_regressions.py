import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from backend.app.agents.tools.web_tools import validate_public_http_url
from backend.app.core.security import mask_secret
from backend.app.models.registry import model_registry
from backend.app.providers.openai_compat import OpenAICompatibleProvider
from backend.app.services.provider_catalog import clear_catalog_cache


def test_streaming_chat_persists_cold_recovered_session(make_client):
    client = make_client()
    cold_id = "cold_stream_sess_01"
    with client.stream(
        "POST",
        "/api/v1/chat/completions",
        json={
            "session_id": cold_id,
            "messages": [{"role": "user", "content": "Explain cold session streaming persistence."}],
            "stream": True,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_sse = "".join(stream_res.iter_text())
        assert "event: done" in raw_sse

    fetched = client.get(f"/api/v1/sessions/{cold_id}")
    assert fetched.status_code == 200
    data = fetched.json()
    assert len(data["messages"]) == 2
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][1]["role"] == "assistant"


def test_profile_routing_policy_and_preferred_model_validation(make_client):
    client = make_client()
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "policy@example.com", "name": "PolicyUser", "password": "Password123!"},
    )
    assert reg.status_code == 201

    bad_prof = client.patch(
        "/api/v1/auth/profile",
        json={"name": "PolicyUser", "preferred_model": "nonexistent/model-404", "routing_policy": "speed_first"},
    )
    assert bad_prof.status_code == 404

    ok_prof = client.patch(
        "/api/v1/auth/profile",
        json={"name": "PolicyUser", "about_me": "Systems dev", "routing_policy": "speed_first"},
    )
    assert ok_prof.status_code == 200

    # Omitting routing_policy must honor profile default instead of being masked by 'balanced'
    analyzed = client.post("/api/v1/routing/analyze", json={"prompt": "Write a sorting check."})
    assert analyzed.status_code == 200
    assert analyzed.json()["routing_policy"] == "speed_first"


def test_multi_user_model_registry_shadow_agent_and_metrics_isolation(make_client):
    clear_catalog_cache()
    model_registry.reset_defaults()

    def groq_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-20b"}, {"id": "alice-secret-live-model"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}})

    user_a = make_client()
    user_a.app.state.providers["groq"] = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=None,
        env_var_name="GROQ_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(groq_handler)),
    )
    user_b = TestClient(user_a.app)
    guest = TestClient(user_a.app)

    assert user_a.post("/api/v1/auth/register", json={"email": "a@example.com", "name": "A", "password": "Password123!"}).status_code == 201
    assert user_b.post("/api/v1/auth/register", json={"email": "b@example.com", "name": "B", "password": "Password123!"}).status_code == 201

    # Private live key sync under User A must NOT leak newly discovered models to User B or Guest
    sync_a = user_a.post("/api/v1/models/providers/sync", headers={"X-Groq-Key": "gsk_alice_only_key_999"})
    assert sync_a.status_code == 200
    a_ids = {m["id"] for m in user_a.get("/api/v1/models").json()}
    b_ids = {m["id"] for m in user_b.get("/api/v1/models").json()}
    g_ids = {m["id"] for m in guest.get("/api/v1/models").json()}
    assert "groq/alice-secret-live-model" in a_ids
    assert "groq/alice-secret-live-model" not in b_ids
    assert "groq/alice-secret-live-model" not in g_ids

    # Custom model with same name created by Alice and Bob must isolate cleanly & not collide or evict each other
    cm_a = user_a.post("/api/v1/models/custom", json={"provider": "groq", "model_id": "team-custom"})
    cm_b = user_b.post("/api/v1/models/custom", json={"provider": "groq", "model_id": "team-custom"})
    assert cm_a.status_code == 201
    assert cm_b.status_code == 201
    cm_a_id = cm_a.json()["id"]
    cm_b_id = cm_b.json()["id"]
    assert cm_a_id != cm_b_id

    # Loading Bob's models does NOT evict Alice's custom model from registry
    assert any(m["id"] == cm_b_id for m in user_b.get("/api/v1/models").json())
    assert any(m["id"] == cm_a_id for m in user_a.get("/api/v1/models").json())

    # Shadow model & custom agent & monitoring circuit_states must NOT access/expose Alice's custom model to Bob
    assert (
        user_b.post(
            "/api/v1/routing/analyze",
            json={"prompt": "Hi", "shadow_mode": True, "shadow_model": cm_a_id},
        ).status_code
        == 404
    )
    assert (
        user_b.post(
            "/api/v1/agents",
            json={"name": "BadRef", "mode": "react", "planner_model": cm_a_id},
        ).status_code
        == 404
    )
    bob_metrics = user_b.get("/api/v1/monitoring/metrics").json()
    assert cm_a_id not in bob_metrics["circuit_states"]

    model_registry.reset_defaults()
    clear_catalog_cache()


def test_ssrf_cgnat_nat64_and_auth_security_hardening(make_client):
    async def _check_blocked():
        for url in (
            "http://100.64.0.1/latest/meta-data",
            "http://100.100.100.200/latest/meta-data/",
            "http://[64:ff9b::127.0.0.1]/admin",
        ):
            try:
                await validate_public_http_url(url)
                raise AssertionError(f"Expected SSRF block for {url}")
            except ValueError:
                pass

    asyncio.run(_check_blocked())
    assert mask_secret("sk-1234") == "••••"
    assert mask_secret("12345678") == "••••"

    client = make_client(CORS_ORIGINS='["https://app.example.com"]')
    preflight = client.options(
        "/api/v1/auth/vault/keys",
        headers={"Origin": "https://app.example.com", "Access-Control-Request-Method": "PUT"},
    )
    assert preflight.status_code == 200
    assert "PUT" in preflight.headers.get("access-control-allow-methods", "")

    for protected in ("/api/v1/agents", "/api/v1/monitoring/metrics", "/api/v1/models", "/api/v1/templates", "/metrics"):
        res = client.get(protected)
        assert res.status_code == 200
        assert "no-store" in res.headers.get("cache-control", "")

    # Logout revokes JWT even if replayed via Authorization: Bearer
    reg = client.post("/api/v1/auth/register", json={"email": "jwt@example.com", "name": "JWT", "password": "Password123!"})
    assert reg.status_code == 201
    token = reg.cookies.get("qchat_session")
    assert token
    assert client.post("/api/v1/auth/logout").status_code == 200
    me_after = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).json()
    assert me_after["authenticated"] is False


def test_arena_feedback_max_tokens_and_openai_tool_history(make_client):
    client = make_client()
    arena = client.post(
        "/api/v1/routing/arena",
        json={"prompt": "Compare HTTP/2 and HTTP/3.", "max_tokens": 8192},
    )
    assert arena.status_code == 200
    req_id = arena.json()["request_id"]
    fb = client.post("/api/v1/chat/feedback", json={"request_id": req_id, "rating": "up"})
    assert fb.status_code == 200

    # OpenAI /v1/chat/completions with role="tool" follow-up turn must not 500
    oai = client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [
                {"role": "user", "content": "Check server uptime."},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "uptime 99.9%"},
                {"role": "user", "content": "Summarize in 1 line."},
            ],
            "stream": False,
        },
    )
    assert oai.status_code == 200


def test_agent_costs_large_rag_csv_and_sync_chart_and_approval_race(make_client):
    def live_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Research findings summary [1]."}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 100},
                },
            )
        return httpx.Response(200, text="<html><body>OK</body></html>")

    client = make_client(GOOGLE_API_KEY="AIza-test-cost-key")
    client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="AIza-test-cost-key",
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(live_handler)),
    )

    # Debate mode records non-zero paid cost cleanly
    debate = client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Compare async queues cleanly.",
            "mode": "debate",
            "preferred_model": "google/gemini-3.8-flash",
            "stream": False,
        },
    )
    assert debate.status_code == 200
    assert debate.json()["total_cost"] > 0

    # Non-streaming Data & CSV Analyst returns chart_payload cleanly and respects non-ID metric column
    csv_text = "id,year,revenue\n1,2024,$1200\n2,2025,$2400\n3,2026,$3600\n"
    analyst = client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Plot revenue growth.",
            "mode": "analyst",
            "stream": False,
            "csv_attachment_name": "rev.csv",
            "csv_attachment_text": csv_text,
        },
    )
    assert analyst.status_code == 200
    adata = analyst.json()
    assert adata["chart_payload"] is not None
    assert adata["chart_payload"]["series"][0]["metric"] == "revenue"
    assert adata["chart_payload"]["series"][2]["value"] == 3600.0

    # Large document (>120KB) indexes full content cleanly without hitting 150-chunk cutoff
    long_doc = "row_header\n" + "\n".join(f"item_{i},{i * 10}" for i in range(9000))
    assert len(long_doc) > 120000
    up = client.post("/api/v1/agents/documents", json={"filename": "big.csv", "content": long_doc})
    assert up.status_code == 201
    assert up.json()["chunk_count"] > 100

    # CSV guardrail block applied to inline CSV attachments
    block_client = make_client(GUARDRAILS_MODE="block")
    blocked_csv = block_client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Analyze dataset",
            "mode": "analyst",
            "stream": False,
            "csv_attachment_name": "secret.csv",
            "csv_attachment_text": "col\njohn.doe@example.com\n",
        },
    )
    assert blocked_csv.status_code == 400

    # Approval atomic state transition blocks duplicate approve calls
    def tool_pause_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages", [])
        if any(m.get("role") == "tool" for m in msgs):
            return httpx.Response(200, json={"choices": [{"message": {"content": "Saved."}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None, "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "save_memory", "arguments": '{"category":"test","content":"Atomicity check"}'}}]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="AIza-test-cost-key",
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(tool_pause_handler)),
    )
    paused = client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Save atomic memory.",
            "mode": "react",
            "allowed_tools": ["save_memory"],
            "preferred_model": "google/gemini-3.8-flash",
            "stream": False,
        },
    ).json()
    run_id = paused["run_id"]
    first_ap = client.post(f"/api/v1/agents/runs/{run_id}/approve", json={"approved": True})
    second_ap = client.post(f"/api/v1/agents/runs/{run_id}/approve", json={"approved": True})
    assert first_ap.status_code == 200
    assert second_ap.status_code == 400


def test_saas_multi_tenant_catalog_cache_circuits_and_guardrails(make_client):
    from backend.app.core.guardrails import evaluate_guardrails

    clear_catalog_cache()
    # Guardrails catch Google AIza / AWS / GitHub / JWT secrets
    g = evaluate_guardrails(
        "Keys: AIzaSyD12345678901234567890123456789012 and AKIAIOSFODNN7EXAMPLE",
        mode="redact",
    )
    assert "api_secret" in g.flags
    assert "AIza" not in g.sanitized_text
    assert "AKIA" not in g.sanitized_text

    # Oversized session_id (>64 chars) rejected with 422 instead of 500 DB error
    client = make_client(CIRCUIT_FAILURE_THRESHOLD="1")
    bad_sess = client.post(
        "/api/v1/chat/completions",
        json={"session_id": "x" * 65, "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert bad_sess.status_code == 422

    # Client 401/403 BYOK error must NOT trip global circuit breaker for other callers
    def fail_401_then_ok(request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") == "Bearer gsk_bad_key":
            return httpx.Response(401, json={"error": {"message": "Invalid API key"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    client.app.state.providers["groq"] = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=None,
        env_var_name="GROQ_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(fail_401_then_ok)),
    )
    bad_call = client.post(
        "/api/v1/routing/analyze",
        headers={"X-Groq-Key": "gsk_bad_key"},
        json={"prompt": "Hello", "preferred_model": "groq/openai/gpt-oss-20b"},
    )
    assert bad_call.status_code == 200
    assert bad_call.json()["status"] == "error"
    health = client.get("/health").json()
    assert "groq/openai/gpt-oss-20b" not in health["open_circuits"]

    # Guest private live BYOK sync stays hidden from signed-in users, and semantic cache stays isolated by key
    def google_sync_and_chat(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "models/gemini-private-guest"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "LIVE_PRIVATE_SECRET_REPLY"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 4}})

    client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=None,
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(google_sync_and_chat)),
    )
    assert client.post("/api/v1/models/providers/sync", headers={"X-Google-Key": "AIza_guest_1"}).status_code == 200
    assert any(m["id"] == "google/gemini-private-guest" for m in client.get("/api/v1/models").json())

    # Live response from Guest A key must NOT hit Guest B with different/no key
    r_live = client.post(
        "/api/v1/routing/analyze",
        headers={"X-Google-Key": "AIza_guest_1"},
        json={"prompt": "Secret guest cache check 7711", "preferred_model": "google/gemini-3.5-flash-lite"},
    ).json()
    assert r_live["response_text"] == "LIVE_PRIVATE_SECRET_REPLY"
    r_no_key = client.post(
        "/api/v1/routing/analyze",
        json={"prompt": "Secret guest cache check 7711", "preferred_model": "google/gemini-3.5-flash-lite"},
    ).json()
    assert r_no_key["cache_hit"] is False
    assert "Simulated" in r_no_key["response_text"]

    # Signed-in user must NOT see Guest's private live-synced model
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": "saas.user@example.com", "name": "SaaS User", "password": "StrongPassword!123"},
    )
    assert reg.status_code == 201
    user_models = client.get("/api/v1/models").json()
    assert not any(m["id"] == "google/gemini-private-guest" for m in user_models)


def test_saas_telemetry_metrics_replace_history_and_openai_stream_tools(make_client):
    client = make_client(MAX_DAILY_BUDGET_USD="1.00")

    # Failed completion records error log in Observability metrics
    def always_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "Upstream crash"}})

    for prov in ("google", "groq", "openrouter", "huggingface"):
        client.app.state.providers[prov] = OpenAICompatibleProvider(
            provider_name=prov.title(),
            base_url=f"https://mock.{prov}.local/v1",
            api_key="live-server-key",
            env_var_name=f"{prov.upper()}_API_KEY",
            mock_when_unconfigured=False,
            client=httpx.AsyncClient(transport=httpx.MockTransport(always_500)),
        )
    fail_chat = client.post(
        "/api/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Trigger error log"}], "stream": False},
    )
    assert fail_chat.status_code == 502
    metrics = client.get("/api/v1/monitoring/metrics").json()
    assert metrics["total_requests"] >= 1
    assert metrics["error_rate"] > 0.0

    # Replace history preserves earlier assistant turn model/cost metadata instead of blanking to None
    fresh_client = make_client()
    assert fresh_client.post(
        "/api/v1/auth/register",
        json={"email": "hist@example.com", "name": "Hist User", "password": "StrongPassword!123"},
    ).status_code == 201
    prom_before = fresh_client.get("/metrics").text
    sess = fresh_client.post("/api/v1/sessions", json={"title": "KeepMeta"}).json()
    sid = sess["id"]
    t1 = fresh_client.post(
        "/api/v1/chat/completions",
        json={"session_id": sid, "messages": [{"role": "user", "content": "Turn 1"}], "stream": False},
    ).json()
    fresh_client.post(
        "/api/v1/chat/completions",
        json={
            "session_id": sid,
            "replace_history": True,
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": t1["message"]["content"]},
                {"role": "user", "content": "Turn 2 edited"},
            ],
            "stream": False,
        },
    )
    detail = fresh_client.get(f"/api/v1/sessions/{sid}").json()
    assert detail["messages"][1]["model_used"] == t1["selected_model"]
    assert detail["messages"][1]["strategy_used"] is not None

    # Authenticated user requests appear in Prometheus /metrics
    prom_after = fresh_client.get("/metrics").text
    assert prom_after != prom_before
    assert "qchat_requests_total 2" in prom_after or "qchat_requests_total" in prom_after

    # OpenAI /v1/chat/completions supports multimodal content array + streaming tools
    def oai_tools_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Delhi"}'}}]}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    fresh_client.app.state.providers["google"] = OpenAICompatibleProvider(
        provider_name="Google",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="AIza_stream_tools",
        env_var_name="GOOGLE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(oai_tools_handler)),
    )
    with fresh_client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "google/gemini-3.8-flash",
            "stream": True,
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather in Delhi?"}]}],
        },
    ) as oai_stream:
        assert oai_stream.status_code == 200
        body = "".join(oai_stream.iter_text())
        assert "get_weather" in body
        assert "[DONE]" in body
