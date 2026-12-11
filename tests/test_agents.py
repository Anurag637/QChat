import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.agents.tools.calculator import safe_eval_math
from backend.app.agents.tools.web_tools import WebFetchTool, validate_public_http_url
from backend.app.agents.tools.base import AgentContext
from backend.app.providers.openai_compat import OpenAICompatibleProvider


def test_agents_builtin_list_custom_crud_and_isolation(make_client):
    user_a = make_client(AUTH_SECRET="agent-test-secret")
    user_b = TestClient(user_a.app)

    user_a.post(
        "/api/v1/auth/register",
        json={"email": "agent_a@example.com", "name": "AgentA", "password": "Password123!"},
    )
    user_b.post(
        "/api/v1/auth/register",
        json={"email": "agent_b@example.com", "name": "AgentB", "password": "Password123!"},
    )

    tools = user_a.get("/api/v1/agents/tools").json()
    tool_names = {t["name"] for t in tools}
    assert {"web_search", "web_fetch", "calculator", "csv_analyze", "rag_search", "save_memory"}.issubset(tool_names)

    builtins = user_a.get("/api/v1/agents").json()
    builtin_ids = {a["id"] for a in builtins if a["is_builtin"]}
    assert {
        "builtin-agent-react",
        "builtin-agent-research",
        "builtin-agent-debate",
        "builtin-agent-analyst",
    }.issubset(builtin_ids)

    # Cannot delete built-in agent
    assert user_a.delete("/api/v1/agents/builtin-agent-react").status_code == 404

    created = user_a.post(
        "/api/v1/agents",
        json={
            "name": "Alice Security Reviewer",
            "mode": "react",
            "description": "Audits Python APIs",
            "system_prompt": "Always check authentication and SSRF.",
            "allowed_tools": ["calculator", "rag_search"],
            "max_steps": 4,
        },
    )
    assert created.status_code == 201
    agt_id = created.json()["id"]

    # Bob cannot see or delete Alice's custom agent
    assert not any(a["id"] == agt_id for a in user_b.get("/api/v1/agents").json())
    assert user_b.delete(f"/api/v1/agents/{agt_id}").status_code == 404

    assert user_a.delete(f"/api/v1/agents/{agt_id}").status_code == 204


def test_react_agent_native_tool_calling_and_json_fallback(make_client):
    turn_counter = {"n": 0}

    def groq_tool_transport(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-20b"}]})
        turn_counter["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if turn_counter["n"] == 1:
            assert body.get("tools")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_calc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "calculator",
                                            "arguments": json.dumps({"expression": "(25 * 4) + 18"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
        assert tool_msgs and "118" in tool_msgs[-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "The computed answer is 118."}}],
                "usage": {"prompt_tokens": 35, "completion_tokens": 8},
            },
        )

    hf_calls = {"n": 0}

    def hf_fallback_transport(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]})
        hf_calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools"):
            return httpx.Response(400, json={"error": {"message": "tools parameter is not supported"}})
        if hf_calls["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"tool": "calculator", "args": {"expression": "6 * 7"}}',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 12},
                },
            )
        assert any("42" in str(m.get("content", "")) for m in body["messages"] if m.get("role") == "tool")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Fallback ReAct computed 42."}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 7},
            },
        )

    client = make_client(GROQ_API_KEY="grq-test", HUGGINGFACE_API_KEY="hf-test")
    client.app.state.providers["groq"] = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="grq-test",
        env_var_name="GROQ_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(groq_tool_transport)),
    )
    client.app.state.providers["huggingface"] = OpenAICompatibleProvider(
        provider_name="HuggingFace",
        base_url="https://router.huggingface.co/v1",
        api_key="hf-test",
        env_var_name="HUGGINGFACE_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(hf_fallback_transport)),
    )

    res = client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Compute (25 * 4) + 18",
            "mode": "react",
            "preferred_model": "groq/openai/gpt-oss-20b",
            "stream": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
    assert "118" in data["final_answer"]
    assert any(s["tool_name"] == "calculator" and s["step_type"] == "tool_result" for s in data["steps"])

    # JSON ReAct fallback when model returns 400 on native `tools`
    res_hf = client.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Compute 6 * 7",
            "mode": "react",
            "preferred_model": "Qwen/Qwen3.8-27B",
            "stream": False,
        },
    )
    assert res_hf.status_code == 200
    hf_data = res_hf.json()
    assert "42" in hf_data["final_answer"]


def test_agent_human_in_the_loop_approval_pause_and_resume(make_client):
    calls = {"n": 0}

    def approval_transport(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls["n"] in (1, 3):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_mem_{calls['n']}",
                                        "type": "function",
                                        "function": {
                                            "name": "save_memory",
                                            "arguments": json.dumps(
                                                {"category": "stack", "content": "Uses FastAPI and Postgres"}
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        tool_msg = next((m for m in reversed(body["messages"]) if m.get("role") == "tool"), {})
        content = f"Processed: {tool_msg.get('content', '')}"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})

    user_a = make_client(GROQ_API_KEY="grq-key", AUTH_SECRET="approval-secret")
    user_a.app.state.providers["groq"] = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="grq-key",
        env_var_name="GROQ_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(approval_transport)),
    )
    user_b = TestClient(user_a.app)

    user_a.post(
        "/api/v1/auth/register",
        json={"email": "alice_hitl@example.com", "name": "Alice", "password": "Password123!"},
    )
    user_b.post(
        "/api/v1/auth/register",
        json={"email": "bob_hitl@example.com", "name": "Bob", "password": "Password123!"},
    )

    paused = user_a.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Remember my stack is FastAPI and Postgres",
            "mode": "react",
            "preferred_model": "groq/openai/gpt-oss-20b",
            "allowed_tools": ["save_memory"],
            "stream": False,
        },
    )
    assert paused.status_code == 200
    pdata = paused.json()
    assert pdata["status"] == "awaiting_approval"
    assert pdata["pending_approval"]["tool_name"] == "save_memory"
    assert user_a.get("/api/v1/agents/memories").json() == []

    # Bob cannot approve or view Alice's paused run
    assert user_b.get(f"/api/v1/agents/runs/{pdata['run_id']}").status_code == 404
    assert user_b.post(f"/api/v1/agents/runs/{pdata['run_id']}/approve", json={"approved": True}).status_code == 404

    # Alice approves -> tool executes & saves memory cleanly
    resumed = user_a.post(
        f"/api/v1/agents/runs/{pdata['run_id']}/approve",
        json={"approved": True},
    )
    assert resumed.status_code == 200
    rdata = resumed.json()
    assert rdata["status"] == "completed"
    assert "Saved persistent memory" in rdata["final_answer"]
    mems = user_a.get("/api/v1/agents/memories").json()
    assert len(mems) == 1
    assert mems[0]["content"] == "Uses FastAPI and Postgres"
    assert user_b.get("/api/v1/agents/memories").json() == []

    # Verify Decline flow does not mutate memory
    paused2 = user_a.post(
        "/api/v1/agents/run",
        json={
            "prompt": "Remember again",
            "mode": "react",
            "preferred_model": "groq/openai/gpt-oss-20b",
            "allowed_tools": ["save_memory"],
            "stream": False,
        },
    ).json()
    assert paused2["status"] == "awaiting_approval"
    declined = user_a.post(
        f"/api/v1/agents/runs/{paused2['run_id']}/approve",
        json={"approved": False},
    ).json()
    assert declined["status"] == "completed"
    assert "declined" in declined["final_answer"].lower()
    assert len(user_a.get("/api/v1/agents/memories").json()) == 1


@pytest.mark.asyncio
async def test_ssrf_and_safe_math_sandbox_guards():
    async def public_dns(host, port):
        return [(2, 1, 6, "", ("93.184.216.34", 0))]

    async def rebinding_private_dns(host, port):
        return [(2, 1, 6, "", ("192.168.1.10", 0))]

    for bad_url in (
        "http://127.0.0.1:8000/health",
        "http://localhost:11434/api/tags",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/admin",
        "http://[::1]/",
        "file:///etc/passwd",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError):
            await validate_public_http_url(bad_url, resolver=public_dns)

    with pytest.raises(ValueError):
        await validate_public_http_url("https://rebind.attacker.example/", resolver=rebinding_private_dns)

    assert await validate_public_http_url("https://example.com/docs", resolver=public_dns) == "https://example.com/docs"

    # Test SSRF redirect protection on WebFetchTool
    def redirect_to_metadata(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})

    fetch_tool = WebFetchTool()
    ctx = AgentContext(
        db=None,  # type: ignore[arg-type]
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(redirect_to_metadata)),
        url_resolver=public_dns,
    )
    res = await fetch_tool.execute({"url": "https://example.com/redir"}, ctx)
    assert res.ok is False
    assert "blocked" in res.output.lower()

    # Pure AST math sandbox rejects code injection & power bombs
    assert safe_eval_math("sqrt(144) + 5 * 2") == 22.0
    for unsafe_expr in ("__import__('os').system('echo pwn')", "open('x')", "2 ** 50000", "'abc'"):
        with pytest.raises(ValueError):
            safe_eval_math(unsafe_expr)


def test_deep_research_debate_and_csv_analyst_sse_workflows(make_client):
    async def public_dns(host, port):
        return [(2, 1, 6, "", ("93.184.216.34", 0))]

    def web_mock(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            html_doc = """
            <div class="result">
              <a class="result__a" href="https://docs.example.com/qchat-guide">QChat Docs Guide</a>
              <a class="result__snippet">Official routing guide covering FastAPI streaming.</a>
            </div>
            """
            return httpx.Response(200, text=html_doc)
        if str(request.url) == "https://docs.example.com/qchat-guide":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><head><title>QChat Docs Guide</title></head><body><script>alert(1)</script><p>FastAPI SSE streaming works reliably.</p></body></html>",
            )
        return httpx.Response(404)

    client = make_client()
    client.app.state.agent_http_client = httpx.AsyncClient(transport=httpx.MockTransport(web_mock))
    client.app.state.agent_url_resolver = public_dns

    # 1. Deep Research SSE stream with real DuckDuckGo + SSRF-safe WebFetch
    sess = client.post("/api/v1/sessions", json={"title": "Research Thread"}).json()
    with client.stream(
        "POST",
        "/api/v1/agents/run",
        json={
            "prompt": "How does QChat FastAPI SSE streaming work?",
            "mode": "research",
            "session_id": sess["id"],
            "stream": True,
        },
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_sse = "".join(stream_res.iter_text())
        assert "event: agent_plan" in raw_sse
        assert "event: tool_result" in raw_sse
        assert "https://docs.example.com/qchat-guide" in raw_sse
        assert "event: delta" in raw_sse
        assert "event: done" in raw_sse

    sess_detail = client.get(f"/api/v1/sessions/{sess['id']}").json()
    assert len(sess_detail["messages"]) == 2

    # 2. Multi-Model Debate & Judge
    debate = client.post(
        "/api/v1/agents/run",
        json={"prompt": "PostgreSQL vs SQLite for SaaS?", "mode": "debate", "stream": False},
    )
    assert debate.status_code == 200
    ddata = debate.json()
    assert ddata["status"] == "completed"
    assert ddata["total_steps"] == 3
    assert "Judge Verdict" in ddata["final_answer"]

    # 3. Data & CSV Analyst emitting chart_data SSE + computed summary
    csv_text = "month,revenue\nJan,1200\nFeb,1850\nMar,2400\n"
    with client.stream(
        "POST",
        "/api/v1/agents/run",
        json={
            "prompt": "Analyze quarterly revenue CSV",
            "mode": "analyst",
            "csv_attachment_name": "revenue.csv",
            "csv_attachment_text": csv_text,
            "stream": True,
        },
    ) as analyst_stream:
        assert analyst_stream.status_code == 200
        analyst_sse = "".join(analyst_stream.iter_text())
        assert "event: chart_data" in analyst_sse
        assert "1816.6667" in analyst_sse


def test_private_rag_documents_isolation_and_openai_sdk_tools(make_client):
    def groq_openai_tools(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        tool_names = [t.get("function", {}).get("name") for t in (body.get("tools") or [])]
        if "get_weather" in tool_names:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_weather_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city":"Delhi"}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 9},
                },
            )

        tool_msgs = [m for m in body.get("messages", []) if m.get("role") == "tool"]
        if "rag_search" in tool_names and not tool_msgs:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_rag_1",
                                        "type": "function",
                                        "function": {"name": "rag_search", "arguments": '{"query":"Aurora"}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )

        obs = tool_msgs[-1].get("content", "") if tool_msgs else ""
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": f"RAG answer: {obs}"}}],
                "usage": {"prompt_tokens": 22, "completion_tokens": 12},
            },
        )

    user_a = make_client(GROQ_API_KEY="grq-key", AUTH_SECRET="rag-test-secret")
    user_a.app.state.providers["groq"] = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="grq-key",
        env_var_name="GROQ_API_KEY",
        client=httpx.AsyncClient(transport=httpx.MockTransport(groq_openai_tools)),
    )
    user_b = TestClient(user_a.app)

    user_a.post(
        "/api/v1/auth/register",
        json={"email": "rag_a@example.com", "name": "RagA", "password": "Password123!"},
    )
    user_b.post(
        "/api/v1/auth/register",
        json={"email": "rag_b@example.com", "name": "RagB", "password": "Password123!"},
    )

    doc_res = user_a.post(
        "/api/v1/agents/documents",
        json={
            "filename": "internal_project_notes.md",
            "content": "Project Codename Aurora deploys on ap-south-1 with Redis cluster port 6379.",
        },
    )
    assert doc_res.status_code == 201
    doc_id = doc_res.json()["id"]

    # Alice searches private Knowledge Base cleanly
    rag_a = user_a.post(
        "/api/v1/agents/run",
        json={"prompt": "Search document for Project Codename Aurora", "mode": "react", "stream": False},
    )
    assert rag_a.status_code == 200
    assert "internal_project_notes.md" in rag_a.json()["final_answer"] or "Aurora" in rag_a.json()["final_answer"]

    # Bob cannot see, search, or delete Alice's document
    assert user_b.get("/api/v1/agents/documents").json() == []
    assert user_b.delete(f"/api/v1/agents/documents/{doc_id}").status_code == 404
    rag_b = user_b.post(
        "/api/v1/agents/run",
        json={"prompt": "Search document for Aurora", "mode": "react", "stream": False},
    )
    assert "6379" not in rag_b.json()["final_answer"]

    # OpenAI SDK `/v1/chat/completions` native `tools` pass-through
    oai_res = user_a.post(
        "/v1/chat/completions",
        json={
            "model": "groq/openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": "What is the weather in Delhi?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
        },
    )
    assert oai_res.status_code == 200
    oai_data = oai_res.json()
    assert oai_data["choices"][0]["finish_reason"] == "tool_calls"
    assert oai_data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
