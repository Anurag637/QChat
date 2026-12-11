import json

import httpx
import pytest

from backend.app.providers.openai_compat import OpenAICompatibleProvider


@pytest.mark.asyncio
async def test_mock_fallback_when_api_key_missing():
    provider = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=None,
        env_var_name="GROQ_API_KEY",
    )
    try:
        assert provider.is_live is False
        result = await provider.complete(model_id="llama-3.1-8b-instant", prompt="Hi there")
        assert result.status == "success"
        assert result.is_mock is True
        assert "GROQ_API_KEY" in result.text
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_live_completion_parses_usage_and_content():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "llama-3.1-8b-instant"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "4"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        env_var_name="GROQ_API_KEY",
        client=async_client,
    )
    try:
        assert provider.is_live is True
        result = await provider.complete(model_id="llama-3.1-8b-instant", prompt="What is 2+2?")
        assert result.status == "success"
        assert result.is_mock is False
        assert result.text == "4"
        assert result.prompt_tokens == 12
        assert result.completion_tokens == 3
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_http_error_returns_error_result():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit exceeded")

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        provider_name="HuggingFace",
        base_url="https://router.huggingface.co/v1",
        api_key="hf-key",
        env_var_name="HUGGINGFACE_API_KEY",
        client=async_client,
    )
    try:
        result = await provider.complete(model_id="microsoft/phi-2", prompt="Hello")
        assert result.status == "error"
        assert "429" in (result.error or "")
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_stream_complete_mock_and_live_sse():
    mock_provider = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key=None,
        env_var_name="GROQ_API_KEY",
    )
    try:
        chunks = [c async for c in mock_provider.stream_complete(model_id="llama-3.1-8b-instant", prompt="Hi")]
        assert any(c.delta for c in chunks)
        assert chunks[-1].done is True
        assert chunks[-1].is_mock is True
    finally:
        await mock_provider.aclose()

    sse_body = (
        'data: {"choices": [{"delta": {"content": "Hello "}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "world!"}}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    def sse_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(sse_handler))
    live_provider = OpenAICompatibleProvider(
        provider_name="Groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="live-key",
        env_var_name="GROQ_API_KEY",
        client=async_client,
    )
    try:
        chunks = [c async for c in live_provider.stream_complete(model_id="llama-3.1-8b-instant", prompt="Hi")]
        combined = "".join(c.delta for c in chunks)
        assert combined == "Hello world!"
        assert chunks[-1].done is True
        assert chunks[-1].is_mock is False
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_multimodal_attachments_normalization_and_mock_flatten():
    captured_bodies = []

    def inspect_handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Looks good"}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 5},
            },
        )

    messages = [
        {
            "role": "user",
            "content": "Inspect both attachments",
            "attachments": [
                {"name": "helper.py", "mime_type": "text/x-python", "text_content": "def f(): return 1"},
                {"name": "shot.png", "mime_type": "image/png", "data_url": "data:image/png;base64,iVBORw0KGgo="},
            ],
        }
    ]

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(inspect_handler))
    live_provider = OpenAICompatibleProvider(
        provider_name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="live-google",
        env_var_name="GOOGLE_API_KEY",
        client=async_client,
    )
    try:
        res = await live_provider.complete(model_id="gemini-3-flash-preview", messages=messages)
        assert res.status == "success"
        content_parts = captured_bodies[0]["messages"][0]["content"]
        assert isinstance(content_parts, list)
        assert "[Attached file: helper.py]" in content_parts[0]["text"]
        assert content_parts[1]["type"] == "image_url"
        assert content_parts[1]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgo="
    finally:
        await async_client.aclose()

    mock_provider = OpenAICompatibleProvider(
        provider_name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key=None,
        env_var_name="GOOGLE_API_KEY",
    )
    try:
        mock_res = await mock_provider.complete(model_id="gemini-3-flash-preview", messages=messages)
        assert mock_res.status == "success"
        assert mock_res.is_mock is True
    finally:
        await mock_provider.aclose()
