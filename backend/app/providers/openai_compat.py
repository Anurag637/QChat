import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from backend.app.providers.base import ProviderResult, StreamChunk, ToolCall

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider:
    """
    Shared async client for OpenAI-compatible chat completion APIs:
    Google Gemini, Groq, OpenRouter, Hugging Face Router, and Local runners (Ollama / LM Studio).
    """

    def __init__(
        self,
        provider_name: str,
        base_url: str,
        api_key: Optional[str],
        env_var_name: str,
        timeout_seconds: float = 30.0,
        extra_headers: Optional[Dict[str, str]] = None,
        mock_when_unconfigured: bool = True,
        client: Optional[httpx.AsyncClient] = None,
    ):
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip() if api_key else None
        self.env_var_name = env_var_name
        self.extra_headers = extra_headers or {}
        self.mock_when_unconfigured = mock_when_unconfigured
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    @property
    def is_live(self) -> bool:
        return bool(self.api_key)

    async def complete(
        self,
        model_id: str,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        api_key_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> ProviderResult:
        normalized_messages = self._normalize_messages(prompt=prompt, messages=messages)
        prompt_text = self._flatten_prompt_text(normalized_messages)
        active_key = (api_key_override or self.api_key or "").strip() or None
        active_base = (base_url_override or self.base_url).rstrip("/")

        if not active_key:
            if self.mock_when_unconfigured:
                return await self._mock_response(model_id, prompt_text)
            return ProviderResult(
                status="error",
                text="",
                prompt_tokens=max(1, len(prompt_text) // 4),
                error=f"{self.provider_name} is not configured ({self.env_var_name}).",
            )

        url = f"{active_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {active_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": normalized_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        try:
            response = await self._client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            msg_obj = choices[0].get("message", {}) if choices else {}
            content = msg_obj.get("content") or ""
            finish_reason = choices[0].get("finish_reason") if choices else None
            parsed_calls = self._parse_tool_calls(msg_obj.get("tool_calls"))
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(prompt_text) // 4))
            completion_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
            return ProviderResult(
                status="success",
                text=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                is_mock=False,
                tool_calls=parsed_calls,
                finish_reason=finish_reason,
            )
        except httpx.HTTPStatusError as exc:
            detail = self._extract_error_detail(exc.response.status_code, exc.response.text)
            logger.error("%s HTTP %s: %s", self.provider_name, exc.response.status_code, exc.response.text[:300])
            return ProviderResult(
                status="error",
                text="",
                prompt_tokens=max(1, len(prompt_text) // 4),
                error=detail,
            )
        except Exception as exc:
            logger.error("%s connection error: %s", self.provider_name, exc)
            return ProviderResult(
                status="error",
                text="",
                prompt_tokens=max(1, len(prompt_text) // 4),
                error=f"{self.provider_name} connection error: {exc}",
            )

    async def stream_complete(
        self,
        model_id: str,
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        api_key_override: Optional[str] = None,
        base_url_override: Optional[str] = None,
    ) -> AsyncIterator[StreamChunk]:
        normalized_messages = self._normalize_messages(prompt=prompt, messages=messages)
        prompt_text = self._flatten_prompt_text(normalized_messages)
        prompt_tokens = max(1, len(prompt_text) // 4)
        active_key = (api_key_override or self.api_key or "").strip() or None
        active_base = (base_url_override or self.base_url).rstrip("/")

        if not active_key:
            if not self.mock_when_unconfigured:
                yield StreamChunk(
                    done=True,
                    prompt_tokens=prompt_tokens,
                    error=f"{self.provider_name} is not configured ({self.env_var_name}).",
                )
                return
            mock = await self._mock_response(model_id, prompt_text)
            words = mock.text.split(" ")
            for idx, word in enumerate(words):
                piece = word if idx == 0 else f" {word}"
                yield StreamChunk(delta=piece, is_mock=True)
                await asyncio.sleep(0.015)
            yield StreamChunk(
                done=True,
                is_mock=True,
                prompt_tokens=prompt_tokens,
                completion_tokens=mock.completion_tokens,
            )
            return

        url = f"{active_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {active_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        payload = {
            "model": model_id,
            "messages": normalized_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        accumulated_len = 0
        final_prompt_tokens = prompt_tokens
        final_completion_tokens = 0
        try:
            async with self._client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    body = await response.aread()
                    body_text = body.decode("utf-8", errors="ignore")
                    detail = self._extract_error_detail(response.status_code, body_text)
                    logger.error("%s stream HTTP %s: %s", self.provider_name, response.status_code, body_text[:300])
                    yield StreamChunk(
                        done=True,
                        prompt_tokens=prompt_tokens,
                        error=detail,
                    )
                    return

                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if raw_data == "[DONE]":
                        break
                    try:
                        chunk_json = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk_json.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens"):
                            final_prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens"):
                            final_completion_tokens = int(usage["completion_tokens"])
                    choices = chunk_json.get("choices") or []
                    if not choices:
                        continue
                    delta_text = choices[0].get("delta", {}).get("content") or ""
                    if delta_text:
                        accumulated_len += len(delta_text)
                        yield StreamChunk(delta=delta_text, is_mock=False)

                yield StreamChunk(
                    done=True,
                    is_mock=False,
                    prompt_tokens=final_prompt_tokens,
                    completion_tokens=final_completion_tokens or (max(1, accumulated_len // 4) if accumulated_len else 0),
                )
        except Exception as exc:
            logger.error("%s stream error: %s", self.provider_name, exc)
            yield StreamChunk(
                done=True,
                prompt_tokens=prompt_tokens,
                error=f"{self.provider_name} connection error: {exc}",
            )

    @staticmethod
    def _parse_tool_calls(raw_calls: Any) -> Tuple[ToolCall, ...]:
        if not isinstance(raw_calls, list):
            return ()
        calls: List[ToolCall] = []
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function") or {}
            name = str(fn.get("name") or item.get("name") or "").strip()
            if not name:
                continue
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                args_str = json.dumps(raw_args)
            else:
                args_str = str(raw_args or "{}")
            call_id = str(item.get("id") or f"call_{idx}_{name}")
            calls.append(ToolCall(id=call_id, name=name, arguments_json=args_str))
        return tuple(calls)

    @staticmethod
    def _normalize_messages(
        prompt: Optional[str],
        messages: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        if messages:
            normalized: List[Dict[str, Any]] = []
            for m in messages:
                role = m.get("role") or "user"
                tool_calls = m.get("tool_calls")
                tool_call_id = m.get("tool_call_id")
                raw_content = m.get("content")
                if isinstance(raw_content, list):
                    text_parts = [
                        str(part.get("text") or "")
                        for part in raw_content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    text = "\n".join(p for p in text_parts if p).strip()
                    raw_image_parts = [
                        part
                        for part in raw_content
                        if isinstance(part, dict) and part.get("type") == "image_url" and part.get("image_url")
                    ]
                else:
                    text = str(raw_content or "").strip()
                    raw_image_parts = []
                atts = m.get("attachments") or []
                if not text and not atts and not tool_calls and not raw_image_parts:
                    continue

                if role == "tool" and tool_call_id:
                    normalized.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tool_call_id),
                            "content": text,
                        }
                    )
                    continue

                if role == "assistant" and tool_calls:
                    entry: Dict[str, Any] = {"role": "assistant", "tool_calls": tool_calls}
                    entry["content"] = text if text else None
                    normalized.append(entry)
                    continue

                text_blocks: List[str] = [text] if text else []
                image_parts: List[Dict[str, Any]] = list(raw_image_parts)
                for att in atts:
                    if isinstance(att, dict):
                        name = att.get("name") or "file"
                        t_content = att.get("text_content")
                        d_url = att.get("data_url")
                    else:
                        name = getattr(att, "name", "file")
                        t_content = getattr(att, "text_content", None)
                        d_url = getattr(att, "data_url", None)

                    if t_content:
                        text_blocks.append(f"\n\n[Attached file: {name}]\n```\n{t_content}\n```")
                    if d_url:
                        image_parts.append({"type": "image_url", "image_url": {"url": d_url}})

                combined_text = "".join(text_blocks).strip() or "Analyze the attached content."
                if image_parts:
                    normalized.append(
                        {
                            "role": role,
                            "content": [{"type": "text", "text": combined_text}, *image_parts],
                        }
                    )
                else:
                    normalized.append({"role": role, "content": combined_text})
            return normalized
        if prompt is not None:
            return [{"role": "user", "content": prompt}]
        raise ValueError("Either prompt or messages must be provided.")

    @staticmethod
    def _flatten_prompt_text(normalized_messages: List[Dict[str, Any]]) -> str:
        parts: List[str] = []
        for m in normalized_messages:
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                img_count = 0
                for item in c:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text") or ""))
                    elif isinstance(item, dict) and item.get("type") == "image_url":
                        img_count += 1
                if img_count:
                    parts.append(f"[{img_count} image attachment(s)]")
        return "\n".join(p for p in parts if p)

    async def _mock_response(self, model_id: str, prompt: str) -> ProviderResult:
        await asyncio.sleep(0.03)
        preview = prompt.strip().replace("\n", " ")[:90]
        text = (
            f"[Simulated {self.provider_name} / {model_id}]\n\n"
            f"Context preview: \"{preview}{'...' if len(prompt) > 90 else ''}\"\n\n"
            f"Set {self.env_var_name} in .env (or in Providers & Local) to enable live completions."
        )
        return ProviderResult(
            status="success",
            text=text,
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=max(1, len(text) // 4),
            is_mock=True,
        )

    _NON_CHAT_MODEL_RE = re.compile(
        r"(whisper|tts|embedding|embed|imagen|veo|lyria|nano-banana|aqa|guard|safeguard|moderation|orpheus|speech|realtime|transcribe|-audio)",
        re.IGNORECASE,
    )

    async def fetch_live_models(self, api_key_override: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
        """Query the provider's /models endpoint to retrieve active chat-capable model IDs."""
        active_key = (api_key_override or self.api_key or "").strip() or None
        if not active_key:
            return None

        headers = {"Authorization": f"Bearer {active_key}", **self.extra_headers}
        try:
            res = await self._client.get(f"{self.base_url}/models", headers=headers, timeout=5.0)
            if res.status_code >= 400:
                return None
            payload = res.json()
            raw_list = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_list, list):
                return None
            seen: set[str] = set()
            models: List[Dict[str, Any]] = []
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                raw_id = str(item.get("id") or "").strip()
                if not raw_id:
                    continue
                if self.provider_name == "Google" and raw_id.startswith("models/"):
                    raw_id = raw_id[len("models/"):]
                if self._NON_CHAT_MODEL_RE.search(raw_id):
                    continue
                if raw_id in seen:
                    continue
                seen.add(raw_id)
                models.append(
                    {
                        "id": raw_id,
                        "context_length": int(item.get("context_window") or item.get("context_length") or 32768),
                    }
                )
            return models
        except Exception:
            return None

    async def check_credentials(self, api_key_override: Optional[str] = None) -> tuple[bool, str]:
        """Verify whether the configured or BYOK API key is accepted by the provider."""
        active_key = (api_key_override or self.api_key or "").strip() or None
        if not active_key:
            return False, f"No API key provided ({self.env_var_name} unset)."

        verify_url = (
            "https://huggingface.co/api/whoami-v2"
            if self.provider_name == "HuggingFace" and "huggingface.co" in self.base_url
            else f"{self.base_url}/models"
        )
        headers = {"Authorization": f"Bearer {active_key}", **self.extra_headers}
        try:
            res = await self._client.get(verify_url, headers=headers)
            if res.status_code < 400:
                if verify_url.endswith("/models"):
                    try:
                        data = res.json().get("data") or []
                        chat_count = sum(
                            1
                            for item in data
                            if isinstance(item, dict)
                            and item.get("id")
                            and not self._NON_CHAT_MODEL_RE.search(str(item.get("id")))
                        )
                        if chat_count:
                            return True, f"{self.provider_name} API key verified ({chat_count} active models)."
                    except Exception:
                        pass
                return True, f"{self.provider_name} API key verified."
            return False, self._extract_error_detail(res.status_code, res.text)
        except Exception as exc:
            return False, f"{self.provider_name} connection error: {exc}"

    def _extract_error_detail(self, status_code: int, body_text: str) -> str:
        """Extract a concise, safe upstream error reason for troubleshooting."""
        reason = ""
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict):
                err_obj = parsed.get("error")
                if isinstance(err_obj, dict):
                    reason = str(err_obj.get("message") or err_obj.get("status") or "")
                elif isinstance(err_obj, str):
                    reason = err_obj
                elif parsed.get("message"):
                    reason = str(parsed.get("message"))
                elif parsed.get("detail"):
                    reason = str(parsed.get("detail"))
            elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                err_obj = parsed[0].get("error")
                if isinstance(err_obj, dict):
                    reason = str(err_obj.get("message") or "")
        except Exception:
            reason = ""

        if not reason:
            reason = " ".join((body_text or "").split())
        reason = reason.strip()[:160]
        if reason:
            return f"{self.provider_name} API error ({status_code}): {reason}"
        return f"{self.provider_name} API error ({status_code})"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
