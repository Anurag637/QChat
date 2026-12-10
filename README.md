# QChat — Multi-Provider & Local LLM Gateway (`v3.1.0`)

A FastAPI + vanilla web AI gateway routing across **Google Gemini**, **Groq**, **OpenRouter**, **Hugging Face Router**, and **locally downloaded models** (Ollama, LM Studio, llama.cpp, vLLM), with streaming SSE chat, semantic caching, PII guardrails, circuit breakers, Arena benchmarks, and OpenAI `/v1/*` SDK compatibility.

## Supported Providers

1. **Google Gemini** (`GOOGLE_API_KEY` / `GEMINI_API_KEY` or `X-Google-Key`): `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-pro-preview`, `gemma-4-31b-it` via `https://generativelanguage.googleapis.com/v1beta/openai`.
2. **Groq** (`GROQ_API_KEY` or `X-Groq-Key`): `llama-3.1-8b-instant`, `qwen/qwen3-32b`, `llama-3.3-70b-versatile`, `meta-llama/llama-4-scout-17b-16e-instruct`.
3. **OpenRouter** (`OPENROUTER_API_KEY` or `X-OpenRouter-Key`): `openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`, `meta-llama/llama-3.3-70b-instruct:free`, `deepseek/deepseek-chat`.
4. **Hugging Face Router** (`HUGGINGFACE_API_KEY` or `X-HF-Key`): Mistral, DeepSeek Coder, Qwen2, Phi-2, plus any custom HF repo ID via `/api/v1/models/custom`.
5. **Local Downloaded Models** (`OLLAMA_BASE_URL`, `LOCAL_LLM_BASE_URL`): Auto-discovers models downloaded in Ollama (`http://localhost:11434`) or LM Studio / llama.cpp (`http://localhost:1234/v1`) via `POST /api/v1/models/local/discover`, with `$0.00` offline-first routing (`local_first`).

## Quickstart

```powershell
copy .env.example .env
pip install -r requirements-dev.txt
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or run `start.bat` on Windows and open `http://localhost:8000`.

## Running Tests

```powershell
pytest -v
```
