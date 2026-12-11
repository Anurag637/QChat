from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ModelSpec:
    """Single source of truth for a registered LLM."""

    id: str
    provider: str  # "google" | "groq" | "openrouter" | "huggingface" | "local"
    provider_model_id: str
    display_name: str
    tier: str  # "fast" | "standard" | "capable" | "premium"
    description: str
    max_tokens: int
    cost_per_1k_tokens: float
    avg_latency_ms: float
    supports_code: bool = False
    supports_reasoning: bool = False
    status: str = "available"
    is_custom: bool = False
    is_local_discovered: bool = False
    base_url: Optional[str] = None


_DEFAULT_MODELS: List[ModelSpec] = [
    # ── GOOGLE GEMINI ─────────────────────────────────────────────
    ModelSpec(
        id="google/gemini-3.8-flash",
        provider="google",
        provider_model_id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        tier="capable",
        description="Google's 1M-context balanced model for fast reasoning, coding, and chat.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=220.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="google/gemini-3.5-flash-lite",
        provider="google",
        provider_model_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier="fast",
        description="Google's fastest low-cost 1M-context model for high-throughput tasks.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00005,
        avg_latency_ms=140.0,
        supports_code=False,
        supports_reasoning=False,
    ),
    ModelSpec(
        id="google/gemini-3.1-pro-preview",
        provider="google",
        provider_model_id="gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro",
        tier="premium",
        description="Google's flagship model for complex reasoning, coding, and deep analysis.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00125,
        avg_latency_ms=420.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="google/gemma-4-31b-it",
        provider="google",
        provider_model_id="gemma-4-31b-it",
        display_name="Gemma 4 31B IT",
        tier="capable",
        description="Open-weights Gemma 4 31B hosted via Google AI Studio API.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00010,
        avg_latency_ms=240.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    # ── GROQ ──────────────────────────────────────────────────────
    ModelSpec(
        id="groq/openai/gpt-oss-20b",
        provider="groq",
        provider_model_id="openai/gpt-oss-20b",
        display_name="GPT-OSS 20B (Groq)",
        tier="fast",
        description="Ultra-fast ~1000 tok/s open-weight MoE model on Groq for low-latency Q&A, code, and tool tasks.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00005,
        avg_latency_ms=110.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="groq/qwen/qwen3-32b",
        provider="groq",
        provider_model_id="qwen/qwen3-32b",
        display_name="Qwen3 32B",
        tier="capable",
        description="Strong multilingual instruction following, coding, and reasoning on Groq.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00029,
        avg_latency_ms=210.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="groq/openai/gpt-oss-120b",
        provider="groq",
        provider_model_id="openai/gpt-oss-120b",
        display_name="GPT-OSS 120B (Groq)",
        tier="premium",
        description="High-capacity flagship open-weight reasoning, coding, and synthesis model served on Groq.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00025,
        avg_latency_ms=230.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="groq/meta-llama/llama-4-scout-17b-16e-instruct",
        provider="groq",
        provider_model_id="meta-llama/llama-4-scout-17b-16e-instruct",
        display_name="Llama 4 Scout 17B",
        tier="capable",
        description="MoE 16-expert Llama 4 model balancing speed, code, and reasoning.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00011,
        avg_latency_ms=190.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    # ── OPENROUTER ────────────────────────────────────────────────
    ModelSpec(
        id="openrouter/openai/gpt-4o-mini",
        provider="openrouter",
        provider_model_id="openai/gpt-4o-mini",
        display_name="GPT-4o Mini (OpenRouter)",
        tier="fast",
        description="Fast, economical OpenAI model routed via OpenRouter.",
        max_tokens=128000,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=290.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="openrouter/anthropic/claude-sonnet-4",
        provider="openrouter",
        provider_model_id="anthropic/claude-sonnet-4",
        display_name="Claude Sonnet 4 (OpenRouter)",
        tier="premium",
        description="Anthropic Claude Sonnet 4 via OpenRouter for coding and analysis.",
        max_tokens=200000,
        cost_per_1k_tokens=0.00300,
        avg_latency_ms=480.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="openrouter/meta-llama/llama-3.3-70b-instruct:free",
        provider="openrouter",
        provider_model_id="meta-llama/llama-3.3-70b-instruct:free",
        display_name="Llama 3.3 70B Free (OpenRouter)",
        tier="capable",
        description="Free-tier Llama 3.3 70B community endpoint via OpenRouter.",
        max_tokens=131072,
        cost_per_1k_tokens=0.0,
        avg_latency_ms=450.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="openrouter/deepseek/deepseek-chat",
        provider="openrouter",
        provider_model_id="deepseek/deepseek-chat",
        display_name="DeepSeek Chat (OpenRouter)",
        tier="capable",
        description="DeepSeek flagship chat and coding model via OpenRouter.",
        max_tokens=65536,
        cost_per_1k_tokens=0.00027,
        avg_latency_ms=390.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    # ── HUGGING FACE ROUTER ───────────────────────────────────────
    ModelSpec(
        id="meta-llama/Llama-3.1-8B-Instruct",
        provider="huggingface",
        provider_model_id="meta-llama/Llama-3.1-8B-Instruct",
        display_name="Llama 3.1 8B Instruct (HF)",
        tier="fast",
        description="Fast instruction-tuned Llama 3.1 8B served via Hugging Face Router.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00010,
        avg_latency_ms=340.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="Qwen/Qwen2.5-7B-Instruct",
        provider="huggingface",
        provider_model_id="Qwen/Qwen2.5-7B-Instruct",
        display_name="Qwen 2.5 7B Instruct (HF)",
        tier="standard",
        description="Strong multilingual & coding 7B model on Hugging Face Router.",
        max_tokens=32768,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=420.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="mistralai/Mistral-7B-Instruct-v0.3",
        provider="huggingface",
        provider_model_id="mistralai/Mistral-7B-Instruct-v0.3",
        display_name="Mistral 7B Instruct v0.3",
        tier="capable",
        description="Balanced open-weights 7B v0.3 model on Hugging Face Router.",
        max_tokens=32768,
        cost_per_1k_tokens=0.00020,
        avg_latency_ms=480.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="deepseek-ai/DeepSeek-R1",
        provider="huggingface",
        provider_model_id="deepseek-ai/DeepSeek-R1",
        display_name="DeepSeek R1 (HF Router)",
        tier="premium",
        description="DeepSeek R1 frontier reasoning and coding model via Hugging Face Router.",
        max_tokens=65536,
        cost_per_1k_tokens=0.00055,
        avg_latency_ms=650.0,
        supports_code=True,
        supports_reasoning=True,
    ),
]


class ModelRegistry:
    """Mutable catalog combining built-in, custom DB, and discovered local models."""

    def __init__(self, models: Optional[List[ModelSpec]] = None):
        items = models if models is not None else _DEFAULT_MODELS
        self._models: Dict[str, ModelSpec] = {m.id: m for m in items}

    def list_models(self) -> List[ModelSpec]:
        return list(self._models.values())

    def get(self, model_id: str) -> Optional[ModelSpec]:
        return self._models.get(model_id)

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.id] = spec

    def unregister(self, model_id: str) -> bool:
        return self._models.pop(model_id, None) is not None

    def replace_local_discovered(self, specs: List[ModelSpec]) -> None:
        for mid in [k for k, v in self._models.items() if v.is_local_discovered]:
            del self._models[mid]
        for spec in specs:
            self._models[spec.id] = spec

    def reset_defaults(self) -> None:
        self._models = {m.id: m for m in _DEFAULT_MODELS}


model_registry = ModelRegistry()
