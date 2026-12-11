from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional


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
    supports_vision: bool = False
    status: str = "available"
    is_custom: bool = False
    is_local_discovered: bool = False
    base_url: Optional[str] = None
    owner_user_id: Optional[str] = None
    allowed_user_ids: Optional[FrozenSet[str]] = None

    def is_visible_to(self, user_id: Optional[str]) -> bool:
        """Check whether a model spec is visible/usable for the requesting user (or Guest when None)."""
        if self.is_custom and self.owner_user_id is not None and self.owner_user_id != user_id:
            return False
        if self.allowed_user_ids is not None:
            scope = user_id if user_id is not None else "__guest__"
            if scope not in self.allowed_user_ids:
                return False
        return True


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
        supports_vision=True,
    ),
    ModelSpec(
        id="google/gemini-3.5-flash-lite",
        provider="google",
        provider_model_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        tier="fast",
        description="Google's fastest low-cost 1M-context multimodal model for high-throughput tasks.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00005,
        avg_latency_ms=140.0,
        supports_code=False,
        supports_reasoning=False,
        supports_vision=True,
    ),
    ModelSpec(
        id="google/gemini-4-argon",
        provider="google",
        provider_model_id="gemini-4-argon",
        display_name="Gemini 4 Argon",
        tier="premium",
        description="Google's efficient Gemini 4 frontier model for deep reasoning, code, and analysis.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00100,
        avg_latency_ms=390.0,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=True,
    ),
    ModelSpec(
        id="google/gemini-4-hydrogen",
        provider="google",
        provider_model_id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier="capable",
        description="Fast everyday Gemini 4 coding and multimodal agent model via Google AI Studio.",
        max_tokens=1048576,
        cost_per_1k_tokens=0.00012,
        avg_latency_ms=200.0,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=True,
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
        id="groq/compound-mini",
        provider="groq",
        provider_model_id="groq/compound-mini",
        display_name="Groq Compound Mini",
        tier="capable",
        description="Fast Groq Compound agentic system for balanced multi-turn chat and reasoning.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=190.0,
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
        id="groq/compound",
        provider="groq",
        provider_model_id="groq/compound",
        display_name="Groq Compound",
        tier="capable",
        description="Groq agentic reasoning and synthesis system with broad instruction capability.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00020,
        avg_latency_ms=240.0,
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
        description="Fast, economical OpenAI multimodal model routed via OpenRouter.",
        max_tokens=128000,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=290.0,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=True,
    ),
    ModelSpec(
        id="openrouter/anthropic/claude-haiku-5.5",
        provider="openrouter",
        provider_model_id="anthropic/claude-haiku-5.5",
        display_name="Claude Haiku 5.5 (OpenRouter)",
        tier="premium",
        description="Anthropic Claude Haiku 5.5 via OpenRouter for fast coding, vision, and analysis.",
        max_tokens=200000,
        cost_per_1k_tokens=0.00100,
        avg_latency_ms=360.0,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=True,
    ),
    ModelSpec(
        id="openrouter/nvidia/nemotron-3.5-super-vl:free",
        provider="openrouter",
        provider_model_id="nvidia/nemotron-3.5-super-vl:free",
        display_name="Nemotron 3.5 Super VL Free (OpenRouter)",
        tier="capable",
        description="Free-tier NVIDIA Nemotron multimodal model via OpenRouter.",
        max_tokens=131072,
        cost_per_1k_tokens=0.0,
        avg_latency_ms=420.0,
        supports_code=True,
        supports_reasoning=True,
        supports_vision=True,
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
        id="Qwen/Qwen3.8-27B",
        provider="huggingface",
        provider_model_id="Qwen/Qwen3.8-27B",
        display_name="Qwen 3.8 27B (HF)",
        tier="standard",
        description="Strong multilingual & coding Qwen 3.8 27B model on Hugging Face Router.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00015,
        avg_latency_ms=400.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="mistralai/Mistral-Large-4-1T-A52B",
        provider="huggingface",
        provider_model_id="mistralai/Mistral-Large-4-1T-A52B",
        display_name="Mistral Large 4 (HF)",
        tier="capable",
        description="High-capability Mistral Large 4 MoE model on Hugging Face Router.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00030,
        avg_latency_ms=460.0,
        supports_code=True,
        supports_reasoning=True,
    ),
    ModelSpec(
        id="deepseek-ai/DeepSeek-V4.1-Flash",
        provider="huggingface",
        provider_model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        display_name="DeepSeek V4.1 Flash (HF)",
        tier="premium",
        description="DeepSeek V4.1 Flash frontier reasoning and coding model via Hugging Face Router.",
        max_tokens=131072,
        cost_per_1k_tokens=0.00035,
        avg_latency_ms=480.0,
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
