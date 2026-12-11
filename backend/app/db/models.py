from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    """Registered QChat user account (Email/Password or Google OAuth) with personalization preferences."""

    __tablename__ = "users"

    id = Column(String(64), primary_key=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    name = Column(String(120), nullable=False)
    password_hash = Column(String(255), nullable=True)
    google_sub = Column(String(128), unique=True, index=True, nullable=True)
    avatar_url = Column(String(500), nullable=True)
    about_me = Column(Text, nullable=False, default="")
    response_style = Column(Text, nullable=False, default="")
    preferred_model = Column(String(128), nullable=True)
    routing_policy = Column(String(32), nullable=False, default="balanced")
    token_version = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    last_login_at = Column(DateTime(timezone=True), nullable=True)

    provider_keys = relationship(
        "UserProviderKey",
        back_populates="user",
        cascade="all, delete-orphan",
    )


class UserProviderKey(Base):
    """Encrypted upstream BYOK provider credentials scoped per user."""

    __tablename__ = "user_provider_keys"
    __table_args__ = (UniqueConstraint("user_id", "provider", name="uq_user_provider_key"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    provider = Column(String(32), nullable=False)
    encrypted_key = Column(Text, nullable=False)
    key_hint = Column(String(32), nullable=False, default="••••")
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    user = relationship("User", back_populates="provider_keys")


class InferenceLog(Base):
    """Persisted record of each routed inference, arena, or chat request."""

    __tablename__ = "inference_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    request_id = Column(String(64), index=True, nullable=False)
    user_id = Column(String(64), index=True, nullable=True)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    prompt = Column(Text, nullable=False)
    selected_model = Column(String(128), index=True, nullable=False)
    strategy_used = Column(String(180), nullable=False)
    routing_policy = Column(String(32), nullable=False, default="balanced")
    intent = Column(String(64), nullable=False, default="general")
    complexity = Column(String(32), nullable=False, default="low")
    response_text = Column(Text, nullable=False, default="")
    prompt_tokens = Column(Integer, nullable=False, default=0)
    completion_tokens = Column(Integer, nullable=False, default=0)
    latency_ms = Column(Float, nullable=False, default=0.0)
    tokens_per_second = Column(Float, nullable=False, default=0.0)
    cost_estimate = Column(Float, nullable=False, default=0.0)
    status = Column(String(32), nullable=False, default="success")
    error_message = Column(Text, nullable=True)
    cache_hit = Column(Boolean, nullable=False, default=False)
    cache_type = Column(String(16), nullable=False, default="miss")
    guardrail_flags = Column(String(160), nullable=False, default="")
    fallback_triggered = Column(Boolean, nullable=False, default=False)
    fallback_from = Column(String(128), nullable=True)
    shadow_model = Column(String(128), nullable=True)
    shadow_latency_ms = Column(Float, nullable=True)
    shadow_cost = Column(Float, nullable=True)
    feedback = Column(String(16), nullable=True)

    __table_args__ = (
        Index("ix_inference_logs_user_ts", "user_id", "timestamp"),
        Index("ix_inference_logs_user_id_id", "user_id", "id"),
        Index("ix_inference_logs_user_status_model", "user_id", "status", "selected_model"),
    )


class ChatSession(Base):
    """Persistent multi-turn conversation session."""

    __tablename__ = "chat_sessions"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True)
    share_token = Column(String(64), unique=True, index=True, nullable=True)
    is_public = Column(Boolean, nullable=False, default=False)
    title = Column(String(200), nullable=False, default="New Chat")
    system_prompt = Column(Text, nullable=False, default="")
    preferred_model = Column(String(128), nullable=True)
    routing_policy = Column(String(32), nullable=False, default="balanced")
    token_version = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    messages = relationship(
        "ChatMessage",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id.asc()",
    )


class ChatMessage(Base):
    """Individual turn inside a ChatSession."""

    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("chat_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    role = Column(String(32), nullable=False)
    content = Column(Text, nullable=False)
    model_used = Column(String(128), nullable=True)
    strategy_used = Column(String(180), nullable=True)
    latency_ms = Column(Float, nullable=False, default=0.0)
    cost_estimate = Column(Float, nullable=False, default=0.0)
    prompt_tokens = Column(Integer, nullable=False, default=0)
    completion_tokens = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    session = relationship("ChatSession", back_populates="messages")


class PromptTemplate(Base):
    """Reusable parameterized prompt templates with {{variable}} placeholders."""

    __tablename__ = "prompt_templates"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    name = Column(String(120), nullable=False, index=True)
    category = Column(String(64), nullable=False, default="general")
    description = Column(String(300), nullable=False, default="")
    content = Column(Text, nullable=False)
    default_policy = Column(String(32), nullable=False, default="balanced")
    is_builtin = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class CustomModel(Base):
    """User-registered custom models across Google, Groq, OpenRouter, HuggingFace, or Local."""

    __tablename__ = "custom_models"

    id = Column(String(160), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    provider = Column(String(32), nullable=False)
    provider_model_id = Column(String(160), nullable=False)
    display_name = Column(String(160), nullable=False)
    tier = Column(String(32), nullable=False, default="capable")
    description = Column(String(300), nullable=False, default="")
    max_tokens = Column(Integer, nullable=False, default=8192)
    cost_per_1k_tokens = Column(Float, nullable=False, default=0.0)
    supports_code = Column(Boolean, nullable=False, default=True)
    supports_reasoning = Column(Boolean, nullable=False, default=True)
    base_url = Column(String(256), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AgentDefinition(Base):
    """Built-in or user-created AI agent preset with mode, prompt, tools, and model pipeline."""

    __tablename__ = "agent_definitions"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    name = Column(String(120), nullable=False, index=True)
    description = Column(String(300), nullable=False, default="")
    mode = Column(String(32), nullable=False, default="react")  # react | research | debate | analyst
    system_prompt = Column(Text, nullable=False, default="")
    allowed_tools_json = Column(Text, nullable=False, default="[]")
    planner_model = Column(String(128), nullable=True)
    synthesizer_model = Column(String(128), nullable=True)
    max_steps = Column(Integer, nullable=False, default=5)
    is_builtin = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AgentRun(Base):
    """Execution trace container for a multi-step agent, research, debate, or data analysis run."""

    __tablename__ = "agent_runs"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    session_id = Column(String(64), index=True, nullable=True)
    agent_id = Column(String(64), index=True, nullable=True)
    mode = Column(String(32), nullable=False, default="react")
    prompt = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="running")
    pending_tool_json = Column(Text, nullable=True)
    messages_json = Column(Text, nullable=True)
    final_answer = Column(Text, nullable=False, default="")
    total_steps = Column(Integer, nullable=False, default=0)
    total_cost = Column(Float, nullable=False, default=0.0)
    total_latency_ms = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    steps = relationship(
        "AgentStep",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="AgentStep.step_index.asc()",
    )


class AgentStep(Base):
    """Single step inside an AgentRun (plan, tool call, observation, debate turn, synthesis)."""

    __tablename__ = "agent_steps"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True, nullable=False)
    step_index = Column(Integer, nullable=False)
    step_type = Column(String(32), nullable=False)
    model_used = Column(String(128), nullable=True)
    tool_name = Column(String(64), nullable=True)
    input_json = Column(Text, nullable=True)
    output_preview = Column(Text, nullable=False, default="")
    citations_json = Column(Text, nullable=True)
    latency_ms = Column(Float, nullable=False, default=0.0)
    cost_estimate = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    run = relationship("AgentRun", back_populates="steps")


class UserMemory(Base):
    """Durable user-owned knowledge/preferences accessible across sessions."""

    __tablename__ = "user_memories"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    category = Column(String(64), nullable=False, default="general")
    content = Column(Text, nullable=False)
    source_session_id = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class UserDocument(Base):
    """User-uploaded document metadata for private RAG retrieval."""

    __tablename__ = "user_documents"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), index=True, nullable=True)
    filename = Column(String(200), nullable=False)
    mime_type = Column(String(100), nullable=False, default="text/plain")
    char_count = Column(Integer, nullable=False, default=0)
    chunk_count = Column(Integer, nullable=False, default=0)
    raw_content = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    chunks = relationship(
        "UserDocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="UserDocumentChunk.chunk_index.asc()",
    )


class UserDocumentChunk(Base):
    """Searchable text chunk belonging to a UserDocument."""

    __tablename__ = "user_document_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("user_documents.id", ondelete="CASCADE"), index=True, nullable=False)
    user_id = Column(String(64), index=True, nullable=True)
    chunk_index = Column(Integer, nullable=False)
    content_text = Column(Text, nullable=False)

    document = relationship("UserDocument", back_populates="chunks")
