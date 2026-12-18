"""Backend-only configuration loader supporting automatic online/offline modes."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from ai_study_assistant.llm import LLMProvider, build_llm_provider
from ai_study_assistant.models import RAGConfig

EmbeddingBackend = Literal["auto", "huggingface", "gemini", "hash"]


@dataclass(frozen=True)
class BackendRuntime:
    """Resolved backend configuration, LLM provider, and user-facing mode label."""

    rag_config: RAGConfig
    llm_provider: LLMProvider
    google_api_key: str | None
    mode_label: str
    is_online: bool


def _read_setting(
    key: str,
    secrets: Mapping[str, Any] | None = None,
    default: str = "",
) -> str:
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    if secrets is not None and key in secrets:
        raw = secrets[key]
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return default


def has_server_api_key(secrets: Mapping[str, Any] | None = None) -> bool:
    """Return True if at least one online LLM API key is configured on the server."""
    return any(
        _read_setting(k, secrets)
        for k in ("GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
    )


def resolve_session_mode(
    mode: str,
    provider: str = "",
    api_key: str = "",
    secrets: Mapping[str, Any] | None = None,
) -> tuple[LLMProvider, str, bool]:
    """Resolve a user-chosen session mode ('offline' or 'online') cleanly."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "offline":
        return build_llm_provider("offline"), "Offline Study", False
    if normalized_mode != "online":
        raise ValueError("Mode must be 'offline' or 'online'.")

    req_provider = provider.strip().lower()
    req_key = api_key.strip()
    if req_provider:
        if req_provider == "ollama":
            ollama_url = _read_setting("OLLAMA_BASE_URL", secrets) or "http://localhost:11434/v1"
            llm = build_llm_provider("ollama", base_url=ollama_url)
            return llm, "Online AI", True
        if req_key:
            llm = build_llm_provider(req_provider, api_key=req_key)
            return llm, "Online AI", True

    runtime = resolve_backend(secrets)
    if runtime.is_online:
        return runtime.llm_provider, "Online AI", True

    raise ValueError(
        "Enter an API key (Gemini, Groq, OpenAI, or OpenRouter) or choose Ollama for Online AI."
    )
def resolve_backend(secrets: Mapping[str, Any] | None = None) -> BackendRuntime:
    """Resolve RAG and LLM settings from environment/secrets with offline fallback."""
    google_key = _read_setting("GOOGLE_API_KEY", secrets)
    groq_key = _read_setting("GROQ_API_KEY", secrets)
    openai_key = _read_setting("OPENAI_API_KEY", secrets)
    openrouter_key = _read_setting("OPENROUTER_API_KEY", secrets)
    ollama_url = _read_setting("OLLAMA_BASE_URL", secrets)

    requested_provider = _read_setting("STUDY_LLM_PROVIDER", secrets, "auto").lower()
    requested_model = _read_setting("STUDY_LLM_MODEL", secrets) or None
    emb_raw = _read_setting("STUDY_EMBEDDING_BACKEND", secrets, "auto").lower()
    emb_backend: EmbeddingBackend = (
        cast(EmbeddingBackend, emb_raw)
        if emb_raw in {"auto", "huggingface", "gemini", "hash"}
        else "auto"
    )

    chunk_size = int(_read_setting("STUDY_CHUNK_SIZE", secrets, "800"))
    chunk_overlap = int(_read_setting("STUDY_CHUNK_OVERLAP", secrets, "150"))
    top_k = int(_read_setting("STUDY_TOP_K", secrets, "5"))
    dense_weight = float(_read_setting("STUDY_DENSE_WEIGHT", secrets, "0.6"))

    rag_config = RAGConfig(
        chunk_size=max(200, min(4000, chunk_size)),
        chunk_overlap=max(0, min(chunk_overlap, chunk_size - 50)),
        top_k=max(1, min(20, top_k)),
        dense_weight=max(0.0, min(1.0, dense_weight)),
        sparse_weight=round(1.0 - max(0.0, min(1.0, dense_weight)), 2),
        embedding_backend=emb_backend,
    )

    provider_key = requested_provider
    api_key = ""
    base_url: str | None = None

    if provider_key == "auto":
        if google_key:
            provider_key, api_key = "gemini", google_key
        elif groq_key:
            provider_key, api_key = "groq", groq_key
        elif openai_key:
            provider_key, api_key = "openai", openai_key
        elif openrouter_key:
            provider_key, api_key = "openrouter", openrouter_key
        elif _read_setting("STUDY_ENABLE_OLLAMA", secrets, "false").lower() == "true":
            provider_key = "ollama"
            base_url = ollama_url or "http://localhost:11434/v1"
        else:
            provider_key = "offline"
    else:
        key_map = {
            "gemini": google_key,
            "groq": groq_key,
            "openai": openai_key,
            "openrouter": openrouter_key,
        }
        api_key = key_map.get(provider_key, "")
        if provider_key == "ollama":
            base_url = ollama_url or "http://localhost:11434/v1"

    llm = build_llm_provider(
        provider=provider_key,
        api_key=api_key,
        model_name=requested_model,
        base_url=base_url,
    )
    is_online = llm.provider_name != "offline-extractive"
    mode_label = "Online AI" if is_online else "Offline Study"

    return BackendRuntime(
        rag_config=rag_config,
        llm_provider=llm,
        google_api_key=google_key or None,
        mode_label=mode_label,
        is_online=is_online,
    )
