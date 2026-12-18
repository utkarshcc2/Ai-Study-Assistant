"""Tests for backend-only online/offline auto-configuration."""

from __future__ import annotations

import pytest

from ai_study_assistant.config import resolve_backend, resolve_session_mode
from ai_study_assistant.retriever import DeterministicHashEmbeddings, build_embeddings


def test_resolve_backend_defaults_to_offline_without_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "STUDY_LLM_PROVIDER",
        "STUDY_EMBEDDING_BACKEND",
    ):
        monkeypatch.delenv(var, raising=False)

    runtime = resolve_backend()
    assert runtime.is_online is False
    assert runtime.mode_label == "Offline Study"
    assert runtime.llm_provider.provider_name == "offline-extractive"
    assert runtime.rag_config.embedding_backend == "auto"


def test_resolve_backend_picks_groq_from_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("STUDY_LLM_PROVIDER", "auto")

    runtime = resolve_backend(secrets={"GROQ_API_KEY": "gsk_test_key"})
    assert runtime.is_online is True
    assert runtime.mode_label == "Online AI"
    assert runtime.llm_provider.provider_name == "groq"


def test_build_embeddings_auto_falls_back_to_hash_when_offline() -> None:
    emb = build_embeddings("auto", model_name="nonexistent/local-model-xyz")
    assert isinstance(emb, DeterministicHashEmbeddings)


def test_resolve_session_mode_switches_between_offline_and_online(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    llm_off, label_off, online_off = resolve_session_mode("offline")
    assert online_off is False
    assert label_off == "Offline Study"
    assert llm_off.provider_name == "offline-extractive"

    llm_on, label_on, online_on = resolve_session_mode(
        "online",
        provider="groq",
        api_key="gsk_demo_key",
    )
    assert online_on is True
    assert label_on == "Online AI"
    assert llm_on.provider_name == "groq"

    with pytest.raises(ValueError, match="API key"):
        resolve_session_mode("online", provider="gemini", api_key="")
