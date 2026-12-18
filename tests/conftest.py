"""Shared pytest fixtures for AI Study Assistant tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_study_assistant.models import RAGConfig
from ai_study_assistant.pipeline import StudyAssistantPipeline
from ai_study_assistant.sample_pdf import get_demo_study_pdfs


class FakeLLMProvider:
    """Deterministic test LLM returning inspectable responses."""

    def __init__(
        self,
        canned_answer: str = "Mocked grounded answer [operating_systems_notes.pdf p.1].",
    ) -> None:
        self.provider_name = "fake-llm"
        self.model_name = "fake-model-v1"
        self.canned_answer = canned_answer
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.canned_answer


@pytest.fixture()
def demo_pdf_paths(tmp_path: Path) -> list[tuple[str, Path]]:
    """Write demo CS study PDFs to a temporary directory and return (name, path) pairs."""
    pairs: list[tuple[str, Path]] = []
    for name, raw_bytes in get_demo_study_pdfs():
        pdf_path = tmp_path / name
        pdf_path.write_bytes(raw_bytes)
        pairs.append((name, pdf_path))
    return pairs


@pytest.fixture()
def fake_llm() -> FakeLLMProvider:
    """Provide a deterministic LLM stub."""
    return FakeLLMProvider()


@pytest.fixture()
def indexed_pipeline(
    demo_pdf_paths: list[tuple[str, Path]],
    fake_llm: FakeLLMProvider,
) -> StudyAssistantPipeline:
    """Return an indexed StudyAssistantPipeline using deterministic hash embeddings."""
    config = RAGConfig(
        chunk_size=300,
        chunk_overlap=40,
        top_k=3,
        embedding_backend="hash",
    )
    pipeline = StudyAssistantPipeline(config=config, llm_provider=fake_llm)
    pipeline.ingest_pdfs([(name, path) for name, path in demo_pdf_paths])
    return pipeline
