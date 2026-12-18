"""Pydantic data models for the AI Study Assistant RAG pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A normalized text chunk extracted from a specific PDF page."""

    chunk_id: str
    text: str
    source: str
    page: int = Field(ge=1)
    char_count: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    """A document chunk with hybrid retrieval ranking metadata."""

    chunk: DocumentChunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None


class QueryMetrics(BaseModel):
    """Timing and execution metrics for a single RAG query."""

    retrieval_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    chunks_retrieved: int = Field(ge=0)
    provider: str
    model: str


class RAGResponse(BaseModel):
    """Full response returned by the study assistant pipeline."""

    answer: str
    sources: list[RetrievedChunk]
    metrics: QueryMetrics


class SuggestedPrompt(BaseModel):
    """A suggested quick-prompt chip generated from indexed PDF topics."""

    label: str
    query: str


class IndexStats(BaseModel):
    """Summary statistics about the currently indexed study materials."""

    total_documents: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    ocr_pages: int = Field(default=0, ge=0)
    ingestion_ms: float = Field(ge=0.0)
    embedding_backend: str
    document_names: list[str] = Field(default_factory=list)
    suggested_prompts: list[SuggestedPrompt] = Field(default_factory=list)


class QuizQuestion(BaseModel):
    """A grounded practice multiple-choice question derived from PDF notes."""

    question: str
    options: list[str] = Field(min_length=2)
    correct_option: str
    explanation: str
    citation: str


class Flashcard(BaseModel):
    """An interactive flip flashcard grounded in uploaded study notes."""

    card_id: str
    front: str
    back: str
    hint: str = ""
    citation: str = ""


class RAGConfig(BaseModel):
    """Configuration options for chunking, embeddings, and hybrid retrieval."""

    chunk_size: int = Field(default=800, ge=150, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    embedding_backend: Literal["auto", "huggingface", "gemini", "hash"] = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class PersistedChatMessage(BaseModel):
    """A persisted user question + grounded assistant response turn."""

    question: str
    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)
    metrics: QueryMetrics | None = None


class PersistedSummary(BaseModel):
    """A persisted study guide output with its cited chunks."""

    focus_topic: str = ""
    answer: str
    sources: list[RetrievedChunk] = Field(default_factory=list)


class WorkspaceStudyState(BaseModel):
    """Complete per-session study progress saved across reloads and restarts."""

    chat_messages: list[PersistedChatMessage] = Field(default_factory=list)
    flashcards: list[Flashcard] = Field(default_factory=list)
    flashcard_mastery: dict[str, str] = Field(default_factory=dict)
    flashcard_index: int = Field(default=0, ge=0)
    summary: PersistedSummary | None = None
    quiz_questions: list[QuizQuestion] = Field(default_factory=list)
    quiz_answers: dict[str, str] = Field(default_factory=dict)
    active_tool: Literal["chat", "flashcards", "summary", "quiz"] = "chat"
    source_filter: str | None = None
    mode: Literal["offline", "online"] = "offline"
    provider: str = ""
