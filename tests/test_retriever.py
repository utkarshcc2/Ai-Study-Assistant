"""Tests for BM25, FAISS hybrid retrieval, filtering, and persistence."""

from __future__ import annotations

from pathlib import Path

from ai_study_assistant.models import DocumentChunk, RAGConfig
from ai_study_assistant.retriever import (
    BM25Index,
    DeterministicHashEmbeddings,
    HybridRetriever,
)


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="os.pdf::p1::c0",
            text="Translation Lookaside Buffer (TLB) speeds up virtual memory page translation.",
            source="os.pdf",
            page=1,
            char_count=76,
        ),
        DocumentChunk(
            chunk_id="dbms.pdf::p1::c0",
            text="B+ Trees store data pointers in linked leaf nodes for fast range queries.",
            source="dbms.pdf",
            page=1,
            char_count=73,
        ),
        DocumentChunk(
            chunk_id="dbms.pdf::p2::c0",
            text="Two-Phase Locking guarantees conflict serializability in transactions.",
            source="dbms.pdf",
            page=2,
            char_count=70,
        ),
    ]


def test_bm25_ranks_exact_keyword_match_first() -> None:
    index = BM25Index(_sample_chunks())
    hits = index.search("TLB virtual memory", top_k=2)
    assert hits
    assert hits[0][0].chunk_id == "os.pdf::p1::c0"
    assert index.search("   ", top_k=2) == []


def test_hybrid_retriever_filter_and_save_load(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    embeddings = DeterministicHashEmbeddings()
    cfg = RAGConfig(top_k=2, embedding_backend="hash")
    retriever = HybridRetriever.from_chunks(chunks, embeddings=embeddings, config=cfg)

    filtered = retriever.retrieve("serializability TLB", top_k=3, source_filter="dbms.pdf")
    assert filtered
    assert all(item.chunk.source == "dbms.pdf" for item in filtered)

    save_dir = tmp_path / "saved_idx"
    retriever.save(save_dir)
    loaded = HybridRetriever.load(save_dir, embeddings=embeddings)

    reloaded_hits = loaded.retrieve("Translation Lookaside Buffer", top_k=1)
    assert len(reloaded_hits) == 1
    assert reloaded_hits[0].chunk.chunk_id == "os.pdf::p1::c0"
