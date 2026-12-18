"""Hybrid retriever combining FAISS dense search and BM25 sparse search via RRF."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ai_study_assistant.models import DocumentChunk, RAGConfig, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 and deterministic embeddings."""
    return _TOKEN_RE.findall(text.lower())


class DeterministicHashEmbeddings(Embeddings):
    """Lightweight offline embeddings using signed feature hashing over tokens and trigrams.

    Useful for unit tests, CI, and environments without model downloads or API keys.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = tokenize(text)
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "big")
            bucket = raw % self.dimensions
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts."""
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._embed_one(text)


def build_embeddings(
    backend: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    google_api_key: str | None = None,
) -> Embeddings:
    """Instantiate the configured LangChain Embeddings backend."""
    if backend == "auto":
        # Prefer locally cached neural embeddings without blocking offline startup
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            return HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception:
            if google_api_key:
                try:
                    return build_embeddings(
                        "gemini",
                        model_name=model_name,
                        google_api_key=google_api_key,
                    )
                except Exception:
                    return DeterministicHashEmbeddings()
            return DeterministicHashEmbeddings()
    if backend == "hash":
        return DeterministicHashEmbeddings()
    if backend == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )
    if backend == "gemini":
        if not google_api_key:
            raise ValueError("google_api_key is required when embedding_backend='gemini'.")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings.model_validate(
            {
                "model": "models/gemini-embedding-001",
                "google_api_key": google_api_key,
            }
        )
    raise ValueError(f"Unsupported embedding backend: {backend}")


class BM25Index:
    """Pure-Python BM25Okapi sparse index over DocumentChunks."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}

        df: Counter[str] = Counter()
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            df.update(counts.keys())

        n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        for term, freq in df.items():
            self._idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[tuple[DocumentChunk, float]]:
        """Return top_k chunks sorted by BM25 score descending."""
        if not self.chunks or self._avgdl == 0.0:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[int, float]] = []
        for idx, doc_counts in enumerate(self._doc_freqs):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = doc_counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in scored[:top_k]]


class HybridRetriever:
    """Hybrid dense (FAISS) + sparse (BM25) retriever fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        vector_store: FAISS,
        bm25_index: BM25Index,
        config: RAGConfig,
    ) -> None:
        self._chunks_by_id = {c.chunk_id: c for c in chunks}
        self._chunks = chunks
        self._vector_store = vector_store
        self._bm25 = bm25_index
        self.config = config

    @property
    def chunks(self) -> list[DocumentChunk]:
        """Return indexed chunks in insertion order."""
        return self._chunks

    @classmethod
    def from_chunks(
        cls,
        chunks: list[DocumentChunk],
        embeddings: Embeddings,
        config: RAGConfig | None = None,
    ) -> HybridRetriever:
        """Build a FAISS + BM25 hybrid retriever from document chunks."""
        if not chunks:
            raise ValueError("Cannot build HybridRetriever from an empty chunk list.")

        cfg = config or RAGConfig()
        lc_docs = [
            Document(
                page_content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "page": chunk.page,
                    "char_count": chunk.char_count,
                },
            )
            for chunk in chunks
        ]
        vector_store = FAISS.from_documents(lc_docs, embeddings)
        bm25_index = BM25Index(chunks)
        return cls(
            chunks=chunks,
            vector_store=vector_store,
            bm25_index=bm25_index,
            config=cfg,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k relevant chunks using weighted Reciprocal Rank Fusion."""
        k = top_k or self.config.top_k
        pool_size = max(k * 3, 15)
        rrf_k = 60

        dense_filter: dict[str, Any] | None = (
            {"source": source_filter} if source_filter else None
        )
        dense_docs = self._vector_store.similarity_search(
            query,
            k=pool_size,
            filter=dense_filter,
        )

        dense_ranks: dict[str, int] = {}
        for rank, doc in enumerate(dense_docs, start=1):
            chunk_id = str(doc.metadata["chunk_id"])
            if chunk_id not in dense_ranks:
                dense_ranks[chunk_id] = rank

        sparse_hits = self._bm25.search(query, top_k=pool_size * 2)
        sparse_ranks: dict[str, int] = {}
        rank_counter = 1
        for chunk, _bm25_score in sparse_hits:
            if source_filter and chunk.source != source_filter:
                continue
            sparse_ranks[chunk.chunk_id] = rank_counter
            rank_counter += 1
            if rank_counter > pool_size:
                break

        candidate_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        fused: list[RetrievedChunk] = []
        for chunk_id in candidate_ids:
            chunk = self._chunks_by_id[chunk_id]
            d_rank = dense_ranks.get(chunk_id)
            s_rank = sparse_ranks.get(chunk_id)
            score = 0.0
            if d_rank is not None:
                score += self.config.dense_weight / (rrf_k + d_rank)
            if s_rank is not None:
                score += self.config.sparse_weight / (rrf_k + s_rank)
            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(score, 6),
                    dense_rank=d_rank,
                    sparse_rank=s_rank,
                )
            )

        fused.sort(key=lambda item: item.score, reverse=True)
        return fused[:k]

    def save(self, directory: Path) -> None:
        """Persist FAISS index, chunks, and config to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        self._vector_store.save_local(str(directory / "faiss_index"))
        chunks_payload = [chunk.model_dump() for chunk in self._chunks]
        (directory / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2),
            encoding="utf-8",
        )
        (directory / "config.json").write_text(
            self.config.model_dump_json(indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path, embeddings: Embeddings) -> HybridRetriever:
        """Load a previously saved HybridRetriever from disk."""
        config_path = directory / "config.json"
        chunks_path = directory / "chunks.json"
        faiss_dir = directory / "faiss_index"

        config = RAGConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
        vector_store = FAISS.load_local(
            str(faiss_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        bm25_index = BM25Index(chunks)
        return cls(
            chunks=chunks,
            vector_store=vector_store,
            bm25_index=bm25_index,
            config=config,
        )
