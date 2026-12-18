"""End-to-end RAG pipeline orchestration with latency and retrieval metrics."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from ai_study_assistant.llm import (
    ExtractiveFallbackProvider,
    LLMProvider,
    build_flashcard_prompts,
    build_llm_provider,
    build_qa_prompts,
    build_quiz_prompts,
    build_summary_prompts,
    parse_flashcards_json,
    parse_quiz_json,
    stream_from_provider,
)
from ai_study_assistant.models import (
    DocumentChunk,
    Flashcard,
    IndexStats,
    QueryMetrics,
    QuizQuestion,
    RAGConfig,
    RAGResponse,
    RetrievedChunk,
    SuggestedPrompt,
)
from ai_study_assistant.pdf_loader import load_and_chunk_pdfs_with_meta
from ai_study_assistant.pdf_preview import render_pdf_page_with_highlights
from ai_study_assistant.retriever import HybridRetriever, build_embeddings


def _read_source_bytes(src: Path | BinaryIO | bytes) -> bytes:
    if isinstance(src, bytes):
        return src
    if isinstance(src, Path):
        return src.read_bytes()
    data = src.read()
    if hasattr(src, "seek"):
        src.seek(0)
    return data


class StudyAssistantPipeline:
    """Orchestrates PDF ingestion, hybrid retrieval, generation, and metrics tracking."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        llm_provider: LLMProvider | None = None,
        google_api_key: str | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.google_api_key = google_api_key
        self.llm: LLMProvider = llm_provider or build_llm_provider("offline")
        self.retriever: HybridRetriever | None = None
        self.chunks: list[DocumentChunk] = []
        self.raw_pdfs: dict[str, bytes] = {}
        self.index_stats: IndexStats | None = None
        self.metrics_history: list[QueryMetrics] = []

    def set_llm_provider(self, provider: LLMProvider) -> None:
        """Swap the active LLM provider without re-indexing PDFs."""
        self.llm = provider

    def ingest_pdfs(
        self,
        sources: Sequence[tuple[str, Path | BinaryIO | bytes]],
    ) -> IndexStats:
        """Extract, chunk, and index one or more PDF files."""
        if not sources:
            raise ValueError("Provide at least one PDF file to ingest.")

        t0 = time.perf_counter()
        raw_map: dict[str, bytes] = {}
        normalized_sources: list[tuple[str, bytes]] = []
        for name, src in sources:
            pdf_bytes = _read_source_bytes(src)
            raw_map[name] = pdf_bytes
            normalized_sources.append((name, pdf_bytes))

        vision_attr = getattr(self.llm, "extract_image_text", None)
        vision_fallback: Callable[[bytes], str] | None = (
            vision_attr if callable(vision_attr) else None
        )

        chunks, pages_per_file, ocr_pages = load_and_chunk_pdfs_with_meta(
            sources=normalized_sources,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            vision_fallback=vision_fallback,
        )
        embeddings = build_embeddings(
            backend=self.config.embedding_backend,
            model_name=self.config.embedding_model,
            google_api_key=self.google_api_key,
        )
        self.retriever = HybridRetriever.from_chunks(
            chunks=chunks,
            embeddings=embeddings,
            config=self.config,
        )
        self.chunks = chunks
        self.raw_pdfs = raw_map
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.index_stats = IndexStats(
            total_documents=len(pages_per_file),
            total_pages=sum(pages_per_file.values()),
            total_chunks=len(chunks),
            ocr_pages=ocr_pages,
            ingestion_ms=elapsed_ms,
            embedding_backend=self.config.embedding_backend,
            document_names=list(pages_per_file.keys()),
            suggested_prompts=self.suggest_prompts(),
        )
        return self.index_stats

    def get_page_image_with_meta(
        self,
        source: str,
        page: int,
        scale: float = 1.6,
        highlight_text: str | None = None,
    ) -> tuple[bytes, int, int]:
        """Render a PDF page to PNG bytes with optional highlights and return match count."""
        if source not in self.raw_pdfs:
            raise KeyError(f"PDF preview unavailable for '{source}'.")
        return render_pdf_page_with_highlights(
            self.raw_pdfs[source],
            page_number=page,
            scale=scale,
            highlight_text=highlight_text,
        )

    def get_page_image(
        self,
        source: str,
        page: int,
        scale: float = 1.6,
        highlight_text: str | None = None,
    ) -> tuple[bytes, int]:
        """Render a page of an indexed PDF as PNG bytes for live preview."""
        png_bytes, total_pages, _ = self.get_page_image_with_meta(
            source,
            page=page,
            scale=scale,
            highlight_text=highlight_text,
        )
        return png_bytes, total_pages

    def _require_retriever(self) -> HybridRetriever:
        if self.retriever is None:
            raise RuntimeError("No PDFs have been indexed yet. Call ingest_pdfs() first.")
        return self.retriever

    def _retrieve_for_study_mode(
        self,
        query: str,
        top_k: int,
        source_filter: str | None,
    ) -> tuple[list[RetrievedChunk], float]:
        retriever = self._require_retriever()
        t_ret0 = time.perf_counter()
        sources = retriever.retrieve(query=query, top_k=top_k, source_filter=source_filter)
        if not sources and self.chunks:
            sources = self._fallback_chunks(limit=top_k, source_filter=source_filter)
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        return sources, retrieval_ms

    def _record_metrics(
        self,
        retrieval_ms: float,
        generation_ms: float,
        t_start: float,
        sources: list[RetrievedChunk],
    ) -> QueryMetrics:
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        metrics = QueryMetrics(
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            chunks_retrieved=len(sources),
            provider=self.llm.provider_name,
            model=self.llm.model_name,
        )
        self.metrics_history.append(metrics)
        return metrics

    def _generate_with_fallback(
        self,
        sys_prompt: str,
        usr_prompt: str,
        prepend_notice: bool = True,
    ) -> str:
        """Call active LLM and fall back gracefully to Offline Study on network/API errors."""
        try:
            return self.llm.generate(sys_prompt, usr_prompt)
        except Exception:
            if self.llm.provider_name == "offline-extractive":
                raise
            offline_text = ExtractiveFallbackProvider().generate(sys_prompt, usr_prompt)
            if prepend_notice and "Return ONLY a valid JSON array" not in usr_prompt:
                return (
                    "> *Online AI unreachable — answered from your notes in Offline mode.*\n\n"
                    f"{offline_text}"
                )
            return offline_text

    def _retrieve_for_question(
        self,
        question: str,
        top_k: int | None,
        source_filter: str | None,
    ) -> tuple[list[RetrievedChunk], float]:
        retriever = self._require_retriever()
        t_ret0 = time.perf_counter()
        k = top_k or self.config.top_k
        unit_target = self._extract_unit_target(question)
        if unit_target is not None:
            sources = self._chunks_for_unit_or_section(
                target=unit_target,
                limit=max(k, 8),
                source_filter=source_filter,
            )
            if not sources:
                sources = retriever.retrieve(
                    query=question,
                    top_k=k,
                    source_filter=source_filter,
                )
        elif self._is_overview_query(question):
            sources = self._representative_chunks(
                limit=max(k, 6),
                source_filter=source_filter,
            )
        else:
            sources = retriever.retrieve(
                query=question,
                top_k=k,
                source_filter=source_filter,
            )
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        return sources, retrieval_ms

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> RAGResponse:
        """Answer a student question grounded in indexed PDF chunks."""
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        t_start = time.perf_counter()
        sources, retrieval_ms = self._retrieve_for_question(question, top_k, source_filter)

        t_gen0 = time.perf_counter()
        if not sources:
            answer = "I could not find this in the uploaded notes."
        else:
            sys_prompt, usr_prompt = build_qa_prompts(
                question=question,
                sources=sources,
                chat_history=chat_history,
            )
            answer = self._generate_with_fallback(sys_prompt, usr_prompt)
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        metrics = self._record_metrics(retrieval_ms, generation_ms, t_start, sources)
        return RAGResponse(answer=answer, sources=sources, metrics=metrics)

    def ask_stream(
        self,
        question: str,
        top_k: int | None = None,
        source_filter: str | None = None,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield SSE-ready retrieval, token, and completion events for a student question."""
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        t_start = time.perf_counter()
        sources, retrieval_ms = self._retrieve_for_question(question, top_k, source_filter)
        yield {
            "type": "sources",
            "sources": [item.model_dump() for item in sources],
            "retrieval_ms": retrieval_ms,
        }

        t_gen0 = time.perf_counter()
        chunks_out: list[str] = []
        if not sources:
            msg = "I could not find this in the uploaded notes."
            chunks_out.append(msg)
            yield {"type": "token", "text": msg}
        else:
            sys_prompt, usr_prompt = build_qa_prompts(
                question=question,
                sources=sources,
                chat_history=chat_history,
            )
            try:
                for token in stream_from_provider(self.llm, sys_prompt, usr_prompt):
                    chunks_out.append(token)
                    yield {"type": "token", "text": token}
            except Exception:
                if self.llm.provider_name == "offline-extractive":
                    raise
                if not chunks_out:
                    notice = (
                        "> *Online AI unreachable — answered from your notes "
                        "in Offline mode.*\n\n"
                    )
                    chunks_out.append(notice)
                    yield {"type": "token", "text": notice}
                    for token in ExtractiveFallbackProvider().stream_generate(
                        sys_prompt,
                        usr_prompt,
                    ):
                        chunks_out.append(token)
                        yield {"type": "token", "text": token}

        full_answer = "".join(chunks_out).strip()
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)
        metrics = self._record_metrics(retrieval_ms, generation_ms, t_start, sources)
        yield {
            "type": "done",
            "answer": full_answer,
            "metrics": metrics.model_dump(),
        }

    def summarize(
        self,
        focus_topic: str = "",
        source_filter: str | None = None,
        top_k: int = 10,
    ) -> RAGResponse:
        """Generate a structured study summary over uploaded PDFs."""
        self._require_retriever()
        t_start = time.perf_counter()
        if focus_topic.strip():
            sources, retrieval_ms = self._retrieve_for_study_mode(
                focus_topic.strip(),
                top_k,
                source_filter,
            )
        else:
            t_ret0 = time.perf_counter()
            sources = self._representative_chunks(limit=top_k, source_filter=source_filter)
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        t_gen0 = time.perf_counter()
        sys_prompt, usr_prompt = build_summary_prompts(sources=sources, focus_topic=focus_topic)
        answer = self._generate_with_fallback(sys_prompt, usr_prompt)
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        metrics = self._record_metrics(retrieval_ms, generation_ms, t_start, sources)
        return RAGResponse(answer=answer, sources=sources, metrics=metrics)

    def generate_quiz(
        self,
        topic: str = "",
        num_questions: int = 5,
        source_filter: str | None = None,
        top_k: int = 8,
    ) -> tuple[list[QuizQuestion], RAGResponse]:
        """Generate grounded multiple-choice practice questions."""
        t_start = time.perf_counter()
        pool_limit = max(top_k, num_questions * 3)
        if topic.strip():
            sources, retrieval_ms = self._retrieve_for_study_mode(
                topic.strip(),
                pool_limit,
                source_filter,
            )
        else:
            self._require_retriever()
            t_ret0 = time.perf_counter()
            sources = self._representative_chunks(limit=pool_limit, source_filter=source_filter)
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        t_gen0 = time.perf_counter()
        sys_prompt, usr_prompt = build_quiz_prompts(
            sources=sources,
            num_questions=num_questions,
            topic=topic,
        )
        raw_output = self._generate_with_fallback(
            sys_prompt,
            usr_prompt,
            prepend_notice=False,
        )
        questions = parse_quiz_json(
            raw_output,
            sources=sources,
            num_questions=num_questions,
        )
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        metrics = self._record_metrics(retrieval_ms, generation_ms, t_start, sources)
        response = RAGResponse(answer=raw_output, sources=sources, metrics=metrics)
        return questions, response

    def generate_flashcards(
        self,
        topic: str = "",
        num_cards: int = 6,
        source_filter: str | None = None,
        top_k: int = 8,
    ) -> tuple[list[Flashcard], RAGResponse]:
        """Generate interactive flip flashcards grounded in uploaded PDFs."""
        t_start = time.perf_counter()
        pool_limit = max(top_k, num_cards * 2)
        if topic.strip():
            sources, retrieval_ms = self._retrieve_for_study_mode(
                topic.strip(),
                pool_limit,
                source_filter,
            )
        else:
            self._require_retriever()
            t_ret0 = time.perf_counter()
            sources = self._representative_chunks(limit=pool_limit, source_filter=source_filter)
            retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        t_gen0 = time.perf_counter()
        sys_prompt, usr_prompt = build_flashcard_prompts(
            sources=sources,
            num_cards=num_cards,
            topic=topic,
        )
        raw_output = self._generate_with_fallback(
            sys_prompt,
            usr_prompt,
            prepend_notice=False,
        )
        cards = parse_flashcards_json(
            raw_output,
            sources=sources,
            num_cards=num_cards,
        )
        generation_ms = round((time.perf_counter() - t_gen0) * 1000.0, 2)

        metrics = self._record_metrics(retrieval_ms, generation_ms, t_start, sources)
        response = RAGResponse(answer=raw_output, sources=sources, metrics=metrics)
        return cards, response

    @staticmethod
    def _is_overview_query(question: str) -> bool:
        """Detect broad overview/summary prompts like 'briefly explain' or 'short explain'."""
        tokens = re.findall(r"[a-z0-9]+", question.lower())
        generic = {
            "short",
            "brief",
            "briefly",
            "concise",
            "concisely",
            "quick",
            "quickly",
            "detail",
            "detailed",
            "details",
            "explain",
            "explanation",
            "summary",
            "summarize",
            "summarise",
            "overview",
            "notes",
            "note",
            "pdf",
            "document",
            "docs",
            "file",
            "points",
            "point",
            "key",
            "main",
            "important",
            "topics",
            "topic",
            "syllabus",
            "chapter",
            "chapters",
            "units",
            "unit",
            "all",
            "everything",
            "whole",
            "entire",
            "full",
            "complete",
            "this",
            "that",
            "about",
            "what",
            "is",
            "are",
            "in",
            "the",
            "of",
            "for",
            "to",
            "me",
            "give",
            "please",
            "tell",
            "tldr",
            "gist",
            "describe",
            "kro",
            "karo",
            "batao",
            "bata",
            "samjhao",
            "pura",
            "poora",
        }
        meaningful = [tok for tok in tokens if tok not in generic]
        return len(tokens) > 0 and len(meaningful) == 0

    @staticmethod
    def _extract_unit_target(question: str) -> str | None:
        """Extract a unit or numbered section reference like 'unit 2' or '1.3'."""
        unit_match = re.search(r"\b(unit\s+\d+|chapter\s+\d+)\b", question, flags=re.I)
        if unit_match:
            return re.sub(r"\s+", " ", unit_match.group(1)).lower()
        sec_match = re.search(r"\b(\d+\.\d+)\b", question)
        if sec_match:
            return sec_match.group(1)
        return None

    def _chunks_for_unit_or_section(
        self,
        target: str,
        limit: int,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return chunks belonging to a requested Unit N or numbered section X.Y."""
        candidates = [
            c for c in self.chunks if source_filter is None or c.source == source_filter
        ]
        if not candidates:
            return []

        if target.startswith(("unit ", "chapter ")):
            kind, num_str = target.split(" ", maxsplit=1)
            unit_num = int(num_str)
            start_re = re.compile(rf"\b{kind}\s+{unit_num}\b", flags=re.I)
            next_re = re.compile(rf"\b{kind}\s+{unit_num + 1}\b", flags=re.I)
            collected: list[DocumentChunk] = []
            capturing = False
            for chunk in candidates:
                if not capturing and start_re.search(chunk.text):
                    capturing = True
                elif capturing and next_re.search(chunk.text) and not start_re.search(chunk.text):
                    break
                if capturing:
                    collected.append(chunk)
            return [RetrievedChunk(chunk=c, score=1.0) for c in collected[:limit]]

        sec_re = re.compile(rf"(?<!\d){re.escape(target)}\b")
        matched = [c for c in candidates if sec_re.search(c.text)]
        return [RetrievedChunk(chunk=c, score=1.0) for c in matched[:limit]]

    def _representative_chunks(
        self,
        limit: int,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Pick evenly spaced chunks across pages for broad overview questions."""
        candidates = [
            c for c in self.chunks if source_filter is None or c.source == source_filter
        ]
        if not candidates:
            return []
        by_page: dict[tuple[str, int], DocumentChunk] = {}
        for chunk in candidates:
            key = (chunk.source, chunk.page)
            if key not in by_page:
                by_page[key] = chunk
        ordered = list(by_page.values())
        if len(ordered) <= limit:
            return [RetrievedChunk(chunk=c, score=1.0) for c in ordered]
        step = len(ordered) / limit
        picked = [ordered[int(i * step)] for i in range(limit)]
        return [RetrievedChunk(chunk=c, score=1.0) for c in picked]

    def suggest_prompts(
        self,
        source_filter: str | None = None,
        limit: int = 4,
    ) -> list[SuggestedPrompt]:
        """Generate dynamic quick-prompt chips directly from indexed PDF topics."""
        prompts: list[SuggestedPrompt] = [
            SuggestedPrompt(label="Quick Summary & Notes", query="briefly explain")
        ]
        seen_labels: set[str] = {"quick summary & notes"}
        chunks = [
            c for c in self.chunks if source_filter is None or c.source == source_filter
        ]

        skip_prefixes = (
            "simple meaning",
            "why it is useful",
            "why we use",
            "why detect",
            "real-life",
            "real life",
            "must-know",
            "key technologies",
            "key feature",
            "example",
            "examples",
            "ex",
            "e.g.",
            "figure",
            "downside",
            "limitation",
            "main challenge",
            "how to",
            "how we",
            "what is",
            "page ",
            "semester",
        )

        def _add_topic(raw_label: str, query_text: str) -> None:
            cleaned = re.sub(r"\s*\([^)]*\)", "", raw_label).strip(" :-\u2014")
            cleaned = re.sub(r"\s+", " ", cleaned)
            if len(cleaned) < 4 or cleaned.lower().startswith(skip_prefixes):
                return
            if re.search(r"\b\d{2}[A-Z]{2,5}\d{2,4}[A-Z]?\b", cleaned):
                return
            short = (cleaned[:26].rstrip() + "…") if len(cleaned) > 28 else cleaned
            key = short.lower()
            if key in seen_labels:
                return
            seen_labels.add(key)
            prompts.append(SuggestedPrompt(label=short, query=query_text))

        # Pass 1: numbered sections/units and clean short headings
        for chunk in chunks:
            for raw_line in chunk.text.splitlines():
                line = re.sub(r"^[•\-\*]\s*", "", raw_line.strip()).strip()
                if not line or len(line) > 85:
                    continue
                sec_match = re.match(r"^(?:\d+\.\d+)\s+(.+)$", line)
                if sec_match:
                    topic = sec_match.group(1).strip()
                    _add_topic(topic, f"Explain {topic} in short and detailed points")
                elif re.match(r"^(?:unit|chapter)\s+\d+\s*:", line, re.I):
                    _add_topic(line, f"Explain {line.split(':', 1)[0].strip()}")
                elif (
                    len(line.split()) in {2, 3, 4, 5}
                    and line[0].isupper()
                    and not re.search(r"[.!?:;=]", line)
                    and not line.isupper()
                ):
                    _add_topic(line, f"Explain {line} in short and detailed points")
                if len(prompts) >= limit:
                    return prompts[:limit]

        # Pass 2: defined terms ("Term: definition")
        for chunk in chunks:
            for raw_line in chunk.text.splitlines():
                line = re.sub(r"^[•\-\*]\s*", "", raw_line.strip()).strip()
                term_match = re.match(r"^([A-Za-z][A-Za-z0-9+/\-() ]{2,34}?)\s*:\s+\S+", line)
                if term_match:
                    term = term_match.group(1).strip()
                    _add_topic(term, f"Explain {term} in short and detailed points")
                if len(prompts) >= limit:
                    return prompts[:limit]

        # Subject-neutral fallbacks if the PDF has few headings/definitions
        neutral_fallbacks = [
            SuggestedPrompt(label="Key Definitions", query="List and explain key definitions"),
            SuggestedPrompt(label="Important Concepts", query="Explain the important concepts"),
            SuggestedPrompt(label="Main Takeaways", query="What are the main exam takeaways?"),
        ]
        for fb in neutral_fallbacks:
            if len(prompts) >= limit:
                break
            if fb.label.lower() not in seen_labels:
                prompts.append(fb)
        return prompts[:limit]

    def _fallback_chunks(
        self,
        limit: int,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        filtered = [
            c for c in self.chunks if source_filter is None or c.source == source_filter
        ][:limit]
        return [RetrievedChunk(chunk=c, score=0.0) for c in filtered]

    def save_index(self, directory: Path) -> None:
        """Persist the active hybrid index, PDFs, and stats metadata to disk."""
        self._require_retriever().save(directory)
        if self.raw_pdfs:
            pdfs_dir = directory / "pdfs"
            pdfs_dir.mkdir(parents=True, exist_ok=True)
            manifest: list[dict[str, str]] = []
            for idx, (source_name, pdf_bytes) in enumerate(self.raw_pdfs.items()):
                filename = f"doc_{idx}.pdf"
                (pdfs_dir / filename).write_bytes(pdf_bytes)
                manifest.append({"source": source_name, "filename": filename})
            (directory / "pdf_manifest.json").write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )
        if self.index_stats is not None:
            (directory / "stats.json").write_text(
                self.index_stats.model_dump_json(indent=2),
                encoding="utf-8",
            )

    def load_index(self, directory: Path) -> None:
        """Load a persisted hybrid index, PDFs, and stats metadata from disk."""
        cfg_path = directory / "config.json"
        if cfg_path.exists():
            self.config = RAGConfig.model_validate_json(cfg_path.read_text(encoding="utf-8"))

        embeddings = build_embeddings(
            backend=self.config.embedding_backend,
            model_name=self.config.embedding_model,
            google_api_key=self.google_api_key,
        )
        self.retriever = HybridRetriever.load(directory, embeddings=embeddings)
        self.chunks = list(self.retriever.chunks)

        raw_map: dict[str, bytes] = {}
        manifest_path = directory / "pdf_manifest.json"
        pdfs_dir = directory / "pdfs"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for entry in manifest:
                src_name = str(entry["source"])
                pdf_file = pdfs_dir / str(entry["filename"])
                if pdf_file.exists():
                    raw_map[src_name] = pdf_file.read_bytes()
        self.raw_pdfs = raw_map

        stats_path = directory / "stats.json"
        if stats_path.exists():
            self.index_stats = IndexStats.model_validate_json(
                stats_path.read_text(encoding="utf-8")
            )
            return

        docs = sorted({c.source for c in self.chunks})
        pages = {(c.source, c.page) for c in self.chunks}
        self.index_stats = IndexStats(
            total_documents=len(docs),
            total_pages=len(pages),
            total_chunks=len(self.chunks),
            ingestion_ms=0.0,
            embedding_backend=self.config.embedding_backend,
            document_names=docs,
            suggested_prompts=self.suggest_prompts(),
        )
