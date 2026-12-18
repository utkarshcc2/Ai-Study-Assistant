"""Retrieval quality and latency evaluation runner for the Study Assistant."""

from __future__ import annotations

import json
import time

from pydantic import BaseModel

from ai_study_assistant.models import RAGConfig
from ai_study_assistant.pipeline import StudyAssistantPipeline
from ai_study_assistant.sample_pdf import get_demo_study_pdfs


class EvalCase(BaseModel):
    """Single retrieval benchmark test case."""

    query: str
    expected_source: str
    expected_page: int
    expected_keyword: str


class EvalResult(BaseModel):
    """Per-query evaluation metrics."""

    query: str
    hit_at_k: bool
    reciprocal_rank: float
    keyword_hit: bool
    retrieval_ms: float


class EvalSummary(BaseModel):
    """Aggregate benchmark results across all evaluation cases."""

    num_cases: int
    top_k: int
    hit_rate: float
    mrr: float
    keyword_recall: float
    avg_retrieval_ms: float
    results: list[EvalResult]


DEFAULT_DEMO_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        query="What is a page fault and how does TLB help?",
        expected_source="operating_systems_notes.pdf",
        expected_page=1,
        expected_keyword="tlb",
    ),
    EvalCase(
        query="List the four Coffman conditions for deadlock.",
        expected_source="operating_systems_notes.pdf",
        expected_page=2,
        expected_keyword="circular wait",
    ),
    EvalCase(
        query="Why do B+ Trees work well for range scans?",
        expected_source="dbms_notes.pdf",
        expected_page=1,
        expected_keyword="leaf nodes",
    ),
    EvalCase(
        query="Explain Write-Ahead Logging and 2PL in transactions.",
        expected_source="dbms_notes.pdf",
        expected_page=2,
        expected_keyword="serializability",
    ),
]


def evaluate_retrieval(
    pipeline: StudyAssistantPipeline,
    cases: list[EvalCase],
    top_k: int = 3,
) -> EvalSummary:
    """Measure Hit@K, MRR, keyword recall, and retrieval latency on benchmark queries."""
    if pipeline.retriever is None:
        raise RuntimeError("Pipeline must be indexed before running evaluation.")
    if not cases:
        raise ValueError("Evaluation cases cannot be empty.")

    results: list[EvalResult] = []
    for case in cases:
        t0 = time.perf_counter()
        hits = pipeline.retriever.retrieve(case.query, top_k=top_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        rr = 0.0
        hit = False
        kw_hit = False
        kw_lower = case.expected_keyword.lower()

        for rank, retrieved in enumerate(hits, start=1):
            c = retrieved.chunk
            if c.source == case.expected_source and c.page == case.expected_page and not hit:
                hit = True
                rr = round(1.0 / rank, 4)
            if kw_lower in c.text.lower():
                kw_hit = True

        results.append(
            EvalResult(
                query=case.query,
                hit_at_k=hit,
                reciprocal_rank=rr,
                keyword_hit=kw_hit,
                retrieval_ms=elapsed_ms,
            )
        )

    n = len(results)
    return EvalSummary(
        num_cases=n,
        top_k=top_k,
        hit_rate=round(sum(1 for r in results if r.hit_at_k) / n, 4),
        mrr=round(sum(r.reciprocal_rank for r in results) / n, 4),
        keyword_recall=round(sum(1 for r in results if r.keyword_hit) / n, 4),
        avg_retrieval_ms=round(sum(r.retrieval_ms for r in results) / n, 3),
        results=results,
    )


def run_demo_benchmark(embedding_backend: str = "hash", top_k: int = 3) -> EvalSummary:
    """Build an index on the built-in CS study PDFs and run benchmark evaluation."""
    config = RAGConfig(
        chunk_size=350,
        chunk_overlap=50,
        top_k=top_k,
        embedding_backend=embedding_backend,  # type: ignore[arg-type]
    )
    pipeline = StudyAssistantPipeline(config=config)
    pipeline.ingest_pdfs(get_demo_study_pdfs())
    return evaluate_retrieval(pipeline, DEFAULT_DEMO_EVAL_CASES, top_k=top_k)


if __name__ == "__main__":
    summary = run_demo_benchmark(embedding_backend="hash", top_k=3)
    print(json.dumps(summary.model_dump(), indent=2))
