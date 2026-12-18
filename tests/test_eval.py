"""Tests for the retrieval benchmark evaluation module."""

from __future__ import annotations

from ai_study_assistant.eval import run_demo_benchmark


def test_demo_benchmark_achieves_high_hit_rate() -> None:
    summary = run_demo_benchmark(embedding_backend="hash", top_k=3)
    assert summary.num_cases == 4
    assert summary.hit_rate >= 0.75
    assert summary.mrr >= 0.5
    assert summary.keyword_recall >= 0.75
    assert summary.avg_retrieval_ms >= 0.0
