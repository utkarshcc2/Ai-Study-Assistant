"""Integration tests for StudyAssistantPipeline and LLM prompt/response handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_study_assistant.llm import build_llm_provider, parse_quiz_json
from ai_study_assistant.models import RAGConfig
from ai_study_assistant.pipeline import StudyAssistantPipeline
from tests.conftest import FakeLLMProvider


def test_pipeline_requires_ingestion_before_query() -> None:
    pipeline = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    with pytest.raises(RuntimeError, match="No PDFs have been indexed"):
        pipeline.ask("What is paging?")


def test_pipeline_ask_records_metrics_and_citations(
    indexed_pipeline: StudyAssistantPipeline,
    fake_llm: FakeLLMProvider,
) -> None:
    assert indexed_pipeline.index_stats is not None
    assert indexed_pipeline.index_stats.total_documents == 2
    assert indexed_pipeline.index_stats.total_pages == 4

    response = indexed_pipeline.ask("Explain page fault and TLB.")
    assert "operating_systems_notes.pdf" in response.answer
    assert response.sources
    assert response.metrics.chunks_retrieved == len(response.sources)
    assert response.metrics.provider == "fake-llm"
    assert len(indexed_pipeline.metrics_history) == 1
    assert "Study Material Context:" in fake_llm.calls[0][1]


def test_pipeline_rejects_empty_question(indexed_pipeline: StudyAssistantPipeline) -> None:
    with pytest.raises(ValueError, match="Question cannot be empty"):
        indexed_pipeline.ask("   ")


def test_pipeline_summarize_and_quiz_parsing(
    indexed_pipeline: StudyAssistantPipeline,
) -> None:
    summary_resp = indexed_pipeline.summarize(focus_topic="ACID")
    assert summary_resp.sources

    quiz_json = """```json
    [
      {
        "question": "What does TLB cache?",
        "options": ["A) Page translations", "B) SQL joins", "C) Disk blocks", "D) Locks"],
        "correct_option": "A) Page translations",
        "explanation": "TLB caches recent virtual-to-physical page translations.",
        "citation": "[operating_systems_notes.pdf p.1]"
      }
    ]
    ```"""
    indexed_pipeline.set_llm_provider(FakeLLMProvider(canned_answer=quiz_json))
    questions, quiz_resp = indexed_pipeline.generate_quiz(topic="TLB", num_questions=1)
    assert len(questions) == 1
    assert questions[0].correct_option == "A) Page translations"
    assert quiz_resp.sources


def test_offline_provider_and_malformed_quiz_fallback(
    indexed_pipeline: StudyAssistantPipeline,
) -> None:
    offline = build_llm_provider("offline")
    indexed_pipeline.set_llm_provider(offline)

    qa_resp = indexed_pipeline.ask("What is BCNF?")
    assert "### Short Explanation" in qa_resp.answer
    assert "### Detailed Points" in qa_resp.answer
    assert not qa_resp.answer.rstrip().endswith("):")

    summary_resp = indexed_pipeline.summarize(focus_topic="ACID")
    assert "Study Guide — Key Concepts" in summary_resp.answer

    fallback_questions = parse_quiz_json("not valid json", sources=qa_resp.sources)
    assert len(fallback_questions) >= 1
    assert all(q.correct_option in q.options for q in fallback_questions)
    assert fallback_questions[0].citation.startswith("[")


def test_pipeline_save_and_load_roundtrip(
    indexed_pipeline: StudyAssistantPipeline,
    tmp_path: Path,
) -> None:
    idx_dir = tmp_path / "rag_index"
    indexed_pipeline.save_index(idx_dir)

    restored = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    restored.load_index(idx_dir)
    assert restored.index_stats is not None
    assert restored.index_stats.total_documents == 2
    resp = restored.ask("What is Write-Ahead Logging?")
    assert resp.sources
    png_bytes, total_pages = restored.get_page_image("operating_systems_notes.pdf", 1)
    assert total_pages == 2
    assert png_bytes.startswith(b"\x89PNG")


def test_pipeline_flashcards_and_page_preview(
    indexed_pipeline: StudyAssistantPipeline,
) -> None:
    flashcard_json = """[
      {
        "front": "What is a Page Fault?",
        "back": "Occurs when a process accesses a virtual page not mapped in RAM.",
        "hint": "Virtual memory miss",
        "citation": "[operating_systems_notes.pdf p.1]"
      }
    ]"""
    indexed_pipeline.set_llm_provider(FakeLLMProvider(canned_answer=flashcard_json))
    cards, resp = indexed_pipeline.generate_flashcards(topic="Virtual Memory", num_cards=1)
    assert len(cards) == 1
    assert cards[0].front == "What is a Page Fault?"
    assert resp.sources

    indexed_pipeline.set_llm_provider(build_llm_provider("offline"))
    offline_cards, _ = indexed_pipeline.generate_flashcards(topic="ACID", num_cards=4)
    assert len(offline_cards) >= 2
    assert all(c.front and c.back for c in offline_cards)

    png_bytes, total_pages = indexed_pipeline.get_page_image("operating_systems_notes.pdf", 1)
    assert total_pages == 2
    assert png_bytes.startswith(b"\x89PNG")


def test_overview_query_filters_boilerplate_and_uses_compact_citations() -> None:
    from ai_study_assistant.sample_pdf import build_text_pdf_bytes

    pdf_bytes = build_text_pdf_bytes(
        [
            "21CSE455T • SEVENTH SEMESTER • COMPLETE UNIT-WISE NOTES\n"
            "Social Network Analysis — Easy Exam Notes (Units 1-5)\n"
            "Unit 1: Introduction\n"
            "1.1 Semantic Web (Making the Internet Smart)\n"
            "Simple Meaning: The Semantic Web adds clear meaning to data so machines can "
            "understand it.\n"
            "Metadata: Data about data such as author name and topic.\n"
            "Ex: Self-driving cars connected to smart cities.\n"
            "Ex: AI mood therapists.",
            "Unit 2: Ontology Languages\n"
            "2.1 Ontology Languages for the Semantic Web\n"
            "RDF (Resource Description Framework): Stores every fact as a Triple "
            "(Subject, Predicate, Object).\n"
            "OWL (Web Ontology Language): Defines strict rules and automated reasoning.\n"
            "Trust Transitivity: If A trusts B and B trusts C, then A may indirectly trust C.\n"
            "Example calculation: 0.8 x 0.7 =",
        ]
    )
    long_name = "Social Network Analysis (21CSE455T) — Easy Exam Notes (Units 1-5).pdf"
    pipeline = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    pipeline.ingest_pdfs([(long_name, pdf_bytes)])

    resp = pipeline.ask("briefly explain")
    assert "### Short Summary" in resp.answer
    assert "### Detailed Points by Topic" in resp.answer
    assert "SEVENTH SEMESTER" not in resp.answer
    assert "21CSE455T" not in resp.answer
    assert "0.8 x 0.7 =" not in resp.answer
    assert "- **Ex:**" not in resp.answer
    assert "Semantic Web" in resp.answer
    assert "[p.1]" not in resp.answer
    assert long_name not in resp.answer
    assert any(src.chunk.page == 1 for src in resp.sources)

    unit_resp = pipeline.ask("explain unit 2")
    assert "RDF" in unit_resp.answer or "Ontology" in unit_resp.answer
    assert "[p.2]" not in unit_resp.answer
    assert any(src.chunk.page == 2 for src in unit_resp.sources)

    topic_resp = pipeline.ask("What is Trust Transitivity?")
    assert topic_resp.answer
    assert "### Short Explanation" in topic_resp.answer
    assert "### Detailed Points" in topic_resp.answer
    assert "Trust Transitivity" in topic_resp.answer

    prompts = pipeline.suggest_prompts()
    labels = " ".join(p.label for p in prompts)
    assert "Semantic Web" in labels
    assert "Page Fault" not in labels
    assert "3NF" not in labels


def test_online_failure_falls_back_gracefully_to_offline(
    indexed_pipeline: StudyAssistantPipeline,
) -> None:
    class FailingLLM:
        provider_name = "broken-online"
        model_name = "broken-v1"

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise RuntimeError("Simulated API outage")

    indexed_pipeline.set_llm_provider(FailingLLM())
    resp = indexed_pipeline.ask("What is a page fault?")
    assert "Online AI unreachable" in resp.answer
    assert "### Short Explanation" in resp.answer


def test_ask_stream_emits_sources_tokens_and_done(
    indexed_pipeline: StudyAssistantPipeline,
) -> None:
    indexed_pipeline.set_llm_provider(build_llm_provider("offline"))
    events = list(indexed_pipeline.ask_stream("What is a page fault?"))
    assert events[0]["type"] == "sources"
    assert events[0]["sources"]
    token_events = [ev for ev in events if ev["type"] == "token"]
    assert len(token_events) >= 2
    assert events[-1]["type"] == "done"
    assert "Short Explanation" in events[-1]["answer"]
    assert events[-1]["metrics"]["chunks_retrieved"] >= 1


def test_offline_quiz_generates_unique_concept_mcqs_without_page_guesses() -> None:
    from ai_study_assistant.sample_pdf import build_text_pdf_bytes

    pdf_bytes = build_text_pdf_bytes(
        [
            "Unit 1: Introduction\n"
            "1.1 Semantic Web (Making the Internet Smart)\n"
            "Simple Meaning: The Semantic Web adds clear meaning so machines understand data.\n"
            "Linked Data: Connecting different datasets so machines jump between facts.\n"
            "Metadata: Data about data such as author name and webpage topic.\n"
            "Unit 2: Ontologies\n"
            "RDF (Resource Description Framework): Stores every fact as a "
            "Subject-Predicate-Object triple.\n"
            "RDFS (RDF Schema): Defines grammar rules and class hierarchies for RDF data."
        ]
    )
    pipeline = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    pipeline.ingest_pdfs([("Semantic Web Notes.pdf", pdf_bytes)])

    questions, _resp = pipeline.generate_quiz(num_questions=4)
    assert len(questions) == 4
    for q in questions:
        assert "Which section of your study notes" not in q.question
        assert len(set(q.options)) == 4
        assert q.correct_option in q.options
        assert all("(Page " not in opt for opt in q.options)
        assert all("Unit 1:" not in opt and "Unit 2:" not in opt for opt in q.options)


def test_flashcards_and_study_guide_filter_banners_tables_and_truncated_lines() -> None:
    from ai_study_assistant.sample_pdf import build_text_pdf_bytes

    pdf_bytes = build_text_pdf_bytes(
        [
            "21CSE455T • SEVENTH SEMESTER • COMPLETE UNIT-WISE NOTES\n"
            "Unit 1: Introduction\n"
            "1.1 Semantic Web (Making the Internet Smart)\n"
            "Simple Meaning: The Semantic Web adds clear meaning so machines understand data.\n"
            "Metadata: Data about data such as author name and topic.\n"
            "Linked Data: Connecting different datasets so machines jump across facts.\n"
            "What Users Do & Examples\n"
            "Tool Type Best Used For (Easy Exam Points)\n"
            "Human + Machine working as one\n"
            "1.4 Components of SNA\n"
            "Nodes (Vertices): Entities represented as dots in a graph.\n"
            "Edges (Links): Relationships connecting nodes.\n"
            "Can be Directed (one-way, like Twitter follow) or"
        ]
    )
    pipeline = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    pipeline.ingest_pdfs([("sna_notes.pdf", pdf_bytes)])

    cards, _ = pipeline.generate_flashcards(num_cards=4)
    assert len(cards) == 4
    for card in cards:
        assert "21CSE455T" not in card.front
        assert "SEVENTH SEMESTER" not in card.front
        assert "What Users Do" not in card.front
        assert card.back

    guide = pipeline.summarize()
    assert "What Users Do & Examples" not in guide.answer
    assert "Tool Type Best Used For" not in guide.answer
    assert "Human + Machine working as one" not in guide.answer
    assert "Simple Meaning:" not in guide.answer
    assert not guide.answer.rstrip().endswith(" or")
    assert "Semantic Web" in guide.answer
    assert "Metadata" in guide.answer


def test_textbook_overview_and_flashcards_clean_noise() -> None:
    from ai_study_assistant.sample_pdf import build_text_pdf_bytes

    pdf_bytes = build_text_pdf_bytes(
        [
            "Speech and Language Processing.\n"
            "Daniel Jurafsky & James H.\n"
            "Draft of December 29, 2021.\n"
            "“I want to talk the dialect of your people.\n"
            "It's no use of talking unless people understand what you say.” "
            "Zora Neale Hurston, Moses, Man of the Mountain 1939, p.\n"
            "121 This chapter introduces machine translation (MT) cleanly.\n"
            "10.1 Encoder-Decoder Models\n"
            "Encoder-Decoder Models: Map an input sequence to an output sequence.\n"
            "0.2, a: 0.1, witch: 0.1).\n"
            "0.1, and 0.1, and chose the word based on which side comes up.\n"
            "There is a representational bottleneck when compressing long inputs into one vector.",
            "6 CHAPTER 10 • MACHINE TRANSLATION AND ENCODER-DECODER MODELS\n"
            "(10.6) [El jefe]i dio con un libro.\n"
            "/0i Mostr'o a un descifrador ambulante.\n"
            "[The boss] came upon a book.\n"
            "information from the entire source sentence to pass through this bottleneck.\n"
            "Attention Mechanism: Computes dynamic context vectors over encoder hidden states.",
            "8 CHAPTER 10 • MACHINE TRANSLATION AND ENCODER-DECODER MODELS\n"
            "Teacher Forcing: Feeds ground-truth target tokens during decoder training.\n"
            "Beam Search: Maintains top candidate translations at each decoding step.",
        ]
    )
    pipeline = StudyAssistantPipeline(config=RAGConfig(embedding_backend="hash"))
    pipeline.ingest_pdfs([("Unit-5 10 (1).pdf", pdf_bytes)])

    cards, _ = pipeline.generate_flashcards(num_cards=6)
    assert cards
    for card in cards:
        assert card.front != "What is There?"
        assert "There?" not in card.front
        assert "Daniel Jurafsky" not in card.front
        assert "Draft of December" not in card.front

    resp = pipeline.ask("briefly explain")
    assert resp.answer.count("#### Key Concepts") <= 1
    assert "Daniel Jurafsky" not in resp.answer
    assert "Draft of December" not in resp.answer
    assert "Speech and Language Processing" not in resp.answer
    assert "CHAPTER 10" not in resp.answer
    assert "Mostr'o" not in resp.answer
    assert "information from the entire source sentence" not in resp.answer
    assert "Zora Neale Hurston" not in resp.answer
    assert "witch: 0.1" not in resp.answer
    assert "0.1, and 0.1" not in resp.answer
    assert "Encoder-Decoder Models" in resp.answer or "Attention Mechanism" in resp.answer
