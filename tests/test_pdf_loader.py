"""Tests for PDF extraction, normalization, and page-aware chunking."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from ai_study_assistant.pdf_loader import (
    chunk_pdf_pages,
    extract_pdf_pages,
    extract_pdf_pages_with_meta,
    load_and_chunk_pdfs,
    normalize_pdf_text,
)
from ai_study_assistant.sample_pdf import build_text_pdf_bytes


def test_normalize_pdf_text_rejoins_hyphenation_and_collapses_whitespace() -> None:
    raw = "Operating sys-\ntems manage   memo-\nry.\r\n\r\n\r\nNext   paragraph."
    cleaned = normalize_pdf_text(raw)
    assert cleaned == "Operating systems manage memory.\n\nNext paragraph."


def test_extract_pdf_pages_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_bytes = build_text_pdf_bytes(["Page one virtual memory.", "Page two deadlock."])
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(pdf_bytes)

    name, pages = extract_pdf_pages(pdf_path)
    assert name == "notes.pdf"
    assert len(pages) == 2
    assert pages[0][0] == 1
    assert "virtual memory" in pages[0][1].lower()
    assert pages[1][0] == 2
    assert "deadlock" in pages[1][1].lower()


def test_extract_pdf_pages_raises_on_blank_pdf() -> None:
    blank_pdf = build_text_pdf_bytes(["   "])
    with pytest.raises(ValueError, match="No extractable text"):
        extract_pdf_pages(blank_pdf, filename="scanned.pdf")


def test_chunk_pdf_pages_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pdf_pages("notes.pdf", [(1, "Some text")], chunk_size=200, chunk_overlap=200)


def test_load_and_chunk_pdfs_tracks_pages_and_chunk_ids() -> None:
    pdf_a = build_text_pdf_bytes(["A" * 400, "B" * 400])
    chunks, pages_per_file = load_and_chunk_pdfs(
        [("a.pdf", pdf_a)],
        chunk_size=250,
        chunk_overlap=50,
    )
    assert pages_per_file == {"a.pdf": 2}
    assert len(chunks) >= 2
    assert chunks[0].chunk_id.startswith("a.pdf::p1::c")
    assert any(c.page == 2 for c in chunks)


def test_extract_pdf_pages_strips_repeated_headers_and_page_markers() -> None:
    pdf_bytes = build_text_pdf_bytes(
        [
            "21CSE455T — Social Network Analysis (Unit-Wise Short Notes) Page 1 of 3\n"
            "Centrality measures rank influential nodes in a graph.",
            "21CSE455T — Social Network Analysis (Unit-Wise Short Notes) Page 2 of 3\n"
            "Degree centrality counts direct neighbors of a vertex.",
            "21CSE455T — Social Network Analysis (Unit-Wise Short Notes) Page 3 of 3\n"
            "Betweenness centrality tracks shortest paths through a node.",
        ]
    )
    _name, pages = extract_pdf_pages(pdf_bytes, filename="sna.pdf")
    assert len(pages) == 3
    for _page_num, text in pages:
        assert "21CSE455T" not in text
        assert "Unit-Wise Short Notes" not in text
        assert "Page " not in text
    assert "Centrality measures" in pages[0][1]


def _make_scanned_image_pdf(lines: list[str]) -> bytes:
    img = Image.new("RGB", (1100, 440), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += 62
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    return buf.getvalue()


def test_extract_pdf_pages_uses_offline_ocr_for_scanned_images() -> None:
    scanned_pdf = _make_scanned_image_pdf(
        [
            "Unit 1: Virtual Memory",
            "Page Fault: Triggered when a virtual page is missing in RAM.",
            "TLB: Caches recent page translations for fast lookup.",
        ]
    )
    reader = PdfReader(io.BytesIO(scanned_pdf))
    assert (reader.pages[0].extract_text() or "").strip() == ""

    name, pages, ocr_pages = extract_pdf_pages_with_meta(
        scanned_pdf,
        filename="scanned_os.pdf",
    )
    assert name == "scanned_os.pdf"
    assert ocr_pages == 1
    assert len(pages) == 1
    extracted = pages[0][1].lower()
    assert "virtual memory" in extracted
    assert "page fault" in extracted


def test_vision_fallback_runs_when_offline_ocr_yields_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanned_pdf = _make_scanned_image_pdf(["Handwritten-like diagram"])
    monkeypatch.setattr("ai_study_assistant.ocr.extract_ocr_lines_from_image", lambda _img: [])

    seen_calls: list[bytes] = []

    def fake_vision(img_png: bytes) -> str:
        seen_calls.append(img_png)
        return "Unit 3: Deadlocks\nBanker's Algorithm checks for safe allocation sequence."

    _name, pages, ocr_pages = extract_pdf_pages_with_meta(
        scanned_pdf,
        filename="handwritten.pdf",
        vision_fallback=fake_vision,
    )
    assert len(seen_calls) == 1
    assert seen_calls[0].startswith(b"\x89PNG")
    assert ocr_pages == 1
    assert "Banker's Algorithm" in pages[0][1]
