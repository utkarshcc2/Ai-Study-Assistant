"""Tests for live PDF page PNG rendering."""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

from ai_study_assistant.pdf_preview import (
    get_pdf_page_count,
    render_pdf_page_png,
    render_pdf_page_with_highlights,
)
from ai_study_assistant.sample_pdf import get_demo_study_pdfs


def test_render_pdf_page_png_returns_valid_png_and_checks_bounds() -> None:
    _name, pdf_bytes = get_demo_study_pdfs()[0]
    assert get_pdf_page_count(pdf_bytes) == 2

    png_bytes, total = render_pdf_page_png(pdf_bytes, page_number=2, scale=1.2)
    assert total == 2
    assert png_bytes.startswith(b"\x89PNG")

    with pytest.raises(ValueError, match="out of range"):
        render_pdf_page_png(pdf_bytes, page_number=5)


def test_render_pdf_page_with_highlights_marks_matching_text() -> None:
    _name, pdf_bytes = get_demo_study_pdfs()[0]

    plain_png, total_plain, count_plain = render_pdf_page_with_highlights(
        pdf_bytes,
        page_number=1,
        scale=1.4,
    )
    highlighted_png, total_hl, count_hl = render_pdf_page_with_highlights(
        pdf_bytes,
        page_number=1,
        scale=1.4,
        highlight_text=(
            "Page Fault occurs when a process accesses a virtual page not currently "
            "mapped in physical RAM."
        ),
    )
    assert total_plain == total_hl == 2
    assert count_plain == 0
    assert count_hl >= 1
    assert highlighted_png.startswith(b"\x89PNG")
    assert highlighted_png != plain_png


def test_render_pdf_page_highlights_scanned_ocr_pages() -> None:
    img = Image.new("RGB", (1050, 360), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((40, 40), "Unit 2: Deadlocks", fill="black", font=font)
    draw.text(
        (40, 110),
        "Coffman Conditions define when system deadlock occurs.",
        fill="black",
        font=font,
    )
    buf = io.BytesIO()
    img.save(buf, format="PDF")
    scanned_pdf = buf.getvalue()

    plain_png, total_plain, count_plain = render_pdf_page_with_highlights(
        scanned_pdf,
        page_number=1,
        scale=1.5,
    )
    hl_png, total_hl, count_hl = render_pdf_page_with_highlights(
        scanned_pdf,
        page_number=1,
        scale=1.5,
        highlight_text="Coffman Conditions define when system deadlock occurs.",
    )
    assert total_plain == total_hl == 1
    assert count_plain == 0
    assert count_hl >= 1
    assert hl_png != plain_png
