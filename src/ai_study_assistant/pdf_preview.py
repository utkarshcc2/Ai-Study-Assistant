"""PDF page rendering utilities for live citation page previews and text highlights."""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

PixelRect = tuple[float, float, float, float]


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return total page count of an in-memory PDF document."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        return len(doc)
    finally:
        doc.close()


def _extract_highlight_phrases(highlight_text: str) -> list[str]:
    """Build concise search phrases from a retrieved chunk for bounding-box matching."""
    cleaned = highlight_text.strip()
    if not cleaned:
        return []

    phrases: list[str] = []
    seen: set[str] = set()

    def add_phrase(raw: str) -> None:
        candidate = raw.strip(" \t\r\n.,;:()[]{}\"'`-*•●▪◦")
        candidate = re.sub(r"\s+", " ", candidate)
        if len(candidate) < 8:
            return
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            phrases.append(candidate)

    segments = re.split(r"[\r\n]+|(?<=[.!?])\s+|\s*[•●▪◦]\s*", cleaned)
    for segment in segments:
        words = re.sub(r"\s+", " ", segment.strip(" -*•●▪◦")).split()
        if len(words) < 3:
            continue
        if len(words) <= 6:
            add_phrase(" ".join(words))
        else:
            for start in range(0, max(1, len(words) - 3), 4):
                window = words[start : start + 5]
                if len(window) >= 3:
                    add_phrase(" ".join(window))
        if len(phrases) >= 18:
            break

    if not phrases:
        fallback = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n.,;:\"'")
        if len(fallback) >= 4:
            phrases.append(fallback[:80])

    return phrases[:18]


def _merge_line_rects(rects: list[PixelRect]) -> list[PixelRect]:
    """Merge overlapping or horizontally adjacent highlight boxes on the same text line."""
    if not rects:
        return []
    ordered = sorted(rects, key=lambda r: (round(r[1] / 6.0), r[0]))
    merged: list[PixelRect] = []
    for x0, y0, x1, y1 in ordered:
        height = max(1.0, y1 - y0)
        matched = False
        for idx, (mx0, my0, mx1, my1) in enumerate(merged):
            mheight = max(1.0, my1 - my0)
            v_overlap = min(y1, my1) - max(y0, my0)
            same_line = v_overlap > 0.45 * min(height, mheight)
            close_x = x0 <= mx1 + 8.0 and mx0 <= x1 + 8.0
            if same_line and close_x:
                merged[idx] = (
                    min(mx0, x0),
                    min(my0, y0),
                    max(mx1, x1),
                    max(my1, y1),
                )
                matched = True
                break
        if not matched:
            merged.append((x0, y0, x1, y1))
    return merged


_OCR_STOP_WORDS = {
    "the",
    "and",
    "for",
    "are",
    "that",
    "with",
    "this",
    "from",
    "into",
    "when",
    "your",
    "not",
}


def _find_ocr_highlight_rects(
    pil_image: Image.Image,
    highlight_text: str,
    phrases: list[str],
) -> list[PixelRect]:
    """Match cited phrases against RapidOCR bounding boxes for scanned PDFs."""
    from ai_study_assistant.ocr import extract_ocr_lines_from_image

    lines = extract_ocr_lines_from_image(pil_image)
    if not lines:
        return []

    query_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", highlight_text.lower())
        if len(tok) >= 3 and tok not in _OCR_STOP_WORDS
    }
    lower_phrases = [p.lower() for p in phrases]
    compact_highlight = re.sub(r"[^a-z0-9]+", "", highlight_text.lower())
    compact_phrases = [re.sub(r"[^a-z0-9]+", "", p) for p in lower_phrases]
    matched: list[PixelRect] = []
    for line in lines:
        line_lower = re.sub(r"\s+", " ", line.text.lower()).strip()
        line_compact = re.sub(r"[^a-z0-9]+", "", line_lower)
        if any(
            phrase in line_lower or (len(line_lower) >= 6 and line_lower in phrase)
            for phrase in lower_phrases
        ) or (
            len(line_compact) >= 10
            and (
                line_compact in compact_highlight
                or any(cp in line_compact for cp in compact_phrases if len(cp) >= 10)
            )
        ):
            matched.append((line.x0, line.y0, line.x1, line.y1))
            continue
        line_tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]+", line_lower)
            if len(tok) >= 3 and tok not in _OCR_STOP_WORDS
        }
        overlap = len(line_tokens & query_tokens)
        if len(line_tokens) >= 2 and overlap >= max(2, len(line_tokens) // 2):
            matched.append((line.x0, line.y0, line.x1, line.y1))
    return matched


def _draw_highlights(pil_image: Image.Image, rects: list[PixelRect]) -> Image.Image:
    """Composite translucent yellow-amber highlighter overlays onto a rendered page image."""
    from PIL import Image, ImageDraw

    base = pil_image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = base.size

    for rx0, ry0, rx1, ry1 in rects:
        x0 = max(0.0, rx0 - 3.0)
        y0 = max(0.0, ry0 - 2.0)
        x1 = min(float(width), rx1 + 3.0)
        y1 = min(float(height), ry1 + 2.0)
        if x1 <= x0 or y1 <= y0:
            continue
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=4,
            fill=(250, 204, 21, 74),
            outline=(245, 158, 11, 185),
            width=2,
        )

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_pdf_page_with_highlights(
    pdf_bytes: bytes,
    page_number: int,
    scale: float = 1.6,
    highlight_text: str | None = None,
) -> tuple[bytes, int, int]:
    """Render a 1-indexed PDF page to PNG bytes, optionally highlighting matching text.

    Returns (png_bytes, total_pages, highlight_count).
    """
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise ValueError(f"Page {page_number} is out of range (1..{total_pages}).")
        page = doc[page_number - 1]
        highlight_count = 0
        try:
            pil_image = page.render(scale=scale).to_pil()
            phrases = _extract_highlight_phrases(highlight_text or "")
            if phrases:
                page_w, page_h = page.get_size()
                sx = pil_image.width / max(1.0, float(page_w))
                sy = pil_image.height / max(1.0, float(page_h))
                raw_rects: list[PixelRect] = []
                text_char_count = 0
                textpage = page.get_textpage()
                try:
                    text_char_count = int(textpage.count_chars())
                    for phrase in phrases:
                        searcher = textpage.search(phrase, match_case=False)
                        try:
                            for _ in range(4):
                                match = searcher.get_next()
                                if match is None:
                                    break
                                char_idx, char_cnt = match
                                n_rects = textpage.count_rects(char_idx, char_cnt)
                                for rect_idx in range(n_rects):
                                    left, bottom, right, top = textpage.get_rect(rect_idx)
                                    raw_rects.append(
                                        (
                                            float(left) * sx,
                                            (float(page_h) - float(top)) * sy,
                                            float(right) * sx,
                                            (float(page_h) - float(bottom)) * sy,
                                        )
                                    )
                        finally:
                            searcher.close()
                finally:
                    textpage.close()

                merged_rects = _merge_line_rects(raw_rects)
                if not merged_rects and text_char_count < 25:
                    ocr_img = pil_image if scale >= 2.0 else page.render(scale=2.0).to_pil()
                    ocr_rects = _find_ocr_highlight_rects(
                        ocr_img,
                        highlight_text or "",
                        phrases,
                    )
                    if ocr_img is not pil_image and ocr_rects:
                        rx = pil_image.width / max(1, ocr_img.width)
                        ry = pil_image.height / max(1, ocr_img.height)
                        ocr_rects = [
                            (x0 * rx, y0 * ry, x1 * rx, y1 * ry)
                            for x0, y0, x1, y1 in ocr_rects
                        ]
                    merged_rects = _merge_line_rects(ocr_rects)
                if merged_rects:
                    pil_image = _draw_highlights(pil_image, merged_rects)
                    highlight_count = len(merged_rects)
        finally:
            page.close()

        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue(), total_pages, highlight_count
    finally:
        doc.close()


def render_pdf_page_png(
    pdf_bytes: bytes,
    page_number: int,
    scale: float = 1.6,
    highlight_text: str | None = None,
) -> tuple[bytes, int]:
    """Render a 1-indexed PDF page to PNG bytes and return (png_bytes, total_pages)."""
    png_bytes, total_pages, _ = render_pdf_page_with_highlights(
        pdf_bytes,
        page_number=page_number,
        scale=scale,
        highlight_text=highlight_text,
    )
    return png_bytes, total_pages
