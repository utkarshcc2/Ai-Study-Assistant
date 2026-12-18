"""PDF text extraction and page-aware chunking utilities."""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from ai_study_assistant.models import DocumentChunk
from ai_study_assistant.ocr import extract_text_from_image


def normalize_pdf_text(raw_text: str) -> str:
    """Clean extracted PDF text while rejoining wrapped lines inside sentences."""
    # Rejoin words split across line breaks by hyphens
    text = re.sub(r"-\s*\n\s*", "", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    merged_lines: list[str] = []
    for line in raw_lines:
        if not line:
            if merged_lines and merged_lines[-1] != "":
                merged_lines.append("")
            continue
        is_list_or_heading = bool(
            re.match(
                r"^(?:[•\-\*]|\d+[.)]|\d+\.\d+|\(\d+(?:\.\d+)+\)|"
                r"(?:\d+\s+)?(?:unit|chapter)\s+\d+|figure\s+\d+)\b",
                line,
                re.I,
            )
        )
        prev = merged_lines[-1] if merged_lines else ""
        prev_is_heading = bool(
            re.match(
                r"^(?:(?:\d+\s+)?(?:unit|chapter)\s+\d+|\d+\.\d+\s+|figure\s+\d+)",
                prev,
                re.I,
            )
            or (
                "•" in prev
                and bool(re.search(r"\b(?:chapter|unit)\s+\d+\b", prev, re.I))
            )
        )
        prev_is_wrapped = bool(
            prev
            and not prev_is_heading
            and not re.search(r"[.!?:;)]$", prev)
            and (len(prev) >= 42 or prev.endswith(",") or line[0].islower() or line[0] in "(,;")
        )
        if prev_is_wrapped and not is_list_or_heading:
            merged_lines[-1] = f"{prev} {line}"
        else:
            merged_lines.append(line)

    cleaned = "\n".join(merged_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


_PAGE_NUM_LINE_RE = re.compile(
    r"^(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*(?:/|of)\s*\d+|\d+)$",
    flags=re.IGNORECASE,
)
_INLINE_PAGE_MARKER_RE = re.compile(
    r"^(?:[A-Z0-9]{4,}[^\n]{0,120}?\s+)?Page\s+\d+\s+of\s+\d+\s*",
    flags=re.IGNORECASE,
)
_TRAILING_PAGE_MARKER_RE = re.compile(
    r"\s+(?:[A-Z0-9]{4,}[^\n]{0,120}?\s+)?Page\s+\d+\s+of\s+\d+\s*$",
    flags=re.IGNORECASE,
)


def _header_template(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip())).lower()


def strip_running_headers_footers(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Remove repeated page headers/footers and standalone page numbers across PDF pages."""
    if not pages:
        return pages

    repeated_templates: set[str] = set()
    if len(pages) >= 2:
        edge_counts: dict[str, int] = {}
        for _page_num, text in pages:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            edge_lines = lines[:3] + lines[-3:] if len(lines) > 3 else lines
            seen_on_page = {_header_template(ln) for ln in edge_lines if len(ln) <= 140}
            for tpl in seen_on_page:
                edge_counts[tpl] = edge_counts.get(tpl, 0) + 1

        threshold = 2 if len(pages) <= 3 else max(2, (len(pages) * 2 + 4) // 5)
        repeated_templates = {
            tpl for tpl, count in edge_counts.items() if count >= threshold
        }

    cleaned_pages: list[tuple[int, str]] = []
    for page_num, text in pages:
        lines = text.splitlines()
        kept: list[str] = []
        total_lines = len(lines)
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if not stripped:
                kept.append("")
                continue
            if _PAGE_NUM_LINE_RE.match(stripped):
                continue
            is_edge = idx < 4 or idx >= max(0, total_lines - 4)
            if is_edge and _header_template(stripped) in repeated_templates:
                continue
            if is_edge:
                stripped = _INLINE_PAGE_MARKER_RE.sub("", stripped).strip()
                stripped = _TRAILING_PAGE_MARKER_RE.sub("", stripped).strip()
                if not stripped:
                    continue
            kept.append(stripped)

        merged = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        if merged:
            cleaned_pages.append((page_num, merged))
        else:
            cleaned_pages.append((page_num, text))
    return cleaned_pages


def _read_pdf_input(
    source: Path | BinaryIO | bytes,
    filename: str | None = None,
) -> tuple[str, bytes]:
    if isinstance(source, Path):
        return filename or source.name, source.read_bytes()
    if isinstance(source, bytes):
        return filename or "uploaded.pdf", source
    resolved_name = filename or getattr(source, "name", "uploaded.pdf")
    data = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    return resolved_name, data


def extract_pdf_pages_with_meta(
    source: Path | BinaryIO | bytes,
    filename: str | None = None,
    vision_fallback: Callable[[bytes], str] | None = None,
) -> tuple[str, list[tuple[int, str]], int]:
    """Extract (page_number, cleaned_text) pairs with automatic OCR fallback for scans.

    Returns (resolved_filename, non_empty_pages, ocr_page_count).
    Raises ValueError if neither digital text nor OCR yields readable content.
    """
    resolved_name, pdf_bytes = _read_pdf_input(source, filename=filename)
    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages: list[tuple[int, str]] = []
    ocr_pages = 0
    pdfium_doc = None
    try:
        for page_idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = normalize_pdf_text(raw)
            digital_chars = len(re.sub(r"\s+", "", cleaned))
            if digital_chars >= 25:
                pages.append((page_idx, cleaned))
                continue

            import pypdfium2 as pdfium

            if pdfium_doc is None:
                pdfium_doc = pdfium.PdfDocument(pdf_bytes)
            pdf_page = pdfium_doc[page_idx - 1]
            try:
                pil_img = pdf_page.render(scale=2.0).to_pil()
            finally:
                pdf_page.close()

            ocr_raw, _method = extract_text_from_image(pil_img, vision_fallback=vision_fallback)
            ocr_cleaned = normalize_pdf_text(ocr_raw) if ocr_raw else ""
            ocr_chars = len(re.sub(r"\s+", "", ocr_cleaned))
            if ocr_chars > digital_chars and ocr_cleaned:
                pages.append((page_idx, ocr_cleaned))
                ocr_pages += 1
            elif cleaned:
                pages.append((page_idx, cleaned))
    finally:
        if pdfium_doc is not None:
            pdfium_doc.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in '{resolved_name}'. "
            "The PDF appears blank or unreadable even after OCR."
        )

    return resolved_name, strip_running_headers_footers(pages), ocr_pages


def extract_pdf_pages(
    source: Path | BinaryIO | bytes,
    filename: str | None = None,
    vision_fallback: Callable[[bytes], str] | None = None,
) -> tuple[str, list[tuple[int, str]]]:
    """Extract (page_number, cleaned_text) pairs from digital or scanned PDFs."""
    resolved_name, pages, _ocr_pages = extract_pdf_pages_with_meta(
        source,
        filename=filename,
        vision_fallback=vision_fallback,
    )
    return resolved_name, pages


def _clean_chunk_boundaries(text: str, is_first: bool, is_last: bool) -> str:
    """Trim ragged mid-sentence starts/ends introduced by overlap splitting."""
    cleaned = text.strip()
    if not is_first and cleaned and (cleaned[0].islower() or cleaned[0] in "),.;:"):
        match = re.search(r"(?<=[.!?])\s+(?=[A-Z0-9•\-\(])|\n+(?=[A-Z0-9•\-])", cleaned)
        if match and len(cleaned) - match.end() >= 80:
            cleaned = cleaned[match.end() :].strip()

    if not is_last and cleaned and not re.search(r"[.!?)]$", cleaned):
        last_end = max(cleaned.rfind(". "), cleaned.rfind("\n"))
        if last_end >= 120:
            tail = cleaned[: last_end + 1].strip()
            if tail:
                cleaned = tail
    return cleaned


def chunk_pdf_pages(
    filename: str,
    pages: list[tuple[int, str]],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split extracted PDF pages into overlapping chunks preserving page numbers."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    for page_num, page_text in pages:
        splits = splitter.split_text(page_text)
        total_splits = len(splits)
        for split_idx, split_text in enumerate(splits):
            stripped = _clean_chunk_boundaries(
                split_text,
                is_first=(split_idx == 0),
                is_last=(split_idx == total_splits - 1),
            )
            if not stripped:
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{filename}::p{page_num}::c{split_idx}",
                    text=stripped,
                    source=filename,
                    page=page_num,
                    char_count=len(stripped),
                )
            )
    return chunks


def load_and_chunk_pdfs_with_meta(
    sources: Sequence[tuple[str, Path | BinaryIO | bytes]],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    vision_fallback: Callable[[bytes], str] | None = None,
) -> tuple[list[DocumentChunk], dict[str, int], int]:
    """Load multiple digital/scanned PDFs and return (all_chunks, page_count_by_file, ocr_pages)."""
    all_chunks: list[DocumentChunk] = []
    pages_per_file: dict[str, int] = {}
    total_ocr_pages = 0

    for name, src in sources:
        resolved_name, pages, doc_ocr = extract_pdf_pages_with_meta(
            src,
            filename=name,
            vision_fallback=vision_fallback,
        )
        pages_per_file[resolved_name] = len(pages)
        total_ocr_pages += doc_ocr
        all_chunks.extend(
            chunk_pdf_pages(
                filename=resolved_name,
                pages=pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return all_chunks, pages_per_file, total_ocr_pages


def load_and_chunk_pdfs(
    sources: Sequence[tuple[str, Path | BinaryIO | bytes]],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    vision_fallback: Callable[[bytes], str] | None = None,
) -> tuple[list[DocumentChunk], dict[str, int]]:
    """Load multiple PDFs and return (all_chunks, page_count_by_file)."""
    all_chunks, pages_per_file, _ocr = load_and_chunk_pdfs_with_meta(
        sources=sources,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        vision_fallback=vision_fallback,
    )
    return all_chunks, pages_per_file
