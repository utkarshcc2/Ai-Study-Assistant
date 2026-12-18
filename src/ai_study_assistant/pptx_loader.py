"""PowerPoint (.pptx) extraction and upload normalization into searchable PDFs."""

from __future__ import annotations

import io
import posixpath
import re
import textwrap
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ai_study_assistant.ocr import (
    SUPPORTED_IMAGE_EXTENSIONS,
    extract_text_from_image,
    image_bytes_to_pdf_bytes,
)
from ai_study_assistant.sample_pdf import build_text_pdf_bytes

SUPPORTED_PPTX_EXTENSIONS = (".pptx",)

_DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_MAX_PDF_LINES_PER_PAGE = 32
_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2022": "-",
        "\u25cf": "-",
        "\u25aa": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2192": "->",
        "\u00a0": " ",
    }
)


def _normalize_slide_text(text: str) -> str:
    return text.translate(_UNICODE_REPLACEMENTS).strip()


def _resolve_pptx_target(base_dir: str, target: str) -> str:
    cleaned = target.lstrip("/")
    if target.startswith("/"):
        return posixpath.normpath(cleaned)
    return posixpath.normpath(posixpath.join(base_dir, target))


def _ordered_slide_paths(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    ordered: list[str] = []

    if "ppt/presentation.xml" in names and "ppt/_rels/presentation.xml.rels" in names:
        try:
            pres_root = ET.fromstring(zf.read("ppt/presentation.xml"))
            rels_root = ET.fromstring(zf.read("ppt/_rels/presentation.xml.rels"))
            rel_map: dict[str, str] = {}
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    rel_map[rid] = _resolve_pptx_target("ppt", target)
            for elem in pres_root.iter():
                if elem.tag.endswith("}sldId") or elem.tag == "sldId":
                    rid = elem.attrib.get(f"{{{_REL_NS}}}id", "")
                    resolved = rel_map.get(rid, "")
                    if resolved in names and resolved not in ordered:
                        ordered.append(resolved)
        except ET.ParseError:
            ordered = []

    if ordered:
        return ordered

    fallback = [
        name
        for name in names
        if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
    ]

    def _slide_num(path: str) -> int:
        match = re.search(r"(\d+)", path)
        return int(match.group(1)) if match else 0

    return sorted(fallback, key=_slide_num)


def _extract_xml_paragraphs(xml_bytes: bytes) -> list[str]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    paragraphs: list[str] = []
    seen_prev = ""
    p_tag = f"{{{_DRAWING_NS}}}p"
    t_tag = f"{{{_DRAWING_NS}}}t"
    fld_tag = f"{{{_DRAWING_NS}}}fld"

    for p_elem in root.iter(p_tag):
        parts: list[str] = []
        skip_ids = {
            id(child_t)
            for fld in p_elem.iter(fld_tag)
            if fld.attrib.get("type") == "slidenum"
            for child_t in fld.iter(t_tag)
        }
        for t_elem in p_elem.iter(t_tag):
            if id(t_elem) in skip_ids:
                continue
            if t_elem.text:
                parts.append(t_elem.text)
        line = _normalize_slide_text("".join(parts))
        if line and line != seen_prev:
            paragraphs.append(line)
            seen_prev = line
    return paragraphs


def _linked_slide_assets(zf: zipfile.ZipFile, slide_path: str) -> tuple[list[str], list[str]]:
    slide_dir = posixpath.dirname(slide_path)
    slide_file = posixpath.basename(slide_path)
    rels_path = posixpath.join(slide_dir, "_rels", f"{slide_file}.rels")
    if rels_path not in zf.namelist():
        return [], []

    notes_paths: list[str] = []
    media_paths: list[str] = []
    try:
        rels_root = ET.fromstring(zf.read(rels_path))
    except ET.ParseError:
        return [], []

    all_names = set(zf.namelist())
    for rel in rels_root:
        rel_type = rel.attrib.get("Type", "").lower()
        target = rel.attrib.get("Target", "")
        if not target:
            continue
        resolved = _resolve_pptx_target(slide_dir, target)
        if resolved not in all_names:
            continue
        if "notesslide" in rel_type:
            notes_paths.append(resolved)
        elif "image" in rel_type and resolved.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
            media_paths.append(resolved)
    return notes_paths, media_paths


def _ocr_slide_images(zf: zipfile.ZipFile, media_paths: list[str]) -> list[str]:
    from PIL import Image

    extracted: list[str] = []
    for media_path in media_paths:
        try:
            with Image.open(io.BytesIO(zf.read(media_path))) as img:
                text, _method = extract_text_from_image(img)
        except Exception:
            continue
        cleaned = _normalize_slide_text(text)
        if cleaned:
            extracted.extend(line.strip() for line in cleaned.splitlines() if line.strip())
    return extracted


def _paginate_slide_lines(lines: list[str]) -> list[str]:
    wrapped: list[str] = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=68, break_on_hyphens=False) or [""])

    if len(wrapped) <= _MAX_PDF_LINES_PER_PAGE:
        return ["\n".join(wrapped)]

    pages: list[str] = []
    for start in range(0, len(wrapped), _MAX_PDF_LINES_PER_PAGE):
        pages.append("\n".join(wrapped[start : start + _MAX_PDF_LINES_PER_PAGE]))
    return pages


def pptx_bytes_to_pdf_bytes(raw_bytes: bytes) -> bytes:
    """Extract slides and speaker notes from a .pptx deck into searchable PDF pages."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"Invalid or corrupted PowerPoint (.pptx) file: {exc}") from exc

    pages: list[str] = []
    with zf:
        slide_paths = _ordered_slide_paths(zf)
        if not slide_paths:
            raise ValueError("No slides found in PowerPoint (.pptx) file.")

        for idx, slide_path in enumerate(slide_paths, start=1):
            slide_lines = _extract_xml_paragraphs(zf.read(slide_path))
            notes_paths, media_paths = _linked_slide_assets(zf, slide_path)

            note_lines: list[str] = []
            for note_path in notes_paths:
                note_lines.extend(_extract_xml_paragraphs(zf.read(note_path)))

            char_count = sum(len(ln.replace(" ", "")) for ln in slide_lines + note_lines)
            if char_count < 25 and media_paths:
                slide_lines.extend(_ocr_slide_images(zf, media_paths))

            if not slide_lines and not note_lines:
                continue

            heading = f"Slide {idx}: {slide_lines[0]}" if slide_lines else f"Slide {idx}"
            body = slide_lines[1:] if slide_lines else []
            combined = [heading, *body]
            if note_lines:
                combined.append("Speaker Notes: " + " ".join(note_lines))
            pages.extend(_paginate_slide_lines(combined))

    if not pages:
        raise ValueError("No readable text or slide content found in PowerPoint (.pptx) file.")
    return build_text_pdf_bytes(pages)


def prepare_uploaded_document(name: str, raw: bytes) -> tuple[str, bytes]:
    """Validate an uploaded study file and normalize it into PDF bytes for indexing."""
    resolved_name = name or "document.pdf"
    lower_name = resolved_name.lower()

    if lower_name.endswith(".pdf"):
        return resolved_name, raw
    if lower_name.endswith(SUPPORTED_IMAGE_EXTENSIONS):
        return resolved_name, image_bytes_to_pdf_bytes(raw)
    if lower_name.endswith(SUPPORTED_PPTX_EXTENSIONS):
        return resolved_name, pptx_bytes_to_pdf_bytes(raw)
    if lower_name.endswith(".ppt"):
        raise ValueError(
            f"Legacy .ppt file '{resolved_name}' is not supported. "
            "Please save it as .pptx or export as PDF."
        )
    allowed = ", ".join([".pdf", ".pptx", *SUPPORTED_IMAGE_EXTENSIONS])
    raise ValueError(
        f"Unsupported file '{resolved_name}'. Supported formats: {allowed}."
    )


def strip_document_extension(filename: str) -> str:
    """Remove supported study document extensions cleanly for display labels."""
    lower = filename.lower()
    for ext in (".pdf", *SUPPORTED_PPTX_EXTENSIONS, *SUPPORTED_IMAGE_EXTENSIONS):
        if lower.endswith(ext):
            return Path(filename).stem
    return filename
