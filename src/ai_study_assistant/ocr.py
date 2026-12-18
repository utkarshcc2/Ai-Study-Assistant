"""Offline OCR (RapidOCR) and optional Online Vision fallback for scanned PDFs."""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


@dataclass(frozen=True)
class OCRTextLine:
    """A single line of OCR text with pixel bounding box (top-left origin)."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@lru_cache(maxsize=1)
def _get_rapidocr_engine() -> Any:
    """Lazily initialize a cached RapidOCR ONNX engine for fast repeated OCR."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def extract_ocr_lines_from_image(pil_image: Image.Image) -> list[OCRTextLine]:
    """Run offline RapidOCR on a PIL image and return reading-order text lines + boxes."""
    import numpy as np

    engine = _get_rapidocr_engine()
    rgb_array = np.asarray(pil_image.convert("RGB"))
    raw_result, _elapsed = engine(rgb_array)
    if not raw_result:
        return []

    lines: list[OCRTextLine] = []
    for item in raw_result:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        box, text = item[0], str(item[1]).strip()
        if not text:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        lines.append(
            OCRTextLine(
                text=text,
                x0=min(xs),
                y0=min(ys),
                x1=max(xs),
                y1=max(ys),
            )
        )

    lines.sort(key=lambda ln: (round(ln.y0 / 16.0), ln.x0))
    return lines


def extract_text_from_image(
    pil_image: Image.Image,
    vision_fallback: Callable[[bytes], str] | None = None,
) -> tuple[str, str]:
    """Extract readable text from an image using offline OCR, then optional Vision AI.

    Returns (extracted_text, method) where method is 'ocr', 'vision', or 'none'.
    """
    lines = extract_ocr_lines_from_image(pil_image)
    ocr_text = "\n".join(line.text for line in lines).strip()
    if len(ocr_text.replace(" ", "").replace("\n", "")) >= 20:
        return ocr_text, "ocr"

    if vision_fallback is not None:
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        try:
            vision_text = vision_fallback(buf.getvalue()).strip()
        except Exception:
            vision_text = ""
        if vision_text:
            return vision_text, "vision"

    if ocr_text:
        return ocr_text, "ocr"
    return "", "none"


def render_pdf_page_image(
    pdf_bytes: bytes,
    page_number: int,
    scale: float = 2.0,
) -> Image.Image:
    """Render a 1-indexed PDF page into a PIL image for OCR or Vision processing."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        total = len(doc)
        if page_number < 1 or page_number > total:
            raise ValueError(f"Page {page_number} is out of range (1..{total}).")
        page = doc[page_number - 1]
        try:
            rendered: Image.Image = cast("Image.Image", page.render(scale=scale).to_pil())
            return rendered
        finally:
            page.close()
    finally:
        doc.close()


def image_bytes_to_pdf_bytes(raw_bytes: bytes, max_dimension: int = 2400) -> bytes:
    """Convert an uploaded PNG/JPG/WebP note image into a clean 1-page PDF."""
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = ImageOps.exif_transpose(opened)
            if img.mode in {"RGBA", "LA"} or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[3])
                rgb_img = canvas
            else:
                rgb_img = img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable image file: {exc}") from exc

    width, height = rgb_img.size
    longest = max(width, height)
    if longest > max_dimension:
        ratio = max_dimension / float(longest)
        new_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
        rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)

    out = io.BytesIO()
    rgb_img.save(out, format="PDF")
    return out.getvalue()
