"""Pure-Python PDF generator for built-in demo study notes and automated tests."""

from __future__ import annotations

import textwrap


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_text_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid multi-page PDF byte stream from plain text pages."""
    if not pages:
        raise ValueError("pages must contain at least one page.")

    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages, Object 3: Helvetica Font
    page_obj_ids = [4 + idx * 2 for idx in range(len(pages))]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, page_text in enumerate(pages):
        page_id = 4 + idx * 2
        content_id = page_id + 1
        raw_lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        lines: list[str] = []
        for raw_line in raw_lines:
            lines.extend(textwrap.wrap(raw_line, width=68, break_on_hyphens=False) or [""])
        stream_cmds = ["BT", "/F1 13 Tf", "48 742 Td", "20 TL"]
        for line_idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line.encode("latin-1", "replace").decode("latin-1"))
            if line_idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("latin-1")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref_lines = [f"xref\n0 {len(offsets)}\n", "0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    body.extend("".join(xref_lines).encode("latin-1"))
    body.extend(trailer.encode("latin-1"))
    return bytes(body)


def get_demo_study_pdfs() -> list[tuple[str, bytes]]:
    """Return two sample CS study PDFs (Operating Systems & DBMS) for instant testing."""
    os_pages = [
        (
            "Operating Systems Notes - Page 1\n"
            "Virtual Memory and Paging\n"
            "Virtual memory separates logical memory seen by a process from physical RAM.\n"
            "A page fault occurs when a program accesses a page not currently mapped in RAM.\n"
            "The Translation Lookaside Buffer (TLB) caches recent virtual-to-physical page "
            "translations to reduce memory access latency.\n"
            "Thrashing happens when a system spends more time swapping pages than executing."
        ),
        (
            "Operating Systems Notes - Page 2\n"
            "CPU Scheduling and Deadlocks\n"
            "Round Robin scheduling assigns a fixed time quantum to each ready process.\n"
            "Coffman conditions for deadlock: Mutual Exclusion, Hold and Wait, No Preemption, "
            "and Circular Wait.\n"
            "Banker's Algorithm checks for a safe execution sequence before allocating resources."
        ),
    ]
    dbms_pages = [
        (
            "DBMS Notes - Page 1\n"
            "Normalization and Indexing\n"
            "Third Normal Form (3NF) removes transitive dependencies on non-prime attributes.\n"
            "Boyce-Codd Normal Form (BCNF) requires every determinant to be a candidate key.\n"
            "B+ Trees store all data pointers in leaf nodes linked sequentially "
            "for fast range scans."
        ),
        (
            "DBMS Notes - Page 2\n"
            "Transactions and ACID Properties\n"
            "ACID stands for Atomicity, Consistency, Isolation, and Durability.\n"
            "Two-Phase Locking (2PL) guarantees conflict serializability via growing and "
            "shrinking phases.\n"
            "Write-Ahead Logging (WAL) flushes log records to disk before dirty data pages."
        ),
    ]
    return [
        ("operating_systems_notes.pdf", build_text_pdf_bytes(os_pages)),
        ("dbms_notes.pdf", build_text_pdf_bytes(dbms_pages)),
    ]
