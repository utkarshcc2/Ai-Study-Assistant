"""Integration tests for the FastAPI web server using TestClient."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from ai_study_assistant.sample_pdf import build_text_pdf_bytes
from ai_study_assistant.server import create_app


def test_server_full_study_flow_with_demo_and_upload(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    headers = {"X-Session-Id": "test-session-1"}

    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "AI Study Assistant" in home_res.text

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    status_res = client.get("/api/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["index_stats"] is None

    unindexed_ask = client.post("/api/ask", json={"question": "What is paging?"}, headers=headers)
    assert unindexed_ask.status_code == 400

    demo_res = client.post("/api/demo", headers=headers)
    assert demo_res.status_code == 200
    assert demo_res.json()["total_documents"] == 2

    ask_res = client.post(
        "/api/ask",
        json={"question": "What is a page fault?"},
        headers=headers,
    )
    assert ask_res.status_code == 200
    assert ask_res.json()["sources"]

    fc_res = client.post(
        "/api/flashcards",
        json={"topic": "Virtual Memory", "num_cards": 4},
        headers=headers,
    )
    assert fc_res.status_code == 200
    assert len(fc_res.json()["cards"]) >= 2

    sum_res = client.post("/api/summarize", json={"focus_topic": "ACID"}, headers=headers)
    assert sum_res.status_code == 200
    assert "Study Guide — Key Concepts" in sum_res.json()["answer"]

    quiz_res = client.post("/api/quiz", json={"num_questions": 3}, headers=headers)
    assert quiz_res.status_code == 200
    assert quiz_res.json()["questions"]

    preview_res = client.get(
        "/api/preview",
        params={"source": "operating_systems_notes.pdf", "page": 1},
        headers=headers,
    )
    assert preview_res.status_code == 200
    assert preview_res.headers["content-type"] == "image/png"
    assert preview_res.headers["x-total-pages"] == "2"
    assert preview_res.headers["x-highlight-count"] == "0"
    assert preview_res.content.startswith(b"\x89PNG")

    hl_preview_res = client.get(
        "/api/preview",
        params={
            "source": "operating_systems_notes.pdf",
            "page": 1,
            "highlight": "Translation Lookaside Buffer (TLB)",
        },
        headers=headers,
    )
    assert hl_preview_res.status_code == 200
    assert int(hl_preview_res.headers["x-highlight-count"]) >= 1
    assert hl_preview_res.content != preview_res.content

    bad_upload = client.post(
        "/api/ingest",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
        headers=headers,
    )
    assert bad_upload.status_code == 400

    custom_pdf = build_text_pdf_bytes(
        [
            "1.1 Photosynthesis Basics\n"
            "Chlorophyll: Light-absorbing pigment inside plant chloroplasts."
        ]
    )
    ok_upload = client.post(
        "/api/ingest",
        files=[("files", ("biology.pdf", custom_pdf, "application/pdf"))],
        headers=headers,
    )
    assert ok_upload.status_code == 200
    assert ok_upload.json()["document_names"] == ["biology.pdf"]
    upload_prompts = [p["label"] for p in ok_upload.json()["suggested_prompts"]]
    assert any("Photosynthesis" in lbl for lbl in upload_prompts)

    prompts_res = client.get(
        "/api/prompts",
        params={"source_filter": "biology.pdf"},
        headers=headers,
    )
    assert prompts_res.status_code == 200
    assert any("Photosynthesis" in p["label"] for p in prompts_res.json())

    mode_on = client.post(
        "/api/mode",
        json={"mode": "online", "provider": "groq", "api_key": "gsk_test"},
        headers=headers,
    )
    assert mode_on.status_code == 200
    assert mode_on.json()["is_online"] is True
    assert mode_on.json()["mode_label"] == "Online AI"

    mode_off = client.post("/api/mode", json={"mode": "offline"}, headers=headers)
    assert mode_off.status_code == 200
    assert mode_off.json()["is_online"] is False
    assert mode_off.json()["mode_label"] == "Offline Study"

    stream_res = client.post(
        "/api/ask/stream",
        json={"question": "What is photosynthesis?"},
        headers=headers,
    )
    assert stream_res.status_code == 200
    assert stream_res.headers["content-type"].startswith("text/event-stream")
    assert "event: sources" in stream_res.text
    assert "event: token" in stream_res.text
    assert "event: done" in stream_res.text


def test_server_persists_workspace_across_app_restart(tmp_path: Path) -> None:
    headers = {"X-Session-Id": "persist-user-42"}
    custom_pdf = build_text_pdf_bytes(
        [
            "Unit 1: Cellular Biology\n"
            "Mitochondria: Organelle that produces cellular ATP via oxidative phosphorylation.\n"
            "Ribosome: Cellular structure that synthesizes proteins from mRNA."
        ]
    )

    app1 = create_app(workspace_dir=tmp_path)
    client1 = TestClient(app1)

    upload = client1.post(
        "/api/ingest",
        files=[("files", ("biology.pdf", custom_pdf, "application/pdf"))],
        headers=headers,
    )
    assert upload.status_code == 200

    stream_res = client1.post(
        "/api/ask/stream",
        json={"question": "What does Mitochondria do?"},
        headers=headers,
    )
    assert stream_res.status_code == 200
    assert "event: done" in stream_res.text

    fc_res = client1.post("/api/flashcards", json={"num_cards": 2}, headers=headers)
    assert fc_res.status_code == 200
    cards = fc_res.json()["cards"]
    assert cards

    sum_res = client1.post("/api/summarize", json={"focus_topic": ""}, headers=headers)
    assert sum_res.status_code == 200

    quiz_res = client1.post("/api/quiz", json={"num_questions": 2}, headers=headers)
    assert quiz_res.status_code == 200

    patch_res = client1.patch(
        "/api/workspace/state",
        json={
            "active_tool": "flashcards",
            "source_filter": "biology.pdf",
            "flashcard_mastery": {cards[0]["card_id"]: "mastered"},
            "flashcard_index": 0,
            "quiz_answers": {"0": quiz_res.json()["questions"][0]["correct_option"]},
        },
        headers=headers,
    )
    assert patch_res.status_code == 200

    # Simulate full server restart by creating an independent FastAPI instance on same disk dir
    app2 = create_app(workspace_dir=tmp_path)
    client2 = TestClient(app2)

    snap_res = client2.get("/api/workspace", headers=headers)
    assert snap_res.status_code == 200
    snap = snap_res.json()
    assert snap["status"]["has_saved_workspace"] is True
    assert snap["status"]["index_stats"]["document_names"] == ["biology.pdf"]

    saved_state = snap["state"]
    assert len(saved_state["chat_messages"]) == 1
    assert saved_state["chat_messages"][0]["question"] == "What does Mitochondria do?"
    assert saved_state["chat_messages"][0]["sources"]
    assert saved_state["active_tool"] == "flashcards"
    assert saved_state["source_filter"] == "biology.pdf"
    assert saved_state["flashcard_mastery"][cards[0]["card_id"]] == "mastered"
    assert saved_state["summary"]["answer"]
    assert len(saved_state["quiz_answers"]) == 1

    # Preview PNG & follow-up RAG queries must work after restart without re-upload
    prev_res = client2.get(
        "/api/preview",
        params={"source": "biology.pdf", "page": 1, "highlight": "cellular ATP"},
        headers=headers,
    )
    assert prev_res.status_code == 200
    assert prev_res.content.startswith(b"\x89PNG")
    assert int(prev_res.headers["x-highlight-count"]) >= 1

    follow_up = client2.post(
        "/api/ask",
        json={"question": "What do ribosomes do?"},
        headers=headers,
    )
    assert follow_up.status_code == 200
    assert "Ribosome" in follow_up.json()["answer"] or follow_up.json()["sources"]

    # Reset must remove persisted files completely
    reset_res = client2.post("/api/reset", headers=headers)
    assert reset_res.status_code == 200
    after_reset = client2.get("/api/workspace", headers=headers).json()
    assert after_reset["status"]["index_stats"] is None
    assert after_reset["state"]["chat_messages"] == []


def test_server_ingests_and_queries_scanned_image_pdf(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    headers = {"X-Session-Id": "ocr-session"}

    img = Image.new("RGB", (1100, 420), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((40, 40), "Unit 1: Newtonian Mechanics", fill="black", font=font)
    draw.text(
        (40, 110),
        "Newton Second Law: Force equals mass times acceleration.",
        fill="black",
        font=font,
    )
    draw.text(
        (40, 180),
        "Inertia: Tendency of an object to resist motion changes.",
        fill="black",
        font=font,
    )
    pdf_buf = io.BytesIO()
    img.save(pdf_buf, format="PDF")

    upload = client.post(
        "/api/ingest",
        files=[("files", ("scanned_physics.pdf", pdf_buf.getvalue(), "application/pdf"))],
        headers=headers,
    )
    assert upload.status_code == 200
    stats = upload.json()
    assert stats["ocr_pages"] == 1
    assert stats["document_names"] == ["scanned_physics.pdf"]

    stream_res = client.post(
        "/api/ask/stream",
        json={"question": "What is Newton Second Law and Inertia?"},
        headers=headers,
    )
    assert stream_res.status_code == 200
    assert "Newton" in stream_res.text or "Force" in stream_res.text

    prev_res = client.get(
        "/api/preview",
        params={
            "source": "scanned_physics.pdf",
            "page": 1,
            "highlight": "Force equals mass times acceleration",
        },
        headers=headers,
    )
    assert prev_res.status_code == 200
    assert prev_res.content.startswith(b"\x89PNG")
    assert int(prev_res.headers["x-highlight-count"]) >= 1


def test_server_ingests_and_highlights_uploaded_image_file(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    headers = {"X-Session-Id": "image-upload-session"}

    img = Image.new("RGB", (1100, 380), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((40, 40), "Unit 4: Computer Networks", fill="black", font=font)
    draw.text(
        (40, 115),
        "TCP Handshake uses SYN, SYN-ACK, and ACK packets.",
        fill="black",
        font=font,
    )
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")

    upload = client.post(
        "/api/ingest",
        files=[("files", ("networks_snap.png", png_buf.getvalue(), "image/png"))],
        headers=headers,
    )
    assert upload.status_code == 200
    assert upload.json()["document_names"] == ["networks_snap.png"]
    assert upload.json()["ocr_pages"] == 1

    ask_res = client.post(
        "/api/ask",
        json={"question": "How does TCP Handshake work?"},
        headers=headers,
    )
    assert ask_res.status_code == 200
    assert "TCP" in ask_res.json()["answer"] or "SYN" in ask_res.json()["answer"]

    prev_res = client.get(
        "/api/preview",
        params={
            "source": "networks_snap.png",
            "page": 1,
            "highlight": "TCP Handshake uses SYN, SYN-ACK, and ACK packets",
        },
        headers=headers,
    )
    assert prev_res.status_code == 200
    assert prev_res.content.startswith(b"\x89PNG")
    assert int(prev_res.headers["x-highlight-count"]) >= 1


def _build_minimal_pptx_bytes() -> bytes:
    import zipfile

    buf = io.BytesIO()
    slide1 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Cloud Security &amp; IAM</a:t></a:r></a:p>"
        "<a:p><a:r><a:t>Authentication proves who you are using passwords or MFA.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    slide2 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Principle of Least Privilege</a:t></a:r></a:p>"
        "<a:p><a:r><a:t>Grant users only the minimum permissions needed.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
    )
    slide2_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1"'
        ' Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide"'
        ' Target="../notesSlides/notesSlide2.xml"/>'
        "</Relationships>"
    )
    notes2 = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        "<p:cSld><p:spTree><p:sp><p:txBody>"
        "<a:p><a:r><a:t>Never use root credentials for daily app workloads.</a:t></a:r></a:p>"
        "</p:txBody></p:sp></p:spTree></p:cSld></p:notes>"
    )
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ppt/slides/slide1.xml", slide1)
        zf.writestr("ppt/slides/slide2.xml", slide2)
        zf.writestr("ppt/slides/_rels/slide2.xml.rels", slide2_rels)
        zf.writestr("ppt/notesSlides/notesSlide2.xml", notes2)
    return buf.getvalue()


def test_server_ingests_queries_and_highlights_pptx_slides(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    headers = {"X-Session-Id": "pptx-upload-session"}

    pptx_bytes = _build_minimal_pptx_bytes()
    upload = client.post(
        "/api/ingest",
        files=[
            (
                "files",
                (
                    "cloud_iam_slides.pptx",
                    pptx_bytes,
                    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                ),
            )
        ],
        headers=headers,
    )
    assert upload.status_code == 200
    assert upload.json()["document_names"] == ["cloud_iam_slides.pptx"]
    assert upload.json()["total_pages"] == 2

    ask_res = client.post(
        "/api/ask",
        json={
            "question": (
                "What does Principle of Least Privilege mean and "
                "what do notes say about root credentials?"
            )
        },
        headers=headers,
    )
    assert ask_res.status_code == 200
    answer = ask_res.json()["answer"]
    assert "minimum permissions" in answer or "root credentials" in answer

    prev_res = client.get(
        "/api/preview",
        params={
            "source": "cloud_iam_slides.pptx",
            "page": 2,
            "highlight": "Grant users only the minimum permissions needed",
        },
        headers=headers,
    )
    assert prev_res.status_code == 200
    assert prev_res.content.startswith(b"\x89PNG")
    assert int(prev_res.headers["x-highlight-count"]) >= 1

    legacy_res = client.post(
        "/api/ingest",
        files=[("files", ("legacy_deck.ppt", b"old-binary-ppt", "application/vnd.ms-powerpoint"))],
        headers=headers,
    )
    assert legacy_res.status_code == 400
    assert ".pptx" in legacy_res.json()["detail"]
