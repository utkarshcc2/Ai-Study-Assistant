"""Streamlit web interface for the AI Study Assistant (PDF-Based RAG)."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from ai_study_assistant.config import BackendRuntime, resolve_backend
from ai_study_assistant.models import Flashcard, IndexStats, QuizQuestion, RAGResponse
from ai_study_assistant.ocr import SUPPORTED_IMAGE_EXTENSIONS, image_bytes_to_pdf_bytes
from ai_study_assistant.pipeline import StudyAssistantPipeline
from ai_study_assistant.sample_pdf import get_demo_study_pdfs

load_dotenv()

st.set_page_config(
    page_title="AI Study Assistant — PDF RAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', monospace;
        }
        .stApp {
            background:
                radial-gradient(900px 420px at 15% -5%, rgba(99, 102, 241, 0.16), transparent 60%),
                radial-gradient(700px 360px at 88% 0%, rgba(56, 189, 248, 0.10), transparent 55%),
                #070B14;
        }
        [data-testid="stSidebar"] {
            background-color: #0B1120;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.55));
            border: 1px solid rgba(129, 140, 248, 0.25);
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #A5B4FC;
            background: rgba(99, 102, 241, 0.18);
            border: 1px solid rgba(129, 140, 248, 0.35);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            color: #94A3B8;
            font-size: 0.94rem;
            margin: 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.9rem;
        }
        .status-pill {
            font-size: 0.78rem;
            color: #E2E8F0;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
        }
        .status-pill b {
            color: #818CF8;
        }
        .feature-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            height: 100%;
        }
        .feature-icon {
            font-size: 1.35rem;
            margin-bottom: 0.45rem;
        }
        .feature-title {
            font-size: 1.0rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-bottom: 0.3rem;
        }
        .feature-desc {
            font-size: 0.86rem;
            line-height: 1.5;
            color: #94A3B8;
        }
        .citation-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 3px solid #6366F1;
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.45rem;
        }
        .citation-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.45rem;
        }
        .citation-source {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            color: #38BDF8;
        }
        .citation-scores {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #94A3B8;
            background: rgba(30, 41, 59, 0.85);
            border-radius: 6px;
            padding: 0.15rem 0.5rem;
        }
        .citation-body {
            font-size: 0.85rem;
            line-height: 1.5;
            color: #CBD5E1;
            white-space: pre-wrap;
        }
        .metrics-strip {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #94A3B8;
            margin-top: 0.4rem;
            margin-bottom: 0.35rem;
        }
        .quiz-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .preview-shell {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(129, 140, 248, 0.25);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "pipeline": None,
        "chat_messages": [],
        "summary_response": None,
        "quiz_questions": [],
        "quiz_response": None,
        "quiz_checked": {},
        "flashcards": [],
        "flashcard_index": 0,
        "flashcard_mastery": {},
        "preview_target": None,
        "pending_prompt": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _safe_streamlit_secrets() -> dict[str, Any]:
    try:
        return dict(st.secrets)
    except Exception:
        return {}


def _build_and_index(
    runtime: BackendRuntime,
    use_demo: bool,
    uploaded_files: list[Any],
) -> None:
    try:
        pipeline = StudyAssistantPipeline(
            config=runtime.rag_config,
            llm_provider=runtime.llm_provider,
            google_api_key=runtime.google_api_key,
        )
        with st.spinner("Reading PDFs and preparing your study workspace..."):
            if use_demo:
                pipeline.ingest_pdfs(get_demo_study_pdfs())
            else:
                if not uploaded_files:
                    st.warning("Upload at least one PDF first, or load the demo notes.")
                    return
                sources: list[tuple[str, Any]] = []
                for f in uploaded_files:
                    raw = f.getvalue()
                    if f.name.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS):
                        raw = image_bytes_to_pdf_bytes(raw)
                    sources.append((f.name, raw))
                pipeline.ingest_pdfs(sources)

        st.session_state.pipeline = pipeline
        st.session_state.chat_messages = []
        st.session_state.summary_response = None
        st.session_state.quiz_questions = []
        st.session_state.quiz_checked = {}
        st.session_state.flashcards = []
        st.session_state.flashcard_index = 0
        st.session_state.flashcard_mastery = {}
        st.session_state.preview_target = None
        st.session_state.pending_prompt = None
        st.success("Notes ready!")
    except Exception as exc:
        st.error(f"Could not process PDF: {exc}")


def _render_hero(stats: IndexStats | None, mode_label: str) -> None:
    pills_html = ""
    if stats is not None:
        pills_html = (
            '<div class="pill-row">'
            f'<span class="status-pill"><b>{stats.total_documents}</b> PDFs</span>'
            f'<span class="status-pill"><b>{stats.total_pages}</b> Pages</span>'
            f'<span class="status-pill"><b>{stats.total_chunks}</b> Sections</span>'
            f'<span class="status-pill">Mode: <b>{html.escape(mode_label)}</b></span>'
            "</div>"
        )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">PDF Study Assistant</div>
            <h1 class="hero-title">📚 AI Study Assistant</h1>
            <p class="hero-sub">
                Ask doubts with live PDF page previews, flip interactive flashcards,
                and generate revision summaries & quizzes — online or offline.
            </p>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_welcome(runtime: BackendRuntime) -> None:
    c1, c2, c3 = st.columns(3)
    cards = [
        (
            "👁️",
            "Live PDF Page Previews",
            "Click any source citation to inspect the exact textbook or note page "
            "side-by-side without leaving the app.",
        ),
        (
            "🗂️",
            "Interactive 3D Flashcards",
            "Flip study cards, track mastery progress, filter weak concepts, "
            "and export your revision deck.",
        ),
        (
            "🧠",
            "Summaries & Practice Quizzes",
            "Generate concise revision sheets and self-graded quizzes grounded "
            "directly in your PDFs — online or offline.",
        ),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3], cards, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    cta_left, cta_right = st.columns([2.2, 1.4])
    with cta_left:
        st.info(
            "Upload your study PDFs in the sidebar and click **Build Index from Uploads**, "
            "or try the built-in **Operating Systems & DBMS** notes right away."
        )
    with cta_right:
        if st.button("🚀 Load Demo Notes", type="primary", use_container_width=True):
            _build_and_index(runtime=runtime, use_demo=True, uploaded_files=[])
            st.rerun()


def _render_sources(response: RAGResponse, key_prefix: str) -> None:
    with st.expander(f"Source Citations ({len(response.sources)} matches)"):
        for idx, item in enumerate(response.sources, start=1):
            c = item.chunk
            safe_source = html.escape(c.source)
            safe_text = html.escape(c.text)
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-header">
                        <span class="citation-source">[{idx}] {safe_source} • Page {c.page}</span>
                        <span class="citation-scores">Relevance {item.score:.4f}</span>
                    </div>
                    <div class="citation-body">{safe_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"👁️ Preview Page {c.page}",
                key=f"{key_prefix}_preview_{idx}_{c.chunk_id}",
            ):
                st.session_state.preview_target = (c.source, c.page)
                st.rerun()


def _render_flashcard_widget(card: Flashcard, index: int, total: int, status: str) -> None:
    front_html = html.escape(card.front)
    back_html = html.escape(card.back)
    hint_html = html.escape(card.hint or "Think through the core concept before flipping.")
    citation_html = html.escape(card.citation)
    badge_color = "#10B981" if status == "mastered" else "#F59E0B"
    badge_text = "MASTERED" if status == "mastered" else "STUDYING"

    card_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
          padding: 4px;
        }}
        .scene {{
          width: 100%;
          height: 248px;
          perspective: 1100px;
          cursor: pointer;
        }}
        .card {{
          width: 100%;
          height: 100%;
          position: relative;
          transform-style: preserve-3d;
          transition: transform 0.55s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .card.is-flipped {{
          transform: rotateY(180deg);
        }}
        .face {{
          position: absolute;
          inset: 0;
          backface-visibility: hidden;
          border-radius: 16px;
          padding: 20px 22px;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
        }}
        .front {{
          background: linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.88));
          border: 1px solid rgba(129, 140, 248, 0.38);
        }}
        .back {{
          background: linear-gradient(145deg, rgba(17, 24, 39, 0.98), rgba(30, 58, 138, 0.42));
          border: 1px solid rgba(56, 189, 248, 0.42);
          transform: rotateY(180deg);
        }}
        .top-row {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 11px;
          font-weight: 700;
          letter-spacing: 0.06em;
          text-transform: uppercase;
        }}
        .pill {{
          padding: 4px 10px;
          border-radius: 999px;
          background: rgba(99, 102, 241, 0.20);
          color: #A5B4FC;
          border: 1px solid rgba(129, 140, 248, 0.35);
        }}
        .pill-back {{
          background: rgba(56, 189, 248, 0.16);
          color: #7DD3FC;
          border: 1px solid rgba(56, 189, 248, 0.35);
        }}
        .status-tag {{
          color: {badge_color};
        }}
        .main-text {{
          font-size: 17px;
          font-weight: 600;
          line-height: 1.45;
          color: #F8FAFC;
          text-align: center;
          padding: 8px 10px;
          overflow-y: auto;
        }}
        .back-text {{
          font-size: 15px;
          font-weight: 500;
          line-height: 1.5;
          color: #E2E8F0;
        }}
        .bottom-row {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 12px;
          color: #94A3B8;
        }}
        .cite {{
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          color: #38BDF8;
        }}
      </style>
    </head>
    <body>
      <div class="scene"
           onclick="document.getElementById('flip-card').classList.toggle('is-flipped')">
        <div class="card" id="flip-card">
          <div class="face front">
            <div class="top-row">
              <span class="pill">Card {index + 1} of {total} • Prompt</span>
              <span class="status-tag">{badge_text}</span>
            </div>
            <div class="main-text">{front_html}</div>
            <div class="bottom-row">
              <span>💡 {hint_html}</span>
              <span>Click card to flip ↻</span>
            </div>
          </div>
          <div class="face back">
            <div class="top-row">
              <span class="pill pill-back">Answer</span>
              <span class="status-tag">{badge_text}</span>
            </div>
            <div class="main-text back-text">{back_html}</div>
            <div class="bottom-row">
              <span class="cite">{citation_html}</span>
              <span>Click to flip back ↺</span>
            </div>
          </div>
        </div>
      </div>
    </body>
    </html>
    """
    components.html(card_html, height=262)


def _render_page_preview_panel(pipeline: StudyAssistantPipeline) -> None:
    target = st.session_state.preview_target
    if not isinstance(target, tuple) or len(target) != 2:
        return
    source_name, page_num = target

    st.markdown('<div class="preview-shell">', unsafe_allow_html=True)
    head_left, head_right = st.columns([3.2, 1])
    head_left.markdown(f"**👁️ Page Preview** — `{source_name}`")
    if head_right.button("✕ Close", key="close_preview", use_container_width=True):
        st.session_state.preview_target = None
        st.rerun()

    try:
        png_bytes, total_pages = pipeline.get_page_image(source_name, page_num)
        nav1, nav2, nav3 = st.columns([1, 1.3, 1])
        if nav1.button(
            "◀ Prev",
            disabled=page_num <= 1,
            key="prev_pdf_page",
            use_container_width=True,
        ):
            st.session_state.preview_target = (source_name, page_num - 1)
            st.rerun()
        nav2.markdown(
            f"<div style='text-align:center; padding-top:6px; color:#94A3B8; font-size:0.85rem;'>"
            f"Page <b>{page_num}</b> / {total_pages}</div>",
            unsafe_allow_html=True,
        )
        if nav3.button(
            "Next ▶",
            disabled=page_num >= total_pages,
            key="next_pdf_page",
            use_container_width=True,
        ):
            st.session_state.preview_target = (source_name, page_num + 1)
            st.rerun()
        st.image(png_bytes, use_container_width=True)
    except Exception as exc:
        st.warning(f"Preview unavailable: {exc}")
    st.markdown("</div>", unsafe_allow_html=True)


def _submit_chat_question(
    pipeline: StudyAssistantPipeline,
    question: str,
    source_filter: str | None,
) -> None:
    st.session_state.chat_messages.append({"role": "user", "content": question})
    history_pairs = [
        (
            st.session_state.chat_messages[i]["content"],
            st.session_state.chat_messages[i + 1]["content"],
        )
        for i in range(0, len(st.session_state.chat_messages) - 1, 2)
        if st.session_state.chat_messages[i]["role"] == "user"
        and st.session_state.chat_messages[i + 1]["role"] == "assistant"
    ]
    with st.spinner("Searching your notes..."):
        response = pipeline.ask(
            question=question,
            source_filter=source_filter,
            chat_history=history_pairs,
        )
    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "response": response,
        }
    )


def _flashcards_markdown(cards: list[Flashcard]) -> str:
    lines = ["# AI Study Assistant — Flashcards Deck\n"]
    for idx, c in enumerate(cards, start=1):
        lines.append(f"## Card {idx}: {c.front}")
        lines.append(f"- **Answer:** {c.back}")
        if c.hint:
            lines.append(f"- **Hint:** {c.hint}")
        if c.citation:
            lines.append(f"- **Source:** {c.citation}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    _init_state()
    _inject_custom_css()
    runtime = resolve_backend(secrets=_safe_streamlit_secrets())

    with st.sidebar:
        st.markdown("### 📄 Study Materials")
        uploaded_files = st.file_uploader(
            "Upload PDFs or Note Images (PNG/JPG)",
            type=["pdf", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
        )

        index_clicked = st.button(
            "Build Index from Uploads",
            type="primary",
            use_container_width=True,
        )
        demo_clicked = st.button("Load Demo Study PDFs", use_container_width=True)

        if index_clicked or demo_clicked:
            _build_and_index(
                runtime=runtime,
                use_demo=demo_clicked,
                uploaded_files=list(uploaded_files or []),
            )

        pipeline: StudyAssistantPipeline | None = st.session_state.pipeline
        if pipeline is not None and pipeline.index_stats is not None:
            stats = pipeline.index_stats
            st.divider()
            st.markdown("### 📦 Indexed Files")
            m1, m2 = st.columns(2)
            m1.metric("PDFs", stats.total_documents)
            m2.metric("Pages", stats.total_pages)
            m3, m4 = st.columns(2)
            m3.metric("Sections", stats.total_chunks)
            m4.metric("Ingest", f"{stats.ingestion_ms:.0f}ms")
            for doc_name in stats.document_names:
                st.caption(f"📄 `{doc_name}`")

        st.divider()
        mode_icon = "🟢" if runtime.is_online else "⚡"
        st.caption(f"{mode_icon} **{runtime.mode_label}**")

    pipeline = st.session_state.pipeline
    _render_hero(
        stats=pipeline.index_stats if pipeline is not None else None,
        mode_label=runtime.mode_label,
    )

    if pipeline is None or pipeline.index_stats is None:
        _render_welcome(runtime=runtime)
        return

    pipeline.set_llm_provider(runtime.llm_provider)

    toolbar_left, toolbar_mid, toolbar_right = st.columns([2.4, 1.3, 1.0])
    with toolbar_left:
        doc_options = ["All PDFs", *pipeline.index_stats.document_names]
        selected_doc = st.selectbox("Filter by Document", options=doc_options, index=0)
        source_filter = None if selected_doc == "All PDFs" else selected_doc
    with toolbar_mid:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("📖 Page Viewer", use_container_width=True):
            if st.session_state.preview_target is None:
                default_doc = source_filter or pipeline.index_stats.document_names[0]
                st.session_state.preview_target = (default_doc, 1)
            else:
                st.session_state.preview_target = None
            st.rerun()
    with toolbar_right:
        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    has_preview = st.session_state.preview_target is not None
    if has_preview:
        main_col, preview_col = st.columns([1.45, 1.0])
    else:
        main_col = st.container()
        preview_col = None

    with main_col:
        tab_qa, tab_cards, tab_summary, tab_quiz, tab_metrics = st.tabs(
            [
                "💬 Ask",
                "🗂️ Flashcards",
                "📝 Summary",
                "🧠 Quiz",
                "📊 Metrics",
            ]
        )

        with tab_qa:
            if not st.session_state.chat_messages:
                st.caption("Quick prompts from your notes:")
                chip_cols = st.columns(2)
                for idx, item in enumerate(pipeline.suggest_prompts(source_filter=source_filter)):
                    if chip_cols[idx % 2].button(
                        f"✨ {item.label}",
                        key=f"chip_{idx}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_prompt = item.query
                        st.rerun()

            for msg_idx, msg in enumerate(st.session_state.chat_messages):
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if "response" in msg:
                        resp: RAGResponse = msg["response"]
                        st.markdown(
                            f'<div class="metrics-strip">'
                            f"Answered in {resp.metrics.total_ms:.1f} ms"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        _render_sources(resp, key_prefix=f"qa_{msg_idx}")

            typed_prompt = st.chat_input("Ask a question from your study notes...")
            active_prompt = typed_prompt or st.session_state.pending_prompt
            if active_prompt:
                st.session_state.pending_prompt = None
                _submit_chat_question(pipeline, active_prompt, source_filter)
                st.rerun()

        with tab_cards:
            fc_col1, fc_col2, fc_col3 = st.columns([2.5, 1.0, 1.3])
            fc_topic = fc_col1.text_input(
                "Flashcard topic (optional)",
                placeholder="e.g., Virtual Memory, Deadlocks, Normalization...",
            )
            num_cards = fc_col2.number_input("Cards", min_value=2, max_value=12, value=6)
            with fc_col3:
                st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
                gen_cards = st.button("Build Deck", type="primary", use_container_width=True)

            if gen_cards:
                with st.spinner("Creating interactive flashcards..."):
                    cards, _fc_resp = pipeline.generate_flashcards(
                        topic=fc_topic,
                        num_cards=int(num_cards),
                        source_filter=source_filter,
                    )
                    st.session_state.flashcards = cards
                    st.session_state.flashcard_index = 0
                    st.session_state.flashcard_mastery = {}

            all_cards: list[Flashcard] = st.session_state.flashcards
            if not all_cards:
                st.info(
                    "Click **Build Deck** to generate interactive 3D flip flashcards "
                    "from your PDFs."
                )
            else:
                mastery: dict[str, str] = st.session_state.flashcard_mastery
                mastered_count = sum(
                    1 for c in all_cards if mastery.get(c.card_id) == "mastered"
                )
                prog_left, prog_right = st.columns([2.5, 1.2])
                with prog_left:
                    st.progress(
                        mastered_count / len(all_cards),
                        text=f"Mastered {mastered_count} / {len(all_cards)} cards",
                    )
                with prog_right:
                    deck_filter = st.selectbox(
                        "Deck Filter",
                        options=["All Cards", "Needs Review"],
                        label_visibility="collapsed",
                    )

                visible_cards = (
                    [c for c in all_cards if mastery.get(c.card_id) != "mastered"]
                    if deck_filter == "Needs Review"
                    else all_cards
                )
                if not visible_cards:
                    st.success("All cards mastered! Switch back to All Cards or build a new deck.")
                else:
                    idx = min(st.session_state.flashcard_index, len(visible_cards) - 1)
                    st.session_state.flashcard_index = idx
                    active_card = visible_cards[idx]
                    _render_flashcard_widget(
                        card=active_card,
                        index=idx,
                        total=len(visible_cards),
                        status=mastery.get(active_card.card_id, "studying"),
                    )

                    b1, b2, b3, b4 = st.columns(4)
                    if b1.button("◀ Prev", use_container_width=True, key="fc_prev"):
                        st.session_state.flashcard_index = (idx - 1) % len(visible_cards)
                        st.rerun()
                    if b2.button("🔁 Review", use_container_width=True, key="fc_review"):
                        mastery[active_card.card_id] = "review"
                        st.session_state.flashcard_index = (idx + 1) % len(visible_cards)
                        st.rerun()
                    if b3.button(
                        "✅ Got It",
                        type="primary",
                        use_container_width=True,
                        key="fc_got",
                    ):
                        mastery[active_card.card_id] = "mastered"
                        st.session_state.flashcard_index = (idx + 1) % len(visible_cards)
                        st.rerun()
                    if b4.button("Next ▶", use_container_width=True, key="fc_next"):
                        st.session_state.flashcard_index = (idx + 1) % len(visible_cards)
                        st.rerun()

                st.download_button(
                    "⬇️ Download Deck (.md)",
                    data=_flashcards_markdown(all_cards),
                    file_name="study_flashcards.md",
                    mime="text/markdown",
                )

        with tab_summary:
            s_col1, s_col2 = st.columns([3.0, 1.3])
            focus = s_col1.text_input(
                "Optional focus topic",
                placeholder="e.g., Virtual Memory, Normalization, ACID properties...",
            )
            with s_col2:
                st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
                gen_summary = st.button(
                    "Generate Guide",
                    type="primary",
                    use_container_width=True,
                )

            if gen_summary:
                with st.spinner("Creating study guide..."):
                    st.session_state.summary_response = pipeline.summarize(
                        focus_topic=focus,
                        source_filter=source_filter,
                    )
            if st.session_state.summary_response is not None:
                s_resp: RAGResponse = st.session_state.summary_response
                st.markdown(s_resp.answer)
                st.markdown(
                    f'<div class="metrics-strip">'
                    f"Generated in {s_resp.metrics.total_ms:.1f} ms"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                _render_sources(s_resp, key_prefix="summary")

        with tab_quiz:
            q_col1, q_col2, q_col3 = st.columns([2.6, 1.0, 1.3])
            quiz_topic = q_col1.text_input(
                "Quiz topic (optional)",
                placeholder="Leave blank to cover main concepts across selected PDFs",
            )
            num_q = q_col2.number_input("Questions", min_value=1, max_value=10, value=4)
            with q_col3:
                st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
                gen_quiz = st.button("Generate Quiz", type="primary", use_container_width=True)

            if gen_quiz:
                with st.spinner("Preparing practice questions..."):
                    questions, q_resp = pipeline.generate_quiz(
                        topic=quiz_topic,
                        num_questions=int(num_q),
                        source_filter=source_filter,
                    )
                    st.session_state.quiz_questions = questions
                    st.session_state.quiz_response = q_resp
                    st.session_state.quiz_checked = {}

            quiz_list: list[QuizQuestion] = st.session_state.quiz_questions
            if quiz_list:
                checked_map: dict[int, bool] = st.session_state.quiz_checked
                if checked_map:
                    correct_count = sum(1 for v in checked_map.values() if v)
                    st.info(f"Score so far: **{correct_count} / {len(quiz_list)}** checked")

                for idx, q in enumerate(quiz_list, start=1):
                    st.markdown(
                        f'<div class="quiz-card"><b>Q{idx}. {html.escape(q.question)}</b></div>',
                        unsafe_allow_html=True,
                    )
                    choice = st.radio(
                        f"Select answer for Q{idx}",
                        options=q.options,
                        key=f"quiz_choice_{idx}",
                        label_visibility="collapsed",
                    )
                    if st.button(f"Check Q{idx}", key=f"check_q_{idx}"):
                        is_correct = choice == q.correct_option
                        checked_map[idx] = is_correct
                        if is_correct:
                            st.success(f"Correct! {q.explanation} {q.citation}")
                        else:
                            st.error(
                                f"Incorrect. Correct answer: **{q.correct_option}** — "
                                f"{q.explanation} {q.citation}"
                            )
                    st.divider()

        with tab_metrics:
            st.subheader("Query & Index Telemetry")
            if not pipeline.metrics_history:
                st.info("Run a query, flashcard deck, summary, or quiz to view latency telemetry.")
            else:
                history = pipeline.metrics_history
                avg_ret = sum(m.retrieval_ms for m in history) / len(history)
                avg_gen = sum(m.generation_ms for m in history) / len(history)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Queries Run", len(history))
                c2.metric("Avg Retrieval", f"{avg_ret:.2f} ms")
                c3.metric("Avg Generation", f"{avg_gen:.2f} ms")
                c4.metric("Indexed Sections", pipeline.index_stats.total_chunks)

                chart_rows = [
                    {
                        "Query #": idx,
                        "Retrieval (ms)": m.retrieval_ms,
                        "Generation (ms)": m.generation_ms,
                    }
                    for idx, m in enumerate(history, start=1)
                ]
                st.bar_chart(chart_rows, x="Query #", y=["Retrieval (ms)", "Generation (ms)"])
                st.dataframe([m.model_dump() for m in history], use_container_width=True)

    if preview_col is not None:
        with preview_col:
            _render_page_preview_panel(pipeline)


if __name__ == "__main__":
    main()
