"""FastAPI web server powering the AI Study Assistant web interface."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Header, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_study_assistant.config import (
    has_server_api_key,
    resolve_backend,
    resolve_session_mode,
)
from ai_study_assistant.llm import LLMProvider
from ai_study_assistant.models import (
    Flashcard,
    IndexStats,
    PersistedChatMessage,
    PersistedSummary,
    QueryMetrics,
    QuizQuestion,
    RAGResponse,
    RetrievedChunk,
    SuggestedPrompt,
    WorkspaceStudyState,
)
from ai_study_assistant.ocr import SUPPORTED_IMAGE_EXTENSIONS, image_bytes_to_pdf_bytes
from ai_study_assistant.pipeline import StudyAssistantPipeline
from ai_study_assistant.sample_pdf import get_demo_study_pdfs
from ai_study_assistant.workspace_store import WorkspaceStore

load_dotenv()


def _resolve_project_root() -> Path:
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / "frontend").exists():
        return package_root
    if (Path.cwd() / "frontend").exists():
        return Path.cwd()
    return package_root


PROJECT_ROOT = _resolve_project_root()
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class StatusResponse(BaseModel):
    """Public runtime status without exposing internal keys or tuning knobs."""

    mode_label: str
    is_online: bool
    has_server_key: bool = False
    provider: str = "offline-extractive"
    index_stats: IndexStats | None = None
    has_saved_workspace: bool = False


class WorkspaceStatePatch(BaseModel):
    """Partial UI study-progress updates saved into the active workspace."""

    active_tool: Literal["chat", "flashcards", "summary", "quiz"] | None = None
    source_filter: str | None = None
    flashcard_mastery: dict[str, str] | None = None
    flashcard_index: int | None = Field(default=None, ge=0)
    quiz_answers: dict[str, str] | None = None


class WorkspaceSnapshotResponse(BaseModel):
    """Complete restored workspace snapshot returned on page reload or startup."""

    status: StatusResponse
    state: WorkspaceStudyState


class ModeUpdateRequest(BaseModel):
    """User-triggered study mode switch ('offline' or 'online')."""

    mode: str
    provider: str = ""
    api_key: str = ""


class AskRequest(BaseModel):
    """Request body for grounded PDF Q&A."""

    question: str = Field(min_length=1)
    source_filter: str | None = None
    chat_history: list[tuple[str, str]] = Field(default_factory=list)


class SummarizeRequest(BaseModel):
    """Request body for structured study guide generation."""

    focus_topic: str = ""
    source_filter: str | None = None


class QuizRequest(BaseModel):
    """Request body for practice quiz generation."""

    topic: str = ""
    num_questions: int = Field(default=4, ge=1, le=10)
    source_filter: str | None = None


class QuizResponse(BaseModel):
    """Practice quiz questions paired with RAG metadata."""

    questions: list[QuizQuestion]
    response: RAGResponse


class FlashcardsRequest(BaseModel):
    """Request body for 3D flashcard generation."""

    topic: str = ""
    num_cards: int = Field(default=6, ge=2, le=12)
    source_filter: str | None = None


class FlashcardsResponse(BaseModel):
    """Flashcards deck paired with RAG metadata."""

    cards: list[Flashcard]
    response: RAGResponse


class _SessionStore:
    def __init__(self, workspace_dir: Path) -> None:
        self.store = WorkspaceStore(workspace_dir)
        self._pipelines: dict[str, StudyAssistantPipeline] = {}
        self._modes: dict[str, tuple[LLMProvider, str, bool, str]] = {}
        self._states: dict[str, WorkspaceStudyState] = {}

    def get_state(self, session_id: str) -> WorkspaceStudyState:
        if session_id not in self._states:
            self._states[session_id] = self.store.load_state(session_id)
        return self._states[session_id]

    def save_state(self, session_id: str, state: WorkspaceStudyState) -> WorkspaceStudyState:
        self._states[session_id] = state
        self.store.save_state(session_id, state)
        return state

    def get(self, session_id: str) -> StudyAssistantPipeline | None:
        if session_id in self._pipelines:
            return self._pipelines[session_id]
        runtime = resolve_backend()
        llm_provider, _label, _online, _prov = self.get_mode(session_id)
        restored = self.store.load_pipeline(
            session_id=session_id,
            config=runtime.rag_config,
            llm_provider=llm_provider,
            google_api_key=runtime.google_api_key,
        )
        if restored is not None:
            self._pipelines[session_id] = restored
        return restored

    def get_mode(self, session_id: str) -> tuple[LLMProvider, str, bool, str]:
        if session_id in self._modes:
            return self._modes[session_id]
        state_path = self.store.session_dir(session_id) / "study_state.json"
        if state_path.exists():
            saved = self.get_state(session_id)
            if saved.mode == "online":
                try:
                    llm, label, is_online = resolve_session_mode(
                        mode="online",
                        provider=saved.provider,
                    )
                    entry = (llm, label, is_online, saved.provider)
                    self._modes[session_id] = entry
                    return entry
                except ValueError:
                    saved.mode = "offline"
                    saved.provider = ""
                    self.save_state(session_id, saved)
            llm_off, label_off, online_off = resolve_session_mode("offline")
            entry_off = (llm_off, label_off, online_off, "")
            self._modes[session_id] = entry_off
            return entry_off

        runtime = resolve_backend()
        return runtime.llm_provider, runtime.mode_label, runtime.is_online, ""

    def set_mode(
        self,
        session_id: str,
        llm_provider: LLMProvider,
        mode_label: str,
        is_online: bool,
        provider_key: str = "",
    ) -> None:
        self._modes[session_id] = (llm_provider, mode_label, is_online, provider_key)
        if session_id in self._pipelines:
            self._pipelines[session_id].set_llm_provider(llm_provider)
        state = self.get_state(session_id)
        state.mode = "online" if is_online else "offline"
        state.provider = provider_key if is_online else ""
        if self.store.has_index(session_id) or (
            self.store.session_dir(session_id) / "study_state.json"
        ).exists():
            self.save_state(session_id, state)

    def create(self, session_id: str) -> StudyAssistantPipeline:
        runtime = resolve_backend()
        llm_provider, _label, _online, _prov = self.get_mode(session_id)
        pipeline = StudyAssistantPipeline(
            config=runtime.rag_config,
            llm_provider=llm_provider,
            google_api_key=runtime.google_api_key,
        )
        self._pipelines[session_id] = pipeline
        return pipeline

    def persist_ingestion(self, session_id: str, pipeline: StudyAssistantPipeline) -> None:
        prev_state = self.get_state(session_id)
        fresh_state = WorkspaceStudyState(
            active_tool="chat",
            source_filter=None,
            mode=prev_state.mode,
            provider=prev_state.provider,
        )
        self.store.save_pipeline(session_id, pipeline)
        self.save_state(session_id, fresh_state)

    def record_chat_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[RetrievedChunk],
        metrics: QueryMetrics | None,
    ) -> None:
        state = self.get_state(session_id)
        state.chat_messages.append(
            PersistedChatMessage(
                question=question,
                answer=answer,
                sources=sources,
                metrics=metrics,
            )
        )
        self.save_state(session_id, state)

    def record_summary(
        self,
        session_id: str,
        focus_topic: str,
        response: RAGResponse,
    ) -> None:
        state = self.get_state(session_id)
        state.summary = PersistedSummary(
            focus_topic=focus_topic,
            answer=response.answer,
            sources=response.sources,
        )
        self.save_state(session_id, state)

    def record_flashcards(self, session_id: str, cards: list[Flashcard]) -> None:
        state = self.get_state(session_id)
        state.flashcards = cards
        state.flashcard_mastery = {}
        state.flashcard_index = 0
        self.save_state(session_id, state)

    def record_quiz(self, session_id: str, questions: list[QuizQuestion]) -> None:
        state = self.get_state(session_id)
        state.quiz_questions = questions
        state.quiz_answers = {}
        self.save_state(session_id, state)

    def reset(self, session_id: str) -> None:
        self._pipelines.pop(session_id, None)
        self._states.pop(session_id, None)
        self.store.delete(session_id)


def create_app(workspace_dir: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(title="AI Study Assistant — PDF-Based RAG", version="0.2.0")
    resolved_dir = workspace_dir or Path(
        os.getenv("STUDY_WORKSPACE_DIR") or str(PROJECT_ROOT / "data" / "workspaces")
    )
    sessions = _SessionStore(resolved_dir)

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    def _require_pipeline(session_id: str) -> StudyAssistantPipeline:
        pipeline = sessions.get(session_id)
        if pipeline is None or pipeline.index_stats is None:
            raise HTTPException(
                status_code=400,
                detail="Please upload PDFs or load demo notes first.",
            )
        llm_provider, _label, _online, _prov = sessions.get_mode(session_id)
        pipeline.set_llm_provider(llm_provider)
        return pipeline

    def _build_status(session_id: str) -> StatusResponse:
        llm_provider, mode_label, is_online, _prov = sessions.get_mode(session_id)
        pipeline = sessions.get(session_id)
        return StatusResponse(
            mode_label=mode_label,
            is_online=is_online,
            has_server_key=has_server_api_key(),
            provider=llm_provider.provider_name,
            index_stats=pipeline.index_stats if pipeline else None,
            has_saved_workspace=pipeline is not None and pipeline.index_stats is not None,
        )

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend bundle not found.")
        return FileResponse(index_path)

    @app.get("/health", tags=["system"])
    def healthcheck() -> dict[str, str]:
        """Lightweight healthcheck endpoint for reviewers and deployments."""
        return {"status": "ok", "version": "0.2.0"}

    @app.get("/api/status", response_model=StatusResponse)
    def get_status(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> StatusResponse:
        return _build_status(x_session_id)

    @app.get("/api/workspace", response_model=WorkspaceSnapshotResponse)
    def get_workspace_snapshot(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> WorkspaceSnapshotResponse:
        status = _build_status(x_session_id)
        state = sessions.get_state(x_session_id)
        return WorkspaceSnapshotResponse(status=status, state=state)

    @app.patch("/api/workspace/state", response_model=WorkspaceStudyState)
    def patch_workspace_state(
        body: WorkspaceStatePatch,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> WorkspaceStudyState:
        state = sessions.get_state(x_session_id)
        fields = body.model_fields_set
        if "active_tool" in fields and body.active_tool is not None:
            state.active_tool = body.active_tool
        if "source_filter" in fields:
            state.source_filter = body.source_filter
        if "flashcard_mastery" in fields and body.flashcard_mastery is not None:
            state.flashcard_mastery = body.flashcard_mastery
        if "flashcard_index" in fields and body.flashcard_index is not None:
            state.flashcard_index = body.flashcard_index
        if "quiz_answers" in fields and body.quiz_answers is not None:
            state.quiz_answers = body.quiz_answers
        return sessions.save_state(x_session_id, state)

    @app.post("/api/mode", response_model=StatusResponse)
    def update_mode(
        body: ModeUpdateRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> StatusResponse:
        try:
            llm_provider, mode_label, is_online = resolve_session_mode(
                mode=body.mode,
                provider=body.provider,
                api_key=body.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sessions.set_mode(
            x_session_id,
            llm_provider,
            mode_label,
            is_online,
            provider_key=body.provider.strip().lower(),
        )
        return _build_status(x_session_id)

    @app.post("/api/demo", response_model=IndexStats)
    def load_demo(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> IndexStats:
        pipeline = sessions.create(x_session_id)
        stats = pipeline.ingest_pdfs(get_demo_study_pdfs())
        sessions.persist_ingestion(x_session_id, pipeline)
        return stats

    @app.post("/api/ingest", response_model=IndexStats)
    async def ingest_uploads(
        files: Annotated[list[UploadFile], File(...)],
        x_session_id: Annotated[str, Header()] = "default",
    ) -> IndexStats:
        if not files:
            raise HTTPException(
                status_code=400,
                detail="Select at least one PDF or note image file.",
            )
        sources: list[tuple[str, bytes]] = []
        for uploaded in files:
            raw = await uploaded.read()
            name = uploaded.filename or "document.pdf"
            lower_name = name.lower()
            if lower_name.endswith(".pdf"):
                sources.append((name, raw))
            elif lower_name.endswith(SUPPORTED_IMAGE_EXTENSIONS):
                try:
                    pdf_bytes = image_bytes_to_pdf_bytes(raw)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                sources.append((name, pdf_bytes))
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported file '{name}'. "
                        "Upload PDF or image files (PNG, JPG, WebP)."
                    ),
                )

        pipeline = sessions.create(x_session_id)
        try:
            stats = pipeline.ingest_pdfs(sources)
            sessions.persist_ingestion(x_session_id, pipeline)
            return stats
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/prompts", response_model=list[SuggestedPrompt])
    def get_prompts(
        source_filter: Annotated[str | None, Query()] = None,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> list[SuggestedPrompt]:
        pipeline = _require_pipeline(x_session_id)
        return pipeline.suggest_prompts(source_filter=source_filter)

    @app.post("/api/reset")
    def reset_session(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, bool]:
        sessions.reset(x_session_id)
        return {"ok": True}

    @app.post("/api/ask", response_model=RAGResponse)
    def ask_question(
        body: AskRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> RAGResponse:
        pipeline = _require_pipeline(x_session_id)
        try:
            response = pipeline.ask(
                question=body.question,
                source_filter=body.source_filter,
                chat_history=body.chat_history,
            )
            sessions.record_chat_turn(
                x_session_id,
                question=body.question,
                answer=response.answer,
                sources=response.sources,
                metrics=response.metrics,
            )
            return response
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ask/stream")
    def ask_question_stream(
        body: AskRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> StreamingResponse:
        pipeline = _require_pipeline(x_session_id)
        if not body.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        def event_stream() -> Iterator[str]:
            streamed_sources: list[RetrievedChunk] = []
            try:
                for event in pipeline.ask_stream(
                    question=body.question,
                    source_filter=body.source_filter,
                    chat_history=body.chat_history,
                ):
                    event_name = str(event.get("type", "message"))
                    if event_name == "sources":
                        raw_sources = event.get("sources")
                        if isinstance(raw_sources, list):
                            streamed_sources = [
                                RetrievedChunk.model_validate(item) for item in raw_sources
                            ]
                    elif event_name == "done":
                        raw_metrics = event.get("metrics")
                        parsed_metrics = (
                            QueryMetrics.model_validate(raw_metrics)
                            if isinstance(raw_metrics, dict)
                            else None
                        )
                        sessions.record_chat_turn(
                            x_session_id,
                            question=body.question,
                            answer=str(event.get("answer", "")),
                            sources=streamed_sources,
                            metrics=parsed_metrics,
                        )
                    yield f"event: {event_name}\ndata: {json.dumps(event)}\n\n"
            except Exception as exc:
                err_payload = json.dumps({"type": "error", "detail": str(exc)})
                yield f"event: error\ndata: {err_payload}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/summarize", response_model=RAGResponse)
    def summarize_notes(
        body: SummarizeRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> RAGResponse:
        pipeline = _require_pipeline(x_session_id)
        response = pipeline.summarize(
            focus_topic=body.focus_topic,
            source_filter=body.source_filter,
        )
        sessions.record_summary(x_session_id, focus_topic=body.focus_topic, response=response)
        return response

    @app.post("/api/quiz", response_model=QuizResponse)
    def generate_quiz(
        body: QuizRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> QuizResponse:
        pipeline = _require_pipeline(x_session_id)
        questions, response = pipeline.generate_quiz(
            topic=body.topic,
            num_questions=body.num_questions,
            source_filter=body.source_filter,
        )
        sessions.record_quiz(x_session_id, questions=questions)
        return QuizResponse(questions=questions, response=response)

    @app.post("/api/flashcards", response_model=FlashcardsResponse)
    def generate_flashcards(
        body: FlashcardsRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> FlashcardsResponse:
        pipeline = _require_pipeline(x_session_id)
        cards, response = pipeline.generate_flashcards(
            topic=body.topic,
            num_cards=body.num_cards,
            source_filter=body.source_filter,
        )
        sessions.record_flashcards(x_session_id, cards=cards)
        return FlashcardsResponse(cards=cards, response=response)

    @app.get("/api/preview")
    def preview_pdf_page(
        source: Annotated[str, Query(min_length=1)],
        page: Annotated[int, Query(ge=1)] = 1,
        highlight: Annotated[str | None, Query(max_length=600)] = None,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> Response:
        pipeline = _require_pipeline(x_session_id)
        try:
            png_bytes, total_pages, highlight_count = pipeline.get_page_image_with_meta(
                source,
                page=page,
                highlight_text=highlight,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Total-Pages": str(total_pages),
                "X-Highlight-Count": str(highlight_count),
            },
        )

    return app


app = create_app()


def main() -> None:
    """Run the production ASGI web server."""
    import uvicorn

    host = os.getenv("STUDY_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", os.getenv("STUDY_PORT", "8000")))
    uvicorn.run("ai_study_assistant.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
