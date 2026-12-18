"""Disk-backed workspace persistence for PDFs, RAG index, and study progress."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from ai_study_assistant.llm import LLMProvider
from ai_study_assistant.models import RAGConfig, WorkspaceStudyState
from ai_study_assistant.pipeline import StudyAssistantPipeline

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_session_id(session_id: str) -> str:
    """Convert an arbitrary session header into a safe directory-friendly identifier."""
    cleaned = _SAFE_SESSION_RE.sub("_", session_id.strip()).strip("_") or "default"
    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8]
    if cleaned != session_id.strip() or len(cleaned) > 48:
        return f"{cleaned[:32]}_{digest}"
    return cleaned


class WorkspaceStore:
    """Manages per-session workspace directories for index + raw PDFs + study state."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir

    def session_dir(self, session_id: str) -> Path:
        """Return the directory path backing a given session ID."""
        return self.root_dir / sanitize_session_id(session_id)

    def has_index(self, session_id: str) -> bool:
        """Return True if a persisted hybrid index exists on disk for session_id."""
        idx_dir = self.session_dir(session_id) / "index"
        return (idx_dir / "config.json").exists() and (idx_dir / "chunks.json").exists()

    def save_pipeline(self, session_id: str, pipeline: StudyAssistantPipeline) -> None:
        """Persist the indexed chunks, FAISS index, metadata, and raw PDFs to disk."""
        ws_dir = self.session_dir(session_id)
        ws_dir.mkdir(parents=True, exist_ok=True)
        pdfs_dir = ws_dir / "index" / "pdfs"
        if pdfs_dir.exists():
            shutil.rmtree(pdfs_dir, ignore_errors=True)
        pipeline.save_index(ws_dir / "index")

    def load_pipeline(
        self,
        session_id: str,
        config: RAGConfig,
        llm_provider: LLMProvider,
        google_api_key: str | None = None,
    ) -> StudyAssistantPipeline | None:
        """Restore a persisted StudyAssistantPipeline from disk if present."""
        if not self.has_index(session_id):
            return None
        pipeline = StudyAssistantPipeline(
            config=config,
            llm_provider=llm_provider,
            google_api_key=google_api_key,
        )
        pipeline.load_index(self.session_dir(session_id) / "index")
        return pipeline

    def load_state(self, session_id: str) -> WorkspaceStudyState:
        """Load saved study progress JSON for session_id or return empty defaults."""
        state_path = self.session_dir(session_id) / "study_state.json"
        if not state_path.exists():
            return WorkspaceStudyState()
        try:
            return WorkspaceStudyState.model_validate_json(state_path.read_text(encoding="utf-8"))
        except Exception:
            return WorkspaceStudyState()

    def save_state(self, session_id: str, state: WorkspaceStudyState) -> None:
        """Persist study progress JSON atomically to disk."""
        ws_dir = self.session_dir(session_id)
        ws_dir.mkdir(parents=True, exist_ok=True)
        state_path = ws_dir / "study_state.json"
        tmp_path = ws_dir / "study_state.json.tmp"
        tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(state_path)

    def delete(self, session_id: str) -> None:
        """Remove all persisted files and folders for session_id."""
        ws_dir = self.session_dir(session_id)
        if ws_dir.exists():
            shutil.rmtree(ws_dir, ignore_errors=True)
