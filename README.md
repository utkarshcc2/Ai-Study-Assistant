# AI Study Assistant — PDF, PPTX & Image RAG Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-6366F1?logo=render&logoColor=white)](https://ai-study-assistant-zkbk.onrender.com/)
[![CI](https://github.com/utkarshcc2/Ai-Study-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/utkarshcc2/Ai-Study-Assistant/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> **🚀 Live Web App:** **https://ai-study-assistant-zkbk.onrender.com/**  
> *(Hosted on Render Free Tier — works immediately in **Offline Study** mode with built-in OS/DBMS demo notes or your own PDF/image uploads; first request after inactivity may take ~30–50s to wake.)*

A dark-aesthetic, **online + offline** AI Study Assistant built with **Python, LangChain, FAISS + BM25 Hybrid Search, RapidOCR, PyPDFium2, FastAPI**, and a custom Midnight-Aurora web UI (with an optional Streamlit interface in `app.py`).

Upload **digital PDFs, scanned image-only PDFs, PowerPoint slides (`.pptx` + speaker notes), or direct note photos (`PNG`, `JPG`, `WebP`)**, ask doubts with **real-time SSE token streaming**, inspect **highlighted citations directly on live page previews**, revise with **3D active-recall flashcards**, export **structured study guides**, and practice with **concept-based MCQs**.

---

## Screenshots

### 1. Midnight-Aurora Landing & Workspace
![Landing Hero](docs/screenshots/hero-landing.png)

### 2. Streaming Chat + Highlighted Live PDF Page Preview
![Chat PDF and Highlighted Preview](docs/screenshots/chat-highlighted-preview.png)

### 3. Direct Note Image (`PNG`/`JPG`) Upload + Automatic OCR + Highlights
![Direct Image Upload and OCR Highlight](docs/screenshots/image-ocr-highlight.png)

---

## Architecture Overview

```mermaid
flowchart LR
    U["PDF / PPTX / Note Image"] --> EXT{"Digital Text >= 25 chars?"}
    EXT -- "Yes" --> NORM["Normalize & Page-Aware Chunking"]
    EXT -- "No (Scan / Photo)" --> OCR["Offline RapidOCR (ONNX)"]
    OCR -- "Sparse Text & Online" --> VIS["Online Vision Fallback"]
    OCR --> NORM
    VIS --> NORM
    NORM --> IDX["Hybrid Index: FAISS Dense + BM25Okapi Sparse"]
    IDX --> RRF["Reciprocal Rank Fusion (RRF)"]
    RRF --> GEN{"Offline Extractive or Online LLM"}
    GEN --> SSE["Chat PDF (SSE Stream)"]
    GEN --> FC["3D Flashcards + Mastery + .md Export"]
    GEN --> SG["Study Guide + .md Export"]
    GEN --> QZ["Concept MCQs + Retake"]
    RRF --> PREV["PyPDFium2 + Pillow RGBA Passage Highlights"]
    IDX --> STORE["Persistent Workspace (data/workspaces/)"]
```

---

## Key Features
- **Hybrid RAG Retrieval (`FAISS` + `BM25Okapi` + RRF):** Combines semantic vector search with exact keyword BM25 ranking ([retriever.py](src/ai_study_assistant/retriever.py)) and includes an automated benchmark ([eval.py](src/ai_study_assistant/eval.py)).
- **Live SSE Streaming (`💬 Chat PDF`):** Real-time token streaming via `/api/ask/stream` producing structured **Short Explanation + Detailed Points** with clickable bottom `👁️ Page X` source pills.
- **Highlighted Live Page Previews:** Clicking any `👁️` source pill renders the exact cited page PNG with **translucent yellow-amber highlighter overlays** over matched passages—using `pypdfium2` text bounding boxes on digital PDFs and `RapidOCR` pixel bounding boxes on scans/images ([pdf_preview.py](src/ai_study_assistant/pdf_preview.py)).
- **PowerPoint (`.pptx`), Scanned PDF & Direct Image OCR + Online Vision Fallback:**
  - Parses `.pptx` slides, tables, and **speaker notes** into indexed slide previews ([pptx_loader.py](src/ai_study_assistant/pptx_loader.py)), with automatic OCR fallback for image-only slides.
  - Runs **offline ONNX OCR (`rapidocr-onnxruntime`)** on scanned PDFs and uploaded `PNG`, `JPG`, `JPEG`, or `WebP` photos ([ocr.py](src/ai_study_assistant/ocr.py)).
  - Seamlessly falls back to multimodal **Online Vision** (`GeminiProvider` / `OpenAICompatibleProvider`) when Online AI mode is enabled and offline OCR finds sparse text.
- **Persistent Workspaces:** Auto-saves indexed PDFs/images, hybrid index, chat history, flashcards mastery progress, study guide, and quiz answers to `data/workspaces/` across browser reloads and server restarts ([workspace_store.py](src/ai_study_assistant/workspace_store.py)).
- **4 Integrated Study Tools:**
  - **💬 Chat PDF:** Grounded Q&A, quick document-specific topic chips, and inline `📎` file upload.
  - **🗂️ 3D Flashcards:** Active-recall flip cards (`🔄 Show Answer`), clickable back-side page pills, mastery progress bar, and Markdown export.
  - **📝 Study Guide:** Topic-grouped revision guide with boilerplate/table noise filtering and `.md` export.
  - **🧠 Practice Quiz:** Auto-generated concept MCQs (4 distinct options), instant explanations with page links, and `🔄 Retake Quiz`.
- **Automatic Online & Offline Modes:** Works 100% offline with zero API keys, or switch anytime via the in-app **Study Mode** modal (`Gemini`, `Groq`, `OpenAI`, `OpenRouter`, or local `Ollama`).

---

## Project Structure

```text
ai-study-assistant/
├── .github/workflows/ci.yml        # Automated CI: mypy --strict, ruff check, pytest
├── docs/screenshots/               # UI showcase screenshots
├── frontend/                       # Custom Midnight-Aurora SPA (HTML / CSS / JS)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/ai_study_assistant/
│   ├── server.py                   # FastAPI server, SSE streaming & REST API
│   ├── config.py                   # Backend & session mode resolver (online/offline)
│   ├── models.py                   # Pydantic schemas (chunks, quiz, workspace state)
│   ├── ocr.py                      # RapidOCR extraction, image->PDF & Vision fallback
│   ├── pdf_loader.py               # Digital + scanned PDF extraction & chunking
│   ├── pptx_loader.py              # PowerPoint (.pptx) slide & notes parser + upload router
│   ├── pdf_preview.py              # pypdfium2 PNG renderer & RGBA passage highlighter
│   ├── retriever.py                # BM25Okapi + FAISS + RRF hybrid search
│   ├── llm.py                      # Gemini / OpenAI-compatible / Offline synthesis & quiz
│   ├── pipeline.py                 # End-to-end RAG & streaming orchestration
│   ├── workspace_store.py          # Disk-backed session workspace persistence
│   ├── sample_pdf.py               # Built-in demo OS & DBMS notes PDF generator
│   └── eval.py                     # Retrieval Hit@K / MRR benchmark runner
├── app.py                          # Optional Streamlit UI
├── pyproject.toml                  # Dependencies & strict mypy / ruff configuration
├── LICENSE                         # MIT License
└── tests/                          # Unit, OCR, preview, restart-persistence & API tests
```

---

## Quick Start (60-Second Reviewer Setup — Zero API Keys Needed)

```bash
# 1. Clone the repository
git clone https://github.com/utkarshcc2/Ai-Study-Assistant.git
cd Ai-Study-Assistant

# 2. Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies (either command works cleanly)
pip install -r requirements.txt
# or: pip install -e ".[dev]"

# 4. (Optional) Enable Online AI keys in .env — leave skipped for 100% Offline mode!
cp .env.example .env

# 5. Launch the FastAPI web app
python -m ai_study_assistant.server
# or: ai-study-assistant
```

Then open **http://127.0.0.1:8000** in your browser and click **Try Interactive Demo** (or upload your own PDFs / PNG / JPG notes).

> **Optional Streamlit Interface:** Prefer Streamlit? Run `streamlit run app.py` (also supports PDF + PNG/JPG uploads and offline/online modes).

---

## Verification & Benchmarking

```bash
# Run retrieval Hit@K / MRR benchmark
python -m ai_study_assistant.eval

# Run strict type-checking, linting, and full test suite
mypy src tests --strict
ruff check .
pytest -v --tb=short
```

---

## Live Cloud Deployment (Free 24×7 Hosting)

- **Render (1-Click Docker Blueprint via `render.yaml`):**
  1. Sign in to [Render](https://render.com) with GitHub → **New +** → **Blueprint** → select `utkarshcc2/Ai-Study-Assistant`.
  2. Click **Apply** — Render builds [Dockerfile](Dockerfile), verifies `/health`, and publishes a public `https://...onrender.com` URL.
- **Hugging Face Spaces (Free 16 GB RAM Docker Space):**
  - Ready for container deployment via [Dockerfile](Dockerfile) on port `7860` with non-root UID `1000` workspace persistence.
