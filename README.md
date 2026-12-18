# AI Study Assistant — PDF & Image RAG Platform

A dark-aesthetic, **online + offline** AI Study Assistant built with **Python, LangChain, FAISS + BM25 Hybrid Search, RapidOCR, PyPDFium2, FastAPI**, and an interactive single-page web UI (plus an optional Streamlit interface in `app.py`).

Upload **digital PDFs, scanned image-only PDFs, or direct note photos (`PNG`, `JPG`, `WebP`)**, ask questions with **real-time SSE streaming**, inspect **highlighted source citations on live page previews**, revise with **3D flashcards**, generate **structured study guides**, and test yourself with **concept-based practice MCQs**.

## Key Features
- **Hybrid RAG Retrieval Engine (`FAISS` + `BM25` + RRF):** Combines dense vector search with sparse BM25Okapi keyword scoring via Reciprocal Rank Fusion ([eval.py](src/ai_study_assistant/eval.py)).
- **Live SSE Streaming Answers (`💬 Chat PDF`):** Real-time token streaming via Server-Sent Events (`/api/ask/stream`) cleanly structured into Short Explanation + Detailed Points with bottom clickable `👁️ Page X` pills.
- **Highlighted Live PDF Page Previews:** Clicking any source pill renders the exact cited page PNG with **translucent yellow-amber highlighter overlays** over the matched passages—working on both digital PDFs (`pypdfium2` text bounding boxes) and scanned/image uploads (`RapidOCR` pixel bounding boxes).
- **Scanned PDF & Direct Image OCR + Online Vision Fallback:**
  - Automatically runs **offline ONNX OCR (`rapidocr-onnxruntime`)** on scanned PDFs and uploaded `PNG`/`JPG`/`JPEG`/`WebP` photos.
  - Falls back to multimodal **Online Vision** (`GeminiProvider` / `OpenAICompatibleProvider`) when Online AI is active and offline OCR yields sparse text.
- **Persistent Workspaces (`data/workspaces/`):** Automatically saves indexed PDFs/images, FAISS + BM25 index, chat history, flashcards mastery progress, study guide, and quiz answers across reloads and server restarts.
- **4 Study Tools in One Workspace:**
  - **💬 Chat PDF:** Grounded Q&A with quick file upload (`📎`) and highlighted citations.
  - **🗂️ 3D Flashcards:** Interactive active-recall flip cards (`🔄 Show Answer`), mastery tracker, and `.md` export.
  - **📝 Study Guide:** Topic-grouped revision notes with boilerplate/table noise filtering.
  - **🧠 Practice Quiz:** Concept-driven A/B/C/D MCQs with instant explanations and page preview pills.
- **Automatic Online & Offline Modes:**
  - **Offline Study (Zero Key):** Works completely offline out of the box using local embeddings, RapidOCR, and grounded extractive synthesis.
  - **Online AI Mode:** Configure `GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` in `.env` or switch anytime via the in-app **Study Mode** modal (also supports local Ollama).

## Project Structure

```text
ai-study-assistant/
├── frontend/                       # Custom Midnight-Aurora SPA (HTML / CSS / JS)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── src/ai_study_assistant/
│   ├── server.py                   # FastAPI server, SSE streaming & REST API
│   ├── config.py                   # Backend & session mode resolver (online/offline)
│   ├── models.py                   # Pydantic schemas (chunks, quiz, workspace state)
│   ├── ocr.py                      # RapidOCR offline extraction, image->PDF, Vision fallback
│   ├── pdf_loader.py               # Digital + scanned PDF extraction & page-aware chunking
│   ├── pdf_preview.py              # pypdfium2 PNG renderer & RGBA passage highlighter
│   ├── retriever.py                # BM25Okapi + FAISS + RRF hybrid search & persistence
│   ├── llm.py                      # Gemini / OpenAI-compatible / Offline synthesis & quiz builders
│   ├── pipeline.py                 # End-to-end RAG & streaming orchestration
│   ├── workspace_store.py          # Disk-backed session workspace persistence
│   ├── sample_pdf.py               # Built-in demo CS notes PDF generator
│   └── eval.py                     # Retrieval Hit@K / MRR benchmark runner
├── app.py                          # Optional Streamlit UI
├── pyproject.toml                  # Dependencies & strict mypy / ruff configuration
└── tests/                          # Unit, OCR, preview, restart-persistence & server tests
```

## Quick Start (Fresh Clone)

```bash
# 1. Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install the package and dependencies
pip install -e ".[dev]"

# 3. (Optional) Enable Online AI mode in .env — leave skipped for 100% Offline Study mode!
cp .env.example .env

# 4. Launch the AI Study Assistant web app
python -m uvicorn ai_study_assistant.server:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

## Verification & Benchmarking

```bash
# Run retrieval benchmark
python -m ai_study_assistant.eval

# Run strict type-checking, linting, and tests
mypy src tests --strict
ruff check .
pytest -v --tb=short
```
