FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheel first so cloud free tiers stay fast and lightweight
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY frontend ./frontend
COPY app.py ./

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu .

RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data/workspaces \
    && chown -R appuser:appuser /app

USER appuser

ENV HOME=/home/appuser \
    PYTHONUNBUFFERED=1 \
    STUDY_HOST=0.0.0.0 \
    STUDY_WORKSPACE_DIR=/app/data/workspaces

EXPOSE 7860

CMD ["sh", "-c", "uvicorn ai_study_assistant.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
